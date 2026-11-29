"""Prepare complete UTC bars and compare engines on exactly matching forecast origins."""

import argparse
from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import t as student
from threadpoolctl import threadpool_limits
from .calibration import GRID, MAIN, quantiles, integrate, Tracker
from .data import Panel, portfolio_weights
from .run import run

SYMBOLS = ["BTCUSDT", "ETHUSDT"]
COLUMNS = ["open", "high", "low", "close", "volume", "amount"]
# Both pinned HF revisions were published on 2025-09-09 (UTC).
RELEASE = pd.Timestamp("2025-09-10")


def load_bars(root, minutes):
    bars = []
    for symbol in SYMBOLS:
        frame = pd.read_csv(
            root / f"{symbol}-1m-2025-10.zip",
            header=None,
            usecols=[0, 1, 2, 3, 4, 5, 7],
        )
        frame.columns = ["time"] + COLUMNS
        frame.index = pd.to_datetime(frame.pop("time"), unit="us")
        if not np.all(np.diff(frame.index.asi8) == 60_000_000_000):
            raise ValueError("Minute archive has a gap, duplicate or disorder")
        # A left-closed bin is only available at its right end.
        out = frame.resample(f"{minutes}min", label="right", closed="left")
        bar = out.agg(
            dict(
                open="first",
                high="max",
                low="min",
                close="last",
                volume="sum",
                amount="sum",
            )
        )
        bars.append(bar[out.size() == minutes])
    if not bars[0].index.equals(bars[1].index):
        raise ValueError("Asset calendars differ")
    return bars


class KronosMarginals:
    def __init__(self, root, seed):
        import torch

        sys.path.insert(0, str(root.resolve()))
        from model import Kronos, KronosTokenizer, KronosPredictor

        torch.set_num_threads(2)
        torch.manual_seed(seed)
        tok = KronosTokenizer.from_pretrained(str(root / "tokenizer")).eval()
        model = Kronos.from_pretrained(str(root / "mini")).eval()
        self.predictor = KronosPredictor(model, tok, device="cpu", max_context=128)

    def sample(self, bars, t, n, context):
        # Repeated series occupy separate batch slots, keeping every stochastic draw.
        # The upstream sample_count parameter would average paths internally.
        samples = []
        for frame in bars:
            hist = frame.iloc[t - context : t]
            x = hist[COLUMNS].to_numpy(dtype=np.float32)
            mean, sd = x.mean(0), x.std(0) + 1e-5
            x = np.clip((x - mean) / sd, -5, 5)

            def stamps(index):
                return np.array(
                    [index.minute, index.hour, index.weekday, index.day, index.month]
                ).T

            prev = stamps(hist.index)
            future = stamps(frame.index[t : t + 1])
            paths = []
            for offset in range(0, n, 32):
                k = min(32, n - offset)

                def batch(values):
                    return np.broadcast_to(values, (k, *values.shape)).copy()

                pred = self.predictor.generate(
                    batch(x), batch(prev), batch(future), 1, 1.0, 0, 0.9, 1, False
                )
                paths.extend(
                    (pred[:, -1, 3] * sd[3] + mean[3]) / hist.close.iloc[-1] - 1
                )
            samples.append(paths)
        return np.array(samples).T


def couple(marginal, pit, rng, df=6):
    transformed = student.ppf(np.asarray(pit), df)
    corr = np.corrcoef(transformed.T)
    corr = np.nan_to_num(corr, nan=0)
    np.fill_diagonal(corr, 1)
    corr = 0.97 * corr + 0.03 * np.eye(len(corr))
    z = rng.multivariate_normal(np.zeros(len(corr)), corr, size=len(marginal))
    u = student.cdf(z * np.sqrt(df / rng.chisquare(df, size=(len(z), 1))), df)
    # Rank rearrangement keeps every empirical marginal draw exactly once.
    rank = np.argsort(np.argsort(u, axis=0), axis=0)
    return np.take_along_axis(np.sort(marginal, axis=0), rank, axis=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archives", type=Path, default=Path("data/crypto"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--minutes", choices=[15, 60], type=int, default=15)
    p.add_argument("--bars", type=int, default=192)
    p.add_argument("--paths", type=int, default=500)
    p.add_argument("--start", default="2025-10-10")
    p.add_argument("--kronos-dir", type=Path)
    p.add_argument("--context", type=int, default=24)
    args = p.parse_args()
    bars = load_bars(args.archives, args.minutes)
    prices = pd.concat([f.close for f in bars], axis=1, keys=SYMBOLS)
    r = prices.pct_change().dropna()
    panel = Panel(r, np.zeros((len(r), 0)), np.full(len(r), "normal", dtype=object))
    start = r.index.searchsorted(args.start)
    end = start + args.bars
    warm = 32
    if (
        start < max(126, warm + args.context)
        or end > len(r)
        or args.bars < 1
        or args.paths < 32
    ):
        p.error("not enough history or future observations for this experiment")
    if args.kronos_dir and r.index[start - warm] < RELEASE:
        p.error("Kronos forecasts must postdate the pinned model and tokenizer")
    args.out.mkdir(parents=True, exist_ok=True)
    names, w = portfolio_weights(r.to_numpy()[:start], SYMBOLS)
    # Fixed equal-weight portfolio isolates scenario forecasts in the frequency comparison.
    weights = np.repeat(w[None, :, :1], args.bars, axis=0)
    manifest = dict(
        test_days=args.bars,
        unit=f"{args.minutes}min bars",
        assets=SYMBOLS,
        scenarios=args.paths,
        train_bars=int(start),
        start=str(r.index[start]),
        end=str(r.index[end - 1]),
        seed=11,
        context=args.context,
        pit_warmup=warm,
        kronos=bool(args.kronos_dir),
        archives={
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(args.archives.glob("*.zip"))
        },
    )
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        p.error("output directory holds a different crypto experiment")
    manifest_path.write_text(json.dumps(manifest, indent=2))
    np.savez_compressed(
        args.out / "portfolios.npz",
        weights=weights,
        returns=r.iloc[start:end],
        names=["equal"],
    )
    with threadpool_limits(1):
        for engine in ["g1", "fhs"]:
            f, q = run(
                panel,
                start,
                end,
                engine,
                11,
                args.paths,
                252,
                False,
                (["equal"], weights),
            )
            f.to_parquet(args.out / f"{engine}-11.parquet", index=False)
            np.savez_compressed(args.out / f"{engine}-11-quality.npz", observations=q)
    from .realized import minute_variation, realized_forecasts

    rv = minute_variation(args.archives, SYMBOLS, args.minutes)
    realized_forecasts(panel, start, end, rv).to_parquet(
        args.out / "realized-11.parquet", index=False
    )
    if not args.kronos_dir:
        return
    model = KronosMarginals(args.kronos_dir, 11)
    rng = np.random.default_rng(951)
    pit, rows, observations = [], [], []
    tracker = Tracker(1, "gate")
    now = time.monotonic()
    for t in range(start - warm, end):
        values = model.sample(bars, t + 1, args.paths, args.context)
        actual = r.iloc[t].to_numpy()
        if t >= start:
            joint = couple(values, pit[-252:], rng)
            samples = np.sort(-joint.mean(1))[:, None]
            raw = quantiles(samples, GRID[None])
            q = tracker.forecast(raw, samples)
            loss = np.array([-actual.mean()])
            for mode, v in [("raw", raw), ("gate", q)]:
                es = integrate(v, v[:, -1] + samples[-1] - raw[:, -1])
                for k in MAIN:
                    rows.append(
                        (
                            r.index[t],
                            "equal",
                            mode,
                            GRID[k],
                            loss[0],
                            v[0, k],
                            es[0, k],
                            tracker.rate[0, k] if mode == "gate" else 0,
                            tracker.log_gate[0, k] if mode == "gate" else 0,
                            "normal",
                        )
                    )
            tracker.update(loss, q, samples.std(0), samples)
            observations.append(np.r_[joint[0], actual, joint.mean(0), joint.std(0)])
        pit.append(((values < actual).sum(0) + 0.5) / (len(values) + 1))
        if (t - start + warm + 1) % 16 == 0:
            print(r.index[t], round(time.monotonic() - now, 1), "seconds", flush=True)
    pd.DataFrame(rows, columns=f.columns).to_parquet(
        args.out / "kronos-11.parquet", index=False
    )
    np.savez_compressed(
        args.out / "kronos-11-quality.npz", observations=np.stack(observations)
    )


if __name__ == "__main__":
    main()
