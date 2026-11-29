"""Daily out-of-sample extensions using the ETF main panel and matched forecast origins."""

import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .data import price_panel, ASSETS, Panel
from .run import run
from .crypto import couple, RELEASE
from .diffusion import Diffusion


def read_chart(path):
    chart = json.loads(path.read_bytes())["chart"]["result"][0]
    time = pd.to_datetime(chart["timestamp"], unit="s", utc=True)
    dates = (
        time.tz_convert(chart["meta"]["exchangeTimezoneName"])
        .normalize()
        .tz_localize(None)
    )
    frame = pd.DataFrame(chart["indicators"]["quote"][0], index=dates)
    if dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError(f"Invalid calendar in {path}")
    return frame


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def index_history(root):
    series = [
        read_chart(path)["close"].rename(path.stem)
        for path in sorted(root.glob("*.json"))
    ]
    # Calculate local one-session returns before taking the cross-market calendar intersection.
    common = pd.concat(
        [s.pct_change(fill_method=None) for s in series], axis=1
    ).dropna()
    if (
        common.empty
        or common.index[-1] >= pd.Timestamp("2005")
        or common.shape[1] != 12
    ):
        raise ValueError("Invalid index pretraining sample")
    return common


class DailyKronos:
    def __init__(self, marginals, warm_returns):
        self.marginals = marginals
        self.pit = []
        self.index = 0
        for r in warm_returns:
            self.observe(r)

    def fit(self, history, features):
        pass  # Frozen pretrained model; dependence is updated online below.

    def sample(self, n, features, rng):
        values = self.marginals[self.index]
        if len(values) != n:
            raise ValueError("Path count mismatch")
        return couple(values, self.pit[-252:], rng)

    def observe(self, returns):
        values = self.marginals[self.index]
        self.pit.append(((values < returns).sum(0) + 0.5) / (len(values) + 1))
        self.index += 1


def marginals(root, cache, model_dir, prices, origins, seed, n):
    import torch
    from .crypto import KronosMarginals
    from .kronos_daily import sample_day

    expected = {
        "mini": "a7d5f37e2e9fbd9891f7d7d4f72574512dd1f704fee14223e0a8cd0fbf54197c",
        "tokenizer": "b97ec46b3b72160509e289183eaf7bdf5f0dac5bb9b49522f6d46638a99a8717",
    }
    for part, digest in expected.items():
        if sha(model_dir / part / "model.safetensors") != digest:
            raise ValueError("Expected the pinned " + part + " checkpoint")
    cache.mkdir(parents=True, exist_ok=True)
    predictor = KronosMarginals(model_dir, seed).predictor
    torch.set_num_threads(1)
    slices = []
    for j, symbol in enumerate(ASSETS):
        src = root / (symbol + ".json")
        key = hashlib.sha256(
            (
                sha(src)
                + sha(Path("data/etf_prices.csv"))
                + str((origins[0], origins[-1], seed, n, 24, "v1"))
            ).encode()
        ).hexdigest()[:18]
        file = cache / f"{symbol}_{key}.npy"
        if not file.exists():
            frame = read_chart(src)
            if not origins.isin(frame.index).all():
                raise ValueError("Missing ETF bars: " + symbol)
            frame = frame.loc[frame.index.intersection(prices.index)].copy()
            ohlc = frame[["open", "high", "low", "close"]].mul(
                prices.loc[frame.index, symbol] / frame.close, axis=0
            )
            # Rebase the raw OHLC to the study's adjusted closing prices for the same dates.
            frame = ohlc.assign(volume=frame.volume, amount=ohlc.mean(1) * frame.volume)
            if not np.isfinite(frame).all().all() or (frame.close <= 0).any():
                raise ValueError("Invalid bars: " + symbol)
            x = frame.to_numpy(dtype="float32")
            idx = frame.index
            stamps = np.stack(
                [idx.minute, idx.hour, idx.weekday, idx.day, idx.month], axis=1
            )
            draws = []
            first = time.monotonic()
            for k, t in enumerate(frame.index.get_indexer(origins)):
                if t < 24:
                    raise ValueError("Insufficient history")
                rng = torch.Generator().manual_seed(seed * 100000003 + j * 100000 + k)
                draws.append(
                    sample_day(
                        predictor,
                        x[t - 24 : t],
                        stamps[t - 24 : t],
                        n,
                        rng,
                        verify=k == 0,
                    )
                )
            tmp = file.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.save(stream, np.stack(draws))
            tmp.replace(file)
            print(
                symbol,
                len(draws),
                "bars",
                round(time.monotonic() - first, 1),
                "seconds",
                flush=True,
            )
        slices.append(np.load(file))
    return np.stack(slices, axis=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("experiment", choices=["kronos", "pretrain", "macro", "combined"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--backbone", choices=["mlp", "dit"], default="mlp")
    p.add_argument("--root", type=Path, default=Path("data/extension"))
    args = p.parse_args()
    if args.experiment == "kronos" and (not args.model_dir or args.backbone != "mlp"):
        p.error("Kronos requires --model-dir and uses the matched MLP comparison")
    source = Path("data/etf_prices.csv")
    panel = price_panel(source)
    dates = panel.returns.index
    first = dates.searchsorted("2015")
    seed = args.seed
    features = panel.features
    n = 1000
    provenance = dict(price_sha256=sha(source), seed=seed)
    if args.experiment in ("macro", "combined"):
        macro_file = args.root / "macro_asof.parquet"
        daily = pd.read_parquet(macro_file).loc[dates]
        features = daily.to_numpy()
        provenance.update(features=list(daily), macro_sha256=sha(macro_file))
    model = None
    if args.experiment in ("pretrain", "combined"):
        indices = index_history(args.root / "indices")
        model = Diffusion(seed, backbone=args.backbone)
        # Neutral macro channels during historical pretraining. Finetuning recomputes all scales.
        model.fit(indices.to_numpy(), np.zeros((len(indices), features.shape[1])))
        # Give the downstream ETF fit the same training-step budget as the cold-start control.
        model.finetune_steps = 420
        provenance.update(
            pretrain_start=str(indices.index[0].date()),
            pretrain_end=str(indices.index[-1].date()),
            pretrain_days=len(indices),
            indices=list(indices),
            index_sha256={
                p.stem: sha(p) for p in (args.root / "indices").glob("*.json")
            },
        )
    if args.experiment == "kronos":
        n = 500
        warm = dates.searchsorted(RELEASE)
        first = warm + 32
        prices = pd.read_csv(source, index_col=0, parse_dates=True)
        draws = marginals(
            args.root / "etf",
            args.root / "kronos_cache",
            args.model_dir,
            prices,
            dates[warm:],
            seed,
            n,
        )
        model = DailyKronos(draws, panel.returns.iloc[warm:first].to_numpy())
        provenance.update(
            pit_start=str(dates[warm].date()),
            warmup=32,
            checkpoint_sha256=sha(args.model_dir / "mini/model.safetensors"),
            tokenizer_sha256=sha(args.model_dir / "tokenizer/model.safetensors"),
        )
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    base_weights = np.load("results/main/portfolios.npz")
    weights = base_weights["weights"][first - dates.searchsorted("2015") :]
    names = list(base_weights["names"])
    manifest = dict(
        start=str(dates[first].date()),
        end=str(dates[-1].date()),
        test_days=int(len(dates) - first),
        train_days=int(first),
        refit=252,
        scenarios=n,
        assets=ASSETS,
        experiment=args.experiment,
        **provenance,
    )
    if args.backbone == "dit":
        manifest["backbone"] = "dit"
    dest = folder / "manifest.json"
    if dest.exists() and json.loads(dest.read_text()) != manifest:
        raise ValueError("Different experiment already present")
    dest.write_text(json.dumps(manifest, indent=2))
    np.savez_compressed(
        folder / "portfolios.npz",
        weights=weights,
        names=names,
        returns=panel.returns.iloc[first:].to_numpy(),
    )
    engines = (
        ["g1", "fhs", "kronos"]
        if args.experiment == "kronos"
        else ["g1dit" if args.backbone == "dit" else "g1"]
    )
    for engine in engines:
        f, q = run(
            Panel(panel.returns, features, panel.event),
            first,
            len(dates),
            engine,
            seed,
            n,
            252,
            False,
            (names, weights),
            model=model if engine == engines[-1] else None,
            log_refits=True,
        )
        forecast_path = folder / f"{engine}-{seed}.parquet"
        tmp = forecast_path.with_suffix(".tmp")
        f.to_parquet(tmp, index=False)
        tmp.replace(forecast_path)
        np.savez_compressed(folder / f"{engine}-{seed}-quality.npz", observations=q)
    print(folder, "complete", flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
