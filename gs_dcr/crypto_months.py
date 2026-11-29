"""Full October and November forward evaluation, using September as warm-up."""

import argparse
import os
import tempfile
from pathlib import Path
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .crypto import SYMBOLS, COLUMNS, RELEASE, KronosMarginals
from .data import Panel
from .run import run
from .realized import realized_forecasts
from .extension import DailyKronos, sha

MONTHS = ["2025-09", "2025-10", "2025-11"]


def inputs(freq):
    bars, closes, digests = [], [], {}
    for sym in SYMBOLS:
        pieces = []
        for month in MONTHS:
            path = Path("data/crypto") / f"{sym}-1m-{month}.zip"
            digests[path.name] = sha(path)
            f = pd.read_csv(path, header=None, usecols=[0, 1, 2, 3, 4, 5, 7])
            f.columns = ["time", *COLUMNS]
            f.index = pd.to_datetime(f.pop("time"), unit="us")
            pieces.append(f)
        f = pd.concat(pieces)
        expected = pd.date_range(MONTHS[0], "2025-12-01", inclusive="left", freq="min")
        if not f.index.equals(expected):
            raise ValueError(f"Incomplete {sym} minute archive")
        closes.append(f.close)
        bars.append(
            f.resample(f"{freq}min", label="right", closed="left").agg(
                dict(
                    open="first",
                    high="max",
                    low="min",
                    close="last",
                    volume="sum",
                    amount="sum",
                )
            )
        )
    px = pd.concat(closes, axis=1)
    key = px.index.floor(f"{freq}min")
    base = px.shift().iloc[::freq].set_axis(key.unique()).reindex(key).to_numpy()
    value = (px.to_numpy() / base).mean(1).reshape(-1, freq)
    rr = value / np.column_stack((np.ones(len(value)), value[:, :-1])) - 1
    variation = pd.Series((rr**2).sum(1), index=bars[0].index)
    r = pd.concat([b.close for b in bars], axis=1, keys=SYMBOLS).pct_change().iloc[1:]
    panel = Panel(r, np.empty((len(r), 0)), np.full(len(r), "normal", object))
    return bars, panel, variation, digests


def experiment(freq, seed, kind, cache_symbols=None, cache_from=0):
    bars, panel, variation, digests = inputs(freq)
    dates = panel.returns.index
    # Bins represent (previous close,current close], grouped by the opening month.
    first = dates.searchsorted("2025-10-01", side="right")
    folder = Path(f"results/completion/crypto{freq}")
    folder.mkdir(parents=True, exist_ok=True)
    weights = np.full((len(dates) - first, 2, 1), 0.5)
    meta = dict(
        start=str(dates[first]),
        end=str(dates[-1]),
        test_days=len(weights),
        unit=f"{freq}min",
        train_bars=int(first),
        assets=SYMBOLS,
        archives=digests,
        scenarios=500,
        refit=252,
    )
    (folder / "manifest.json").write_text(json.dumps(meta, indent=2))
    if kind == "base":
        np.savez_compressed(
            folder / "portfolios.npz",
            weights=weights,
            names=["equal"],
            returns=panel.returns.iloc[first:],
        )
        if seed == 11:
            realized_forecasts(panel, first, len(dates), variation).to_parquet(
                folder / "realized-11.parquet"
            )
        models = [("g1", None), ("fhs", None)]
    else:
        import torch
        from .kronos_daily import sample_day

        predictor = KronosMarginals(
            Path(os.environ.get("GSDCR_KRONOS_DIR", "/tmp/gsdcr-model")), seed
        ).predictor
        torch.set_num_threads(1)
        cache = folder / "marginals"
        cache.mkdir(exist_ok=True)
        warm = first - 32
        assert dates[warm] >= RELEASE
        blocks = []
        for j, b in enumerate(bars):
            if cache_symbols and SYMBOLS[j] not in cache_symbols:
                continue
            x = b.to_numpy("float32")
            ix = b.index
            stamps = np.stack(
                [ix.minute, ix.hour, ix.weekday, ix.day, ix.month], axis=1
            )
            pieces = []
            for i in range(warm, len(dates), 64):
                if cache_symbols and i - warm < cache_from:
                    continue
                dest = cache / f"{SYMBOLS[j]}-{seed}-{i}.npy"
                if not dest.exists():
                    draws = []
                    for t in range(i, min(i + 64, len(dates))):
                        k = t + 1
                        rng = torch.Generator().manual_seed(
                            seed * 100000003 + j * 100000 + t
                        )
                        draws.append(
                            sample_day(
                                predictor,
                                x[k - 24 : k],
                                stamps[k - 24 : k],
                                500,
                                rng,
                                verify=t == warm,
                            )
                        )
                    with tempfile.NamedTemporaryFile(
                        dir=cache, suffix=".tmp", delete=False
                    ) as out:
                        np.save(out, draws)
                    Path(out.name).replace(dest)
                pieces.append(np.load(dest))
                if (i - warm) % 512 == 0:
                    print(
                        freq,
                        seed,
                        SYMBOLS[j],
                        i - warm,
                        "/",
                        len(dates) - warm,
                        flush=True,
                    )
            if not cache_symbols:
                blocks.append(np.concatenate(pieces))
        if cache_symbols:
            return
        models = [
            (
                "kronos",
                DailyKronos(
                    np.stack(blocks, axis=2), panel.returns.iloc[warm:first].to_numpy()
                ),
            )
        ]
    for name, model in models:
        dest = folder / f"{name}-{seed}.parquet"
        if dest.exists():
            continue
        f, q = run(
            panel,
            first,
            len(dates),
            name,
            seed,
            500,
            252,
            False,
            (["equal"], weights),
            model=model,
        )
        f.to_parquet(dest, index=False)
        np.savez_compressed(folder / f"{name}-{seed}-quality.npz", observations=q)
        print(dest, len(f), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["base", "kronos"])
    p.add_argument("--minutes", type=int, choices=[15, 60], required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    p.add_argument(
        "--cache-symbols",
        choices=SYMBOLS,
        nargs="+",
        help="precompute just these Kronos marginal archives",
    )
    p.add_argument(
        "--cache-from",
        type=int,
        default=0,
        help="first warm-up-relative block offset for cache-only work",
    )
    a = p.parse_args()
    with threadpool_limits(1):
        for s in a.seeds:
            experiment(a.minutes, s, a.kind, a.cache_symbols, a.cache_from)
