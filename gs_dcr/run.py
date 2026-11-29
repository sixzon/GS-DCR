"""python -m gs_dcr.run --help"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .data import ASSETS, price_panel, synthetic, portfolio_weights
from .engines import HS, FHS, DCC, pot
from .calibration import GRID, MAIN, quantiles, integrate, Tracker

MODES = ["raw", "aci", "gate", "var_only", "experts"]


def run(
    panel,
    start,
    end,
    engine,
    seed,
    n,
    period,
    independent,
    portfolios,
    model=None,
    log_refits=False,
):
    if model is None and engine in ("g1", "g1dit"):
        from .diffusion import Diffusion

        model = Diffusion(seed, backbone="dit" if engine == "g1dit" else "mlp")
    elif model is None:
        model = {"hs": HS, "fhs": FHS, "dcc": DCC}[engine]()
    rng = np.random.default_rng(seed)
    ref_rng = np.random.default_rng(np.random.SeedSequence([seed, 541]))
    r = panel.returns.to_numpy()
    names, weights = portfolios
    states = {mode: Tracker(len(names), mode) for mode in ["aci", "gate", "experts"]}
    ref_state = Tracker(len(names), "gate")
    forecasts, quality = [], []
    modes = MODES if engine in ("g1", "g1dit", "fhs", "kronos") else ["raw"]
    for i, t in enumerate(range(start, end)):
        if i % period == 0:
            if log_refits:
                print(
                    engine,
                    seed,
                    panel.returns.index[t].date(),
                    i,
                    "/",
                    end - start,
                    flush=True,
                )
            model.fit(r[:t], panel.features[:t])
        w = weights[i]
        if engine == "hs":
            scenarios = model.history
        else:
            scenarios = model.sample(n, panel.features[t], rng)
        if not np.isfinite(scenarios).all():
            raise FloatingPointError(
                f"{engine} seed {seed} produced non-finite scenarios at {panel.returns.index[t]}"
            )
        samples = np.sort(-scenarios @ w, axis=0)
        raw = quantiles(samples, GRID[None])
        raw_es = integrate(raw, samples[-1])
        actual = -r[t] @ w
        scale = np.maximum(samples.std(0), 1e-8)
        predicted = {}
        for mode in modes:
            if mode in ("raw", "var_only"):
                continue
            state = states[mode]
            q = state.forecast(raw, samples)
            # Extend the last calibrated segment with the raw terminal tail spread.
            es = integrate(q, q[:, -1] + samples[-1] - raw[:, -1])
            predicted[mode] = (q, es, state.rate.copy(), state.log_gate.copy())
            state.update(actual, q, scale, samples)
        zero = np.zeros_like(raw)
        predicted["raw"] = (raw, raw_es, zero, zero)
        if "var_only" in modes:
            q, _, rate, gate = predicted["gate"]
            predicted["var_only"] = (q, np.maximum(raw_es, q), rate, gate)
        if engine == "fhs":
            q, e = pot(-model.pool() @ w, GRID)
            predicted["pot"] = (q, e, zero, zero)
        if independent:
            draws = model.sample(n * len(names), panel.features[t], ref_rng).reshape(
                len(names), n, -1
            )
            if not np.isfinite(draws).all():
                raise FloatingPointError(
                    f"{engine} seed {seed} produced non-finite independent draws at {panel.returns.index[t]}"
                )
            losses = np.sort(-np.einsum("pnk,kp->np", draws, w), axis=0)
            base = quantiles(losses, GRID[None])
            q = ref_state.forecast(base, losses)
            e = integrate(q, q[:, -1] + losses[-1] - base[:, -1])
            predicted["independent"] = (
                q,
                e,
                ref_state.rate.copy(),
                ref_state.log_gate.copy(),
            )
            ref_state.update(actual, q, losses.std(0), losses)
        for mode, (q, e, rate, gate) in predicted.items():
            for j, name in enumerate(names):
                for k in MAIN:
                    forecasts.append(
                        (
                            panel.returns.index[t],
                            name,
                            mode,
                            GRID[k],
                            actual[j],
                            q[j, k],
                            e[j, k],
                            rate[j, k],
                            gate[j, k],
                            panel.event[t],
                        )
                    )
        # One conditional draw per day gives a chronology for temporal diagnostics.
        # Use a separate stream so diagnostics never perturb forecast draws.
        idx = np.random.default_rng(np.random.SeedSequence([seed, t, 73])).integers(
            len(scenarios)
        )
        quality.append(
            np.r_[scenarios[idx], r[t], scenarios.mean(axis=0), scenarios.std(axis=0)]
        )
        model.observe(r[t])
    cols = [
        "date",
        "portfolio",
        "mode",
        "level",
        "loss",
        "var",
        "es",
        "gamma",
        "log_gate",
        "event",
    ]
    return pd.DataFrame(forecasts, columns=cols), np.stack(quality)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prices", type=Path, default=Path("data/etf_prices.csv"))
    p.add_argument("--assets", nargs="+", default=ASSETS)
    p.add_argument(
        "--macro", default="^VIX", help="lagged close column, empty string disables"
    )
    p.add_argument("--synthetic", action="store_true")
    p.add_argument(
        "--skip-incomplete",
        action="store_true",
        help="exclude both one-session returns touching a missing close",
    )
    p.add_argument(
        "--start", help="first forecast date (default 2015-01-01 or synthetic row 600)"
    )
    p.add_argument("--days", type=int)
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    p.add_argument(
        "--engines",
        choices=["hs", "fhs", "dcc", "g1", "g1dit"],
        nargs="+",
        default=["hs", "fhs", "dcc", "g1"],
    )
    p.add_argument("--scenarios", type=int, default=1000)
    p.add_argument("--refit", type=int, default=252)
    p.add_argument(
        "--h2",
        action="store_true",
        help="draw fresh scenarios per portfolio for each selected diffusion seed",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    panel = (
        synthetic()
        if args.synthetic
        else price_panel(args.prices, args.assets, args.macro, args.skip_incomplete)
    )
    prices = panel.returns
    start = (
        prices.index.searchsorted(args.start)
        if args.start
        else (600 if args.synthetic else prices.index.searchsorted("2015"))
    )
    end = min(len(prices), start + args.days) if args.days is not None else len(prices)
    if not (126 <= start < end) or args.refit < 1 or args.scenarios < 100:
        p.error(
            "require 126 warmup days, a nonempty test interval, refit >= 1 and scenarios >= 100"
        )
    args.out.mkdir(parents=True, exist_ok=True)
    source = (
        "synthetic-v1-seed73"
        if args.synthetic
        else hashlib.sha256(args.prices.read_bytes()).hexdigest()
    )
    manifest = dict(
        source=source,
        assets=list(prices),
        start=str(prices.index[start].date()),
        end=str(prices.index[end - 1].date()),
        train_days=int(start),
        test_days=int(end - start),
        scenarios=args.scenarios,
        refit=args.refit,
        macro=None if args.synthetic else args.macro,
    )
    if args.skip_incomplete:
        manifest["missing_price_policy"] = (
            "drop both adjacent one-session returns before filtering dates"
        )
    m = args.out / "manifest.json"
    if m.exists() and json.loads(m.read_text()) != manifest:
        p.error("output directory already holds a different configuration")
    m.write_text(json.dumps(manifest, indent=2))
    r = prices.to_numpy()
    portfolios = [portfolio_weights(r[:t], list(prices)) for t in range(start, end)]
    names = portfolios[0][0]
    weights = np.stack([w for _, w in portfolios])
    np.savez_compressed(
        args.out / "portfolios.npz", weights=weights, returns=r[start:end], names=names
    )
    with threadpool_limits(1):
        for engine in args.engines:
            for seed in args.seeds[:1] if engine == "hs" else args.seeds:
                now = time.monotonic()
                df, quality = run(
                    panel,
                    start,
                    end,
                    engine,
                    seed,
                    args.scenarios,
                    args.refit,
                    args.h2 and engine in ("g1", "g1dit"),
                    (names, weights),
                )
                key = f"{engine}-{seed}"
                dest = args.out / f"{key}.parquet"
                df.to_parquet(dest.with_suffix(".tmp"), index=False)
                os.replace(dest.with_suffix(".tmp"), dest)
                np.savez_compressed(
                    args.out / f"{key}-quality.npz", observations=quality
                )
                print(
                    key,
                    len(df),
                    round(time.monotonic() - now, 1),
                    "seconds",
                    flush=True,
                )


if __name__ == "__main__":
    main()
