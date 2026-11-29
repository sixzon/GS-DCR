"""Apply direct and online comparator entry points to causal portfolio paths."""

import argparse
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from . import comparators, direct, feedback
from .data import price_panel, portfolio_weights


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["direct", "comparators", "feedback"])
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 29, 47])
    a = p.parse_args()
    folder = Path("results/main")
    file = Path("data/etf_prices.csv")
    panel = price_panel(file)
    r = panel.returns.to_numpy()
    start = panel.returns.index.searchsorted("2015")
    cached = np.load(folder / "portfolios.npz")
    names = list(cached["names"])
    base = cached["weights"]
    past = np.broadcast_to(1 / r.shape[1], (start, r.shape[1], len(names))).copy()
    for t in range(126, start):
        past[t] = portfolio_weights(r[:t], list(panel.returns))[1]
    # Use identical causal P&L histories in training and the live test for each rule.
    returns = np.einsum("td,tdp->tp", r, np.concatenate((past, base)))
    for seed in a.seeds:
        for j, name in enumerate(names):
            dest = Path("results/completion/comparators") / name
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "manifest.json").write_text((folder / "manifest.json").read_text())
            fn = {
                "feedback": "g1control",
                "comparators": "rwc",
                "direct": "transformer",
            }[a.kind]
            if (dest / f"{fn}-{seed}.parquet").exists():
                continue
            if a.kind == "comparators":
                comparators.main(folder, file, seed, name, returns[:, j], dest)
            elif a.kind == "direct":
                direct.main(
                    folder, file, seed, name, returns[:, j], dest, fit_gas=seed == 11
                )
            else:
                feedback.evaluate(folder, file, seed, name, base[:, :, j], dest)
            print(a.kind, seed, name, flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
