"""Daily long-only, cash-permitted allocation under a joint-scenario CVaR constraint."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits
from .data import price_panel
from .diffusion import Diffusion
from .engines import FHS
from .calibration import GRID, quantiles, integrate, Tracker


def allocate(scenarios, mean, additive, budget=0.015, level=0.975):
    """Cutting planes for the exact empirical CVaR of equally weighted scenarios."""
    n, d = scenarios.shape
    k = round(n * (1 - level))
    if not np.isclose(k, n * (1 - level)):
        raise ValueError("Tail mass must span complete draws")
    rows = [np.ones(d)]
    bounds = [1.0]
    for _ in range(200):
        sol = linprog(
            -mean, A_ub=rows, b_ub=bounds, bounds=[(0, 0.30)] * d, method="highs"
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        w = sol.x
        idx = np.argpartition(-(scenarios @ w), -k)[-k:]
        gradient = -scenarios[idx].mean(0) + additive
        risk = gradient @ w
        if risk <= budget + 2e-7:
            return w, risk
        rows.append(gradient)
        bounds.append(budget)
    raise RuntimeError("CVaR cutting plane did not converge")


def main(seed, engine):
    p = price_panel(Path("data/etf_prices.csv"))
    r = p.returns.to_numpy()
    first = p.returns.index.searchsorted("2015")
    model = Diffusion(seed) if engine == "g1" else FHS()
    rng = np.random.default_rng(seed)
    states = {s: Tracker(1, "gate") for s in ["raw", "gate"]}
    buffers = {s: 0.0 for s in states}
    old = {s: np.zeros(r.shape[1]) for s in states}
    rows = []
    for t in range(first, len(r)):
        if (t - first) % 252 == 0:
            model.fit(r[:t], p.features[:t])
        sc = model.sample(1000, p.features[t], rng)
        mean = r[t - 252 : t].mean(0)
        for mode, state in states.items():
            w, risk = allocate(sc, mean, buffers[mode] if mode == "gate" else 0.0)
            gross = w @ r[t]
            trade = np.abs(w - old[mode]).sum()
            exp = w.sum()
            # Maintain a per-unit buffer for the next chosen risky basket, including cash days.
            unit = w / exp if exp > 1e-9 else np.ones(len(w)) / len(w)
            losses = np.sort(-sc @ unit)[:, None]
            raw = quantiles(losses, GRID[None])
            q = state.forecast(raw, losses)
            state.update(np.array([-r[t] @ unit]), q, losses.std(0), losses)
            nextq = state.forecast(raw, losses)
            tail = nextq[:, -1] + losses[-1] - raw[:, -1]
            buffers[mode] = float(
                (integrate(nextq, tail) - integrate(raw, losses[-1]))[0, 1]
            )
            rows.append((p.returns.index[t], mode, trade, exp, gross, risk, *w))
            old[mode] = w * (1 + r[t]) / (1 + gross)
        model.observe(r[t])
    folder = Path("results/completion/allocation")
    folder.mkdir(exist_ok=True)
    d = pd.DataFrame(
        rows,
        columns=[
            "date",
            "mode",
            "turnover",
            "exposure",
            "gross_return",
            "forecast_cvar",
            *p.returns.columns,
        ],
    )
    d.to_parquet(folder / f"{engine}-{seed}.parquet", index=False)
    sums = []
    for name, g in d.groupby("mode"):
        for bp in [0, 5, 10]:
            net = g.gross_return - g.turnover * bp / 10000
            wealth = np.r_[1, (1 + net).cumprod()]
            sums.append(
                (
                    name,
                    bp,
                    len(g),
                    g.turnover.mean(),
                    wealth[-1],
                    1 - np.min(wealth / np.maximum.accumulate(wealth)),
                    g.forecast_cvar.max(),
                )
            )
    pd.DataFrame(
        sums,
        columns=[
            "mode",
            "cost_bp",
            "days",
            "mean_turnover",
            "terminal_wealth",
            "max_drawdown",
            "max_forecast_cvar",
        ],
    ).to_csv(folder / f"{engine}-{seed}.csv", index=False)
    print(engine, seed, len(d), flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        for seed in [11, 29, 47]:
            for eng in ["g1", "fhs"]:
                main(seed, eng)
