"""Additional equal-weight baselines and a two-state regime conditioning ablation."""

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import expit, logit
from scipy.stats import norm
from threadpoolctl import threadpool_limits
from .calibration import GRID, MAIN, integrate
from .data import price_panel
from .run import run


def hmm_probability(values):
    """Filtered high-vol state. Prespecified transition and Gaussian emission parameters."""
    logvol = pd.Series(values).rolling(20).std().shift().clip(lower=1e-7).apply(np.log)
    past = logvol.shift().rolling(126, min_periods=30)
    signal = ((logvol - past.mean()) / past.std().clip(lower=0.05)).fillna(0).to_numpy()
    probability, posterior = 0.5, []
    for z in signal:
        prior = 0.025 + 0.95 * probability
        probability = expit(
            logit(prior) + norm.logpdf(z, 0.8, 1) - norm.logpdf(z, -0.8, 1)
        )
        posterior.append(probability)
    return np.array(posterior)


def caviar_path(y, params, initial):
    offset, persistence, shock = params
    sequence = lfilter(
        [1], [1, -persistence], offset + shock * np.abs(y), zi=[persistence * initial]
    )[0]
    return np.r_[initial, sequence]


def caviar_fit(y, level):
    initial = np.quantile(y, level)

    def loss(par):
        d = y - caviar_path(y, par, initial)[:-1]
        return np.mean(np.maximum(level * d, (level - 1) * d))

    opt = minimize(
        loss,
        [0.06, 0.9, 0.12],
        method="Powell",
        bounds=[(0.00001, 2.0), (0.0, 0.998), (0, 2.0)],
    )
    return opt.x, caviar_path(y, opt.x, initial)[-1]


def main(folder, prices, seed=11, name="equal", portfolio_return=None, output=None):
    from lightgbm import LGBMRegressor

    panel = price_panel(prices)
    manifest = json.loads((folder / "manifest.json").read_text())
    first = panel.returns.index.get_loc(manifest["start"])
    end = first + manifest["test_days"]
    returns = panel.returns.to_numpy()
    output = folder if output is None else output
    y = -(returns.mean(1) if portfolio_return is None else portfolio_return)
    regimes = hmm_probability(y)
    if portfolio_return is None:
        weights = np.full((end - first, returns.shape[1], 1), 1 / returns.shape[1])
        panel.features = np.column_stack((panel.features, regimes))
        with threadpool_limits(1):
            df, observations = run(
                panel,
                first,
                end,
                "g1",
                11,
                manifest["scenarios"],
                manifest["refit"],
                False,
                (["equal"], weights),
            )
        df.to_parquet(folder / "g1hmm-11.parquet", index=False)
        np.savez_compressed(folder / "g1hmm-11-quality.npz", observations=observations)

    series = pd.Series(y)
    x = np.column_stack(
        [
            series.shift(),
            *(series.rolling(w).std().shift() for w in [5, 20, 60]),
            panel.features[:, 0],
        ]
    )
    levels = np.r_[GRID, 0.9999]
    rows = []
    # The raw FHS VaR results are prequential. Calibrate past forecast errors only.
    fhs = pd.read_parquet(folder / f"fhs-{seed}.parquet").query(
        "portfolio==@name and mode=='raw'"
    )
    base = fhs.pivot(index="date", columns="level", values="var").to_numpy()
    base_es = fhs.pivot(index="date", columns="level", values="es").to_numpy()
    score = y[first:end, None] - base
    for t in range(first, end):
        i = t - first
        if i % manifest["refit"] == 0:
            history = y[:t] * 100
            fits = [caviar_fit(history, q) for q in levels]
            params = np.stack([fit[0] for fit in fits])
            q_cav = np.array([fit[1] for fit in fits])
            stop = min(end, t + manifest["refit"])
            estimates = []
            for q in levels:
                reg = LGBMRegressor(
                    objective="quantile",
                    alpha=q,
                    n_estimators=75,
                    num_leaves=7,
                    learning_rate=0.04,
                    min_child_samples=80,
                    verbosity=-1,
                    n_jobs=1,
                    random_state=seed,
                )
                reg.fit(x[60:t], y[60:t])
                estimates.append(reg.booster_.predict(x[t:stop], num_threads=1))
            q_lgb = np.array(estimates).T
        date = panel.returns.index[t]
        for key, v in [("caviar", q_cav / 100), ("lgbm", q_lgb[i % manifest["refit"]])]:
            v = np.maximum.accumulate(v)
            es = integrate(v[None, :-1], v[-1:])[0]
            for k in MAIN:
                rows.append(
                    (
                        key,
                        date,
                        name,
                        "raw",
                        GRID[k],
                        y[t],
                        v[k],
                        es[k],
                        0.0,
                        0.0,
                        panel.event[t],
                    )
                )
        q_cav = params[:, 0] + params[:, 1] * q_cav + params[:, 2] * abs(y[t]) * 100
        for key in ["timeweight", "rwc"]:
            buffer = np.zeros(len(MAIN))
            if i >= 30:
                a = max(0, i - 500)
                values = score[a:i]
                weight = 0.5 ** (np.arange(i - a - 1, -1, -1) / 63)
                if key == "rwc":
                    h = regimes[t]
                    similarity = h * regimes[first + a : t] + (1 - h) * (
                        1 - regimes[first + a : t]
                    )
                    weight = weight * (0.1 + 0.9 * similarity)
                for j, k in enumerate(MAIN):
                    order = np.argsort(values[:, j])
                    cdf = np.cumsum(weight[order])
                    buffer[j] = values[
                        order[np.searchsorted(cdf, GRID[k] * cdf[-1])], j
                    ]
            q = np.maximum.accumulate(base[i] + buffer)
            # These VaR baselines preserve their FHS tail spread at each boundary.
            e = np.maximum(q, base_es[i] + q - base[i])
            for j, k in enumerate(MAIN):
                rows.append(
                    (
                        key,
                        date,
                        name,
                        "raw",
                        GRID[k],
                        y[t],
                        q[j],
                        e[j],
                        0.0,
                        0.0,
                        panel.event[t],
                    )
                )
    extra = pd.DataFrame(rows, columns=["engine", *fhs.columns])
    for engine, g in extra.groupby("engine"):
        g.drop(columns="engine").to_parquet(
            output / f"{engine}-{seed}.parquet", index=False
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--prices", type=Path, default=Path("data/etf_prices.csv"))
    args = p.parse_args()
    main(args.folder, args.prices)
