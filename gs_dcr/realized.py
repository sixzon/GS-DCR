"""Log-linear Realized-GARCH benchmark where actual intraday observations exist."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.stats import t as student
from .calibration import GRID, MAIN


def minute_variation(root, symbols, minutes):
    closes = []
    for symbol in symbols:
        frame = pd.read_csv(
            Path(root) / f"{symbol}-1m-2025-10.zip", header=None, usecols=[0, 4]
        )
        frame.index = pd.to_datetime(frame[0], unit="us") + pd.Timedelta(minutes=1)
        closes.append(frame[4])
    px = pd.concat(closes, axis=1)
    # Equal initial dollar holdings; let their weights drift within each forecast bar.
    key = px.index.ceil(f"{minutes}min")
    denominator = px.shift().groupby(key).transform(lambda col: col.iloc[0])
    value = (px / denominator).mean(1)
    ret = value.pct_change(fill_method=None)
    leading = ~key.duplicated()
    ret.loc[leading] = value.loc[leading] - 1
    return (
        (ret**2)
        .resample(f"{minutes}min", closed="right", label="right")
        .sum(min_count=minutes)
    )


def realized_forecasts(panel, start, end, variation):
    r = panel.returns
    y = -r.mean(1).to_numpy()
    x = variation.reindex(r.index).to_numpy()
    if not np.isfinite(x).all() or (x <= 0).any():
        raise ValueError("Missing positive intrabar realized variation")
    rows = []
    for t in range(start, end):
        if (t - start) % 252 == 0:
            # Center log variation for numerical conditioning; expanding train prefix only.
            center = np.log(x[:t]).mean()
            logx = np.log(x[:t]) - center

            def state(params):
                w, b, g, _, _, _, _ = params
                return np.r_[0.0, lfilter([1], [1, -b], w + g * logx)]

            def objective(params):
                w, b, g, xi, phi, tau1, tau2 = params
                logh = state(params)[:-1]
                h = np.exp(np.clip(logh + center, -40, 5))
                z = -y[:t] / np.sqrt(h)
                # Gaussian quasi-likelihood for the return and measurement equations.
                err = logx - xi - phi * logh - tau1 * z - tau2 * (z * z - 1)
                return 0.5 * (
                    np.mean(logh + center + z * z) + np.log(max(np.mean(err**2), 1e-10))
                )

            fit = minimize(
                objective,
                [0.0, 0.7, 0.2, 0.0, 1.0, 0.0, 0.05],
                method="SLSQP",
                bounds=[
                    (-0.5, 0.5),
                    (0.05, 0.98),
                    (0.001, 0.9),
                    (-2, 2),
                    (0.1, 2),
                    (-1, 1),
                    (-1, 1),
                ],
                constraints=[
                    {"type": "ineq", "fun": lambda p: 0.995 - p[1] - p[2] * p[4]}
                ],
                options={"maxiter": 250},
            )
            if not fit.success:
                raise RuntimeError(f"Realized-GARCH: {fit.message}")
            par = fit.x
            logh = state(par)[-1]
        sigma = np.exp(0.5 * (logh + center)) * np.sqrt(4 / 6)
        for k in MAIN:
            level = GRID[k]
            q = student.ppf(level, 6)
            es = student.pdf(q, 6) * (6 + q * q) / (5 * (1 - level))
            rows.append(
                (
                    r.index[t],
                    "equal",
                    "raw",
                    level,
                    y[t],
                    sigma * q,
                    sigma * es,
                    0.0,
                    0.0,
                    "normal",
                )
            )
        logh = par[0] + par[1] * logh + par[2] * (np.log(x[t]) - center)
    return pd.DataFrame(
        rows,
        columns="date portfolio mode level loss var es gamma log_gate event".split(),
    )
