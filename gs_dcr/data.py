"""Daily close-to-close panels. A feature on row t is available before return t."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

ASSETS = "SPY IEF TLT GLD QQQ IWM EFA EEM XLE XLK XLF LQD".split()
EVENTS = {
    "oil_fx": ("2015-08-01", "2016-02-29"),
    "q4_2018": ("2018-10-01", "2018-12-31"),
    "covid": ("2020-02-01", "2020-04-30"),
    "rates": ("2022-01-01", "2022-12-31"),
    "banks": ("2023-03-01", "2023-03-31"),
    "tariffs": ("2025-04-01", "2025-04-30"),
}


@dataclass
class Panel:
    returns: pd.DataFrame
    features: np.ndarray
    event: np.ndarray


def price_panel(path: Path, symbols=ASSETS, macro="^VIX", skip_incomplete=False):
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    if not prices.index.is_monotonic_increasing or prices.index.has_duplicates:
        raise ValueError("Price dates must be sorted and unique")
    if len(set(symbols)) != len(symbols) or len(symbols) < 2:
        raise ValueError("Specify at least two distinct assets")
    assets = prices[list(symbols)]
    if assets.isna().all().any():
        raise ValueError("An asset has no observations")
    first = max(assets[col].first_valid_index() for col in assets)
    assets = assets.loc[first:]
    if (
        np.isinf(assets).any().any()
        or (assets <= 0).any().any()
        or (not skip_incomplete and assets.isna().any().any())
    ):
        raise ValueError("Missing or invalid price inside common history")
    r = assets.pct_change(fill_method=None).dropna().loc["2005":]
    if macro:
        cond = np.log(prices[macro].where(prices[macro] > 0).ffill().shift()).reindex(
            r.index
        )
        if not np.isfinite(cond).all():
            raise ValueError("Missing lagged macro condition")
        features = cond.to_numpy()[:, None]
    else:
        features = np.zeros((len(r), 0))
    labels = np.full(len(r), "normal", dtype=object)
    for name, (a, b) in EVENTS.items():
        labels[(r.index >= a) & (r.index <= b)] = name
    return Panel(r, features, labels)


def synthetic(seed=73, n=1250):
    rng = np.random.default_rng(seed)
    result = np.zeros((n, len(ASSETS)))
    event = np.full(n, "normal", dtype=object)
    event[690:770] = "shock1"
    event[950:1020] = "shock2"
    scale = np.full(len(ASSETS), 0.008)
    for t in range(n):
        shock = event[t] != "normal"
        rho = 0.75 if shock else 0.22
        z = np.sqrt(rho) * rng.normal() + np.sqrt(1 - rho) * rng.normal(
            size=len(ASSETS)
        )
        result[t] = scale * z * np.sqrt(4 / rng.chisquare(6)) * (1.65 if shock else 1)
        scale = np.sqrt(0.04 * 0.008**2 + 0.05 * result[t] ** 2 + 0.90 * scale**2)
    return Panel(
        pd.DataFrame(
            result, index=pd.bdate_range("2005-01-03", periods=n), columns=ASSETS
        ),
        np.zeros((n, 0)),
        event,
    )


def portfolio_weights(history, names):
    n = len(names)
    cov = np.cov(history[-126:].T) + np.eye(n) * 1e-10
    # Cyclic coordinate descent for equal risk contributions.
    x = 1 / np.sqrt(np.diag(cov))
    for _ in range(75):
        old = x.copy()
        for i in range(n):
            cross = cov[i] @ x - cov[i, i] * x[i]
            x[i] = 2 / (cross + np.sqrt(cross**2 + 4 * cov[i, i]))
        if np.max(np.abs(x - old)) < 1e-7:
            break
    momentum = np.argsort(np.prod(1 + history[-63:], axis=0))
    k = max(1, n // 3)
    ls = np.zeros(n)
    ls[momentum[:k]], ls[momentum[-k:]] = -0.5 / k, 0.5 / k
    weights = {
        "equal": np.full(n, 1 / n),
        "erc": x / x.sum(),
        "momentum": ls,
        "dirichlet": np.random.default_rng(904).dirichlet(np.ones(n)),
    }
    if "SPY" in names and "IEF" in names:
        mix = np.zeros(n)
        mix[names.index("SPY")], mix[names.index("IEF")] = 0.6, 0.4
        weights["60_40"] = mix
    return list(weights), np.stack(list(weights.values()), axis=1)
