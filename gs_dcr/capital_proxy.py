"""Capital sensitivity under the historical VaR plus stressed-VaR specification."""

from pathlib import Path
import numpy as np
import pandas as pd
from .data import ASSETS, price_panel


def main():
    folder = Path("results/completion/allocation")
    panel = price_panel(Path("data/etf_prices.csv"))
    ret = panel.returns
    ten = np.expm1(np.log1p(ret).rolling(10).sum())
    # Require all ten shocks of each stress scenario to lie within this fixed crisis year.
    stress = (
        np.expm1(np.log1p(ret.loc["2008-07":"2009-06"]).rolling(10).sum())
        .dropna()
        .to_numpy()
    )
    result = []
    economics = []
    daily_costs = []
    for seed in (11, 29, 47):
        for engine in ("g1", "fhs"):
            f = pd.read_parquet(folder / f"{engine}-{seed}.parquet")
            for mode, g in f.groupby("mode"):
                actual = ret.loc[g.date, ASSETS].to_numpy()
                target = g[ASSETS].to_numpy()
                gross = (actual * target).sum(1)
                np.testing.assert_allclose(gross, g.gross_return, atol=1e-14)
                prior = np.vstack(
                    [
                        np.zeros(len(ASSETS)),
                        target[:-1] * (1 + actual[:-1]) / (1 + gross[:-1, None]),
                    ]
                )
                for bp in (0, 5, 10):
                    factor = np.ones(len(g))
                    for _ in range(5):
                        trade = abs(factor[:, None] * target - prior).sum(1)
                        factor = 1 - bp / 10000 * trade
                    np.testing.assert_allclose(
                        factor,
                        1 - bp / 10000 * abs(factor[:, None] * target - prior).sum(1),
                        atol=1e-13,
                        rtol=0,
                    )
                    net = factor * (1 + gross) - 1
                    wealth = np.r_[1, np.cumprod(1 + net)]
                    economics.append(
                        dict(
                            engine=engine,
                            seed=seed,
                            mode=mode,
                            cost_bp=bp,
                            days=len(g),
                            turnover=trade.mean(),
                            terminal_wealth=wealth[-1],
                            max_drawdown=1
                            - (wealth / np.maximum.accumulate(wealth)).min(),
                            max_forecast_cvar=g.forecast_cvar.max(),
                            budget_breaches=int((g.forecast_cvar > 0.01500021).sum()),
                        )
                    )
                    daily_costs.append(
                        pd.DataFrame(
                            dict(
                                date=g.date.to_numpy(),
                                engine=engine,
                                seed=seed,
                                mode=mode,
                                cost_bp=bp,
                                turnover=trade,
                                net_return=net,
                                wealth=wealth[1:],
                            )
                        )
                    )
                current = []
                stressed = []
                for d, w in zip(g.date, g[ASSETS].to_numpy()):
                    t = ret.index.get_loc(d)
                    current.append(
                        max(0, np.quantile(-ten.iloc[t - 250 : t].to_numpy() @ w, 0.99))
                    )
                    stressed.append(max(0, np.quantile(-stress @ w, 0.99)))
                c, s = pd.Series(current), pd.Series(stressed)
                # Same fixed multiplier for every strategy, with 60 genuine prior forecasts.
                capital = np.maximum(
                    c.shift(), 3 * c.shift().rolling(60).mean()
                ) + np.maximum(s.shift(), 3 * s.shift().rolling(60).mean())
                result.append(
                    pd.DataFrame(
                        dict(
                            date=g.date.to_numpy(),
                            engine=engine,
                            seed=seed,
                            mode=mode,
                            var_10d=c,
                            stressed_var_10d=s,
                            legacy_capital_proxy=capital,
                        )
                    )
                )
    pd.DataFrame(economics).to_csv(folder / "economics.csv", index=False)
    pd.concat(daily_costs, ignore_index=True).to_parquet(
        folder / "net_returns.parquet", index=False
    )
    out = pd.concat(result, ignore_index=True)
    out.to_parquet(folder / "capital_proxy.parquet", index=False)
    out.groupby(["engine", "seed", "mode"]).legacy_capital_proxy.agg(
        ["count", "mean", "max"]
    ).to_csv(folder / "capital_proxy.csv")


if __name__ == "__main__":
    main()
