"""Construct close-to-close portfolio realized measures from US session bars."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import exchange_calendars as xc
from .data import ASSETS, Panel, price_panel
from .realized import realized_forecasts
from .run import run


def construct(kind, minutes):
    panel = price_panel(Path("data/etf_prices.csv"))
    inputs = Path("data/completion") / kind
    streams = []
    for name in ASSETS:
        c = json.loads((inputs / f"{name}.json").read_bytes())["chart"]["result"][0]
        v = c["indicators"]["quote"][0]
        ix = pd.to_datetime(c["timestamp"], unit="s", utc=True)
        streams.append(pd.DataFrame({"open": v["open"], "close": v["close"]}, index=ix))
    op = pd.concat([v.open for v in streams], axis=1, keys=ASSETS)
    cl = pd.concat([v.close for v in streams], axis=1, keys=ASSETS)
    from .extension import read_chart

    daily = [read_chart(Path("data/extension/etf") / f"{name}.json") for name in ASSETS]
    daily_open = pd.concat([f.open for f in daily], axis=1, keys=ASSETS)
    daily_close = pd.concat([f.close for f in daily], axis=1, keys=ASSETS)
    timeline = panel.returns.index
    s = xc.get_calendar("XNYS").schedule.loc[op.index[0].date() : timeline[-1]]
    z = np.load("results/main/portfolios.npz")
    names = z["names"].tolist()
    base = timeline.searchsorted("2015")
    days = []
    rows = []
    ws = []
    audits = []
    daily_weights = z["weights"]
    for day, rec in s.iterrows():
        idx = pd.date_range(rec.open, rec.close, inclusive="left", freq=f"{minutes}min")
        bars = cl.reindex(idx)
        # Daily OHLC establishes both endpoints even on shortened sessions.
        # Missing intermediate quotes are carried from within the same session.
        first_px = daily_open.loc[day].to_numpy()
        last_px = daily_close.loc[day].to_numpy()
        if not np.isfinite(np.r_[first_px, last_px]).all():
            raise ValueError(day)
        audits.append((day, len(idx), int(bars.isna().sum().sum()), True))
        t = timeline.get_loc(day)
        w = daily_weights[t - base]
        observed = np.vstack([first_px, bars.iloc[:-1].to_numpy(), last_px])
        values = (
            pd.DataFrame(observed).ffill().to_numpy()
            / last_px
            * (1 + panel.returns.iloc[t].to_numpy())
        )
        basket = (values - 1) @ w + 1
        path = np.vstack((np.ones(len(names)), basket))
        rows.append(np.sum((path[1:] / path[:-1] - 1) ** 2, axis=0))
        days.append(day)
        ws.append(w)
    return (
        panel,
        names,
        np.stack(ws),
        pd.DataFrame(rows, index=days, columns=names),
        pd.DataFrame(
            audits, columns=["date", "expected_bars", "missing_asset_bars", "retained"]
        ),
    )


def main():
    folder = Path("results/completion/etf_realized")
    folder.mkdir(exist_ok=True)
    panel, names, weights, rv, audit = construct("hourly_etf", 60)
    audit.to_csv(folder / "bar_audit.csv", index=False)
    rv.to_parquet(folder / "hourly_variation.parquet")
    p5, _, _, rv5, a5 = construct("intraday", 5)
    rv5.to_parquet(folder / "five_minute_variation.parquet")
    a5.to_csv(folder / "five_minute_audit.csv", index=False)
    # Use consecutive sessions in both models, with hourly RV throughout estimation and scoring.
    group = (
        panel.returns.index.get_indexer(rv.index)[1:]
        - panel.returns.index.get_indexer(rv.index)[:-1]
    ) != 1
    groups = np.r_[0, group].cumsum()
    mask = groups == np.bincount(groups).argmax()
    rv = rv.loc[mask]
    weights = weights[mask]
    dates = rv.index
    first = 126
    pos = panel.returns.index.get_indexer(dates)
    panel = Panel(panel.returns.loc[dates], panel.features[pos], panel.event[pos])
    returns = np.einsum("td,tdp->tp", panel.returns.to_numpy(), weights)
    dfs = []
    for j, name in enumerate(names):
        port = Panel(
            pd.DataFrame({name: returns[:, j]}, index=dates),
            panel.features,
            panel.event,
        )
        f = realized_forecasts(port, first, len(dates), rv[name])
        f["portfolio"] = name
        f["event"] = f.date.map(pd.Series(panel.event, index=dates))
        dfs.append(f)
    pd.concat(dfs).to_parquet(folder / "realized-11.parquet", index=False)
    (folder / "manifest.json").write_text(
        json.dumps(
            dict(
                start=str(dates[first]),
                end=str(dates[-1]),
                test_days=len(dates) - first,
                train_days=first,
                assets=ASSETS,
                scenarios=1000,
                refit=252,
            ),
            indent=2,
        )
    )
    for seed in [11, 29, 47]:
        for engine in ["g1", "fhs"]:
            f, quality = run(
                panel,
                first,
                len(dates),
                engine,
                seed,
                1000,
                252,
                False,
                (names, weights[first:]),
            )
            f.to_parquet(folder / f"{engine}-{seed}.parquet", index=False)
            np.savez_compressed(
                folder / f"{engine}-{seed}-quality.npz", observations=quality
            )
    print(len(dates), len(dates) - first, dates[first], dates[-1], flush=True)


if __name__ == "__main__":
    main()
