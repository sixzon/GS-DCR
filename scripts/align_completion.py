"""Align cross-market returns at the actual scheduled NYSE close."""

from pathlib import Path
import json
import pandas as pd
import numpy as np
import exchange_calendars as xc


def series(path, adj=False, daily=False):
    c = json.loads(path.read_bytes())["chart"]["result"][0]
    indicators = c["indicators"]
    v = (
        indicators["adjclose"][0]["adjclose"]
        if adj
        else indicators["quote"][0]["close"]
    )
    idx = pd.to_datetime(c["timestamp"], unit="s", utc=True)
    if daily:
        idx = (
            idx.tz_convert(c["meta"]["exchangeTimezoneName"])
            .normalize()
            .tz_localize(None)
        )
    return pd.Series(v, index=idx)


def main():
    root = Path("data/completion")
    prices = pd.read_csv("data/etf_prices.csv", index_col=0, parse_dates=True)
    schedule = xc.get_calendar("XNYS", start="2004", end="2026-12-01").schedule
    btc = []
    for p in sorted((root / "hourly").glob("*.zip")):
        f = pd.read_csv(p, header=None, usecols=[0, 4])
        idx = pd.to_datetime(
            f[0], unit="us" if f[0].iloc[0] > 10**14 else "ms", utc=True
        ) + pd.Timedelta(hours=1)
        btc.append(pd.Series(f[4].to_numpy(), index=idx))
    btc = pd.concat(btc).sort_index()
    assert btc.index.is_unique
    schedule = schedule.loc["2017-08-17" : prices.index[-1]].copy()
    close = pd.DatetimeIndex(schedule.close)

    def matched(s):
        return pd.Series(s.reindex(close).to_numpy(), index=schedule.index)

    combined = prices.reindex(schedule.index).copy()
    combined["USO"] = series(root / "USO.json", True, True)
    combined["BTCUSDT"] = matched(btc)
    valid = combined[[c for c in combined if not c.startswith("^")]].notna().all(axis=1)
    if not valid.all():
        print("Unavailable sessions", combined.index[~valid].tolist(), flush=True)
    # A gap must never turn a multi-session return into a one-day return.
    if (~valid).any():
        combined = combined.loc[combined.index[~valid][-1] :].iloc[1:]
    combined.to_csv(root / "cross_market.csv")

    def aligned_hourly(name):
        values = series(root / name).dropna()
        ends = values.index + pd.Timedelta(hours=1)
        ends = pd.DatetimeIndex(
            np.minimum(ends.asi8, np.r_[values.index.asi8[1:], ends.asi8[-1]]), tz="UTC"
        )
        values.index = ends
        return matched(values)

    combined["DXY"] = aligned_hourly("dxy_hourly.json")
    d = combined.loc[combined.DXY.first_valid_index() :].copy()
    if d.DXY.isna().any():
        print("DXY missing", d.index[d.DXY.isna()].tolist())
    # Use the longest continuous block for the literal-index study.
    groups = d.DXY.isna().cumsum()
    block = max((v for _, v in d.dropna(subset=["DXY"]).groupby(groups)), key=len)
    block.to_csv(root / "cross_market_dxy.csv")
    block = block.copy()
    block["WTI"] = aligned_hourly("wti_hourly.json")
    missing = block.WTI.isna()
    if missing.any():
        print("WTI missing", block.index[missing].tolist())
    block.to_csv(root / "cross_market_wti.csv")
    schedule.assign(BTCUSDT=combined.BTCUSDT, DXY=combined.DXY, WTI=block.WTI).to_csv(
        root / "ny_close_audit.csv"
    )
    print(len(combined), len(block), block.index[[0, -1]])


if __name__ == "__main__":
    main()
