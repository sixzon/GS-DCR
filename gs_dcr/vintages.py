"""Build one point-in-time row per forecast date from ALFRED real-time intervals."""

import argparse
import hashlib
import heapq
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

SERIES = ["VIXCLS", "DGS10", "T10Y2Y", "BAMLH0A0HYM2", "NFCI"]


def asof_last(intervals, cutoffs):
    """Select latest observed period still valid on cutoff; never use a later revision."""
    rows = intervals.dropna(subset=["value"]).copy()
    rows["realtime_end_date"] = rows.realtime_end_date.fillna("9999-12-31")
    # Daily timestamps with no intraday release clock are deliberately lagged a full day.
    rows["usable"] = np.maximum(rows.period_start_date, rows.realtime_start_date)
    rows = rows.sort_values(["usable", "period_start_date", "realtime_start_date"])
    stream = iter(rows.itertuples(index=False))
    next_row = next(stream, None)
    active = []
    output = []
    for cutoff in cutoffs:
        while next_row is not None and next_row.usable <= cutoff:
            r = next_row
            heapq.heappush(
                active,
                (
                    -int(r.period_start_date.replace("-", "")),
                    -int(r.realtime_start_date.replace("-", "")),
                    r.realtime_end_date,
                    r.value,
                ),
            )
            next_row = next(stream, None)
        while active and active[0][2] < cutoff:
            heapq.heappop(active)
        if active:
            obs, rt, _, value = active[0]
            output.append((value, str(-obs), str(-rt)))
        else:
            output.append((np.nan, None, None))
    return output


def main(root):
    prices = pd.read_csv("data/etf_prices.csv", index_col=0, parse_dates=True)
    dates = prices.loc["2005":].index
    previous = prices.index[prices.index.get_indexer(dates) - 1]
    cutoffs = (previous - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    # Same previous-session close VIX feature as the published primary run.
    features = pd.DataFrame(
        {"etf_lag_log_vix": np.log(prices["^VIX"].shift().loc[dates])}, index=dates
    )
    audit = []
    raw = []
    report = {}
    for series in SERIES:
        paths = sorted((root / "official" / "vintages").glob(series + "_*.zip"))
        if not paths:
            raise ValueError("Missing archival downloads for " + series)
        chunks = []
        for p in paths:
            with zipfile.ZipFile(p) as z:
                csv = next(f for f in z.namelist() if f.endswith(".csv"))
                with z.open(csv) as stream:
                    d = pd.read_csv(stream, dtype=str)
            chunks.append(d.rename(columns={series: "value"}))
        frame = pd.concat(chunks, ignore_index=True).drop_duplicates(ignore_index=True)
        frame["value"] = pd.to_numeric(frame.value, errors="coerce")
        observations = pd.DataFrame(
            asof_last(frame, cutoffs),
            columns=["value", "observation", "vintage"],
            index=dates,
        )
        valid = observations.value.notna()
        features[series] = observations.value.fillna(0)
        features[series + "_available"] = valid.astype(float)
        audit.append(observations.assign(series=series, cutoff=cutoffs))
        raw.append(frame.assign(series=series))
        report[series] = dict(
            archived_intervals=len(frame),
            first_feature_date=str(observations.index[valid][0].date()),
            available_before_2015=int(valid.loc[:"2014"].sum()),
            available_test_days=int(valid.loc["2015":].sum()),
            files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        )
    pd.concat(raw).to_parquet(root / "macro_intervals.parquet", index=False)
    pd.concat(audit).rename_axis("forecast_date").reset_index().to_parquet(
        root / "macro_audit.parquet", index=False
    )
    features.to_parquet(root / "macro_asof.parquet")
    (root / "macro_manifest.json").write_text(json.dumps(report, indent=2))
    print(
        {
            k: (
                v["archived_intervals"],
                v["first_feature_date"],
                v["available_test_days"],
            )
            for k, v in report.items()
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data/extension"))
    main(p.parse_args().root)
