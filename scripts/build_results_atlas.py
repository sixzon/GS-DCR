"""Build the self-contained Chinese results atlas from the experiment outputs."""
import csv
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def build():
    tables = {}
    for file in sorted(RESULTS.rglob("*.csv")):
        with file.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.reader(stream))
        tables[file.relative_to(RESULTS).with_suffix("").as_posix()] = rows

    forecasts = pd.read_parquet(RESULTS / "main/g1-11.parquet")
    series = {}
    for mode in ("raw", "gate"):
        selection = forecasts.query("portfolio=='equal' and level==0.975 and mode==@mode").sort_values("date")
        rate = (selection.loss > selection["var"]).rolling(250).mean().mul(100)
        series[mode] = [None if pd.isna(v) else round(v, 3) for v in rate]
    series["dates"] = selection.date.dt.strftime("%Y-%m-%d").tolist()
    wealth = {}
    net = pd.read_parquet(RESULTS / "completion/allocation/net_returns.parquet")
    for key, group in net.groupby(["engine", "seed", "mode", "cost_bp"]):
        group = group.sort_values("date")
        dates = group.date.dt.strftime("%Y-%m-%d").tolist()
        if dates != series["dates"]:
            raise ValueError("Unexpected allocation calendar")
        wealth["/".join(map(str, key))] = group.wealth.round(6).tolist()
    template = (ROOT / "gs_dcr/results_atlas.html").read_text(encoding="utf-8")
    data = json.dumps(dict(tables=tables, coverage=series, wealth=wealth), ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    output = RESULTS / "GS-DCR-实验图谱.html"
    output.write_text(template.replace("__PAYLOAD__", data), encoding="utf-8-sig")
    print(output, len(tables), sum(len(x)-1 for x in tables.values()))


if __name__ == "__main__":
    build()
