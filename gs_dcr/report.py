"""Build a self-contained offline dashboard from the same forecasts used for scoring."""

import argparse
import base64
import gzip
from html import escape
import json
from pathlib import Path
import numpy as np
import pandas as pd


def build(folder, dest):
    summary = pd.read_csv(folder / "summary.csv")
    manifest = json.loads((folder / "manifest.json").read_text())
    payload = {}
    metrics = {}
    actual = {}
    keycols = ["engine", "mode", "portfolio", "level"]
    for row in summary.query("seed==11 and window=='all'").to_dict("records"):
        key = "/".join(str(row[c]) for c in keycols)
        metrics[key] = [row["breach"], row["uc_p"], row["cc_p"], row["fz0"], row["z2"]]
    for path in sorted(folder.glob("*-11.parquet")):
        engine = path.stem.split("-")[0]
        frame = pd.read_parquet(path)
        for (mode, portfolio, level), g in frame.groupby(
            ["mode", "portfolio", "level"]
        ):
            key = f"{engine}/{mode}/{portfolio}/{level}"
            if key not in metrics:
                continue
            dates = g.date.dt.strftime("%Y-%m-%d").tolist()
            stress = (g.event != "normal").astype(int).tolist()

            def encode(x):
                return np.rint(x * 1e6).astype(int).tolist()

            actual[portfolio] = encode(g.loss)
            exact = (g.loss > g["var"]).astype(int)
            payload[key] = [
                encode(g["var"]),
                encode(g.es),
                exact.tolist(),
                np.rint(100 * g.gamma).astype(int).tolist(),
                np.round(g.log_gate, 2).tolist(),
            ]
    data = dict(
        paths=payload, actual=actual, metrics=metrics, dates=dates, stress=stress
    )
    dump = json.dumps(data, separators=(",", ":"), allow_nan=True).replace(
        "NaN", "null"
    )
    encoded = base64.b64encode(gzip.compress(dump.encode(), mtime=0)).decode()
    main = summary.query(
        "seed==11 and level==0.975 and portfolio=='equal' and window=='stress'"
    )
    records = "".join(
        f"<tr><td>{escape(r.engine)} / {escape(r.mode)}</td><td>{r.hits}</td>"
        f"<td>{100 * r.breach:.2f}%</td><td>{r.z2:.3f}</td><td>{r.fz0:.3f}</td></tr>"
        for r in main.sort_values("fz0").itertuples()
    )
    template = Path(__file__).with_name("report_template.html").read_text()
    images = []
    for filename, caption in [
        ("tail_diagnostics.png", "尾部 QQ 与平方收益自相关"),
        ("stress_correlations.png", "压力期跨资产相关矩阵"),
    ]:
        png = folder / filename
        if png.exists():
            src = base64.b64encode(png.read_bytes()).decode()
            images.append(
                f'<article><h2>{caption}</h2><img style="max-width:100%" alt="{caption}" src="data:image/png;base64,{src}"></article>'
            )
    template = template.replace("__IMAGES__", "".join(images))
    dest.write_text(
        template.replace("__PAYLOAD__", encoded)
        .replace("__TABLE__", records)
        .replace("__INTERVAL__", manifest["start"] + " — " + manifest["end"])
        .replace("__DAYS__", str(manifest["test_days"])),
        encoding="utf8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    build(args.folder, args.destination)
