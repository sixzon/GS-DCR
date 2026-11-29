"""Download public market inputs with individual atomic archives and restart support."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import hashlib
import zipfile
import io
import pandas as pd
from fetch_extension import read, daily, ETF

root = Path("data/completion")
root.mkdir(exist_ok=True)
jobs = []


def add(dest, url):
    jobs.append((dest, url))


for freq, months, symbols in [
    ("1m", ["2025-09", "2025-11"], ["BTCUSDT", "ETHUSDT"]),
    ("1h", pd.period_range("2017-08", "2026-10", freq="M").astype(str), ["BTCUSDT"]),
]:
    for m in months:
        for sym in symbols:
            name = f"{sym}-{freq}-{m}.zip"
            dest = (Path("data/crypto") if freq == "1m" else root / "hourly") / name
            add(
                dest,
                f"https://data.binance.vision/data/spot/monthly/klines/{sym}/{freq}/{name}",
            )
for d in pd.date_range("2026-11-01", "2026-11-20"):
    name = f"BTCUSDT-1h-{d:%Y-%m-%d}.zip"
    add(
        root / "hourly" / name,
        "https://data.binance.vision/data/spot/daily/klines/BTCUSDT/1h/" + name,
    )
add(
    root / "ff5.zip",
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
)
for sym in ETF:
    add(
        root / "intraday" / (sym + ".json"),
        f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?range=1mo&interval=5m",
    )
    add(
        root / "hourly_etf" / (sym + ".json"),
        f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?range=2y&interval=1h",
    )
add(
    root / "dxy_hourly.json",
    "https://query1.finance.yahoo.com/v8/finance/chart/DX-Y.NYB?range=2y&interval=1h",
)
add(
    root / "wti_hourly.json",
    "https://query1.finance.yahoo.com/v8/finance/chart/CL%3DF?range=2y&interval=1h",
)


def fetch(job):
    dest, url = job
    try:
        if dest.exists():
            return
        dest.parent.mkdir(exist_ok=True)
        body = read(url)
        if dest.suffix == ".zip":
            with zipfile.ZipFile(io.BytesIO(body)) as z:
                if z.testzip():
                    raise ValueError("archive CRC")
        else:
            assert json.loads(body)["chart"]["result"][0]["timestamp"]
        tmp = dest.with_suffix(".tmp")
        tmp.write_bytes(body)
        tmp.replace(dest)
    except Exception as exc:
        return f"{dest}: {exc}"


with ThreadPoolExecutor(6) as pool:
    failures = [err for err in pool.map(fetch, jobs) if err]
for sym in ["USO", "DX-Y.NYB"]:
    try:
        daily(root, sym, "2005-01-01", "2026-11-21")
    except Exception as exc:
        failures.append(f"{sym}: {exc}")
print("download failures", failures, flush=True)
if failures:
    raise SystemExit(1)

# Freeze the returned upstream objects, including moving-window chart endpoints.

sources = list(jobs)
for symbol in ["USO", "DX-Y.NYB"]:
    sources.append(
        (
            root / (symbol + ".json"),
            f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?period1=1104537600&period2=1795219200&interval=1d&events=history",
        )
    )
for symbol in ["BTCUSDT", "ETHUSDT"]:
    file = f"{symbol}-1m-2025-10.zip"
    sources.append(
        (
            Path("data/crypto") / file,
            f"https://data.binance.vision/data/spot/monthly/klines/{symbol}/1m/{file}",
        )
    )
manifest = [
    dict(
        path=str(path),
        url=url,
        bytes=path.stat().st_size,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    for path, url in sources
]
(root / "source_manifest.json").write_text(json.dumps(manifest, indent=2))
