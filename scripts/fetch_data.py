"""Fetch or verify the exact public snapshots used in the experiments."""

import argparse
import hashlib
from pathlib import Path
import urllib.request

ETF_REV = "05fee83dc091e75cd27d03bd813432298246c4a9"
FILES = {
    "etf_prices.csv": (
        f"https://raw.githubusercontent.com/manisahni/marketdata/{ETF_REV}/daily_adjclose.csv",
        "6d05c7a8b7e3cdd03331666c67118d2b27bf1547928c04d6e2dc7d9daa6e53fe",
    ),
}
for symbol, digest in [
    ("BTCUSDT", "985d878cacbfdde85c9e0da2e8830ab913fe01bfdcde6e488563d8194df11f6b"),
    ("ETHUSDT", "a384d1bea37e4f59f7cae491a6f3f2dffe262259a4a0bc9324310a9aef16a843"),
]:
    name = f"{symbol}-1m-2025-10.zip"
    FILES["crypto/" + name] = (
        f"https://data.binance.vision/data/spot/monthly/klines/{symbol}/1m/{name}",
        digest,
    )

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    for name, (url, digest) in FILES.items():
        path = args.root / name
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Different snapshot already present: {path}")
        elif args.verify:
            raise FileNotFoundError(path)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Upstream hash differs: {url}")
            tmp.replace(path)
        print(path, digest)
