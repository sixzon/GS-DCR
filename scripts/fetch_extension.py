"""Fetch ALFRED real-time intervals and Yahoo daily bars for the follow-up experiments."""

import argparse
import io
import json
import re
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from time import sleep

MACRO = ["VIXCLS", "DGS10", "T10Y2Y", "BAMLH0A0HYM2", "NFCI"]
ETF = "SPY IEF TLT GLD QQQ IWM EFA EEM XLE XLK XLF LQD".split()
INDICES = "^GSPC ^DJI ^IXIC ^RUT ^NDX ^DJT ^DJU ^NYA ^SOX ^XAU ^FTSE ^N225".split()


def read(url, data=None):
    for attempt in range(3):
        try:
            headers = (
                {}
                if "alfred.stlouisfed.org" in url
                else {"User-Agent": "Mozilla/5.0", "Accept": "*/*"}
            )
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=100) as r:
                return r.read()
        except OSError:
            if attempt == 2:
                raise
            sleep(1 + attempt)


def fetch_vintages(root, series):
    url = "https://alfred.stlouisfed.org/series/downloaddata?seid=" + series
    form = read(url).decode()
    obs_min = max(
        "2004-12-01",
        re.search(r'id="form_obs_start_date"[^>]+value="([0-9-]+)"', form).group(1),
    )
    options = re.findall(r'<option value="(\d{4}-\d{2}-\d{2})"', form)
    dates = sorted({d for d in options if "2004-12-01" <= d <= "2026-11-20"})
    # Always include the starting as-of date for series already archived in 2004.
    before = [d for d in options if d < "2004-12-01"]
    dates = sorted(set(dates + ([max(before)] if before else [])))
    if not dates:
        raise ValueError("No vintage dates for " + series)
    for i in range(0, len(dates), 240):
        batch = dates[i : i + 240]
        dest = root / f"{series}_{batch[0]}_{batch[-1]}.zip"
        if dest.exists():
            continue
        params = {
            "form[units]": "lin",
            "form[obs_start_date]": obs_min,
            "form[obs_end_date]": min(batch[-1], "2026-11-20"),
            "form[selected_vintage_dates][]": batch,
            "form[file_type]": "1",
            "form[file_format]": "csv",
            "form[download_data]": "",
        }
        body = read(url, urllib.parse.urlencode(params, doseq=True).encode())
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            if not any(k.endswith(".csv") for k in z.namelist()):
                raise ValueError("Missing real-time observations for " + series)
        dest.write_bytes(body)
        print(dest.name, len(body), flush=True)
    print(series, len(dates), "vintage dates", flush=True)


def daily(root, symbol, start, end):
    def epoch(date):
        return int(
            datetime.fromisoformat(date).replace(tzinfo=timezone.utc).timestamp()
        )

    url = "https://query1.finance.yahoo.com/v8/finance/chart/" + urllib.parse.quote(
        symbol, safe=""
    )
    query = urllib.parse.urlencode(
        dict(period1=epoch(start), period2=epoch(end), interval="1d", events="history")
    )
    dest = root / (symbol.strip("^") + ".json")
    if not dest.exists():
        body = read(url + "?" + query)
        data = json.loads(body)["chart"]["result"][0]
        if len(data["timestamp"]) < 250 or data["meta"]["symbol"] != symbol:
            raise ValueError("Insufficient or incorrect series " + symbol)
        dest.write_bytes(body)
    print(symbol, dest.stat().st_size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["vintages", "etf", "indices"])
    p.add_argument("--root", type=Path, default=Path("data/extension"))
    p.add_argument("--series", nargs="+", choices=MACRO)
    args = p.parse_args()
    root = args.root / args.kind
    root.mkdir(parents=True, exist_ok=True)
    symbols = {"vintages": MACRO, "etf": ETF, "indices": INDICES}[args.kind]
    errors = []
    for s in args.series or symbols:
        try:
            if args.kind == "vintages":
                fetch_vintages(root, s)
            elif args.kind == "etf":
                daily(root, s, "2024-11-01", "2026-11-21")
            else:
                daily(root, s, "1990-01-01", "2005-01-01")
        except Exception as e:
            print(s, type(e).__name__, str(e), flush=True)
            errors.append(s)
    if errors:
        raise SystemExit("Unavailable series: " + ", ".join(errors))
