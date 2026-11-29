"""Backtest additional conditional features and a selective state space backbone."""

from pathlib import Path
from io import StringIO
from zipfile import ZipFile
import json
import argparse
import os
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from .data import price_panel
from .run import run
from .extension import sha
from .comparators import hmm_probability
from .diffusion import Diffusion


def main(kind, seed):
    panel = price_panel(Path("data/etf_prices.csv"))
    idx = panel.returns.index
    base = Path("results/main")
    out = Path("results/completion") / kind
    out.mkdir(exist_ok=True)
    start = idx.searchsorted("2015")
    end = len(idx)
    meta = json.loads((base / "manifest.json").read_text())
    if kind == "ff5":
        src = Path("data/completion/ff5.zip")
        with ZipFile(src) as z:
            lines = z.read(z.namelist()[0]).decode().splitlines()
        lines = [line for line in lines if line[:8].isdigit()]
        f = pd.read_csv(StringIO("\n".join(lines)), header=None, index_col=0)
        f.index = pd.to_datetime(f.index.astype(str))
        f = f.iloc[:, :5] / 100
        # A fixed 45-calendar-day lag is an availability assumption on a revised archive.
        f.index += pd.Timedelta(days=45)
        features = f.reindex(idx, method="ffill").to_numpy()
        end = idx.searchsorted(f.index[-1], side="right")
        panel.features = np.column_stack((panel.features, features))
        meta.update(
            factor_source=sha(src), factor_lag_calendar_days=45, factor_vintage="202609"
        )
    if kind == "hmm":
        panel.features = np.column_stack(
            (panel.features, hmm_probability(-panel.returns.mean(axis=1)))
        )
    model = Diffusion(seed, "mamba" if kind == "mamba" else "mlp")
    library = os.environ.get("GSDCR_SSM_LIBRARY")
    if kind == "mamba" and library:
        from .native_ssm import NativeSSM

        model = NativeSSM(seed, library)
    data = np.load(base / "portfolios.npz")
    w = data["weights"][: end - start]
    names = list(data["names"])
    meta.update(
        experiment=kind, test_days=int(end - start), end=str(idx[end - 1].date())
    )
    (out / "manifest.json").write_text(json.dumps(meta, indent=2))
    f, q = run(
        panel,
        start,
        end,
        "g1",
        seed,
        1000,
        252,
        False,
        (names, w),
        model=model,
        log_refits=True,
    )
    if (
        not np.isfinite(f[["var", "es", "loss"]]).all().all()
        or not np.isfinite(q).all()
    ):
        raise FloatingPointError(f"Invalid predictions in {kind} seed {seed}")
    dest = out / f"{kind}-{seed}.parquet"
    tmp = dest.with_suffix(".tmp")
    f.to_parquet(tmp, index=False)
    tmp.replace(dest)
    if kind == "mamba" and library:
        (out / f"verification-{seed}.json").write_text(json.dumps(model.errors))
    np.savez_compressed(out / f"{kind}-{seed}-quality.npz", observations=q)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["ff5", "hmm", "mamba"])
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    a = p.parse_args()
    with threadpool_limits(1):
        for s in a.seeds:
            main(a.kind, s)
