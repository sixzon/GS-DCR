"""Equal-weight fixed-step ACI on residual scores and PID with external scorecast."""

import argparse
from collections import deque
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .data import price_panel
from .diffusion import Diffusion
from .calibration import GRID, MAIN, integrate, quantiles


def evaluate(folder, prices, seed=11, name="equal", weights=None, output=None):
    panel = price_panel(prices)
    m = json.loads((folder / "manifest.json").read_text())
    start = panel.returns.index.get_loc(m["start"])
    r = panel.returns.to_numpy()
    output = folder if output is None else output
    model = Diffusion(seed)
    rng = np.random.default_rng(seed)
    past = deque(maxlen=250)
    alpha = 1 - GRID.copy()
    proportional = np.zeros(len(GRID))
    errors = np.zeros(len(GRID))
    records = []
    for i, t in enumerate(range(start, start + m["test_days"])):
        if i % m["refit"] == 0:
            model.fit(r[:t], panel.features[:t])
        w = weights[i] if weights is not None else np.full(r.shape[1], 1 / r.shape[1])
        samples = np.sort(-model.sample(m["scenarios"], panel.features[t], rng) @ w)[
            :, None
        ]
        raw = quantiles(samples, GRID[None])[0]
        scale = samples.std()
        # Projected nominal level guarantees finite quantiles for a finite score cache.
        if len(past) >= 30:
            residuals = np.sort(np.stack(past), axis=0)
            rank = np.ceil((len(past) + 1) * (1 - alpha)).astype(int) - 1
            adjustment = residuals[rank.clip(0, len(past) - 1), np.arange(len(GRID))]
        else:
            adjustment = np.zeros(len(GRID))
        aci = np.maximum.accumulate(raw + adjustment)
        u = errors * np.log(i + 2) / ((i + 1) * 1.5)
        integral = scale * 0.4 * np.tan(np.clip(u, -1.45, 1.45))
        pid = np.maximum.accumulate(raw + proportional + integral)
        loss = -r[t] @ w
        for mode, q in [("residual_aci", aci), ("pid", pid)]:
            e = integrate(q[None], q[-1:] + samples[-1] - raw[-1])[0]
            for k in MAIN:
                records.append(
                    (
                        panel.returns.index[t],
                        name,
                        mode,
                        GRID[k],
                        loss,
                        q[k],
                        e[k],
                        0.0,
                        0.0,
                        panel.event[t],
                    )
                )
        past.append(loss - raw)
        alpha = np.clip(alpha + 0.01 * ((1 - GRID) - (loss > aci)), 0, 1)
        surprise = (loss > pid) - (1 - GRID)
        proportional += 0.08 * scale * surprise
        errors += surprise
        model.observe(r[t])
    cols = "date portfolio mode level loss var es gamma log_gate event".split()
    pd.DataFrame(records, columns=cols).to_parquet(
        output / f"g1control-{seed}.parquet", index=False
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--prices", type=Path, default=Path("data/etf_prices.csv"))
    args = p.parse_args()
    with threadpool_limits(1):
        evaluate(args.folder, args.prices)
