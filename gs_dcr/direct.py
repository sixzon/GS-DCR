"""Direct equal-weight VaR/ES benchmarks, estimated on expanding historical samples."""

import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch
from torch import nn
from .data import price_panel
from .calibration import GRID, MAIN, integrate


def gas_path(y, level, params):
    """Single-factor GAS-FZ recursion with a capped score for numerical stability."""
    mu, phi, gain, ratio = params
    p = 1 - level
    k = mu
    error = 0.0
    for loss in y:
        es = math.exp(k)
        var = ratio * es
        excess = max(loss - var, 0.0)
        error += excess / (p * es) + ratio + k - 1
        score = loss / (p * es) - 1 if loss > var else -1
        k = mu + phi * (k - mu) + gain * min(15, max(-5, score))
    return error / len(y), k


class QuantileTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(2, 16)
        self.pos = nn.Parameter(torch.randn(1, 20, 16) * 0.02)
        layer = nn.TransformerEncoderLayer(16, 2, 48, 0.0, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.head = nn.Linear(16, len(GRID) + 1)

    def forward(self, x):
        z = self.transformer(self.embed(x) + self.pos)[:, -1]
        return self.head(z)


def main(
    folder,
    prices,
    seed=11,
    name="equal",
    portfolio_return=None,
    output=None,
    fit_gas=True,
):
    panel = price_panel(prices)
    output = folder if output is None else output
    y = (
        -(
            panel.returns.mean(axis=1).to_numpy()
            if portfolio_return is None
            else portfolio_return
        )
        * 100
    )
    manifest = json.loads((folder / "manifest.json").read_text())
    start = panel.returns.index.get_loc(manifest["start"])
    end = start + manifest["test_days"]
    # features[t] contains only outcomes through t-1 and VIX observed through t-1.
    x = np.column_stack((np.r_[0.0, y[:-1]], panel.features[:, 0]))
    windows = np.lib.stride_tricks.sliding_window_view(x, 20, axis=0).transpose(0, 2, 1)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = QuantileTransformer()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    levels = torch.tensor(np.r_[GRID, 0.9999], dtype=torch.float32)
    rows = []
    buffer = np.zeros(len(GRID))
    for i, t in enumerate(range(start, end)):
        if i % manifest["refit"] == 0:
            params, states = [], []
            for k in MAIN if fit_gas else []:
                lv = GRID[k]
                tail = y[:t][y[:t] >= np.quantile(y[:t], lv)]
                first = math.log(tail.mean())
                optgas = minimize(
                    lambda par: gas_path(y[:t], lv, par)[0],
                    [first, 0.94, 0.025, 0.78],
                    method="Powell",
                    bounds=[
                        (first - 1.6, first + 1.6),
                        (0.3, 0.995),
                        (0.0001, 0.18),
                        (0.3, 0.98),
                    ],
                    options={"maxiter": 12, "xtol": 0.008, "ftol": 0.0005},
                )
                params.append(optgas.x)
                states.append(gas_path(y[:t], lv, optgas.x)[1])
            params = np.array(params).reshape(-1, 4)
            states = np.array(states)
            mu, sd = x[:t].mean(0), x[:t].std(0).clip(0.01)
            train = torch.tensor((windows[: t - 19] - mu) / sd, dtype=torch.float32)
            target = torch.tensor(y[19:t], dtype=torch.float32)
            for _ in range(400 if i == 0 else 150):
                j = torch.randint(len(train), (64,))
                pred = model(train[j])
                residual = target[j, None] - pred
                objective = torch.maximum(
                    levels * residual, (levels - 1) * residual
                ).mean()
                opt.zero_grad()
                objective.backward()
                opt.step()
            stop = min(end, t + manifest["refit"])
            with torch.inference_mode():
                features = torch.tensor(
                    (windows[t - 19 : stop - 19] - mu) / sd, dtype=torch.float32
                )
                neural = model(features).numpy() / 100
        date, event = panel.returns.index[t], panel.event[t]
        es = np.exp(states)
        var = es * params[:, 3]
        for j, k in enumerate(MAIN if fit_gas else []):
            rows.append(
                (
                    "gas",
                    date,
                    name,
                    "raw",
                    GRID[k],
                    y[t] / 100,
                    var[j] / 100,
                    es[j] / 100,
                    0.0,
                    0.0,
                    event,
                )
            )
        levels_gas = GRID[MAIN] if fit_gas else np.empty(0)
        shock = np.where(y[t] > var, y[t] / ((1 - levels_gas) * es), 0.0) - 1
        states = (
            params[:, 0]
            + params[:, 1] * (states - params[:, 0])
            + params[:, 2] * np.clip(shock, -5, 15)
        )
        base = np.maximum.accumulate(neural[i % manifest["refit"]])
        for mode in ["raw", "tcp_style"]:
            q = (
                base[:-1]
                if mode == "raw"
                else np.maximum.accumulate(base[:-1] + buffer)
            )
            e = integrate(q[None, :], q[-1:] + base[-1] - base[-2])[0]
            for k in MAIN:
                rows.append(
                    (
                        "transformer",
                        date,
                        name,
                        mode,
                        GRID[k],
                        y[t] / 100,
                        q[k],
                        e[k],
                        0.0 if mode == "raw" else 0.08,
                        0.0,
                        event,
                    )
                )
        buffer += 0.08 * np.std(y[t - 63 : t]) / 100 * ((y[t] / 100 > q) - (1 - GRID))
    df = pd.DataFrame(
        rows,
        columns="engine date portfolio mode level loss var es gamma log_gate event".split(),
    )
    for engine, g in df.groupby("engine"):
        g.drop(columns="engine").to_parquet(
            output / f"{engine}-{seed}.parquet", index=False
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--prices", type=Path, default=Path("data/etf_prices.csv"))
    a = p.parse_args()
    main(a.folder, a.prices)
