"""Joint date-block uncertainty and the range-statistic Model Confidence Set."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .evaluate import block_indices, scores


def bootstrap_means(data, idx):
    return np.concatenate([data[part].mean(1) for part in np.array_split(idx, 40)])


def mcs(data, boot, names):
    mean = data.mean(0)
    sample_diff = mean[:, None] - mean
    boot_diff = boot[:, :, None] - boot[:, None, :]
    sd = boot_diff.std(0, ddof=1)
    # Identical loss streams have zero standardized difference.
    scale = np.where(sd > 1e-12, sd, np.inf)
    observed = sample_diff / scale
    centered = (boot_diff - sample_diff) / scale
    active = list(range(len(mean)))
    result = []
    running_p = 0.0
    while len(active) > 1:
        sub = observed[np.ix_(active, active)]
        stat = np.max(np.abs(sub))
        null = np.abs(centered[:, active][:, :, active]).max(axis=(1, 2))
        p = (1 + np.sum(null >= stat)) / (1 + len(null))
        running_p = max(running_p, p)
        worst = active.pop(np.argmax(sub.max(axis=1)))
        result.append(
            dict(model=names[worst], mcs_p=running_p, in_set_90=running_p >= 0.10)
        )
    result.append(dict(model=names[active[0]], mcs_p=1.0, in_set_90=True))
    return result


def main(folder):
    fz, hit = {}, {}
    for path in sorted(folder.glob("*-11.parquet")):
        forecast = pd.read_parquet(
            path, filters=[("portfolio", "==", "equal"), ("level", "==", 0.975)]
        )
        for mode, g in forecast.groupby("mode"):
            if mode == "independent":
                continue
            stats = scores(g)
            label = path.stem.split("-")[0] + "/" + mode
            fz[label] = pd.Series(stats["fz0"], index=g.date)
            hit[label] = pd.Series(stats["hit"], index=g.date)
    loss = pd.DataFrame(fz)
    if loss.isna().any().any():
        raise ValueError("MCS requires matched, valid FZ0 forecasts")
    idx = block_indices([np.arange(len(loss))], repeats=999)
    means = bootstrap_means(loss.to_numpy(), idx)
    rows = mcs(loss.to_numpy(), means, list(loss))
    pd.DataFrame(rows).to_csv(folder / "mcs.csv", index=False)
    h = pd.DataFrame(hit)
    res = bootstrap_means(h.to_numpy(), idx)
    pd.DataFrame(
        {
            "model": h.columns,
            "breach": h.mean().values,
            "block_ci_low": np.quantile(res, 0.025, axis=0),
            "block_ci_high": np.quantile(res, 0.975, axis=0),
        }
    ).to_csv(folder / "coverage_ci.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    main(p.parse_args().folder)
