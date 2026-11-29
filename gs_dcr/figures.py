"""Standalone scientific figures for the primary equal-weight experiment."""

import argparse
from pathlib import Path
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def figures(folder):
    plt.rcParams.update(
        {"axes.spines.top": False, "axes.spines.right": False, "font.size": 9}
    )
    labels = json.loads((folder / "manifest.json").read_text())["assets"]
    f = pd.read_parquet(
        folder / "g1-11.parquet",
        filters=[
            ("portfolio", "==", "equal"),
            ("mode", "==", "gate"),
            ("level", "==", 0.975),
        ],
    )
    stress = f.event.to_numpy() != "normal"
    data = {}
    for engine in ["g1", "fhs", "dcc"]:
        draw, real, *_ = np.hsplit(
            np.load(folder / f"{engine}-11-quality.npz")["observations"], 4
        )
        data[engine.upper()] = draw
    data["Observed"] = real
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    grid = np.linspace(0.9, 0.995, 30)
    truth = np.quantile(-real[stress].mean(1), grid) * 100
    palette = ["#057e78", "#c55734", "#5661a5", "#313d44"]
    for (name, s), color in zip(data.items(), palette):
        if name != "Observed":
            axes[0].plot(
                truth,
                np.quantile(-s[stress].mean(1), grid) * 100,
                label=name,
                color=color,
            )
        v = s.mean(1) ** 2
        axes[1].plot(
            range(1, 21),
            [np.corrcoef(v[:-lag], v[lag:])[0, 1] for lag in range(1, 21)],
            label=name,
            color=color,
        )
    axes[0].plot(truth, truth, "k:", lw=1, label="1:1")
    axes[0].set(
        title="Stress periods · loss quantiles",
        xlabel="Observed (%)",
        ylabel="Generated (%)",
    )
    axes[1].set(
        title="Full period · squared-return ACF",
        xlabel="Lag (trading days)",
        ylabel="Autocorrelation",
    )
    for ax in axes:
        ax.legend(frameon=False)
    fig.savefig(folder / "tail_diagnostics.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.7), layout="constrained")
    for ax, (name, values) in zip(axes, data.items()):
        im = ax.imshow(np.corrcoef(values[stress].T), vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set(xticks=range(len(labels)), yticks=range(len(labels)), title=name)
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_yticklabels(labels, fontsize=7)
    fig.colorbar(im, ax=axes, shrink=0.64, label="Correlation")
    fig.savefig(folder / "stress_correlations.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    figures(parser.parse_args().folder)
