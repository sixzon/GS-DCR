"""Breach frequencies at the 97.5% level for the matched daily and intraday runs."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


def main():
    folder = Path("results/completion/report")
    score = pd.read_csv(folder / "summary.csv").query(
        "portfolio=='equal' and level==.975 and window=='all'"
    )
    fig, axes = plt.subplots(
        1, 3, figsize=(12.8, 4.5), layout="constrained", sharey=True
    )
    daily = [
        ("zero_shot_matched", "fhs", "gate", "FHS"),
        ("zero_shot_matched", "g1", "gate", "MLP"),
        ("dit_matched", "g1dit", "gate", "DiT"),
        ("zero_shot_matched", "kronos", "gate", "Kronos"),
        ("kronos_lora", "kronos", "gate", "LoRA"),
    ]

    def group(exp):
        return [
            (exp, e, "raw" if e == "realized" else "gate", label)
            for e, label in [
                ("fhs", "FHS"),
                ("g1", "MLP"),
                ("kronos", "Kronos"),
                ("realized", "Realized\nGARCH"),
            ]
        ]

    for ax, cases, title in zip(
        axes,
        [daily, group("crypto15"), group("crypto60")],
        [
            "Daily ETFs · 271 sessions",
            "BTC/ETH · 5,856 fifteen-minute bars",
            "BTC/ETH · 1,464 hourly bars",
        ],
    ):
        ax.axhline(0.025, color="#8f432d", linestyle="--", linewidth=1)
        for j, (exp, e, mode, _) in enumerate(cases):
            g = score[
                (score.experiment == exp)
                & (score.engine == e)
                & (score["mode"] == mode)
            ].sort_values("seed")
            assert len(g) == (1 if e == "realized" else 3)
            offsets = np.linspace(-0.12, 0.12, len(g)) if len(g) > 1 else [0]
            ax.scatter(
                j + np.array(offsets),
                g.breach,
                s=37,
                color="#216c80",
                edgecolor="white",
                linewidth=0.5,
                zorder=3,
            )
        ax.set_xticks(range(len(cases)), [c[3] for c in cases])
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 0.072)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", alpha=0.15)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Observed exceedance frequency")
    fig.suptitle("Equal-weight portfolios at 97.5% VaR", fontsize=14)
    fig.supxlabel(
        "Dots show seeds 11, 29 and 47 (left to right). Realized-GARCH is deterministic. Dashed line: nominal 2.5%.",
        fontsize=9,
    )
    fig.savefig(folder / "matched_breaches.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
