"""Paired fold views of all held-out temporal metrics."""

import pandas as pd
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = Path("results/tlp01")


def main():
    d = pd.read_csv(R / "fold.csv")
    methods = ["Mean", "Nearest", "Linear", "MLP", "Released"]
    colors = ["#146864", "#B74526"]
    fig, ax = plt.subplots(2, 2, figsize=(9, 5.6))
    for axis, m, title in zip(
        ax.flat,
        ["nmse", "velocity", "variance", "hit"],
        [
            "Energy-normalized error ↓",
            "First-difference cosine ↑",
            "Within-gap variance ratio",
            "Same-speaker text retrieval ↑",
        ],
    ):
        for i, e in enumerate(["jepa", "hubert"]):
            for j, method in enumerate(methods):
                v = d[(d.encoder == e) & (d.method == method)][m].to_numpy()
                if len(v) == 0:
                    continue
                y = 4 - j + (0.13 if i == 0 else -0.13)
                axis.plot(v, [y] * len(v), color=colors[i], lw=1.2, marker="|", ms=7)
                axis.scatter(v.mean(), y, color=colors[i], s=24, zorder=4)
        axis.set_title(title, loc="left", fontsize=10, fontweight="bold")
        axis.set_yticks(range(5), methods[::-1], fontsize=9)
        axis.grid(axis="x", color="#d5dee5", lw=0.6)
        axis.spines[["right", "top"]].set_visible(False)
        axis.tick_params(axis="x", labelsize=8)
        axis.set_ylim(-0.5, 4.5)
        ref = {
            "nmse": 1,
            "variance": 1,
            "hit": 1
            / pd.read_csv(R / "manifest.csv").query("role=='test'").prompt.nunique(),
            "velocity": 0,
        }[m]
        axis.axvline(ref, color="#728395", lw=1, ls="--")
    fig.legend(
        handles=[
            Line2D([], [], color=c, marker="o", label=n)
            for c, n in zip(colors, ["Speech-JEPA", "HuBERT"])
        ],
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.04),
    )
    fig.text(
        0.5,
        0.02,
        "Points are means. Bars span the two held-out folds. The released decoder exists only for Speech-JEPA.",
        ha="center",
        size=9,
    )
    fig.tight_layout(rect=[0, 0.11, 1, 1])
    for ext in ["png", "pdf"]:
        fig.savefig(R / ("gaps." + ext), dpi=310)
    print("Saved four endpoints for", len(d), "fold rows")


if __name__ == "__main__":
    main()
