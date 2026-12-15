"""Publication-style figures from exported estimates. No private data needed."""

from pathlib import Path
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

R = Path("results/invariance")
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.grid": True,
        "grid.color": "#dfe5ec",
        "axes.axisbelow": True,
        "axes.titleweight": "bold",
        "text.color": "#142e46",
        "axes.labelcolor": "#142e46",
        "xtick.color": "#355168",
        "ytick.color": "#355168",
        "axes.edgecolor": "#9faeb9",
        "legend.frameon": False,
        "figure.dpi": 100,
    }
)
colors = ["#007d75", "#c35021", "#5051ac", "#a03e75", "#478639", "#596976"]


def curve(ax, d, x, label, j):
    d = d.sort_values(x)
    ax.plot(d[x], d["mean"], marker="o", ms=3, lw=1.7, color=colors[j], label=label)
    ax.fill_between(d[x], d.low, d.high, color=colors[j], alpha=0.10, lw=0)
    ax.grid(axis="x", visible=False)


def finish(fig, title, filename, caption):
    fig.text(0.07, 0.952, title, fontsize=16, weight="bold")
    fig.text(0.07, 0.02, caption, fontsize=9)
    fig.savefig(R / (filename + ".png"), dpi=150)
    plt.close(fig)


def layers(stage):
    d = pd.read_csv(R / f"layers_{stage}.csv")
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.6))
    fig.subplots_adjust(
        top=0.80, bottom=0.13, left=0.075, right=0.98, wspace=0.24, hspace=0.36
    )
    for col, (k, label) in enumerate(
        [
            ("noise", "Gaussian noise"),
            ("pitch_controlled", "Pitch vs resynthesis"),
            ("gain", "Gain −6 dB"),
        ]
    ):
        for row, (m, name) in enumerate(
            [("score", "1 − CE / log N"), ("S", "Displacement S")]
        ):
            ax = axs[row, col]
            for j, (model, legend) in enumerate(
                zip(
                    ["jepa", "hubert", "wavlm", "data2vec"],
                    ["Speech-JEPA", "HuBERT", "WavLM", "data2vec"],
                )
            ):
                curve(
                    ax,
                    d[(d["view"] == k) & (d.model == model) & (d.metric == m)],
                    "layer",
                    legend,
                    j,
                )
            if row == 0:
                ax.set_title(label, loc="left")
            else:
                ax.set_xlabel("State")
            if col == 0:
                ax.set_ylabel(name)
            ax.set_xticks(range(0, 13, 2))
    axs[0, 0].legend(loc="lower left", bbox_to_anchor=(-0.03, 1.16), ncol=4)
    finish(
        fig,
        "Frame identification and displacement by layer",
        "layers_" + stage,
        "Shading shows paired-panel 95% crossed bootstrap intervals. Each column has its own scale. Gain uses floating-point audio without clipping.",
    )


def gaps(stage):
    d = pd.read_csv(R / f"prediction_{stage}.csv")
    d = d[(d.geometry == "full") & (d["view"] == "noise")]
    spaces = [
        "student",
        "ema",
        "target",
        "predictor",
        "target3",
        "target7",
        "target13",
        "constant",
    ]
    fig, axs = plt.subplots(1, 3, figsize=(11.6, 5))
    fig.subplots_adjust(top=0.78, bottom=0.18, left=0.19, right=0.97, wspace=0.27)
    for col, (m, label) in enumerate(
        [
            ("S", "Sensitivity S"),
            ("A_nmse", "Transformed NMSE"),
            ("A_velocity", "Velocity cosine"),
        ]
    ):
        ax = axs[col]
        ax.set_title(label, loc="left")
        for j, l in enumerate([4, 8]):
            frame = (
                d[(d.length == l) & (d.metric == m)].set_index("space").reindex(spaces)
            )
            ax.errorbar(
                frame["mean"],
                np.arange(len(spaces)) + 0.22 * (j - 0.5),
                xerr=[frame["mean"] - frame.low, frame.high - frame["mean"]],
                fmt="o",
                ms=4,
                capsize=2,
                color=colors[j],
                label=str(l) + " frames",
            )
        ax.set_ylim(7.6, -0.6)
        ax.set_yticks(
            range(8),
            (
                [
                    "Student",
                    "EMA final",
                    "EMA target",
                    "Predictor",
                    "Target · smooth 3",
                    "Target · smooth 7",
                    "Target · smooth 13",
                    "Gap mean",
                ]
                if not col
                else [""] * 8
            ),
        )
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(MaxNLocator(4))
    axs[0].legend(ncol=2, loc="lower left", bbox_to_anchor=(-0.05, 1.085))
    finish(
        fig,
        "Gaussian noise at corresponding gap positions",
        "gaps_" + stage,
        "Whiskers show 95% crossed bootstrap intervals. Fidelity is defined only in target coordinates. Smoothers and gap mean have full signal access.",
    )


def temporal(stage):
    d = pd.read_csv(R / f"profiles_{stage}.csv")
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.6))
    fig.subplots_adjust(
        top=0.80, bottom=0.14, left=0.08, right=0.98, wspace=0.28, hspace=0.38
    )
    for row, fam in enumerate(["FM", "AM"]):
        for col, (m, spaces, label) in enumerate(
            [
                ("S", ["student", "ema", "target"], "Full trajectory S"),
                ("harmonic", ["student", "ema", "target"], "Fitted oscillation"),
                ("S", ["student_gap", "target_gap", "predictor"], "8-frame gap S"),
            ]
        ):
            ax = axs[row, col]
            for space in spaces:
                j, legend = {
                    "student": (0, "Student"),
                    "ema": (1, "EMA final"),
                    "target": (2, "EMA target"),
                    "predictor": (3, "Predictor"),
                }[space.split("_")[0]]
                curve(
                    ax,
                    d[(d.space == space) & (d.metric == m) & (d.family == fam)],
                    "rate",
                    legend,
                    j,
                )
            ax.set_xscale("log", base=2)
            ax.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
            if not row:
                ax.set_title(label, loc="left")
            else:
                ax.set_xlabel("Modulation rate (Hz)")
            if not col:
                ax.set_ylabel(["Pitch", "Amplitude"][row])
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(
        handles + [axs[0, 2].lines[-1]],
        labels + ["Predictor"],
        loc="upper left",
        bbox_to_anchor=(0.07, 0.928),
        ncol=4,
    )
    finish(
        fig,
        "Sensitivity to imposed modulation",
        "rates_" + stage,
        "Pointwise 95% crossed bootstrap intervals. Scales differ. Values use within-trajectory half shifts. Gap responses depend on local phase and drive.",
    )


if __name__ == "__main__":
    for fn, stage in zip([layers, gaps, temporal], sys.argv[1:], strict=True):
        fn(stage)
