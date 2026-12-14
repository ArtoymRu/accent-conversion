"""Render the measured grid and paired test deltas, without fitting a trend."""

from pathlib import Path
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

R = Path("results/conditional")
G = json.loads(Path("configs/clp01_gate.json").read_text())
C = json.loads(Path("configs/clp01.json").read_text())
names = {"jepa": "Speech-JEPA", "hubert": "HuBERT"}
style = {
    "Content": ("#006E62", "-"),
    "MLP": ("#DA792A", "-"),
    "Ridge": ("#4067AA", "-"),
    "Centroid": ("#A02F63", "-"),
    "Gaussian OT": ("#7351A5", "--"),
    "Entropic OT": ("#796553", "--"),
    "PairShuffle": ("#6295B0", ":"),
    "LabelShuffle": ("#868C3C", ":"),
    "Identity": ("#152D40", ""),
}
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#C2CBD2",
        "axes.labelcolor": "#263747",
        "text.color": "#172D3B",
        "xtick.color": "#374D5C",
        "ytick.color": "#374D5C",
        "pdf.fonttype": 42,
        "axes.titleweight": "bold",
    }
)


def save(fig, name):
    fig.savefig(R / (name + ".png"), dpi=320)
    fig.savefig(R / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print(name)


def curves():
    grid = pd.read_csv(R / "test_curves.csv")
    summary = pd.read_csv(R / "summary.csv").set_index(["encoder", "method"])
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.98, wspace=0.1, top=0.9, bottom=0.33)
    for ax, (model, title) in zip(axs, names.items()):
        ax.set_title(title, loc="left")
        ax.set_axisbelow(True)
        ax.grid(color="#E5EAEF", lw=0.65)
        ax.set(xlim=(0, 100), ylim=(0, 55), xlabel="Requested L1 predicted (%)")
        ax.axvspan(
            100 * (C["control_reference"] - C["validation_tolerance"]),
            100 * (C["control_reference"] + C["validation_tolerance"]),
            color="#E9EFF2",
        )
        for method, (color, ls) in reversed(list(style.items())):
            df = grid[(grid.encoder == model) & (grid.method == method)].sort_values(
                "strength"
            )
            ax.plot(
                100 * df.target,
                100 * df.recall,
                color=color,
                ls=ls,
                marker=".",
                ms=3,
                lw=1.9 if method == "Content" else 1.15,
                label=method,
            )
            v = summary.loc[model, method]
            ax.scatter(
                100 * v.target,
                100 * v.recall,
                s=50 if method == "Content" else 37,
                marker="D",
                color=color,
                edgecolor="white",
                lw=0.8,
                zorder=5 if method == "Content" else 4,
            )
    axs[0].set_ylabel("Same-prompt recall@1 (%)")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(
        handles[::-1],
        labels[::-1],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.082),
        ncol=5,
        frameon=False,
    )
    fig.text(
        0.5,
        0.036,
        "Dots show measured strengths in sequence. Diamonds show fold-specific validation choices averaged on test.\nShading marks the validation target band.",
        ha="center",
        fontsize=8,
    )
    save(fig, "tradeoff")


def paired():
    d = pd.read_csv(R / "folds.csv").set_index(["encoder", "method", "fold"])
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.1), sharey=True)
    fig.subplots_adjust(left=0.215, right=0.98, wspace=0.12, top=0.88, bottom=0.26)
    colors = ["#00796B", "#4764AB"]
    markers = ["o", "s", "^", "v"]
    labels = []
    for ax, metric, title in zip(
        axs, ["target", "recall"], ["Change in target rate", "Change in recall@1"]
    ):
        ax.set_title(title, loc="left")
        ax.axvline(0, color="#738493", lw=0.9)
        lim = 100 * G["max_target_gap"]
        if metric == "target":
            ax.axvspan(-lim, lim, color="#E9EFF2")
        else:
            ax.axvline(
                100 * G["min_recall_gain"], color="#738493", linestyle="--", lw=1
            )
        ax.set_xlabel("Percentage points")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE6EC")
        labels = []
        for i, (encoder, name) in enumerate(names.items()):
            for j, method in enumerate(G["comparators"] + ["MLP"]):
                labels.append(name + "  /  " + method)
                y = 6 - 4 * i - j
                diff = (
                    d.loc[encoder, "Content"][metric] - d.loc[encoder, method][metric]
                ) * 100
                ax.hlines(y, diff.min(), diff.max(), color=colors[i], alpha=0.4)
                for k, x in enumerate(diff):
                    ax.scatter(
                        x,
                        y + (k - 1.5) * 0.104,
                        marker=markers[k],
                        s=27,
                        color=colors[i],
                        edgecolor="white",
                        lw=0.4,
                    )
                ax.scatter(
                    diff.mean(),
                    y,
                    marker="D",
                    color="#192B38",
                    s=39,
                    zorder=5,
                    edgecolor="white",
                    lw=0.7,
                )
        ax.set(yticks=[6, 5, 4, 2, 1, 0], yticklabels=labels, ylim=(-0.55, 6.6))
    fig.legend(
        handles=[
            Line2D([], [], marker=m, ls="", color="#435966", label=f"Fold {i}")
            for i, m in enumerate(markers)
        ]
        + [Line2D([], [], marker="D", ls="", color="#192B38", label="Mean")],
        ncol=5,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.55, 0.065),
    )
    fig.text(
        0.55,
        0.035,
        "Content minus each comparator. Shading shows the target tolerance. Dashes show the recall threshold.",
        ha="center",
        fontsize=8,
    )
    save(fig, "paired")


if __name__ == "__main__":
    curves()
    paired()
