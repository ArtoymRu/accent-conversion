"""The four VP-01 figures, drawn entirely from public numeric tables."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from figures import BLUE, GOLD, INK, RED, SUB, TEAL, VIOLET, header, plt

BASE = Path("results/variance")
D = BASE / "tables"
F = BASE / "figures"
# Preserve the original palette for shared systems. Separate overlapping families.
STYLE = {
    "Identity": ("#596978", "--", "Identity"),
    "Centroid": (BLUE, "-", "Centroid"),
    "Gaussian": (RED, "-", "Gaussian OT"),
    "Entropic": (TEAL, "-", "Barycentric OT"),
    "Shrinkage": (GOLD, (0, (4, 2)), "Shrinkage"),
    "Covariance": (VIOLET, "-", "Covariance"),
    "Residual 0.25": ("#be5989", (0, (2, 1.5)), "α = 0.25"),
    "Residual 0.5": ("#932963", "-", "α = 0.5"),
    "Residual 0.75": ("#58143f", (0, (5, 2)), "α = 0.75"),
}
PANELS = [list(STYLE)[:5], ["Entropic", *list(STYLE)[5:]]]


def save(fig, stem):
    F.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf"]:
        fig.savefig(
            F / f"{stem}.{ext}",
            dpi=320,
            bbox_inches="tight",
            pad_inches=0.1,
            metadata={"CreationDate": None} if ext == "pdf" else {},
        )
    plt.close(fig)
    print(stem)


def legend(ax, names):
    handles = []
    for name in names:
        c, style, label = STYLE[name]
        handles.append(Line2D([], [], lw=1.8, c=c, ls=style, label=label))
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(-0.012, -0.19),
        ncols=3,
        fontsize=8.4,
        columnspacing=1.2,
        handlelength=2,
        handletextpad=0.5,
        borderaxespad=0,
    )


def sweeps(d, key, title, stem):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.5), sharey=True)
    fig.subplots_adjust(left=0.067, right=0.977, top=0.78, bottom=0.25, wspace=0.08)
    header(
        fig,
        title,
        "Means over 120 directed speaker pairs  ·  Bands show pointwise 95% intervals from paired speaker and prompt draws.",
    )
    for i, (ax, names) in enumerate(zip(axes, PANELS)):
        ax.set_title(
            [
                "A    Baselines and trace-matched shrinkage",
                "B    Covariance and residual corrections",
            ][i],
            loc="left",
            pad=9,
        )
        for name in names:
            c, style, _ = STYLE[name]
            r = d[d.method == name]
            ax.fill_between(
                r.strength, r[key + "_low"], r[key + "_high"], color=c, alpha=0.09, lw=0
            )
            ax.plot(r.strength, r[key], color=c, ls=style, lw=1.75)
        ax.set(xlabel="Edit strength λ", xlim=(0, 1), xticks=np.linspace(0, 1, 6))
        ax.grid(axis="y")
        if key == "trace":
            ax.set_ylim(bottom=0)
        legend(ax, names)
    axes[0].set_ylabel(
        "Raw covariance trace" if key == "trace" else "Target W₂  ·  lower is closer"
    )
    note = (
        "Identity and centroid coincide at every strength."
        if key == "trace"
        else "Distances compare held-out clouds with the same 32 prompts. The target speaker is excluded from fitting."
    )
    fig.text(0.067, 0.015, note, fontsize=8, color=SUB)
    save(fig, stem)


def tradeoff(d):
    fig = plt.figure(figsize=(9.4, 7.4))
    header(
        fig,
        "Text retrieval at comparable distribution alignment",
        "Positive horizontal gain means closer to target. Dots mark λ = 1. The vertical line marks the primary first crossing.",
    )
    top = [fig.add_axes([x, 0.55, 0.402, 0.31]) for x in [0.078, 0.565]]
    bottom = fig.add_axes([0.207, 0.078, 0.6, 0.27])
    p = (
        pd.read_csv(D / "support.csv")
        .query("comparison=='primary' and method=='Common'")
        .iloc[0]
    )
    for i, (ax, names) in enumerate(zip(top, PANELS)):
        ax.set_title(
            ["A    Baselines and shrinkage", "B    Variance corrections"][i],
            loc="left",
            pad=8,
        )
        ax.axvline(p.start - p.match, ls=":", color=SUB, lw=1)
        for name in names:
            c, style, _ = STYLE[name]
            r = d[d.method == name]
            gain = p.start - r.target_w2
            ax.plot(gain, r.hit, color=c, ls=style, lw=1.65)
            ax.scatter(
                gain.iloc[-1],
                r.hit.iloc[-1],
                s=25,
                color=c,
                ec="white",
                lw=0.6,
                zorder=4,
            )
        ax.set(
            xlim=(-0.25, 0.50),
            ylim=(0.05, 0.41),
            xlabel="Reduction in target W₂",
            xticks=np.arange(-0.2, 0.51, 0.1),
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.grid(axis="y")
        legend(ax, names)
    top[0].set_ylabel("Top-1 text retrieval")
    c = (
        pd.read_csv(D / "contrasts.csv")
        .query("comparison=='primary' and relative_to=='Entropic' and metric=='hit'")
        .set_index("method")
    )
    names = ["Centroid", "Gaussian", "Shrinkage", *PANELS[1][1:]]
    fig.text(
        0.078,
        0.377,
        f"C    Paired retrieval differences from barycentric OT at W₂ = {p.match:.3f}",
        weight="bold",
        fontsize=10,
    )
    bottom.axvline(0, color=SUB, lw=0.8)
    bottom.axvline(3, color=SUB, lw=1, ls=":")
    bottom.grid(axis="x")
    for i, name in enumerate(names):
        color, _, _label = STYLE[name]
        v, lo, hi = 100 * c.loc[name, ["estimate", "low", "high"]].to_numpy(float)
        bottom.plot([lo, hi], [i, i], color=color, lw=1.6)
        bottom.scatter(v, i, s=28, color=color, zorder=4)
        bottom.text(
            1.025,
            i,
            f"{v:+.2f}  [{lo:+.2f}, {hi:+.2f}]",
            transform=bottom.get_yaxis_transform(),
            fontsize=8,
            va="center",
            color=INK,
        )
    bottom.set_yticks(range(len(names)), [STYLE[n][2] for n in names])
    bottom.set_ylim(len(names) - 0.4, -0.6)
    bottom.set_xlabel("Difference in percentage points  ·  Dotted line marks +3 points")
    fig.text(0.823, 0.36, "Estimate and 95% interval", color=SUB, fontsize=8)
    save(fig, "03_retrieval")


def projection():
    p = pd.read_csv(D / "projection.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 7.05), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.08, right=0.97, top=0.847, bottom=0.08, wspace=0.035, hspace=0.18
    )
    header(
        fig,
        "Full-strength edits in the same training PCA",
        "Arabic → Hindi  ·  Fold 0  ·  Filled points show 32 queries. Open circles show the target.",
    )
    for i, (ax, name) in enumerate(
        zip(axes.flat, ["Identity", "Entropic", "Covariance", "Residual 0.5"])
    ):
        r = p[p.method == name]
        c = STYLE[name][0]
        ax.scatter(r.target1, r.target2, ec="#8093a3", facecolors="none", s=32, lw=0.95)
        ax.scatter(r.pc1, r.pc2, color=c, s=22, lw=0.4, ec="white", alpha=0.9)
        ax.scatter(
            r.pc1.mean(), r.pc2.mean(), color=c, s=65, marker="D", ec=INK, lw=0.9
        )
        ax.set_title(
            [
                "A    Original",
                "B    Barycentric OT",
                "C    Covariance correction",
                "D    Residual restoration  ·  α = 0.5",
            ][i],
            color=c,
            loc="left",
        )
        ax.set(
            xlim=(-1.8, 3), ylim=(-1.5, 3.3), xticks=range(-1, 4), yticks=range(-1, 4)
        )
        ax.grid()
        ax.set_aspect("equal")
        if i % 2 == 0:
            ax.set_ylabel("PC 2")
        if i >= 2:
            ax.set_xlabel("PC 1")
    fig.text(
        0.075,
        0.002,
        "Diamonds mark query means. Only two of the twelve fitted coordinates are shown.",
        color=SUB,
        fontsize=8,
    )
    save(fig, "04_projection")


if __name__ == "__main__":
    d = pd.read_csv(D / "curves.csv")
    sweeps(d, "trace", "How much utterance variation survives the edit?", "01_trace")
    sweeps(
        d,
        "target_w2",
        "Distance to the target reaches a minimum before the full edit",
        "02_wasserstein",
    )
    tradeoff(d)
    projection()
