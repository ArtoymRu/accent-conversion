"""All panels use committed numerical sources. No cache, network or fitted models required."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from matplotlib.ticker import PercentFormatter

OUT = Path("results/figures")
OUT.mkdir(parents=True, exist_ok=True)
INK = "#162c42"
SUB = "#455e73"
GRID = "#dce5eb"
BLUE = "#1565aa"
RED = "#c94a21"
TEAL = "#008370"
VIOLET = "#7543ab"
GOLD = "#a77500"
COL = {
    "Identity": "#596978",
    "Centroid": BLUE,
    "Gaussian": RED,
    "Entropic": TEAL,
    "Text 0.25": GOLD,
    "Text 1": VIOLET,
}
STYLE = ["--", "-", "-", "-", (0, (4, 3)), (0, (1, 2))]
LABEL = [
    "Identity",
    "Centroid",
    "Gaussian OT",
    "Entropic OT",
    "Text β = 0.25",
    "Text β = 1",
]
GROUP = ["Arabic", "Hindi", "Korean", "Mandarin", "Spanish", "Vietnamese"]
GCOL = [BLUE, RED, TEAL, VIOLET, GOLD, "#9d4273"]
CM = LinearSegmentedColormap.from_list(
    "ocean", ["#f6f8f6", "#b2e1d5", "#58b6b0", "#187b90", "#123654"]
)
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#a5b6c2",
        "axes.linewidth": 0.65,
        "axes.axisbelow": True,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": SUB,
        "ytick.color": SUB,
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "legend.frameon": False,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "pdf.fonttype": 42,
        "lines.solid_capstyle": "round",
    }
)


def data(name):
    return pd.read_csv(Path("results/tables") / name)


def save(fig, name):
    for ext in ["pdf", "png"]:
        fig.savefig(
            OUT / (name + "." + ext),
            dpi=320,
            bbox_inches="tight",
            pad_inches=0.1,
            metadata={"CreationDate": None} if ext == "pdf" else {},
        )
    plt.close(fig)
    print(name, flush=True)


def header(fig, title, sub):
    h = fig.get_figheight()
    fig.text(0.027, 1 - 0.06 / h, title, size=14, weight="bold", va="top")
    fig.text(0.027, 1 - 0.34 / h, sub, size=9, color=SUB, va="top")


def ellipse(ax, x, c):
    w, v = np.linalg.eigh(np.cov(x.T))
    ax.add_patch(
        Ellipse(
            x.mean(0),
            *2 * np.sqrt(w * 4.60517),
            angle=np.degrees(np.arctan2(*v[::-1, 0])),
            fc="none",
            ec=c,
            lw=1.5,
        )
    )
    ax.scatter(*x.mean(0), marker="D", s=53, c=c, edgecolor="white", zorder=4)


def geometry():
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.25))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.77, bottom=0.13, wspace=0.26)
    header(
        fig,
        "Training distributions overlap in the first two components",
        "Fold 0  ·  144 utterances per L1  ·  Diamonds mark means and ellipses show 90% Gaussian contours.",
    )
    p = data("projection.csv")
    ax = axes[0]
    for name, c in zip(GROUP[:2], GCOL):
        xy = p[p.l1 == name][["pc1", "pc2"]].to_numpy()
        ax.scatter(*xy.T, s=9, c=c, alpha=0.47, lw=0, label=name)
        ellipse(ax, xy, c)
    ax.set(xlabel="PC 1", ylabel="PC 2", xlim=(-3.4, 4.8), ylim=(-3.8, 3.8))
    ax.set_aspect("equal")
    ax.grid()
    ax.legend(loc="upper left", fontsize=8, markerscale=1.7, handletextpad=0.15)
    ax.set_title("A    Arabic and Hindi", loc="left", pad=9)
    mom = data("moments.csv").query("fold==0")
    ax = axes[1]
    for name, c in zip(GROUP, GCOL):
        f = mom[mom.l1 == name]
        ax.plot(f["index"], f.eigenvalue, c=c, lw=1.4, marker=".", ms=4, label=name)
    ax.set(
        xticks=[1, 3, 6, 9, 12],
        xlabel="Component rank within L1",
        ylabel="Covariance eigenvalue",
        ylim=(0, None),
    )
    ax.grid(axis="y")
    ax.set_title("B    Unregularized spectra", loc="left", pad=9)
    ax.legend(fontsize=8, loc="upper right", handlelength=1.4)
    save(fig, "01_geometry")


def matrices():
    d = data("geometry.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.25, 4.65))
    fig.subplots_adjust(left=0.123, right=0.99, top=0.8, bottom=0.205, wspace=0.36)
    header(
        fig,
        "Distances between training groups",
        "Means across four folds  ·  All 15 pairs  ·  Each matrix has its own scale from zero to its maximum.",
    )
    for ax, key, title in zip(
        axes,
        ["w2", "divergence"],
        [
            "A    Gaussian Wasserstein distance",
            "B    Sinkhorn divergence  (squared units)",
        ],
    ):
        x = d.pivot_table(index="source", columns="target", values=key)
        a = x.combine_first(x.T).loc[GROUP, GROUP].to_numpy()
        ax.pcolormesh(
            a, cmap=CM, vmin=0, vmax=a.max(), edgecolors="white", linewidth=0.65
        )
        for i, j in np.ndindex(a.shape):
            ax.text(
                j + 0.5,
                i + 0.5,
                f"{a[i, j]:.2f}",
                ha="center",
                va="center",
                color="white" if a[i, j] > 0.62 * a.max() else INK,
                fontsize=9,
                weight="bold" if i != j else "normal",
            )
        ax.set(xticks=np.arange(6) + 0.5, yticks=np.arange(6) + 0.5, yticklabels=GROUP)
        ax.set_xticklabels(GROUP, rotation=36, ha="right", rotation_mode="anchor")
        ax.tick_params(length=0)
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.spines[:].set_visible(False)
        ax.set_title(title, loc="left", fontsize=9, pad=9)
    save(fig, "02_distances")


def field(ax):
    ax.set(
        xlim=(-2, 3.2),
        ylim=(-1.3, 3.9),
        xticks=[-1, 0, 1, 2, 3],
        yticks=[-1, 0, 1, 2, 3],
    )
    ax.grid()
    ax.set_aspect("equal")


def examples():
    d = data("example.csv")
    names = ["Centroid", "Gaussian", "Entropic"]
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.75), sharey=True)
    header(
        fig,
        "The same utterances follow different paths",
        "Arabic → Hindi  ·  Fold 0  ·  First 16 held-out prompts  ·  Arrows run from the original point to the full edit.",
    )
    fig.subplots_adjust(top=0.77, bottom=0.133, left=0.075, right=0.99, wspace=0.1)
    for i, (ax, name) in enumerate(zip(axes, names)):
        f = d[d.method == name].iloc[:16]
        field(ax)
        ax.scatter(f.x1, f.x2, s=13, c=INK, lw=0, zorder=4)
        ax.quiver(
            f.x1,
            f.x2,
            f.y1 - f.x1,
            f.y2 - f.x2,
            angles="xy",
            scale_units="xy",
            scale=1,
            color=COL[name],
            width=0.006,
            headwidth=3.5,
            headlength=5,
        )
        ax.set_title(LABEL[i + 1], loc="left", color=COL[name])
        ax.set_xlabel("PC 1")
    axes[0].set_ylabel("PC 2")
    save(fig, "03_vectors")
    fig, axes = plt.subplots(3, 5, figsize=(8.6, 5.92), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.109, right=0.99, top=0.838, bottom=0.075, wspace=0.07, hspace=0.08
    )
    header(
        fig,
        "Continuous edits in fixed coordinates",
        "Arabic → Hindi  ·  Fold 0  ·  Filled points show 32 edited utterances. Open circles show the held-out target.",
    )
    for i, name in enumerate(names):
        f = d[d.method == name]
        for j, lam in enumerate([0, 0.25, 0.5, 0.75, 1]):
            ax = axes[i, j]
            field(ax)
            ax.set(xticks=[-1, 1, 3], yticks=[-1, 1, 3])
            ax.scatter(f.t1, f.t2, s=14, lw=0.7, facecolor="none", edgecolor="#8597a7")
            ax.scatter(
                f.x1 + lam * (f.y1 - f.x1),
                f.x2 + lam * (f.y2 - f.x2),
                c=COL[name],
                s=10,
                lw=0,
                alpha=0.85,
            )
            if not j:
                ax.set_ylabel(LABEL[i + 1], color=COL[name], weight="bold")
            if not i:
                ax.set_title(f"λ = {lam:g}", fontsize=9)
    fig.text(0.546, 0.006, "PC 1", ha="center")
    fig.text(0.01, 0.46, "PC 2", rotation=90, va="center")
    save(fig, "04_continuous")


def legend(fig):
    fig.legend(
        handles=[
            Line2D([], [], c=c, lw=2, ls=style, label=label)
            for c, style, label in zip(COL.values(), STYLE, LABEL)
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.005),
        ncols=6,
        columnspacing=1.25,
        handlelength=2.15,
        fontsize=8.5,
    )


def paths(ax, d, x, y, title, xlabel, ci=False):
    ax.grid(axis="y")
    ax.set_title(title, loc="left", pad=9)
    for i, (name, c) in enumerate(COL.items()):
        f = d[d.method == name]
        if ci:
            ax.fill_between(
                f[x], f[y + "_low"], f[y + "_high"], color=c, alpha=0.085, linewidth=0
            )
        ax.plot(f[x], f[y], color=c, lw=1.8 if i in (1, 2, 3) else 1.35, ls=STYLE[i])
        if x != "strength":
            ax.scatter(
                f[x].iloc[-1],
                f[y].iloc[-1],
                c=c,
                s=21,
                edgecolor="white",
                lw=0.4,
                zorder=5,
            )
    if x == "strength":
        ax.set(xlim=(0, 1), xticks=np.linspace(0, 1, 6))
    else:
        ax.xaxis.set_major_formatter(
            PercentFormatter(1, 0)
        ) if x == "probability" else None
    if y in ["hit", "probability", "verification", "within_l1"]:
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_xlabel(xlabel)


def curves():
    d = data("curves.csv")
    fig, axes = plt.subplots(2, 2, figsize=(8.3, 6.25))
    header(
        fig,
        "Target confidence rises beyond the closest approach",
        "All 120 held-out directions across folds  ·  Shading in A and B shows 95% pointwise bootstrap intervals.",
    )
    fig.subplots_adjust(
        left=0.085, right=0.981, top=0.84, bottom=0.133, hspace=0.6, wspace=0.23
    )
    for i, (ax, y, title) in enumerate(
        zip(
            axes.flat,
            ["probability", "target_w2", "mean_gap", "shape_gap"],
            [
                "A    Target L1 probability",
                "B    Distance to target  ·  W₂",
                "C    Mean gap  ·  Euclidean",
                "D    Covariance gap  ·  Bures",
            ],
        )
    ):
        paths(ax, d, "strength", y, title, "Edit strength λ", i < 2)
    legend(fig)
    save(fig, "05_alignment")
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.85))
    header(
        fig,
        "Preservation depends on the verification comparison",
        "Held-out queries  ·  Shading shows 95% pointwise bootstrap intervals. Speaker scores are paired win rates.",
    )
    fig.subplots_adjust(left=0.062, right=0.986, top=0.74, bottom=0.226, wspace=0.27)
    for ax, y, title in zip(
        axes,
        ["hit", "verification", "within_l1"],
        [
            "A    Same text in top 1 of 32",
            "B    Other-L1 impostors",
            "C    Same-L1 impostor",
        ],
    ):
        paths(ax, d, "strength", y, title, "Edit strength λ", True)
        if y == "hit":
            ax.set_ylim(0, 0.5)
            ax.axhline(1 / 32, c=SUB, ls=":", lw=0.8)
        else:
            ax.set_ylim(0.36, 1)
            ax.axhline(0.5, c=SUB, ls=":", lw=0.8)
    legend(fig)
    save(fig, "06_preservation")
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.85))
    header(
        fig,
        "Trade-offs along the measured paths",
        "Dots mark full edits. In A and B the vertical line marks the common probability used for paired comparisons.",
    )
    fig.subplots_adjust(left=0.063, right=0.985, top=0.74, bottom=0.226, wspace=0.3)
    level = (
        data("contrasts.csv")
        .query(
            "comparison=='probability' and metric=='probability' and relative_to=='absolute'"
        )
        .estimate.iloc[0]
    )
    d["gain"] = d.target_w2.iloc[0] - d.target_w2
    for ax, y, title in zip(
        axes[:2],
        ["hit", "verification"],
        ["A    Same-text retrieval", "B    Other-L1 verification"],
    ):
        paths(ax, d, "probability", y, title, "Target L1 probability")
        ax.axvline(level, c=SUB, lw=0.85, ls=":")
    paths(
        axes[2],
        d,
        "displacement",
        "gain",
        "C    Reduction in target W₂",
        "Mean displacement",
    )
    axes[2].axhline(0, c=SUB, ls=":", lw=0.85)
    legend(fig)
    save(fig, "07_tradeoffs")


def coupling():
    d = data("plans.csv.gz")
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.82), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.893, top=0.758, bottom=0.151, wspace=0.11)
    header(
        fig,
        "Text cost concentrates training mass on shared prompts",
        "Arabic → Hindi  ·  Fold 0  ·  First 12 prompts of 48  ·  Three speakers per side pooled without rescaling the crop.",
    )
    for i, (ax, name) in enumerate(zip(axes, ["Entropic", "Text 0.25", "Text 1"])):
        a = (
            d[d.method == name]
            .pivot_table(
                index="source_prompt",
                columns="target_prompt",
                values="mass",
                aggfunc="sum",
            )
            .to_numpy()
            * 48
        )
        assert np.allclose(a.sum(1), 1)
        im = ax.pcolormesh(
            a[:12, :12],
            cmap=CM,
            norm=LogNorm(1e-6, 1),
            edgecolors="white",
            linewidth=0.35,
        )
        ax.set_aspect("equal")
        ax.set(
            xticks=np.arange(0, 12, 2) + 0.5,
            yticks=np.arange(0, 12, 2) + 0.5,
            xticklabels=range(0, 12, 2),
            yticklabels=range(0, 12, 2),
        )
        ax.spines[:].set_visible(False)
        ax.invert_yaxis()
        ax.set_xlabel("Target prompt")
        ax.set_title(
            f"{LABEL[i + 3]}   ·   {np.trace(a) / 48:.1%}",
            loc="left",
            color=COL[name],
            fontsize=9.5,
        )
    axes[0].set_ylabel("Source prompt")
    cb = fig.colorbar(
        im, cax=fig.add_axes([0.911, 0.17, 0.013, 0.566]), ticks=[1e-6, 1e-4, 1e-2, 1]
    )
    cb.solids.set_rasterized(False)
    cb.ax.set_ylabel("Row probability")
    fig.text(
        0.07,
        -0.01,
        "Percentages give total same-prompt mass in each full coupling.",
        fontsize=8,
        color=SUB,
    )
    save(fig, "08_coupling")


if __name__ == "__main__":
    geometry()
    matrices()
    examples()
    curves()
    coupling()
