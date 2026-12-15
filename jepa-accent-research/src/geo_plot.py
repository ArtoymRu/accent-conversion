"""Publication panels using only released numerical tables, no private inputs."""

from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

R = Path("results/geometry")
OUT = R / "figures"
MODELS = ["jepa", "hubert", "wavlm", "data2vec"]
NAMES = ["Speech-JEPA", "HuBERT", "WavLM", "data2vec"]
COLORS = ["#B84317", "#1A609F", "#00816D", "#815098"]
MARKERS = "os^D"
INK = "#192E42"
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.size": 9,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "axes.titlepad": 10,
        "axes.edgecolor": "#9BAABA",
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.size": 3,
        "ytick.major.size": 2,
        "legend.frameon": False,
    }
)


def finish(fig, name, items=None):
    if items is None:
        items = [
            Line2D([], [], marker=m, color=c, label=n, lw=1.5, ms=5)
            for n, c, m in zip(NAMES, COLORS, MARKERS)
        ]
    fig.legend(
        handles=items,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.998),
        ncol=len(items),
        columnspacing=2,
    )
    OUT.mkdir(exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(
            OUT / (name + "." + ext),
            dpi=350,
            bbox_inches="tight",
            pad_inches=0.09,
            metadata={"CreationDate": None} if ext == "pdf" else {},
        )
    plt.close(fig)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color="#E0E7EC", lw=0.65)
    ax.set_axisbelow(True)


def layers(a):
    fig, axes = plt.subplots(2, 2, figsize=(7.25, 4.95))
    fig.subplots_adjust(top=0.85, hspace=0.54, wspace=0.25)
    for i, (ax, f, t) in enumerate(
        zip(
            axes.flat,
            ["rho", "G", "U", "q"],
            [
                r"Temporal mean  $\rho$",
                r"Corpus mean  $\|g\|^2/E$",
                r"Utterance deviation  $\|\mu-g\|^2/E$",
                r"After corpus centering  $q$",
            ],
        )
    ):
        grid(ax)
        for k, (m, c, s) in enumerate(zip(MODELS, COLORS, MARKERS)):
            p = a.query("metric==@f and model==@m").sort_values("layer")
            ax.fill_between(p.layer, p.lo, p.hi, color=c, alpha=0.10, lw=0)
            ax.plot(
                p.layer, p.value, marker=s, ms=3.1, color=c, lw=1.55 if not k else 1.15
            )
        ax.set(xlim=(-0.2, 12.2), xticks=range(0, 13, 2))
        ax.set_ylim(0, 1.05 if i < 2 else None)
        if i == 3:
            ax.set_yticks(np.arange(0, 0.101, 0.02))
        ax.set_title("abcd"[i] + "   " + t, loc="left")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        if i >= 2:
            ax.set_xlabel("Layer")
    finish(fig, "1_geometry")


def spectra(a):
    fig, axes = plt.subplots(
        2, 3, figsize=(7.5, 4.6), gridspec_kw={"height_ratios": [1.45, 1]}
    )
    fig.subplots_adjust(top=0.84, wspace=0.26, hspace=0.72)
    vals = []
    for m in MODELS:
        d = pd.read_csv(R / f"spectra_{m}.csv.gz").query("spectrum=='cov'")
        for l in [0, 6, 12]:
            x = d[d.layer == l].iloc[:, 6:].mean(axis=0)
            for n, y in enumerate(x, 1):
                vals.append(dict(model=m, layer=l, index=n, share=y))
    v = pd.DataFrame(vals)
    v.to_csv(R / "spectrum_means.csv", index=False)
    for i, l in enumerate([0, 6, 12]):
        ax, b = axes[:, i]
        grid(ax)
        grid(b)
        ax.set_title(["Input · layer 0", "Middle · layer 6", "Final · layer 12"][i])
        for k, (m, c, s) in enumerate(zip(MODELS, COLORS, MARKERS)):
            p = v.query("model==@m and layer==@l and index<=128")
            ax.loglog(
                p["index"],
                p.share,
                color=c,
                marker=s,
                ms=3,
                markevery=[0, 3, 15, 63, 127],
                lw=1.4,
            )
            t = a.query("model==@m and layer==@l and metric=='rank_cov'").iloc[0]
            b.bar(k, t.value, color=c, width=0.65)
            b.errorbar(
                k,
                t.value,
                yerr=[[t.value - t.lo], [t.hi - t.value]],
                color=INK,
                capsize=2,
                lw=1,
                fmt="none",
            )
            b.text(k, t.hi + 1.4, f"{t.value:.0f}", ha="center", fontsize=8)
        ax.set(
            xlabel="Eigenvalue index",
            ylim=(1e-6, 1),
            xticks=[1, 4, 16, 128],
            xticklabels=["1", "4", "16", "128"],
        )
        b.set(
            ylim=(
                0,
                a.query("metric=='rank_cov' and layer in [0,6,12]").hi.max() * 1.25,
            ),
            xticks=[],
        )
        if not i:
            ax.set_ylabel("Variance share")
            b.set_ylabel("Effective rank")
    finish(fig, "2_spectrum")


def centering(a):
    fig, axes = plt.subplots(1, 3, figsize=(7.45, 2.83))
    fig.subplots_adjust(top=0.737, wspace=0.23, left=0.15, bottom=0.16)
    for j, (ax, fields, title) in enumerate(
        zip(
            axes,
            [
                ["raw", "corpus", "residual"],
                ["raw", "corpus", "residual"],
                ["rank_raw", "rank_corpus", "rank_cov"],
            ],
            ["16 frames · score", "All frames · score", "All frames · rank"],
        )
    ):
        d = (
            a.query("mode=='s16' and layer==12")
            if j == 0
            else pd.read_csv(R / "layers.csv").query("layer==12")
        )
        grid(ax, "x")
        ax.set_title(title)
        for k, (m, c) in enumerate(zip(MODELS, COLORS)):
            p = d[d.model == m].set_index("metric").loc[fields]
            yy = -k + np.array([0.2, 0, -0.2])
            for y, t, s in zip(yy, p.itertuples(), "os^"):
                ax.plot([t.lo, t.hi], [y, y], color=c, lw=1.2)
                ax.plot(
                    t.value,
                    y,
                    marker=s,
                    ms=5,
                    color=c,
                    mec=INK,
                    mew=0.4 if s != "o" else 1,
                    mfc="white" if s == "o" else c,
                )
        ax.set(
            yticks=-np.arange(4),
            yticklabels=NAMES if j == 0 else [],
            ylim=(-3.5, 0.5),
            xlim=(-0.02, 1.04) if j < 2 else (0, None),
        )
        if j < 2:
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".5", ".75", "1"])
    finish(
        fig,
        "3_centering",
        [
            Line2D(
                [],
                [],
                ls="",
                marker=s,
                label=n,
                color=INK,
                mfc="white" if s == "o" else INK,
            )
            for n, s in zip(["Raw", "Corpus centered", "Utterance centered"], "os^")
        ],
    )


def info():
    a = pd.read_csv(R / "information.csv").query(
        "mode=='full' and layer==12 and metric=='skill'"
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.65, 3.45))
    fig.subplots_adjust(top=0.78, wspace=0.22, left=0.16, bottom=0.18)
    for j, (ax, task, title) in enumerate(
        zip(
            axes,
            ["phone", "speaker", "l1"],
            ["Phone identity", "Speaker verification", "L1 transfer"],
        )
    ):
        parts = list("ABCD" if j == 0 else "ABCDE")
        grid(ax, "x")
        ax.axvline(0, ls="--", lw=1, color=INK)
        for i, (m, c, s) in enumerate(zip(MODELS, COLORS, MARKERS)):
            d = a.query("task==@task and model==@m").set_index("component").loc[parts]
            y = -np.arange(len(parts)) + 0.27 - 0.18 * i
            ax.errorbar(
                d.value,
                y,
                xerr=[d.value - d.lo, d.hi - d.value],
                marker=s,
                ms=4,
                lw=1.15,
                color=c,
                ls="",
                capsize=1.5,
            )
        labels = ["A  Raw", "B  Corpus", "C  Mean", "D  Residual", "E  Mixed"]
        ax.set(
            xticks=[0, 0.5, 1],
            xticklabels=["0", ".5", "1"],
            yticks=-np.arange(5),
            yticklabels=labels if j == 0 else list("ABCDE"),
            xlim=(-0.25, 1.05),
            ylim=(-4.48, 0.48),
        )
        ax.set_title(title)
        if j == 0:
            ax.text(
                0.43,
                -4,
                "A–D each use 768",
                ha="center",
                va="center",
                fontsize=7.6,
                color="#506577",
            )
    fig.text(
        0.54, 0.027, "Chance-adjusted skill   ·   0 = chance, 1 = perfect", ha="center"
    )
    finish(fig, "4_information")


if __name__ == "__main__":
    a = pd.read_csv(R / "layers.csv")
    layers(a)
    spectra(a)
    centering(pd.read_csv(R / "sensitivity.csv"))
    info()
