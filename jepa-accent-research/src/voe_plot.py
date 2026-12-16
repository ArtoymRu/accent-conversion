"""VOE-01/02 pilot figures, rebuilt entirely from released reductions."""

from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

R = Path("results/surprise/pilot")
F = R.parent / "figures"
F.mkdir(exist_ok=True)
A, B, D, M = "#08796F", "#C44A20", "#182F47", "#556A80"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#A5B4C2",
        "axes.labelcolor": D,
        "text.color": D,
        "axes.titlecolor": D,
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "xtick.color": M,
        "ytick.color": M,
        "axes.titlepad": 9,
        "pdf.fonttype": 42,
        "legend.frameon": False,
    }
)


def read(name):
    return pd.read_csv(R / (name + ".csv"))


def finish(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(
            F / (name + "." + ext),
            dpi=350,
            bbox_inches="tight",
            pad_inches=0.10,
            metadata={"CreationDate": None} if ext == "pdf" else {},
        )
    plt.close(fig)


def grid(ax, y="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=y, color="#E3E8ED", lw=0.7)


events = read("events")
scores = read("scores").query(
    "mode=='primary' and method=='head' and reference=='clean' and condition!='sham'"
)
means = read("summary").query("reference=='clean'")
pair = (
    read("paired")
    .query("mode=='primary' and method=='head' and reference=='clean'")
    .sort_values(["pair", "text"])
)


def design():
    fig, axes = plt.subplots(3, 1, figsize=(7.36, 3.1), sharex=True)
    fig.subplots_adjust(left=0.19, right=0.70, hspace=0.5, top=0.88)
    env = read("envelope")
    row = scores.query(
        "pair=='p1' and text==0 and side=='A' and condition in ['matched','speaker']"
    ).set_index("condition")
    assert row.target_sha.nunique() == 1
    for i, (ax, side, name, k, col) in enumerate(
        zip(
            axes,
            "AAB",
            ["Clean A", "Context A", "Context B"],
            ["original", "visible", "visible"],
            [D, A, B],
        )
    ):
        v = env[(env.side == side) & (env.signal == k)]
        ax.bar(v.ms, v.rms, width=7.5, linewidth=0, color=col)
        ax.axvspan(-82.5, 82.5, color="#FFDEA3" if not i else "#D8E1EB", zorder=-1)
        ax.set(
            xlim=(-465, 465),
            ylim=(0, env.rms.max() * 1.08),
            yticks=[],
            xticks=[-400, -200, 0, 200, 400],
        )
        ax.spines["left"].set_visible(False)
        ax.text(
            -0.035,
            0.5,
            name,
            ha="right",
            va="center",
            transform=ax.transAxes,
            color=col,
            weight="bold",
        )
        if i:
            ax.text(
                0,
                0.44,
                "erased",
                ha="center",
                va="center",
                transform=ax.get_xaxis_transform(),
                fontsize=8,
            )
            t = row.loc[["matched", "speaker"][i - 1]]
            label = f"Predict from {side}  →  score vs A\nNMSE  {t.score:.3f}"
        else:
            label = "Full utterance → EMA\nLock 8 target vectors"
        ax.text(
            1.055,
            0.48,
            label,
            transform=ax.transAxes,
            ha="left",
            va="center",
            color=col,
            linespacing=1.55,
        )
        if i != 2:
            ax.tick_params(axis="x", length=0)
    axes[0].set_title("One fixed target   ·   ABA and YBAA, “time”", loc="left")
    axes[-1].set_xlabel("Time from aligned event center (ms)")
    fig.text(
        0.19,
        -0.095,
        "RMS in 7.5 ms bins   •   Erase before normalization   •   16 visible tokens on each side",
        fontsize=8,
        color=M,
    )
    finish(fig, "1_paradigm")


def paired():
    fig, (ax, b) = plt.subplots(
        1,
        2,
        figsize=(7.35, 3.52),
        gridspec_kw={"width_ratios": [1.08, 1]},
        constrained_layout=True,
    )
    grid(ax)
    for k, t in enumerate(pair.itertuples()):
        ax.plot([0, 1], [t.matched, t.speaker], lw=1, color=M, alpha=0.62)
        ax.scatter(
            [0, 1],
            [t.matched, t.speaker],
            c=[A, B],
            s=21,
            zorder=4,
            edgecolor="white",
            linewidth=0.4,
        )
    for x, n in [(-0.21, "matched"), (1.21, "speaker")]:
        r = means.query("method=='head' and mode=='primary'").iloc[0]
        ax.plot([x, x], [r[n + "_lo"], r[n + "_hi"]], color=D, lw=1.6)
        ax.plot(x, r[n], marker="D", color=D, ms=5)
    ax.set(
        xticks=[0, 1],
        xticklabels=["Matched", "Swapped"],
        ylabel="Normalized prediction error",
        xlim=(-0.34, 1.34),
        ylim=(0.12, 1.36),
    )
    ax.set_title("a   Reciprocal means", loc="left")
    b.axvline(0, color=M, ls="--", lw=0.9)
    grid(b, "x")
    for i, t in enumerate(pair.itertuples()):
        b.plot(t.delta, 12 - i, "o", color=B if t.delta > 0 else A, ms=4.7)
        if i in [2, 5, 8, 11]:
            b.axhline(11.5 - i, color="#D8E0E6", lw=0.8)
    b.plot([r.delta_lo, r.delta_hi], [-0.05, -0.05], color=D, lw=1.7)
    b.plot(r.delta, -0.05, "D", color=D, ms=5)
    b.set(
        yticks=list(range(12, -1, -1)),
        yticklabels=[f"{t.pair.upper()} · {t.text+1}" for t in pair.itertuples()]
        + ["Mean"],
        xlabel="ΔS   (swapped − matched)",
        xlim=(-0.052, 0.28),
        ylim=(-0.7, 12.7),
    )
    b.tick_params(axis="y", labelsize=8, length=0)
    b.set_title("b   Dyad × text contrast", loc="left")
    finish(fig, "2_paired")


def matrix():
    fig, axes = plt.subplots(2, 2, figsize=(7, 6.35), layout="constrained")
    for ax, (k, g) in zip(axes.flat, events.groupby("pair")):
        g = g.sort_values(["text", "side"])
        idx = list(zip(g.speaker, g.utterance))
        sub = scores[scores.pair == k]
        m = (
            sub.pivot(
                index=["target", "utterance"],
                columns=["context", "context_text"],
                values="score",
            )
            .loc[idx, idx]
            .values
        )
        edges = np.arange(len(m) + 1) - 0.5
        im = ax.pcolormesh(
            edges, edges, m, vmin=0, vmax=2, cmap="viridis", rasterized=False
        )
        ax.invert_yaxis()
        ax.set_aspect("equal")
        labels = [r.side + str(r.text + 1) for r in g.itertuples()]
        for y, x in np.ndindex(m.shape):
            ax.text(
                x,
                y,
                f"{m[y,x]:.2f}",
                color="white" if m[y, x] < 0.92 else "#101F2E",
                ha="center",
                va="center",
                fontsize=7.3,
            )
            if x == y:
                ax.add_patch(
                    Rectangle(
                        (x - 0.46, y - 0.46),
                        0.92,
                        0.92,
                        fill=False,
                        ec="white",
                        lw=1.15,
                    )
                )
        for j in [1.5, 3.5]:
            ax.axvline(j, lw=0.85, color="white")
            ax.axhline(j, lw=0.85, color="white")
        ax.set(xticks=range(6), yticks=range(6), xticklabels=labels, yticklabels=labels)
        ax.tick_params(length=0, labelsize=8)
        ax.set_title(k.upper() + "    " + " / ".join(g.speaker.unique()), fontsize=9.5)
    bar = fig.colorbar(
        im, ax=axes, label="Normalized prediction error", shrink=0.74, aspect=30
    )
    bar.solids.set_rasterized(False)
    fig.supxlabel("Context donor   ·   letter = speaker, number = text", fontsize=9)
    fig.supylabel("Fixed target", fontsize=9)
    finish(fig, "3_matrix")


def baselines():
    names = {
        "head": "Released predictor",
        "nearest": "Nearest EMA frame",
        "linear": "EMA interpolation",
        "local": "Local EMA mean",
        "zero": "Constant zero",
        "mfcc": "MFCC distance",
        "energy": "Log RMS distance",
        "f0": "Pitch distance",
        "acoustic": "Acoustic composite",
        "ema_cos": "EMA cosine",
        "student": "Speech-JEPA cosine",
        "hubert": "HuBERT cosine",
    }
    fig, ax = plt.subplots(figsize=(7.1, 4.65), layout="constrained")
    ax.axvline(0.5, color=D, lw=1, ls="--")
    grid(ax, "x")
    for y in [-0.5, -4.5, -8.5]:
        ax.axhline(y, color="#D6DFE7", lw=0.8)
    for key, c, marker, off, title in [
        ("primary", A, "o", 0.13, "Primary"),
        ("guard", B, "s", -0.13, "60 ms farther per side"),
    ]:
        m = means[means["mode"] == key].set_index("method").loc[list(names)]
        y = -np.arange(len(names)) + off
        ax.errorbar(
            m.win,
            y,
            xerr=[m.win - m.win_lo, m.win_hi - m.win],
            color=c,
            fmt=marker,
            capsize=2,
            ms=4,
            lw=1.2,
            label=title,
        )
    ax.set(
        xlim=(-0.018, 1.018),
        ylim=(-11.52, 0.52),
        yticks=-np.arange(len(names)),
        yticklabels=names.values(),
        xticks=np.arange(0, 1.01, 0.1),
        xlabel="Share of targets with lower error in matched context",
    )
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2)
    ax.get_yticklabels()[0].set_weight("bold")
    finish(fig, "4_baselines")


def profiles():
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.45), sharex=True, sharey=True)
    fig.subplots_adjust(
        hspace=0.48, wspace=0.15, left=0.11, right=0.98, bottom=0.14, top=0.82
    )
    v = scores.query("text==0 and condition in ['matched','speaker']")
    cols = ["f" + str(i) for i in range(8)]
    table = v.groupby(["pair", "condition"])[cols].mean().reset_index()
    table.to_csv(R / "profiles.csv", index=False)
    for ax, (k, g) in zip(axes.flat, table.groupby("pair")):
        grid(ax)
        for key, label, col, mark in [
            ("matched", "Matched", A, "o"),
            ("speaker", "Swapped", B, "s"),
        ]:
            vals = g[g.condition == key][cols].values[0]
            ax.plot(
                np.arange(1, 9),
                vals,
                label=label,
                color=col,
                lw=1.5,
                marker=mark,
                ms=3.7,
            )
        t = events[(events.pair == k) & (events.text == 0)].iloc[0]
        ax.set_title(f"{k.upper()}    {t.phones}", loc="left")
        ax.set(xticks=range(1, 9), ylim=(0, table[cols].values.max() * 1.12))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2)
    fig.supxlabel("Scored position within the gap   ·   text 1", fontsize=9)
    fig.supylabel("Frame MSE / mean target energy", fontsize=9)
    finish(fig, "5_localization")


if __name__ == "__main__":
    design()
    paired()
    matrix()
    baselines()
    profiles()
