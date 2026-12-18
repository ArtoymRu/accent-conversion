"""Regenerate the four report panels directly from the numerical tables."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

from common import directions, read

INK = "#19354a"
COLORS = {"identity":INK, "centroid":"#19749d", "gaussian":"#b36114",
          "entropic":"#a33966", "shrinkage":"#00856c"}
LABELS = ["Identity", "Centroid", "Gaussian OT", "Entropic OT", "Shrinkage"]
plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.edgecolor":"#b4c3ca", "text.color":INK, "axes.labelcolor":INK,
                     "xtick.color":INK, "ytick.color":INK, "axes.titleweight":"bold",
                     "axes.titlepad":12, "axes.axisbelow":True, "axes.grid":True,
                     "grid.color":"#e9eef1", "axes.labelpad":7})


def finish(fig, name, title, note):
    fig.text(.07, .95, title, fontsize=16, weight="bold", va="top")
    fig.text(.07, .875, note, fontsize=10, va="top")
    handles = [Line2D([], [], ls="", marker="o", color=c, label=l)
               for c,l in zip(COLORS.values(), LABELS)]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(.5,.015))
    fig.subplots_adjust(left=.11, right=.975, bottom=.205, top=.73, wspace=.26)
    fig.savefig(Path("figures") / name, dpi=160)
    plt.close(fig)


def projection():
    rows = read("projection.csv")
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.1), sharey=True)
    for ax,(src,tgt,sp) in zip(axs,directions()):
        for name, color in COLORS.items():
            group = [r for r in rows if r["speaker"] == sp and r["method"] == name and r["strength"] != "0.5"]
            x,y = np.array([[float(r["pc1"]),float(r["pc2"])] for r in group]).T
            ax.scatter(x,y, color=color, s=19, alpha=.7, linewidths=0)
        target = [r for r in rows if r["source"] == tgt and r["method"] == "identity"]
        ax.scatter(*np.array([[float(r["pc1"]),float(r["pc2"])] for r in target]).T,
                   marker="x", s=23, color="#72899a", linewidths=1.2)
        ax.set(title=f"{sp}    {src} → {tgt}", xlabel="Training PC 1", xlim=(-.85,.85))
    axs[0].set_ylabel("Training PC 2")
    finish(fig, "01_geometry.png", "Full-strength edits in a common projection",
           "Each color shows 20 conditioning clips. Gray crosses show the held-out target. Axis scales differ.")


def spread():
    rows = [r for r in read("geometry.csv") if r["stage"] == "injected"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.1))
    for ax,field,title in zip(axs,["trace","effective_rank"],["Covariance trace","Effective rank"]):
        for idx,(_,_,sp) in enumerate(directions()):
            for j,(name,c) in enumerate(COLORS.items()):
                values = [float(r[field]) for r in rows if r["speaker"] == sp and r["method"] == name]
                y = 4-j + (.14 if not idx else -.14)
                ax.plot(values, [y]*len(values), lw=1.6, color=c)
                for n, value in enumerate(values):
                    ax.scatter(value, y, s=48, marker="os"[idx], edgecolors=c,
                               facecolors=c if n==len(values)-1 else "white", zorder=3)
        ax.set(yticks=range(5), yticklabels=LABELS[::-1], title=title, ylim=(-.5,4.5))
    axs[0].set_xscale("log")
    axs[0].set_xlabel("Sample trace · logarithmic scale")
    axs[1].set(xlim=(0,18), xlabel="Entropy-based dimension")
    axs[1].tick_params(labelleft=False)
    finish(fig, "02_spread.png", "Variation within each held-out speaker",
           "Circles show SVBI and squares show NCC. Open markers indicate half strength. Filled markers show endpoints or identity.")


def tradeoff(field, fname, title, label):
    rows = read("summary.csv")
    valid = all(int(r["screen_pass"]) for r in rows)
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.1), sharey=True)
    for ax, (src,tgt,sp) in zip(axs, directions()):
        group = [r for r in rows if r["speaker"] == sp]
        origin = next(r for r in group if r["method"]=="identity")
        for name,c in COLORS.items():
            seq = [origin] + [r for r in group if r["method"]==name and name!="identity"]
            x,y = np.array([[float(r["target_margin"]),float(r[field])] for r in seq]).T
            ax.plot(x,y, color=c, lw=1.25, alpha=.85)
            for i in range(len(seq)):
                ax.scatter(x[i], y[i], s=52, marker="D" if i==0 else "o", edgecolors=c if i else INK,
                           facecolors="white" if i==1 else c if i else INK, zorder=3)
        ax.set(title=f"{sp}    {src} → {tgt}", xlabel="Target minus source cosine")
        ax.margins(x=.12,y=.15)
    axs[0].set_ylabel(label)
    if field=="wer":
        axs[0].yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    finish(fig, fname, title if valid else "Unvalidated contrast  /  "+label,
           "Five paired texts per point. Lines connect identity (diamond), half strength (open) and full strength (filled)."
           if valid else "The real-speech check failed. Horizontal shifts cannot establish changes in accent.")


if __name__ == "__main__":
    projection()
    spread()
    tradeoff("wer", "03_wer.png", "Accent proxy and transcription errors", "Word error rate")
    tradeoff("speaker_cos", "04_voice.png", "Accent proxy and source voice similarity", "Source speaker cosine")
