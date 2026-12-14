"""Use predeclared mid-depth for illustrations. All numerical comparisons span depth."""

import sys
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from .study import OUT, load, paths, folds
from .mappings import maps

NAMES = {
    "jepa": "Speech-JEPA",
    "hubert": "HuBERT",
    "wavlm": "WavLM",
    "data2vec": "data2vec",
    "mfcc": "MFCC",
}
COLORS = dict(zip(NAMES, ["#b93819", "#155992", "#00836b", "#88469d", "#525252"]))
METHODS = {"Centroid": "#155992", "Gaussian OT": "#b93819", "Entropic OT": "#00836b"}
plt.rcParams.update(
    {
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": "#253448",
    }
)


def save(fig, d, name):
    dest = d / "figures"
    dest.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(dest / f"{name}.{ext}", dpi=360, bbox_inches="tight")
    plt.close(fig)


def overview(stage, d):
    src = paths(stage)
    layers = pd.read_csv(src / "layerwise_metrics.csv")
    transport = pd.read_csv(src / "transport_comparison.csv")
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.1), layout="constrained")
    metrics = [
        ("balanced_accuracy", "L1 balanced accuracy"),
        ("unseen_accuracy", "L1 • unseen prompts"),
        ("phone_accuracy", "Phone accuracy"),
        ("cross_r1", "Cross-L1 recall@1"),
        ("eer", "Verification EER ↓"),
        ("effective_rank", "Effective rank"),
    ]
    for ax, (metric, title) in zip(axes.flat, metrics):
        for key, g in layers.groupby("model", sort=False):
            c = COLORS[key]
            if key == "mfcc":
                ax.axhline(g[metric].iloc[0], color=c, ls=":", label=NAMES[key])
            else:
                ax.plot(
                    g.layer,
                    g[metric],
                    color=c,
                    marker="o",
                    ms=3,
                    lw=1.6,
                    label=NAMES[key],
                )
        ax.set(title=title, xlabel="Hidden state", xticks=range(0, 13, 2))
        ax.grid(axis="y", alpha=0.2)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=5
    )
    save(fig, d, "depth")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.1), layout="constrained")
    bench = (
        pd.read_csv(OUT / "runtime_benchmark.csv").set_index("model").loc[list(NAMES)]
    )
    for ax, col, title in zip(
        axes,
        ["forward_s", "peak_rss_mib"],
        ["CPU seconds per recording", "Process peak RSS (MiB)"],
    ):
        ax.barh(list(NAMES.values()), bench[col], color=list(COLORS.values()))
        ax.set_title(title)
        ax.invert_yaxis()
    save(fig, d, "runtime")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), layout="constrained")
    for key, name in NAMES.items():
        s = pd.read_csv(src / f"{key}_spectrum.csv")
        g = (
            s[s.layer == (0 if key == "mfcc" else 6)]
            .groupby("component")
            .variance.mean()
        )
        axes[0].semilogy(
            g.index, g.values, label=name, color=COLORS[key], marker=".", ms=5
        )
        w = pd.read_csv(src / f"{key}_wasserstein.csv").groupby("layer").w2_reg.mean()
        axes[1].plot(w.index, w.values, color=COLORS[key], marker="o", ms=3)
    axes[0].set(
        xlabel="Principal component",
        title="Mid-depth • training variance",
        ylabel="Eigenvalue (log scale)",
    )
    axes[1].set(
        xlabel="Hidden state", title="Regularized Gaussian distance", ylabel="Mean W₂"
    )
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5)
    save(fig, d, "geometry")
    mid = transport.query("(model=='mfcc') | (layer==6)")
    fig, axes = plt.subplots(2, 3, figsize=(10.6, 6.2), layout="constrained")
    for ax, (key, name) in zip(axes.flat, NAMES.items()):
        for method, c in METHODS.items():
            g = mid[(mid.model == key) & (mid.method == method)].sort_values("strength")
            ax.plot(g.target_rate, g.retrieval, "o-", ms=4, c=c, label=method)
            r = g[g.strength == 1].iloc[0]
            ax.scatter(r.target_rate, r.retrieval, marker="s", s=46, color=c, zorder=4)
        ax.plot(
            g.target_rate.iloc[0], g.retrieval.iloc[0], "ko", ms=5, label="Identity"
        )
        ax.set(title=name, xlabel="Target prediction rate", ylabel="Cross-L1 recall@1")
        ax.grid(alpha=0.2)
    axes[1, 2].axis("off")
    axes[1, 2].legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="center",
        frameon=False,
        title="Squares mark λ = 1",
    )
    save(fig, d, "tradeoff")
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.3), layout="constrained")
    delta = pd.read_csv(src / "paired_effects.csv").query("method=='Gaussian OT'")
    for ax, metric in zip(axes, ["energy", "target_rate", "retrieval"]):
        ax.axhline(0, c="black", lw=0.8, ls="--")
        for key, name in NAMES.items():
            g = delta[(delta.model == key) & (delta.metric == metric)]
            ax.plot(g.layer, g["mean"], color=COLORS[key], label=name, marker="o", ms=3)
        ax.set(
            title={
                "energy": "Δ energy • lower is better",
                "target_rate": "Δ target prediction",
                "retrieval": "Δ recall@1",
            }[metric],
            xlabel="Hidden state",
        )
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5)
    fig.suptitle("Gaussian OT minus centroid shift at λ = 1")
    save(fig, d, "paired")
    pairs = pd.read_csv(src / "jepa_pairs.csv.gz").query(
        "layer==6 and (strength==1 or method=='Identity')"
    )
    fig, axes = plt.subplots(1, 4, figsize=(12.4, 3.2), layout="constrained")
    for ax, m in zip(axes, ["Identity", *METHODS]):
        p = pairs[pairs.method == m].pivot_table(
            index="source", columns="target", values="target_rate"
        )
        im = ax.imshow(p, vmin=0, vmax=1, cmap="viridis")
        ax.set(
            xticks=range(len(p)),
            xticklabels=p.columns,
            yticks=range(len(p)),
            yticklabels=p.index,
            title=m,
            xlabel="Target",
        )
        ax.tick_params(axis="x", labelrotation=60)
    fig.colorbar(im, ax=axes, label="Target rate", shrink=0.85)
    save(fig, d, "directions")


def projections(stage, key, d):
    import umap

    df, X = load(key, stage)
    layer = 0 if key == "mfcc" else 6
    _, tr, te, z, _ = next(folds(df, X, layer))
    coords = [
        z[tr, :2],
        umap.UMAP(
            n_neighbors=15, min_dist=0.1, random_state=17, n_jobs=1
        ).fit_transform(z[tr]),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.5), layout="constrained")
    for i, xy in enumerate(coords):
        for ax, col in zip(axes[i], ["l1", "speaker", "gender", "prompt"]):
            y = df[col][tr]
            if col == "prompt":
                v = ax.scatter(*xy.T, c=y, s=5, alpha=0.8, cmap="turbo", linewidths=0)
                if i == 1:
                    fig.colorbar(
                        v,
                        ax=ax,
                        orientation="horizontal",
                        shrink=0.75,
                        label="Prompt index",
                    )
            else:
                for j, c in enumerate(sorted(y.unique())):
                    color = plt.get_cmap("tab20" if col == "speaker" else "tab10")(j)
                    ax.scatter(
                        *xy[y == c].T, s=6, color=color, alpha=0.75, lw=0, label=c
                    )
                if i == 1:
                    ax.legend(
                        ncol=4 if col == "speaker" else 2,
                        fontsize=6,
                        loc="upper center",
                        bbox_to_anchor=(0.5, -0.02),
                        frameon=False,
                        markerscale=1.5,
                        columnspacing=0.4,
                        handletextpad=0,
                    )
            ax.set(xticks=[], yticks=[])
            if not i:
                ax.set_title(col.upper())
        axes[i, 0].set_ylabel(["PCA", "UMAP"][i])
    fig.suptitle(f"{NAMES[key]} • state {layer} • fold 0 training speakers")
    save(fig, d, key + "_projection")
    if key != "jepa":
        return
    a, b = [z[tr & (df.language == k)] for k in [0, 1]]
    u, v = [z[te & (df.language == k)] for k in [0, 1]]
    fig, axes = plt.subplots(
        1, 4, figsize=(11, 3.1), sharex=True, sharey=True, layout="constrained"
    )
    for ax, (m, x) in zip(axes, maps(a, b, u)[0].items()):
        ax.scatter(*v[:, :2].T, s=13, color="#155992", label="Mandarin", alpha=0.6)
        ax.scatter(
            *x[:, :2].T,
            s=12,
            color="#b93819",
            marker="x",
            label="Arabic source",
            alpha=0.8,
        )
        ax.set(title=m, xlabel="PC 1")
    axes[0].set_ylabel("PC 2")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    save(fig, d, "before_after")


if __name__ == "__main__":
    stage = sys.argv[1]
    d = OUT if stage == "scale" else paths(stage)
    overview(stage, d)
    for key in NAMES:
        projections(stage, key, d)
