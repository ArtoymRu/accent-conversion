"""From result files to the paper: numbers, tables, figures. Nothing in the paper is typed by hand.

Reads results/*.csv and writes
  paper/numbers.yaml       every number the draft cites, by key
  paper/tables/*.md        the tables
  paper/figures/*.{pdf,png} the figures
Parts whose result file is missing are skipped and listed at the end.
E2 numbers use the test folds only, cross-accent pairs, differences to identity
resynthesis, with 95% intervals from a bootstrap over speakers. Each item has two
random speakers, the source and the held-out reference of the target accent,
and a speaker is one or the other in different items; the bootstrap resamples
speakers once and weights each item by the product of its two speakers'
counts (a two-way cluster bootstrap).

    python -m experiments.paper_assets

With --synthetic everything goes to results_synthetic/paper/ instead: a code check, never the paper.
"""
import re
from pathlib import Path

import numpy as np
import yaml

from experiments.common import read_csv, setup, style

BLUE, ORANGE, AQUA, VIOLET, GREY, INK, MUTED, GRID = \
    "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#a3a299", "#262624", "#6b6a63", "#e6e5df"
SURFACE = "#ffffff"           # paper figures sit on a white page


def axes(plt, n, size, **kw):
    fig, ax = plt.subplots(1, n, figsize=size, facecolor=SURFACE, **kw)
    for a in np.atleast_1d(ax):
        a.set_facecolor(SURFACE)
        a.tick_params(colors=MUTED, length=0)
        a.grid(color=GRID, lw=0.8)
        a.set_axisbelow(True)
        for s in a.spines.values():
            s.set_visible(False)
    return fig, ax


def paper_style(plt):
    """Typography for figures that go into the two-column paper: serif to match Times,
    8 pt (the template's minimum for text in figures), TrueType fonts (no Type 3)."""
    plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman", "Liberation Serif",
                                                                "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 8, "lines.linewidth": 1.4,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.titlepad": 4})


def idea(plt, out):
    """Figure 1, a drawn schematic of the idea (invented coordinates, no data): two accents,
    three speakers each, four phones, in two dimensions. Drawn at the width of one column."""
    rng = np.random.default_rng(3)
    ang = np.pi / 4 + np.arange(4) * np.pi / 2
    mu = 1.6 * np.c_[np.cos(ang), np.sin(ang)]
    v = np.array([[0.5, 0.5], [0.1, -0.7], [0.6, 0.1], [-0.6, 0.3]])              # accent B bends each phone
    u = {0: np.array([[-3.9, 2.0], [-0.9, -2.3], [-4.3, -2.0]]), 1: np.array([[3.5, 2.3], [4.3, -1.7], [0.5, 2.2]])}
    w = rng.normal(0, 0.08, (2, 3, 4, 2))
    pts = {a: mu[None] + u[a][:, None] + a * v[None] + w[a] for a in (0, 1)}      # (speakers, phones, 2)
    col, names = {0: BLUE, 1: ORANGE}, {0: "accent A", 1: "accent B"}
    closed = lambda q: np.r_[q, q[:1]].T
    fig, (l, r) = axes(plt, 2, (3.4, 1.75), gridspec_kw={"wspace": 0.08, "width_ratios": [1.45, 1]})
    for a in (0, 1):
        for s in range(3):
            q = pts[a][s]
            l.fill(*q.T, facecolor=col[a], alpha=0.14, edgecolor="none")
            l.plot(*closed(q), color=col[a], lw=0.8, alpha=0.9)
            l.scatter(*q.T, s=7, color=col[a], edgecolor="none", zorder=3, label=names[a] if s == 0 else None)
            l.scatter(*q.mean(0), marker="+", s=22, color=col[a], lw=1.0, zorder=4)
            r.fill(*(q - q.mean(0)).T, facecolor=col[a], alpha=0.06, edgecolor="none")
    c0, c1 = pts[0].mean((0, 1)), pts[1].mean((0, 1))
    l.annotate("", c1, c0, arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, mutation_scale=7))
    l.text(*((c0 + c1) / 2 + [-0.75, 0.2]), "global delta", color=INK, ha="center", va="bottom", fontsize=7.5,
           rotation=np.degrees(np.arctan2(*(c1 - c0)[::-1])), rotation_mode="anchor")
    l.set_title("(a) as recorded", color=INK, loc="left")
    l.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=2, handletextpad=0.1,
             columnspacing=0.8, labelcolor=INK)
    mean = {a: (pts[a] - pts[a].mean(1, keepdims=True)).mean(0) for a in (0, 1)}
    for a in (0, 1):
        r.plot(*closed(mean[a]), color=col[a], lw=1.2)
        r.scatter(*mean[a].T, s=10, color=col[a], edgecolor="none", zorder=3)
    for k in range(4):
        r.annotate("", mean[1][k], mean[0][k], arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, shrinkA=2,
                                                               shrinkB=2, mutation_scale=6))
        r.text(*(mean[0][k] + [[0.62, -0.25], [-0.5, 0.42], [-0.5, -0.42], [0.5, -0.42]][k]),
               ["/t/", "/w/", "/ae/", "/r/"][k], color=MUTED, ha="center", va="center", fontsize=7.5)
    r.set_title("(b) speaker centres removed", color=INK, loc="left")
    for ax in (l, r):
        ax.set(xticks=[], yticks=[])
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(False)
        ax.margins(0.08)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig1_idea.{ext}", dpi=300, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


PILOT = Path(__file__).resolve().parents[2] / "ot-research" / "results" / "tables"
PILOT_MAPS = {"Centroid": ("translation", BLUE), "Gaussian": ("Gaussian map", AQUA),
              "Entropic": ("barycentric map", ORANGE)}
PILOT_BANDS = ("Centroid", "Entropic")          # intervals drawn for the two maps the paper contrasts


def pilot(num, out, plt, tables=PILOT):
    """The exploratory pilot of ot-research/ (utterance-mean HuBERT layer 6, 12 PCs per fold, maps
    between first-language groups fitted on 18 speakers, scored on the six held out per fold):
    numbers for Section 3.4 and its figure. Reads that study's result tables; computes nothing new
    except the minimum of each distance curve."""
    curves, contrasts = read_csv(tables / "curves.csv"), read_csv(tables / "contrasts.csv")
    if not curves or not contrasts:
        raise FileNotFoundError("no pilot tables")
    by = lambda m: sorted((r for r in curves if r["method"] == m), key=lambda r: r["strength"])
    ident = by("Identity")[0]
    num["pilot.prob.identity"], num["pilot.hit.identity"] = ident["probability"], ident["hit"]
    num["pilot.w2.identity"], num["pilot.trace.identity"] = ident["target_w2"], ident["trace"]
    for m in PILOT_MAPS:
        rows, key = by(m), slug(m)
        end = rows[-1]
        best = min(rows, key=lambda r: r["target_w2"])
        num[f"pilot.prob.end.{key}"], num[f"pilot.hit.end.{key}"] = end["probability"], end["hit"]
        num[f"pilot.w2.end.{key}"], num[f"pilot.trace.end.{key}"] = end["target_w2"], end["trace"]
        num[f"pilot.w2.min.{key}"], num[f"pilot.w2.argmin.{key}"] = best["target_w2"], best["strength"]
        for r in contrasts:
            if (r["comparison"], r["method"], r["relative_to"], r["metric"]) == ("endpoint", m, "Identity", "target_w2"):
                num[f"pilot.w2.end_vs_identity.{key}"] = r["estimate"]
                num[f"pilot.w2.end_vs_identity.{key}.lo"], num[f"pilot.w2.end_vs_identity.{key}.hi"] = r["low"], r["high"]
    for r in contrasts:
        if (r["comparison"], r["method"], r["relative_to"], r["metric"]) == ("probability", "Entropic", "Centroid", "hit"):
            num["pilot.matched.hit.entropic_vs_centroid"] = r["estimate"]
            num["pilot.matched.hit.entropic_vs_centroid.lo"] = r["low"]
            num["pilot.matched.hit.entropic_vs_centroid.hi"] = r["high"]
        if (r["comparison"], r["method"], r["relative_to"], r["metric"]) == ("probability", "Centroid", "absolute",
                                                                              "probability"):
            num["pilot.matched.probability"] = r["estimate"]

    panels = [("probability", "(a) probe: target group", "probability", 100, "%"),
              ("target_w2", "(b) distance to held-out target", "$W_2$", 1, ""),
              ("hit", "(c) same-sentence retrieval", "top-1", 100, "%")]
    fig, axs = axes(plt, 3, (7.0, 1.75), gridspec_kw={"wspace": 0.32})
    for ax, (col_, title, ylab, scale, unit) in zip(axs, panels):
        ax.axhline(ident[col_] * scale, color=GREY, lw=0.9, ls=(0, (3, 2)), zorder=1)
        for m, (label, color) in PILOT_MAPS.items():
            rows = by(m)
            x = [r["strength"] for r in rows]
            y = np.array([r[col_] for r in rows]) * scale
            ax.plot(x, y, color=color, label=label, zorder=3, lw=1.0 if m not in PILOT_BANDS else 1.5)
            if f"{col_}_low" in rows[0] and m in PILOT_BANDS:
                ax.fill_between(x, [r[f"{col_}_low"] * scale for r in rows], [r[f"{col_}_high"] * scale for r in rows],
                                color=color, alpha=0.13, lw=0, zorder=2)
            if col_ == "target_w2":
                best = min(rows, key=lambda r: r["target_w2"])
                ax.scatter([best["strength"]], [best["target_w2"]], s=14, color=color, edgecolor=SURFACE, lw=0.6,
                           zorder=4)
        ax.set_title(title, color=INK, loc="left")
        ax.set_xlabel("edit strength $\\lambda$", color=MUTED)
        ax.set_ylabel(ylab + (f" ({unit})" if unit else ""), color=MUTED)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.grid(axis="x", visible=False)
    axs[0].text(0.98, ident["probability"] * 100 + 3, "unedited", color=MUTED, ha="right", fontsize=7)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.1), ncol=3, frameon=False,
               labelcolor=INK, handlelength=1.6)
    for ext in ("pdf", "png"):
        fig.savefig(out / "figures" / f"fig_pilot.{ext}", dpi=300, facecolor=SURFACE, bbox_inches="tight",
                    pad_inches=0.02)
    plt.close(fig)


MAIN_SYSTEMS = ["placebo", "placebo, matched", "global shift", "conditional shift", "conditional + global shift", "global affine",
                "conditional affine", "global barycentre", "conditional barycentre",
                "conditional barycentre, centred", "PACE-like, stage 1", "PACE-like"]
METRICS = ["d_accent", "d_position", "accent_hit", "d_secs", "d_ecapa", "d_wer", "d_cer", "stoi", "centre_shift", "profile_kept",
           "d_accent_fit", "d_accent_phones", "d_wer_native"]
RESCORED = ("accent_phones", "wer_native")      # from experiments/rescore.py on the saved audio (A10, A12)
CONTRASTS = [("conditional shift", "placebo, matched"), ("conditional shift", "placebo"), ("conditional shift", "PACE-like"),
             ("conditional shift", "global barycentre"), ("PACE-like", "placebo")]
slug = lambda name: re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def bootstrap(values, clusters, refs=None, n=2000, seed=0):
    """Mean and 95% interval of `values`, resampling speakers with replacement.

    clusters: the source speaker of each item. refs: optionally a second speaker
    of each item (the held-out reference of the target accent), in the same name
    space, so one person drawn k times counts k times wherever they appear. An
    item's weight in a draw is count(source), or count(source) * count(reference).
    """
    two_way = refs is not None
    values, clusters = np.asarray(values, float), np.asarray(clusters)
    refs = clusters if refs is None else np.asarray(refs)
    keep = ~np.isnan(values)
    values, clusters, refs = values[keep], clusters[keep], refs[keep]
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    ids = np.unique(np.r_[clusters, refs] if two_way else clusters)
    ci, ri = np.searchsorted(ids, clusters), np.searchsorted(ids, refs)
    rng = np.random.default_rng(seed)
    counts = np.stack([np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)) for _ in range(n)])
    w = counts[:, ci] * (counts[:, ri] if two_way else 1)                 # (n, items)
    ok = w.sum(1) > 0
    means = (w[ok] @ values) / w[ok].sum(1)
    return float(values.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def e0(cfg, num):
    for r in read_csv(cfg.results / "e0_channel.csv"):
        for k in ("wer", "secs", "ecapa", "accent_hit", "accent_margin", "accent_retention"):
            if k in r:
                num[f"e0.{slug(r['system'])}.{k}"] = r[k]


def e1(cfg, num, out, plt):
    rows, ids = read_csv(cfg.results / "e1_variance.csv"), read_csv(cfg.results / "e1_accent_id.csv")
    layers = sorted({int(r["layer"]) for r in rows})
    get = lambda layer, comp: next(r for r in rows if int(r["layer"]) == layer and r["component"] == comp)
    comps = list(dict.fromkeys(r["component"] for r in rows))
    for r in rows:
        key = f"e1.L{int(r['layer'])}.{slug(r['component'])}"
        for k in ("share", "loo_min", "loo_max", "placebo_lo", "placebo_hi"):
            num[f"{key}.{k}"] = 100 * r[k]                                  # percent of the total variance
    for r in ids:
        num[f"e1.L{int(r['layer'])}.id_conditional"], num[f"e1.L{int(r['layer'])}.id_global"] = r["conditional"], r["global"]
    best = max(layers, key=lambda l: get(l, "accent x content")["share"])
    num["e1.best_layer"] = best
    num["e1.layers_above_placebo"] = sum(get(l, "accent x content")["share"] > get(l, "accent x content")["placebo_hi"]
                                         for l in layers)
    num["e1.n_layers"] = len(layers)

    lines = ["| Component | " + " | ".join(f"L{l}" for l in layers) + " |", "|---|" + "---|" * len(layers)]
    for c in comps:
        cells = []
        for l in layers:
            r = get(l, c)
            band = f" ({100 * r['placebo_lo']:.2f} to {100 * r['placebo_hi']:.2f})" if not np.isnan(r["placebo_hi"]) else ""
            cells.append(f"{100 * r['share']:.2f}{band}")
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    (out / "tables" / "tab2_variance.md").write_text("\n".join(lines) + "\n")

    fig, (a, b) = axes(plt, 2, (9.5, 3.2), gridspec_kw={"wspace": 0.3})
    x = np.arange(len(layers))
    for c, col in (("accent x content", BLUE), ("accent (global)", ORANGE)):
        sel = [get(l, c) for l in layers]
        a.plot(x, [100 * r["share"] for r in sel], "-o", color=col, lw=2, ms=5, mec=SURFACE, label=c)
        a.fill_between(x, [100 * r["placebo_lo"] for r in sel], [100 * r["placebo_hi"] for r in sel], color=col, alpha=0.18, lw=0)
        a.errorbar(x, [100 * r["share"] for r in sel],
                   [[100 * (r["share"] - r["loo_min"]) for r in sel], [100 * (r["loo_max"] - r["share"]) for r in sel]],
                   fmt="none", color=col, capsize=2, lw=1)
    a.axhline(0, color=MUTED, lw=0.6)
    a.set(xticks=x, xticklabels=layers)
    a.set_xlabel("layer", color=MUTED)
    a.set_ylabel("% of frame variance", color=MUTED)
    a.set_title("Accent terms (bars: leave-one-speaker-out range; band: placebo)", color=INK, fontsize=9, loc="left")
    a.legend(frameon=False, fontsize=8, labelcolor=INK)
    for key, col, name in (("conditional", BLUE, "phone profile"), ("global", ORANGE, "speaker centre")):
        b.plot(x, [next(r for r in ids if int(r["layer"]) == l)[key] for l in layers], "-o", color=col, lw=2, ms=5,
               mec=SURFACE, label=name)
    b.set(xticks=x, xticklabels=layers, ylim=(0, 1.05))
    b.set_xlabel("layer", color=MUTED)
    b.set_ylabel("accuracy", color=MUTED)
    b.set_title("Accent of an unseen speaker, identified from", color=INK, fontsize=9, loc="left")
    b.legend(frameon=False, fontsize=8, labelcolor=INK)
    for ext in ("pdf", "png"):
        fig.savefig(out / "figures" / f"fig2_variance.{ext}", dpi=200, facecolor=SURFACE, bbox_inches="tight")


def e4(cfg, num):
    for r in read_csv(cfg.results / "e4_speaker_count.csv"):
        S, ratio = int(r["S"]), (lambda x: x / r["signal"] if r["signal"] > 0 else np.nan)
        for k in ("error", "predicted", "signal"):
            num[f"e4.S{S}.{r['delta']}.{k}"] = r[k]
        num[f"e4.S{S}.{r['delta']}.error_over_signal"] = ratio(r["error"])
        if S == 2:      # Proposition 1 carried to the three reference speakers the maps of E2 use
            num[f"e4.S3.{r['delta']}.rho_predicted"] = ratio(r["predicted"] * 2 / 3)


def load_e2(cfg, path):
    """Test-fold rows of one E2 file, with differences to identity resynthesis added."""
    rows = [r for r in read_csv(path) if int(r["fold"]) in cfg.test_folds]
    if not rows:
        raise FileNotFoundError(f"{path.name} has no rows for the test folds yet")
    key = lambda r: (int(r["fold"]), r["source"], r["target"], r["system"], float(r["strength"]))
    rescored = {key(r): r for r in read_csv(path.with_name(f"{path.stem}_rescore.csv"))}
    for r in rows:                                                       # NaN until rescore.py has run
        for k in RESCORED:
            r[k] = rescored.get(key(r), {}).get(k, np.nan)
    base = {(r["fold"], r["source"], r["target"]): r for r in rows if r["system"] == "identity"}
    for r in rows:
        b = base[(r["fold"], r["source"], r["target"])]
        for k in ("accent", "accent_fit", "position", "secs", "ecapa", "wer", "cer", *RESCORED):
            r["d_" + k] = r[k] - b[k]
        # the held-out speaker of an accent in a fold is one person: name them by (fold, accent)
        r["speaker"], r["reference"] = f"{int(r['fold'])}/{r['source']}", f"{int(r['fold'])}/{r['target']}"
        r["item"] = (r["fold"], r["source"], r["target"])
    return rows


def e2(cfg, num, out, plt):
    rows = load_e2(cfg, cfg.results / "e2_maps.csv")
    cross = [r for r in rows if r["source"] != r["target"]]
    same = [r for r in rows if r["source"] == r["target"]]
    num["e2.items"] = len([r for r in cross if r["system"] == "identity"])
    num["e2.source_speakers"] = len({r["speaker"] for r in cross})

    def table(sel_rows, prefix, path):
        lines = ["| System | Δ accent | Δ position | hit | Δ SECS | Δ ECAPA | Δ WER | Δ CER | STOI | centre shift "
                 "| profile kept | Δ accent (fit) | Δ accent (phones) | Δ WER (native ASR) |", "|" + "---|" * (len(METRICS) + 1)]
        for name in MAIN_SYSTEMS:
            sel = [r for r in sel_rows if r["system"] == name and r["strength"] == 1.0]
            if not sel:
                continue
            cells = []
            for k in METRICS:
                mean, lo, hi = bootstrap([r[k] for r in sel], [r["speaker"] for r in sel], [r["reference"] for r in sel])
                num[f"{prefix}.{slug(name)}.{k}"], num[f"{prefix}.{slug(name)}.{k}.lo"], num[f"{prefix}.{slug(name)}.{k}.hi"] = mean, lo, hi
                cells.append("—" if np.isnan(mean) else f"{mean:+.3f} [{lo:+.3f}, {hi:+.3f}]" if k.startswith("d_") else f"{mean:.3f}")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        path.write_text("\n".join(lines) + "\n")

    table(cross, "e2", out / "tables" / "tab1_main.md")
    if same:
        table(same, "e2same", out / "tables" / "tab3_same_accent.md")
    for path in sorted(cfg.results.glob("e2_maps_*.csv")):               # variant runs: e2_maps_<tag>.csv
        tag = path.stem[len("e2_maps_"):]
        if not tag.endswith(("summary", "rescore")):
            try:
                variant = load_e2(cfg, path)
            except FileNotFoundError:
                continue
            if tag == "same":                                             # the same-accent control of M1
                table(variant, "e2same", out / "tables" / "tab3_same_accent.md")
            else:
                table([r for r in variant if r["source"] != r["target"]], f"e2[{tag}]",
                      out / "tables" / f"tab_e2_{tag}.md")

    # paired differences between two systems on the same items, at strength 1
    at1 = lambda name: {r["item"]: r for r in cross if r["system"] == name and r["strength"] == 1.0}
    for a, b in CONTRASTS:
        ra, rb = at1(a), at1(b)
        items = sorted(set(ra) & set(rb))
        for k in METRICS:
            if items:
                mean, lo, hi = bootstrap([ra[i][k] - rb[i][k] for i in items], [ra[i]["speaker"] for i in items],
                                         [ra[i]["reference"] for i in items])
                key = f"e2.contrast.{slug(a)}__{slug(b)}.{k}"
                num[key], num[key + ".lo"], num[key + ".hi"] = mean, lo, hi

    # A12: on the remove family (towards native) the accent-sensitive WER should fall below identity and placebo
    remove = {name: {r["item"]: r for r in cross if r["target"] == "native" and r["system"] == name and r["strength"] == 1.0}
              for name in ("conditional shift", "placebo, matched")}
    for name, sel in remove.items():
        if sel:
            v = list(sel.values())
            mean, lo, hi = bootstrap([r["d_wer_native"] for r in v], [r["speaker"] for r in v], [r["reference"] for r in v])
            num[f"e2.remove.{slug(name)}.d_wer_native"], num[f"e2.remove.{slug(name)}.d_wer_native.lo"], \
                num[f"e2.remove.{slug(name)}.d_wer_native.hi"] = mean, lo, hi
    items = sorted(set(remove["conditional shift"]) & set(remove["placebo, matched"]))
    if items:
        a, b = remove["conditional shift"], remove["placebo, matched"]
        mean, lo, hi = bootstrap([a[i]["d_wer_native"] - b[i]["d_wer_native"] for i in items],
                                 [a[i]["speaker"] for i in items], [a[i]["reference"] for i in items])
        key = "e2.remove.contrast.conditional_shift__placebo_matched.d_wer_native"
        num[key], num[key + ".lo"], num[key + ".hi"] = mean, lo, hi

    # accent against identity as strength grows, and each system's speaker cosine at the accent level of the baseline
    audio = not np.isnan(cross[0]["secs"])
    ykey = "d_secs" if audio else "centre_shift"
    curves = {}
    for name in MAIN_SYSTEMS:
        strengths = sorted({r["strength"] for r in cross if r["system"] == name})
        pts = [[r for r in cross if r["system"] == name and r["strength"] == a] for a in strengths]
        if pts:
            curves[name] = (np.array([0.0] + [np.mean([r["d_accent"] for r in q]) for q in pts]),
                            np.array([0.0] + [np.nanmean([r[ykey] for r in q]) for q in pts]))
    ref = curves.get("PACE-like")
    if ref is not None and len(ref[0]) > 1:
        level = ref[0][list(sorted({r["strength"] for r in cross if r["system"] == "PACE-like"})).index(1.0) + 1]
        num["e2.iso.accent_level"] = float(level)
        for name, (acc, y) in curves.items():
            order = np.argsort(acc)
            reached = acc.max() >= level
            num[f"e2.iso.{slug(name)}.{ykey}"] = float(np.interp(level, acc[order], y[order])) if reached else np.nan
            num[f"e2.iso.{slug(name)}.reaches_level"] = bool(reached)
    fig, ax = axes(plt, 1, (5.2, 3.6))
    palette = [GREY, ORANGE, BLUE, "#eda100", "#e87ba4", VIOLET, "#e34948", AQUA, "#008300", "#8a5a00", INK]
    for (name, (acc, y)), col in zip(curves.items(), palette):
        ax.plot(acc, y, "-o", color=col, lw=2.4 if name == "conditional shift" else 1.2, ms=3.5, label=name)
    if not audio:
        ax.invert_yaxis()
    ax.set_xlabel("accent moved towards the target (Δ profile cosine, held-out references)", color=MUTED, fontsize=8)
    ax.set_ylabel("Δ speaker cosine (Resemblyzer)" if audio else "shift of the voice centre", color=MUTED, fontsize=8)
    ax.legend(frameon=False, fontsize=6, labelcolor=INK)
    for ext in ("pdf", "png"):
        fig.savefig(out / "figures" / f"fig3_frontier.{ext}", dpi=200, facecolor=SURFACE, bbox_inches="tight")


def a10(cfg, num):
    """The A10 validity gate: share of held-out L2 speakers whose natural speech the confusion
    profile assigns to their own accent, with an interval over speakers. C3b needs its lower end
    above chance."""
    rows = read_csv(cfg.results / "a10_gate.csv")
    mean, lo, hi = bootstrap([r["hit"] for r in rows], [f"{int(r['fold'])}/{r['accent']}" for r in rows])
    num["a10.gate.accuracy"], num["a10.gate.accuracy.lo"], num["a10.gate.accuracy.hi"] = mean, lo, hi
    num["a10.gate.chance"] = 1 / len({r["accent"] for r in rows})
    num["a10.gate.speakers"] = len(rows)


def main():
    cfg = setup(__doc__)
    plt = style()
    paper_style(plt)
    out = cfg.results / "paper" if cfg.synthetic else Path("paper")
    for sub in ("tables", "figures"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    num, skipped = {}, []
    idea(plt, out / "figures")
    for name, part in (("e0_channel", lambda: e0(cfg, num)), ("e1_variance", lambda: e1(cfg, num, out, plt)),
                       ("e4_speaker_count", lambda: e4(cfg, num)), ("e2_maps", lambda: e2(cfg, num, out, plt)),
                       ("a10_gate", lambda: a10(cfg, num))):
        try:
            if not (cfg.results / f"{name}.csv").exists():
                raise FileNotFoundError("no result file yet")
            part()
        except FileNotFoundError as e:
            skipped.append(f"{name} ({e})")
    if cfg.synthetic:
        skipped.append("pilot (not with --synthetic)")
    else:
        try:
            pilot(num, out, plt)
        except FileNotFoundError as e:
            skipped.append(f"pilot ({e})")
    clean = {k: (None if isinstance(v, float) and np.isnan(v) else v.item() if hasattr(v, "item") else v)
             for k, v in sorted(num.items())}
    header = "# Generated by experiments/paper_assets.py from results/. Do not edit by hand.\n"
    (out / "numbers.yaml").write_text(header + yaml.safe_dump(clean, sort_keys=True))
    print(f"wrote {len(clean)} numbers, tables and figures to {out}/")
    if skipped:
        print("skipped:", "; ".join(skipped))


if __name__ == "__main__":
    main()
