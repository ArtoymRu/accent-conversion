from pathlib import Path
from collections import defaultdict
from statistics import fmean
import gzip, csv, json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("results/clp02")
C = json.load(open("configs/clp02.json"))
G = json.load(open(C["gate"]))
M = ["logistic", "nearest", "euclidean", "cosine"]


def reduce():
    d = pd.read_csv(R / "test.csv.gz")
    d = d.assign(
        logistic=d.predicted == d.destination,
        nearest=d.nearest == d.destination,
        euclidean=d["rank"] == 1,
        cosine=d.cosine_rank == 1,
    )
    for level in ["fold", "block", "seed"]:
        tab = d.groupby(["encoder", "method", level])[M].mean()
        tab.to_csv(R / (level + ".csv"))
    f = pd.read_csv(R / "fold.csv").set_index(["encoder", "method", "fold"])
    b = pd.read_csv(R / "block.csv").set_index(["encoder", "method", "block"])
    s = f.groupby(level=[0, 1]).mean()
    s.to_csv(R / "summary.csv")
    p = pd.read_csv(R / "test_probe.csv")
    q = (
        p.assign(logistic=p.predicted == p.language, nearest=p.nearest == p.language)
        .groupby(["encoder", "fold"])[M[:2]]
        .mean()
    )
    q.to_csv(R / "probe.csv")
    effects = []
    for e in ("jepa", "hubert"):
        for lhs, rhs in [
            ("Content", "AffineContent"),
            ("AffineContent", "Affine"),
            ("AffineContent", "AffineShuffle"),
            ("Content", "PairShuffle"),
            ("Content", "MLP"),
            ("Content", "Centroid"),
        ]:
            x = f.loc[e, lhs] - f.loc[e, rhs]
            blocks = b.loc[e, lhs] - b.loc[e, rhs]
            match = x[M[:2]].mean().abs().le(G["max_target_gap"]).all()
            passed = match and q.loc[e].mean().gt(C["minimum_probe_accuracy"]).all()
            for col in M[2:]:
                passed = (
                    passed
                    and x[col].mean() >= G["min_recall_gain"]
                    and (x[col] > 0).sum() >= G["min_positive_folds"]
                    and (blocks[col] > 0).all()
                )
            effects.append(
                dict(
                    encoder=e,
                    lhs=lhs,
                    rhs=rhs,
                    **x.mean().to_dict(),
                    matched=match,
                    folds_matched=x[M[:2]]
                    .abs()
                    .le(G["max_target_gap"])
                    .all(axis=1)
                    .sum(),
                    **{m + "_wins": (x[m] > 0).sum() for m in M[2:]},
                    **{m + str(i): blocks.loc[i, m] for m in M[2:] for i in (0, 1)},
                    gate=passed if rhs == "AffineContent" else "diagnostic"
                )
            )
    pd.DataFrame(effects).to_csv(R / "effects.csv", index=False)
    print(s.round(4))
    print(q.groupby(level=0).mean())
    fig, axes = plt.subplots(2, 2, figsize=(9, 5), sharex=True, sharey=True)
    for a, e in enumerate(("jepa", "hubert")):
        sub = s.loc[e].loc[C["methods"]]
        for j, columns in enumerate([M[:2], M[2:]]):
            ax = axes[a, j]
            for i, col in enumerate(columns):
                ax.scatter(
                    sub[col] * 100,
                    np.arange(len(sub)) + 0.21 * i,
                    marker=["o", "D"][i],
                    label=col.title(),
                    color=["#1B6B70", "#BA533C"][i],
                    s=20,
                )
            ax.set(
                yticks=np.arange(len(sub)) + 0.1, yticklabels=sub.index, xlim=(0, 85)
            )
            ax.grid(axis="x", alpha=0.2)
            if a == 0:
                ax.set_title(["Requested group (%)", "Same text at rank one (%)"][j])
            if j == 0:
                ax.set_ylabel(["Speech-JEPA", "HuBERT"][a], fontweight="bold")
            if a:
                ax.legend(
                    ncol=2,
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.12),
                    frameon=False,
                )
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(R / ("readouts." + ext), dpi=300)


def verify():
    # Count individual events directly, independent of the dataframe reductions.
    obs = defaultdict(list)
    probes = defaultdict(list)
    seen = set()
    checks = []
    choices = {
        (r["encoder"], r["method"], r["fold"]): float(r["strength"])
        for r in csv.DictReader(open(R / "selection.csv"))
    }
    for r in csv.DictReader(gzip.open(R / "test.csv.gz", "rt")):
        e, m, f, b, s, i, j, p = [
            r[k]
            for k in "encoder method fold block seed source destination prompt".split()
        ]
        assert (
            float(r["strength"]) == choices[e, m, f]
            and i != j
            and int(p) in range(55 + 16 * int(b), 71 + 16 * int(b))
        )
        k = e, m, f, b, s, i, j, p
        assert k not in seen
        seen.add(k)
        v = (
            r["predicted"] == j,
            r["nearest"] == j,
            r["rank"] == "1",
            r["cosine_rank"] == "1",
        )
        for suffix in [(), ("fold", f), ("block", b), ("seed", s)]:
            obs[(e, m) + suffix].append(v)
    assert len(seen) == 2 * 4 * 2 * 30 * 16 * (6 * 3 + 1)
    for r in csv.DictReader(open(R / "test_probe.csv")):
        probes[r["encoder"], r["fold"]].append(
            (r["predicted"] == r["language"], r["nearest"] == r["language"])
        )

    def compare(k, c, x, y):
        err = abs(float(x) - float(y))
        assert err < 1e-12, (k, c, x, y)
        checks.append(("/".join(k), c, x, y, err))

    def score(k):
        return list(map(fmean, zip(*obs[k])))

    for name in ["summary", "fold", "block", "seed", "probe"]:
        for r in csv.DictReader(open(R / (name + ".csv"))):
            if name == "probe":
                k = r["encoder"], r["fold"]
                v = map(fmean, zip(*probes[k]))
            else:
                k = (r["encoder"], r["method"]) + (
                    () if name == "summary" else (name, r[name])
                )
                v = score(k)
            for col, y in zip(M, v):
                compare(k, col, r[col], y)
    for r in csv.DictReader(open(R / "effects.csv")):
        e, l, h = r["encoder"], r["lhs"], r["rhs"]

        def delta(*a):
            return [x - y for x, y in zip(score((e, l) + a), score((e, h) + a))]

        diff = delta()
        k = (e, l, h)
        for c, v in zip(M, diff):
            compare(k, c, r[c], v)
        match = max(map(abs, diff[:2])) <= G["max_target_gap"]
        assert str(match) == r["matched"]
        folds = [delta("fold", i) for i in "0123"]
        compare(
            k,
            "folds_matched",
            r["folds_matched"],
            sum(max(map(abs, v[:2])) <= G["max_target_gap"] for v in folds),
        )
        ok = (
            match
            and min(map(fmean, zip(*(v for i in "0123" for v in probes[e, i]))))
            > C["minimum_probe_accuracy"]
        )
        for t in (2, 3):
            wins = sum(x[t] > 0 for x in folds)
            compare(k, M[t] + "_wins", r[M[t] + "_wins"], wins)
            ok = (
                ok
                and wins >= G["min_positive_folds"]
                and diff[t] >= G["min_recall_gain"]
            )
            for b in "01":
                x = delta("block", b)[t]
                compare(k, M[t] + b, r[M[t] + b], x)
                ok = ok and x > 0
        if h == "AffineContent":
            assert str(ok) == r["gate"]
    pd.DataFrame(
        checks, columns=["key", "metric", "reported", "counted", "error"]
    ).to_csv(R / "verification.csv", index=False)
    print("PASS", len(checks), max(x[-1] for x in checks))


if __name__ == "__main__":
    reduce()
    verify()
