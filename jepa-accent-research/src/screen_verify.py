"""Recount TLP-02 training screens without loading a model or held-out features."""

import csv, gzip, json
from collections import defaultdict
from statistics import fmean
from pathlib import Path

R = Path("results/tlp02")
C = json.loads(Path("configs/tlp02.json").read_text())["screen"]


def main():
    if not __debug__:
        raise RuntimeError("Run with checks enabled")
    train = {
        r["sha256"]: r
        for r in csv.DictReader(open("results/tlp01/manifest.csv"))
        if r["role"] == "train"
    }
    ids = {}
    truth = defaultdict(list)
    by_sp = defaultdict(list)
    for x in csv.DictReader(open(R / "screen_probe.csv")):
        r = train.pop(x["sha256"])
        assert all(r[k] == x[k] for k in ["language", "fold", "speaker", "prompt"])
        sp = x["speaker"]
        ids[sp] = (x["fold"], x["language"])
        truth[x["fold"]].append(x["language"] == x["predicted"])
        by_sp[sp].append(x["language"] == x["predicted"])
    assert not train
    trials = defaultdict(dict)
    with gzip.open(R / "screen_pairs.csv.gz", "rt") as f:
        for x in csv.DictReader(f):
            i, j = x["speaker"], x["target"]
            assert ids[i][0] == x["fold"] != ids[j][0] and ids[i][1] != ids[j][1]
            k = i, j, int(x["prompt"])
            p = int(x["candidate"])
            assert p not in trials[k]
            trials[k][p] = float(x["distance"]), float(x["velocity"])
    assert len(trials) == len(ids) * 5 * 8
    hit = defaultdict(list)
    paired = defaultdict(list)
    wrong = defaultdict(list)
    for (i, j, p), v in trials.items():
        assert set(v) == set(range(8))
        f = ids[i][0]
        hit[f].append(min(v, key=lambda q: (v[q][0], q)) == p)
        paired[f].append(v[p][1])
        wrong[f].extend(x[1] for q, x in v.items() if q != p)
    metrics = []
    for row in csv.DictReader(open(R / "screen.csv")):
        f = row["fold"]
        means = dict(
            retrieval=fmean(hit[f]),
            matched=fmean(paired[f]),
            wrong=fmean(wrong[f]),
            probe=fmean(truth[f]),
        )
        means["gap"] = means["matched"] - means["wrong"]
        for k, m in means.items():
            err = abs(m - float(row[k]))
            assert err < 1e-12
            metrics.append([f, k, row[k], m, err])
    assert len(metrics) == 10
    with open(R / "verification.csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["fold", "metric", "reported", "recomputed", "error"])
        w.writerows(metrics)
    accuracy = fmean(x for v in truth.values() for x in v)
    ok = all(
        fmean(hit[f]) > C["min_retrieval"]
        and fmean(paired[f]) - fmean(wrong[f]) > C["min_velocity_gap"]
        for f in truth
    )
    decision = dict(
        alignment=ok,
        probe=accuracy > C["min_probe"],
        proceed=ok and accuracy > C["min_probe"],
    )
    (R / "screen_gate.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(
        "PASS", sum(map(sum, truth.values())), sum(map(len, truth.values())), decision
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for idx, (axis, vals, ref, title) in enumerate(
        zip(
            axs,
            [hit, truth],
            [C["min_retrieval"], C["min_probe"]],
            ["Cross-voice prompt retrieval", "Held-out training speaker L1"],
        )
    ):
        axis.bar(
            ["Fold " + f for f in vals],
            [100 * fmean(x) for x in vals.values()],
            color=["#236965", "#546D9D"],
            width=0.5,
        )
        if idx:
            for i, fold in enumerate(vals):
                for p, sp in enumerate(sorted(sp for sp in ids if ids[sp][0] == fold)):
                    axis.scatter(
                        i + (p - 2.5) * 0.06,
                        100 * fmean(by_sp[sp]),
                        s=19,
                        c="#993B20",
                        edgecolor="white",
                        lw=0.6,
                        zorder=4,
                    )
        axis.axhline(100 * ref, ls="--", color="#293C50")
        axis.set(ylim=(0, 100), ylabel="Accuracy (%)", title=title)
        axis.spines[["right", "top"]].set_visible(False)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.text(
        0.5,
        0.04,
        "Dashed lines mark uniform guessing. Dots show individual speakers. Training data only.",
        ha="center",
        fontsize=9,
    )
    for ext in ["pdf", "png"]:
        fig.savefig(R / ("screen." + ext), dpi=300)


if __name__ == "__main__":
    main()
