"""Independent CLP-01 audit. Uses only the standard library and published data."""

import csv, gzip, hashlib, json
from collections import defaultdict, Counter
from itertools import product
from pathlib import Path
from statistics import fmean, stdev

R = Path("results/conditional")
C = json.loads(Path("configs/clp01.json").read_text())
G = json.loads(Path("configs/clp01_gate.json").read_text())
scores = ["target", "recall", "mrr", "source_cosine"]
seeds = {
    m: list(map(str, C["seeds"]))
    for m in ("Content", "MLP", "PairShuffle", "LabelShuffle")
}
seeds.update(
    {m: ["-1"] for m in ("Identity", "Centroid", "Ridge", "Gaussian OT", "Entropic OT")}
)
folds = list("0123")
models = C["models"]
L = list("012345")
checks = []


def rows(name):
    p = R / name
    with (gzip.open if p.suffix == ".gz" else open)(p, "rt") as f:
        yield from csv.DictReader(f)


def compare(file, key, col, x, y):
    err = abs(float(x) - float(y))
    if not err < 1e-11:
        raise ValueError((file, key, col, x, y))
    checks.append([file, "/".join(map(str, key)), col, x, y, err])


def check_split():
    meta = json.loads((R / "inputs.json").read_text())
    for name, sha in [
        ("splits.csv", meta["splits"]),
        ("../dataset_manifest.csv", meta["manifest"]),
        ("selection.csv", G["selection_sha256"]),
        ("../../configs/clp01.json", meta["config"]),
    ]:
        assert hashlib.sha256((R / name).read_bytes()).hexdigest() == sha
    manifest = {x["sha256"]: x for x in rows("../dataset_manifest.csv")}
    seen = set()
    people = {}
    prompts = defaultdict(set)
    strata = Counter()
    for r in rows("splits.csv"):
        f, h = r["outer"], r["sha256"]
        x = manifest[h]
        assert all(
            x[k] == r[k] for k in ["language", "speaker", "l1", "prompt", "utterance"]
        )
        assert (f, h) not in seen
        seen.add((f, h))
        role = ["test", "validation", "train", "train"][(int(x["fold"]) - int(f)) % 4]
        p = int(x["prompt"])
        q = C["train_prompts"] + C["validation_prompts"]
        text = (
            "train" if p < C["train_prompts"] else ("validation" if p < q else "test")
        )
        assert r["speaker_split"] == role and r["prompt_split"] == text
        assert r["role"] == (role if role == text else "excluded")
        if role != text:
            continue
        strata[f, role] += 1
        if role == "train":
            continue
        b = str((p - q) // C["gallery"]) if role == "test" else "0"
        assert b == r["block"]
        k = f, role, x["language"]
        assert people.setdefault(k, x["speaker"]) == x["speaker"]
        prompts[role, b].add(str(p))
    assert seen == set(product(folds, manifest))
    for f in folds:
        assert [strata[f, s] for s in ("train", "validation", "test")] == [
            12 * C["train_prompts"],
            6 * C["validation_prompts"],
            12 * C["gallery"],
        ]
    return people, prompts


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    people, prompts = check_split()
    val = {(r["encoder"], r["fold"], r["method"]): r for r in rows("selection.csv")}
    assert set(val) == set(product(models, folds, seeds))
    trial = defaultdict(list)
    ids = defaultdict(set)
    tables = {
        s: defaultdict(list)
        for s in ("folds", "seeds", "blocks", "speakers", "summary")
    }
    for r in rows("selected_predictions.csv.gz"):
        e, f, b, i, j, m, s, p = [
            r[k]
            for k in "encoder fold block source destination method seed prompt".split()
        ]
        assert i != j and s in seeds[m] and p in prompts["test", b]
        assert (
            r["speaker"] == people[f, "test", i]
            and r["reference"] == people[f, "test", j]
        )
        assert float(r["strength"]) == float(val[e, f, m]["strength"])
        key = e, f, b, i, j, m, s
        assert p not in ids[key]
        ids[key].add(p)
        rank = int(r["rank"])
        assert 1 <= rank <= C["gallery"] and r["predicted"] in L
        v = (
            int(r["predicted"] == j),
            int(rank == 1),
            1 / rank,
            float(r["source_cosine"]),
        )
        trial[key].append(v)
        for name, k in [
            ("folds", (f,)),
            ("seeds", (s,)),
            ("blocks", (b,)),
            ("speakers", (f, r["speaker"], b)),
            ("summary", ()),
        ]:
            tables[name][(e, m) + k].append(v)
    assert len(ids) == len(models) * len(folds) * 2 * 30 * sum(map(len, seeds.values()))
    assert all(len(a) == C["gallery"] for a in ids.values())
    fit = {}
    probe = {}
    for phase in ("validation", "test"):
        fits = {
            (r["encoder"], r["fold"], r["method"], r["seed"]): r["weights"]
            for r in rows(phase + "_fit.csv")
        }
        assert set(fits) == {
            (e, f, m, s)
            for e, f, m in product(models, folds, seeds)
            for s in seeds[m]
            if s != "-1"
        }
        if fit:
            assert fits == fit
        fit = fits
        blocks = "0" if phase == "validation" else "01"
        obs = set()
        for r in rows(phase + "_probe.csv"):
            e, f, b, i, p = [r[k] for k in "encoder fold block language prompt".split()]
            assert (
                r["speaker"] == people[f, phase, i]
                and p in prompts[phase, b]
                and b in blocks
            )
            assert (e, f, b, i, p) not in obs
            obs.add((e, f, b, i, p))
            probe.setdefault((e, f, b, phase), []).append(int(i == r["predicted"]))
        assert len(obs) == len(models) * len(folds) * len(blocks) * 6 * C["gallery"]
        allpoints = defaultdict(list)
        for e, f in product(models, folds):
            raw = f"{phase}_{e}_{f}.csv.gz"
            seen = set()
            points = defaultdict(list)
            for r in rows(raw):
                b, i, j, m, s = [
                    r[k] for k in "block source destination method seed".split()
                ]
                x = float(r["strength"])
                key = e, f, b, i, j, m, s
                assert (
                    (r["encoder"], r["fold"]) == (e, f)
                    and i != j
                    and s in seeds[m]
                    and b in blocks
                )
                assert x in C["strengths"] and (m != "Identity" or x == 0)
                assert (key, x) not in seen
                seen.add((key, x))
                v = tuple(float(r[k]) for k in scores[:3])
                points[m, x].append(v)
                allpoints[e, m, x].append(v)
                if phase == "test" and x == float(val[e, f, m]["strength"]):
                    for c, y in zip(scores[:3], zip(*trial.pop(key))):
                        compare(raw, key, c, r[c], fmean(y))
            assert len(seen) == len(blocks) * 30 * sum(
                len(a) * (1 if m == "Identity" else len(C["strengths"]))
                for m, a in seeds.items()
            )
            if phase == "validation":
                for m in seeds:
                    options = []
                    for (method, x), v in points.items():
                        if method != m:
                            continue
                        t, h, _ = map(fmean, zip(*v))
                        gap = abs(t - C["control_reference"])
                        miss = gap > C["validation_tolerance"] + 1e-12
                        options.append((miss, gap if miss else 0, -h, gap, x, t))
                    miss, _, neg, gap, x, t = min(options)
                    k = e, f, m
                    assert val[k]["miss"] == str(miss)
                    for c, y in zip(
                        ["strength", "target", "recall", "gap"], [x, t, -neg, gap]
                    ):
                        compare("selection", k, c, val[k][c], y)
        for r in rows(phase + "_curves.csv"):
            k = r["encoder"], r["method"], float(r["strength"])
            for c, y in zip(scores, zip(*allpoints.pop(k))):
                compare(phase, k, c, r[c], fmean(y))
        assert not allpoints
    assert not trial
    for r in rows("probe_scores.csv"):
        k = tuple(r[c] for c in ["encoder", "fold", "block", "phase"])
        compare("probe", k, "hit", r["hit"], fmean(probe.pop(k)))
    assert not probe
    stats = {}
    for name, fields in [
        ("folds", ["fold"]),
        ("seeds", ["seed"]),
        ("blocks", ["block"]),
        ("speakers", ["fold", "speaker", "block"]),
        ("summary", []),
    ]:
        stats[name] = {}
        for r in rows(name + ".csv"):
            k = tuple(r[c] for c in ["encoder", "method"] + fields)
            means = list(map(fmean, zip(*tables[name].pop(k))))
            stats[name][k] = means
            for idx, (c, y) in enumerate(zip(scores, means)):
                compare(name, k, c, r[c], y)
                if name == "summary" and idx < 2:
                    dist = [stats["folds"][k + (f,)][idx] for f in folds]
                    for suffix, fn in [("min", min), ("max", max), ("std", stdev)]:
                        compare(name, k, c + suffix, r[c + "_" + suffix], fn(dist))
            if name == "summary":
                compare(
                    name,
                    k,
                    "misses",
                    r["validation_misses"],
                    sum(val[k[0], f, k[1]]["miss"] == "True" for f in folds),
                )
        assert not tables[name]
    verdict = {e: True for e in models}
    expected = set(product(models, set(seeds) - {G["primary"]}))
    for r in rows("effects.csv"):
        e, m = r["encoder"], r["against"]
        expected.remove((e, m))

        def diff(table, idx, keys):
            return [
                stats[table][e, G["primary"], k][idx] - stats[table][e, m, k][idx]
                for k in keys
            ]

        t = fmean(diff("folds", 0, folds))
        h = diff("folds", 1, folds)
        a, b = diff("blocks", 1, "01")
        pos = sum(y > 0 for y in h)
        match = abs(t) <= G["max_target_gap"]
        assert str(match) == r["comparable"]
        for c, y in zip(
            "delta_target delta_recall recall_sd positive_folds block_a block_b".split(),
            [t, fmean(h), stdev(h), pos, a, b],
        ):
            compare("effects", (e, m), c, r[c], y)
        if m in G["comparators"]:
            verdict[e] &= (
                match
                and fmean(h) >= G["min_recall_gain"]
                and pos >= G["min_positive_folds"]
                and min(a, b) > 0
            )
        if m in G["control_checks"]:
            verdict[e] &= (t if G["control_checks"][m] == "target" else fmean(h)) > 0
    assert not expected
    assert {r["encoder"]: r["passed"] for r in rows("gate.csv")} == {
        k: str(v) for k, v in verdict.items()
    }
    with gzip.GzipFile(R / "verification.csv.gz", "wb", mtime=0) as z:
        import io

        with io.TextIOWrapper(z, newline="") as out:
            writer = csv.writer(out)
            writer.writerow(
                [
                    "artifact",
                    "key",
                    "metric",
                    "recorded",
                    "recomputed",
                    "absolute_error",
                ]
            )
            writer.writerows(checks)
    print(
        "PASS",
        len(checks),
        "numeric comparisons, maximum absolute error",
        max(r[-1] for r in checks),
        "decisions",
        verdict,
    )


if __name__ == "__main__":
    main()
