"""Independent reductions using only saved observations and the standard library."""

from collections import Counter, defaultdict
from pathlib import Path
import csv, gzip, json, statistics as stat, sys, math

ROOT = Path("results")
COLUMNS = "energy target_rate retrieval mrr paired_rmse displacement source_cosine mmd2".split()


def rows(p):
    with (gzip.open if p.suffix == ".gz" else open)(p, "rt") as f:
        yield from csv.DictReader(f)


def check(stage):
    d = ROOT / stage
    verified = []

    def compare(model, layer, metric, observed, expected):
        delta = abs(float(observed) - float(expected))
        if not delta < 1e-7:
            raise AssertionError((model, layer, metric, observed, expected))
        verified.append([model, layer, metric, observed, expected, delta])

    models = list(json.load(open("configs/models.json"))) + ["mfcc"]
    config = json.load(open("configs/real.json"))
    n, p = config["stages"][stage]
    manifest = {
        (r["speaker"], r["utterance"]): r
        for r in rows(ROOT / "dataset_manifest.csv")
        if int(r["prompt"]) < p and int(r["language"]) < n
    }
    prompts = len(manifest) // (4 * n)
    assert len(manifest) == 4 * n * prompts
    summary = {(r["model"], r["layer"]): r for r in rows(d / "layerwise_metrics.csv")}
    tr = {
        (r["model"], r["layer"], r["method"], float(r["strength"])): r
        for r in rows(d / "transport_comparison.csv")
    }
    effects = {
        (r["model"], r["layer"], r["method"], r["metric"]): r
        for r in rows(d / "paired_effects.csv")
    }
    for key in models:
        layers = (
            ["0"]
            if key == "mfcc"
            else list(
                map(str, config["pilot_layers"] if stage == "pilot" else range(13))
            )
        )
        trials = defaultdict(Counter)
        unique = set()
        for r in rows(d / f"{key}_predictions.csv.gz"):
            location = (r["speaker"], r["utterance"])
            item = manifest[location]
            u = r["unseen"] == "True"
            assert r["fold"] == item["fold"] and item["language"] == r["language"]
            assert not u or int(item["prompt"]) >= prompts // 2
            sample = (*location, u, r["layer"])
            assert sample not in unique
            unique.add(sample)
            trials[r["layer"], r["fold"], u][
                int(r["language"]), int(r["prediction"])
            ] += 1
        probes = {(r["layer"], r["fold"]): r for r in rows(d / f"{key}_probes.csv")}
        values = defaultdict(list)
        seen = set()
        for r in rows(d / f"{key}_pairs.csv.gz"):
            direction = r["source"], r["target"]
            k = (r["layer"], r["method"], float(r["strength"]), r["fold"])
            assert direction[0] != direction[1] and (*k, *direction) not in seen
            seen.add((*k, *direction))
            for col in COLUMNS:
                values[*k, col].append(float(r[col]))
        for layer in layers:
            stats = summary[key, layer]
            fold_metrics = defaultdict(list)
            for f in "0123":
                result = probes[layer, f]
                for unseen in (False, True):
                    m = trials[layer, f, unseen]
                    recalls = []
                    f1 = []
                    for c in range(n):
                        actual = sum(m[c, b] for b in range(n))
                        predicted = sum(m[b, c] for b in range(n))
                        assert actual == (prompts - prompts // 2 if unseen else prompts)
                        recalls.append(m[c, c] / actual)
                        f1.append(2 * m[c, c] / (actual + predicted))
                    fold_metrics[
                        "unseen_accuracy" if unseen else "balanced_accuracy"
                    ].append(stat.mean(recalls))
                    if not unseen:
                        fold_metrics["macro_f1"].append(stat.mean(f1))
                fold_metrics["phone_accuracy"].append(
                    int(result["phone_correct"]) / int(result["phone_n"])
                )
                for name in [
                    "eer",
                    "effective_rank",
                    "within_l1",
                    "between_l1",
                    "within_speaker",
                    "speaker_silhouette",
                    "l1_silhouette",
                ]:
                    fold_metrics[name].append(float(result[name]))
                for col, metric in [("retrieval", "cross_r1"), ("mrr", "cross_mrr")]:
                    fold_metrics[metric].append(
                        stat.mean(values[layer, "Identity", 0, f, col])
                    )
                for metric, series in fold_metrics.items():
                    compare(key, layer, f"{metric}/fold{f}", series[-1], result[metric])
            for metric, series in fold_metrics.items():
                compare(key, layer, metric, stat.mean(series), stats[metric])
                if metric + "_std" in stats:
                    for op in [min, max, stat.stdev]:
                        name = (
                            metric + "_" + ("std" if op == stat.stdev else op.__name__)
                        )
                        compare(key, layer, name, op(series), stats[name])
            for method in ["Identity", "Centroid", "Gaussian OT", "Entropic OT"]:
                for strength in ([0] if method == "Identity" else config["strengths"]):
                    row = tr[key, layer, method, strength]
                    for col in COLUMNS:
                        samples = [
                            values[layer, method, strength, f, col] for f in "0123"
                        ]
                        assert all(len(x) == n * (n - 1) for x in samples)
                        means = [stat.mean(x) for x in samples]
                        label = f"{method}/{strength}/{col}"
                        compare(key, layer, label, stat.mean(means), row[col])
                        compare(
                            key,
                            layer,
                            label + "/sd",
                            stat.stdev(means),
                            row[col + "_sd"],
                        )
                        if strength == 1 and method.endswith("OT"):
                            delta = [
                                m - stat.mean(values[layer, "Centroid", 1, f, col])
                                for m, f in zip(means, "0123")
                            ]
                            e = effects[key, layer, method, col]
                            for name, op in [
                                ("mean", stat.mean),
                                ("std", stat.stdev),
                                ("min", min),
                                ("max", max),
                            ]:
                                compare(
                                    key,
                                    layer,
                                    label + "/delta/" + name,
                                    op(delta),
                                    e[name],
                                )
    for row in rows(d / "model_comparison.csv"):
        assert row == summary[row["model"], row["layer"]]
    for r in rows(ROOT / "runtime_benchmark.csv"):
        vals = list(rows(ROOT / "logs" / (r["model"] + "_timings.csv")))
        assert len(vals) == int(r["n"])
        compare(
            r["model"],
            "all",
            "forward_s",
            stat.mean(float(x["forward_s"]) for x in vals),
            r["forward_s"],
        )
    with gzip.GzipFile(
        filename=str(d / "verification.csv.gz"), mode="wb", mtime=0
    ) as g:
        import io

        with io.TextIOWrapper(g, newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(
                [
                    "model",
                    "layer",
                    "metric",
                    "independent",
                    "reported",
                    "absolute_error",
                ]
            )
            writer.writerows(verified)
    print(
        stage,
        "PASS",
        len(verified),
        "checks",
        "max_abs_error",
        max(row[-1] for row in verified),
    )


if __name__ == "__main__":
    check(sys.argv[1])
