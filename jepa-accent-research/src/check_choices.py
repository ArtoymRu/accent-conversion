"""Rebuild the new validation decisions from direction scores and check the old lock."""

import csv, gzip, json, hashlib
from collections import defaultdict
from statistics import fmean
from pathlib import Path

P = Path("results/clp02")
C = json.load(open("configs/clp01.json"))


def main():
    assert (
        hashlib.sha256((P / "selection.csv").read_bytes()).hexdigest()
        == Path("configs/clp02.lock").read_text().strip()
    )

    def read(d, phase):
        return {
            (r["encoder"], r["fold"], r["method"], r["seed"]): (
                r["final_loss"] if "final_loss" in r else r["loss"]
            )
            for r in csv.DictReader(open(d / (phase + "_fit.csv")))
        }

    old = Path("results/conditional")
    train = read(P, "validation")
    ref = read(old, "validation")
    held = read(P, "test")
    assert len(held) == 144 and len(train) == 72
    for k, loss in held.items():
        assert loss == (train[k] if k in train else ref[k])
    choices = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(gzip.open(P / "validation.csv.gz", "rt")):
        k = r["encoder"], r["fold"], r["method"]
        choices[k][float(r["strength"])].append(
            (float(r["target"]), float(r["recall"]))
        )
    parent = {
        (r["encoder"], r["fold"], r["method"]): r
        for r in csv.DictReader((old / "selection.csv").open())
    }
    records = []
    for r in csv.DictReader((P / "selection.csv").open()):
        k = r["encoder"], r["fold"], r["method"]
        if k in parent:
            point = float(parent[k]["strength"])
            miss = parent[k]["miss"] == "True"
        else:
            grid = choices.pop(k)
            assert set(grid) == set(C["strengths"])
            options = []
            for x, metrics in grid.items():
                assert len(metrics) == 90
                target, recall = map(fmean, zip(*metrics))
                gap = abs(target - C["control_reference"])
                off = gap > C["validation_tolerance"] + 1e-12
                options.append((off, gap if off else 0, -recall, gap, x))
            miss, _, _, _, point = min(options)
        assert float(r["strength"]) == point and str(miss) == r["miss"]
        records.append([*k, point, miss, k in parent])
    assert len(records) == 56 and not choices
    with (P / "choice_check.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["encoder", "fold", "method", "strength", "miss", "reused"])
        w.writerows(records)
    print("PASS", len(records), "choices", len(held), "training loss matches")


if __name__ == "__main__":
    main()
