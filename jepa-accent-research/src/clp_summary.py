"""Aggregate actual test blocks without selecting a new operating point."""

import json
import pandas as pd
from .clp import OUT, csv

G = json.load(open("configs/clp01_gate.json"))
KEY = ["encoder", "method"]
M = ["target", "recall", "mrr", "source_cosine"]


def average(x, by, values=M):
    return x.groupby(by, as_index=False)[values].mean()


def main():
    choices = pd.read_csv(OUT / "selection.csv")
    trials = pd.read_csv(OUT / "selected_predictions.csv.gz")
    trials = trials.assign(
        target=trials.predicted == trials.destination,
        recall=trials["rank"] == 1,
        mrr=1 / trials["rank"],
    )
    csv(average(trials, KEY + ["fold", "speaker", "block"]), "speakers.csv")
    csv(average(trials, KEY + ["seed"]), "seeds.csv")
    csv(average(trials, KEY + ["block"]), "blocks.csv")
    byfold = average(trials, KEY + ["fold"])
    csv(byfold, "folds.csv")
    summary = average(byfold, KEY)
    for score in ["target", "recall"]:
        v = (
            byfold.groupby(KEY)[score]
            .agg(["min", "max", "std"])
            .add_prefix(score + "_")
        )
        summary = summary.join(v, on=KEY)
    summary = summary.join(
        choices.groupby(KEY).miss.sum().rename("validation_misses"), on=KEY
    )
    csv(summary, "summary.csv")
    probe = []
    for phase in ["validation", "test"]:
        obs = pd.read_csv(OUT / (phase + "_probe.csv"))
        obs["hit"] = obs.predicted == obs.language
        probe.append(
            average(obs, ["encoder", "fold", "block"], ["hit"]).assign(phase=phase)
        )
        counts = (
            obs.groupby(["encoder", "fold", "language", "predicted"])
            .size()
            .rename("n")
            .reset_index()
        )
        csv(counts, phase + "_confusion.csv")
        curve = pd.concat(
            [pd.read_csv(p) for p in sorted(OUT.glob(phase + "_*_[0-3].csv.gz"))]
        )
        csv(average(curve, KEY + ["strength"], M[:3]), phase + "_curves.csv")
    csv(pd.concat(probe), "probe_scores.csv")
    gate = []
    effects = []
    for encoder, sub in trials.groupby("encoder"):
        v = average(sub, ["method", "fold", "block"]).set_index(
            ["method", "fold", "block"]
        )
        content = v.loc[G["primary"]]
        tests = []
        for method in sorted(set(sub.method) - {G["primary"]}):
            diff = content - v.loc[method]
            f = diff.groupby("fold").mean()
            b = diff.groupby("block").mean()
            row = dict(
                encoder=encoder,
                against=method,
                delta_target=f.target.mean(),
                delta_recall=f.recall.mean(),
                recall_sd=f.recall.std(),
                positive_folds=int((f.recall > 0).sum()),
                block_a=b.recall.iloc[0],
                block_b=b.recall.iloc[1],
                comparable=abs(f.target.mean()) <= G["max_target_gap"],
            )
            effects.append(row)
            if method in G["comparators"]:
                tests.append(
                    row["comparable"]
                    and row["delta_recall"] >= G["min_recall_gain"]
                    and row["positive_folds"] >= G["min_positive_folds"]
                    and min(row["block_a"], row["block_b"]) > 0
                )
            if method in G["control_checks"]:
                tests.append(row["delta_" + G["control_checks"][method]] > 0)
        assert len(tests) == 4
        gate.append(dict(encoder=encoder, passed=all(tests)))
    csv(pd.DataFrame(effects), "effects.csv")
    csv(pd.DataFrame(gate), "gate.csv")
    print(summary[KEY + M].round(4).to_string(index=False), gate)


if __name__ == "__main__":
    main()
