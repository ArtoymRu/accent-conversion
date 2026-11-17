"""E2-dev, last step: how wide will the test-fold intervals be? Read before spending the test folds.

From the development-fold rows of results/e2_maps.csv: for each strength, the
paired contrast of `conditional shift` against `placebo, matched` per item,
averaged per source speaker. The spread of those speaker means predicts the
half-width of the 95% interval on the test folds,
    1.96 * sd(speaker means) / sqrt(number of test source speakers),
which is a rough figure: it ignores the reference speaker (the reported
intervals do not) and rests on as many speakers as there are accents.
It is a planning number, not a result, and it does not enter the paper.

    python -m experiments.e2_dev_power
"""
import numpy as np

from experiments.common import read_csv, setup, show, write_csv

CONTRAST = ("conditional shift", "placebo, matched")
METRICS = ("accent", "position", "secs")


def main():
    cfg = setup(__doc__)
    rows = [r for r in read_csv(cfg.results / "e2_maps.csv")
            if int(r["fold"]) in cfg.dev_folds and r["source"] != r["target"]]
    assert rows, "no development-fold rows in results/e2_maps.csv: run e2_maps --folds dev first"
    key = lambda r: (r["fold"], r["source"], r["target"])
    by = {(key(r), r["system"], r["strength"]): r for r in rows}
    n_groups = len({r["source"] for r in rows})
    n_test = n_groups * len(cfg.test_folds)
    out = []
    for a in sorted({r["strength"] for r in rows if r["system"] == CONTRAST[0]}):
        items = sorted({key(r) for r in rows if r["system"] == CONTRAST[0] and r["strength"] == a})
        items = [i for i in items if (i, CONTRAST[1], a) in by]
        if not items:
            continue
        row = dict(strength=a, dev_items=len(items), dev_speakers=len({i[1] for i in items}), test_speakers=n_test)
        for k in METRICS:
            diff = {i: by[(i, CONTRAST[0], a)][k] - by[(i, CONTRAST[1], a)][k] for i in items}
            speaker = [np.nanmean([d for i, d in diff.items() if i[1] == s]) for s in sorted({i[1] for i in items})]
            sd = float(np.nanstd(speaker, ddof=1)) if len(speaker) > 1 else np.nan
            row[f"{k}_contrast"] = float(np.nanmean(speaker))
            row[f"{k}_speaker_sd"] = sd
            row[f"{k}_test_halfwidth"] = 1.96 * sd / np.sqrt(n_test)
        out.append(row)
    show(out, list(out[0]))
    write_csv(cfg.results / "e2_dev_power.csv", out)
    print("planning numbers for the decisions log; never cite them")


if __name__ == "__main__":
    main()
