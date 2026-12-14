"""Per-encoder checkpoint, without ranking incomplete panels."""

from pathlib import Path
import sys
import pandas as pd
import numpy as np
from .real import OUT, panel, cache
from .archive import digest


def summarize(key):
    d = OUT / "scale"
    prediction = pd.read_csv(d / f"{key}_predictions.csv.gz")
    pairs = pd.read_csv(d / f"{key}_pairs.csv.gz")
    probes = pd.read_csv(d / f"{key}_probes.csv")
    manifest = panel("scale")
    model_records = []
    for r in manifest.itertuples():
        filename = cache(key) / (r.sha256 + ".npz")
        model_records.append(
            dict(audio=r.sha256, feature=digest(filename), file=filename)
        )
    pd.DataFrame(model_records).to_csv(d / (key + "_hashes.csv"), index=False)
    # Balanced test groups have equal prompt counts. Compute accuracy from
    # correct counts without using sklearn or the main aggregation function.
    prediction["hit"] = prediction.prediction == prediction.language
    for unseen, col in [(False, "balanced_accuracy"), (True, "unseen_accuracy")]:
        subset = prediction[prediction.unseen == unseen]
        assert subset.groupby(["layer", "fold", "language"]).size().nunique() == 1
        acc = subset.groupby(["layer", "fold"]).hit.mean().sort_index()
        np.testing.assert_allclose(
            acc, probes.set_index(["layer", "fold"])[col].sort_index(), atol=1e-12
        )
    ranks = (
        pairs[pairs.method == "Identity"]
        .groupby(["layer", "fold"])
        .retrieval.mean()
        .sort_index()
    )
    np.testing.assert_allclose(
        ranks, probes.set_index(["layer", "fold"]).cross_r1.sort_index(), atol=1e-8
    )
    assert np.isfinite(pairs.select_dtypes("number")).all().all()
    assert (
        len(pairs)
        == manifest.l1.nunique() * (manifest.l1.nunique() - 1) * len(probes) * 22
    )
    fixed = 6 if key != "mfcc" else 0
    print("encoder", key, "n", len(manifest), "state", fixed, "verification PASS")
    print(
        probes[probes.layer == fixed][
            [
                "balanced_accuracy",
                "unseen_accuracy",
                "cross_r1",
                "phone_accuracy",
                "eer",
            ]
        ]
        .mean()
        .to_string()
    )
    selection = pairs[
        (pairs.layer == fixed) & ((pairs.strength == 1) | (pairs.method == "Identity"))
    ]
    print(
        selection.groupby(["method", "fold"])[["target_rate", "retrieval", "energy"]]
        .mean()
        .groupby("method")
        .mean()
        .to_string()
    )


if __name__ == "__main__":
    summarize(sys.argv[1])
