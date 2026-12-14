"""Fold-level estimates. Ranges are descriptive, not confidence intervals."""

import sys
import pandas as pd
import numpy as np
from .real import MODELS, OUT
from .study import paths

METRICS = [
    "target_rate",
    "energy",
    "mmd2",
    "retrieval",
    "mrr",
    "paired_rmse",
    "displacement",
    "source_cosine",
]


def summarize(stage):
    d = paths(stage)

    def combine(suffix):
        return pd.concat(
            [pd.read_csv(d / f"{key}_{suffix}") for key in MODELS], ignore_index=True
        )

    probes = combine("probes.csv")
    keys = ["model", "layer"]
    layers = probes.groupby(keys).mean(numeric_only=True).drop(columns="fold")
    for metric in [
        "balanced_accuracy",
        "unseen_accuracy",
        "phone_accuracy",
        "cross_r1",
        "eer",
    ]:
        for fun in ["min", "max", "std"]:
            layers[metric + "_" + fun] = probes.groupby(keys)[metric].agg(fun)
    layers.to_csv(d / "layerwise_metrics.csv")
    pairs = combine("pairs.csv.gz")
    idx = keys + ["method", "strength"]
    folds = pairs.groupby(idx + ["fold"])[METRICS].mean()
    folds.to_csv(d / "transport_folds.csv")
    means = folds.groupby(idx).mean()
    at_one = folds.reset_index().query("strength==1")
    effects = []
    for method in ["Gaussian OT", "Entropic OT"]:
        delta = (
            at_one[at_one.method == method].set_index(keys + ["fold"])[METRICS]
            - at_one[at_one.method == "Centroid"].set_index(keys + ["fold"])[METRICS]
        )
        for metric in METRICS:
            part = (
                delta[metric]
                .groupby(keys)
                .agg(["mean", "std", "min", "max"])
                .reset_index()
            )
            part["method"] = method
            part["metric"] = metric
            effects.append(part)
    pd.concat(effects).to_csv(d / "paired_effects.csv", index=False)
    for col in METRICS:
        means[col + "_sd"] = folds.groupby(idx)[col].std()
    means.to_csv(d / "transport_comparison.csv")
    fixed = layers.reset_index().query("(layer==6) or (model=='mfcc')").set_index(keys)
    fixed.to_csv(d / "model_comparison.csv")
    if stage == "scale":
        for name in ["transport_comparison", "model_comparison", "layerwise_metrics"]:
            (OUT / (name + ".csv")).write_bytes((d / (name + ".csv")).read_bytes())


if __name__ == "__main__":
    summarize(sys.argv[1])
