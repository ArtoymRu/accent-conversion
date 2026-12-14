"""Common train-only coordinates and speaker-disjoint splits."""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from .real import CFG, OUT, cache, panel


def load(key, stage):
    frame = panel(stage)
    means = []
    for sha in frame.sha256:
        with np.load(cache(key) / (sha + ".npz")) as x:
            means.append(x["mean"])
    return frame, np.stack(means)


def project(x, mask, n=None):
    n = n or CFG["dimensions"]
    model = PCA(n, svd_solver="full", random_state=17).fit(x[mask])
    return model.transform(x) / np.sqrt(model.explained_variance_.mean())


def folds(frame, features, layer, unseen=False):
    x = features[:, layer].astype(float)
    half = frame.prompt.nunique() // 2
    for f in range(4):
        test = (frame.fold == f).to_numpy()
        train = ~test
        if unseen:
            train = train & (frame.prompt < half).to_numpy()
            test = test & (frame.prompt >= half).to_numpy()
        z = project(x, train)
        clf = LogisticRegression(C=CFG["C"], max_iter=1000).fit(
            z[train], frame.language[train]
        )
        yield f, train, test, z, clf


def paths(stage):
    d = OUT / stage
    d.mkdir(exist_ok=True)
    return d


def layer_ids(stage, key):
    if key == "mfcc":
        return [0]
    return CFG["pilot_layers"] if stage == "pilot" else range(13)
