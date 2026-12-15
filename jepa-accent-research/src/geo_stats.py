"""Paired crossed intervals conditional on trained readouts and galleries."""

import numpy as np
import pandas as pd
from .geo_extract import C, panel

GRID = panel("dev").reset_index(drop=True)
KEY = ["speaker", "utterance"]


def weights():
    rng = np.random.default_rng(C["seed"])
    w = np.ones((C["draws"], len(GRID)))
    for key in ("l1", "utterance"):
        idx, labels = pd.factorize(GRID[key])
        n = len(labels)
        w *= rng.multinomial(n, np.full(n, 1 / n), size=len(w))[:, idx]
    w /= len(GRID)
    assert np.allclose(w.sum(1), 1)
    return w


W = weights()


def summary(d, keys, fields):
    a = (
        d.set_index(KEY + keys)[fields]
        .unstack(keys)
        .reindex(pd.MultiIndex.from_frame(GRID[KEY]))
    )
    assert np.isfinite(a.to_numpy()).all()
    p = C["bootstrap_tail"]
    lo, hi = np.quantile(W @ a.values, [p, 1 - p], axis=0)
    return pd.DataFrame(
        dict(value=a.mean().values, lo=lo, hi=hi),
        index=a.columns.set_names(["metric", *keys]),
    ).reset_index()


def contrast(d, keys, metric):
    a = d.pivot(index=KEY + keys, columns="model", values=metric)
    for name in C["models"][1:]:
        a["vs_" + name] = a.jepa - a[name]
    a["excess"] = a.jepa - a[C["models"][1:]].mean(axis=1)
    return summary(a.reset_index(), keys, list(a.columns))
