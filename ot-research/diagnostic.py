"""Exploratory controls added after reading primary tables."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from bootstrap import TABLE
from panel import ROOT, C, panel
from study import write
from transport import gaps


def null_terms(a, order):
    """Group three entire speakers, one from each training slot."""
    groups, slots, n, dim = a.shape
    b = a[order, np.arange(slots)].reshape(len(order), groups, slots * n, dim)
    means = b.mean(2)
    z = b - means[:, :, None]
    cov = z.swapaxes(-1, -2) @ z / (slots * n - 1) + C["ridge"] * np.eye(dim)
    i, j = np.triu_indices(groups, k=1)
    m, v = gaps((means[:, i], cov[:, i]), (means[:, j], cov[:, j]))
    return np.stack([m.mean(1), v.mean(1)], axis=1)


def main():
    d, x = panel()
    rng = np.random.default_rng(C["seed"])
    records = []
    terms = []
    starts = (
        pd.read_csv(TABLE / "directions.csv.gz")
        .query("strength==0")
        .reset_index(drop=True)
    )
    coords = np.load(ROOT / "bootstrap.npy", mmap_mode="r")
    for f in range(4):
        tr = d.fold.ne(f) & d.prompt.lt(C["fit"])
        te = d.fold.eq(f) & d.prompt.ge(C["fit"] + C["enrol"])
        p = PCA(C["dimensions"], svd_solver="full").fit(x[tr])
        scale = np.sqrt(p.explained_variance_.mean())
        full = (x - p.mean_) / scale
        clf = LogisticRegression(C=1, max_iter=2000).fit(full[tr], d[tr].l1)
        assert clf.n_iter_.max() < 2000
        acc = clf.score(full[te], d[te].l1)
        z = full @ p.components_.T
        a = z[d[tr].sort_values(["l1", "fold", "prompt"]).index].reshape(
            6, 3, C["fit"], -1
        )
        order = np.argsort(rng.random((500, 6, 3)), axis=1)
        order[0] = np.arange(6)[:, None]
        terms.append(np.vstack([null_terms(a, b) for b in np.array_split(order, 20)]))
        for k, r in starts[starts.fold == f].iterrows():
            u, v, y = coords[k]
            src = full[d[te & d.speaker.eq(r.speaker)].sort_values("prompt").index]
            ref = full[d[te & d.speaker.eq(r.reference)].sort_values("prompt").index]
            assert np.allclose(src @ p.components_.T, u) and np.allclose(
                ref @ p.components_.T, v
            )
            change = (y - u) @ p.components_
            j = list(clf.classes_).index(r.target)
            for lam in C["lambdas"]:
                edited = src + lam * change
                D = cdist(edited, ref)
                records.append(
                    [
                        f,
                        r.source,
                        r.target,
                        r.method,
                        lam,
                        acc,
                        clf.predict_proba(edited)[:, j].mean(),
                        (D.argmin(1) == np.arange(len(u))).mean(),
                    ]
                )
    reg = np.mean(terms, axis=0)
    observed = (
        pd.read_csv(TABLE / "geometry.csv")
        .query("source!=target")[["mean_sq", "shape_sq"]]
        .mean()
    )
    assert np.allclose(reg[0], observed)
    write(
        TABLE,
        "regrouping.csv",
        pd.DataFrame(reg, columns=observed.index).rename_axis("draw").reset_index(),
    )
    print(
        "Observed, shuffled mean, shuffled tail",
        reg[0],
        reg[1:].mean(0),
        (reg >= reg[0]).mean(0),
    )
    frame = pd.DataFrame(
        records,
        columns=["fold", "source", "target", "method", "strength", "accuracy", "probability", "hit"],
    )
    write(TABLE, "lifted.csv.gz", frame)
    print(
        frame.query("strength==1")
        .groupby("method")[["accuracy", "probability", "hit"]]
        .mean()
    )


if __name__ == "__main__":
    main()
