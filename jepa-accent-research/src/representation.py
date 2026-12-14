"""Accent and phone probes, verification, retrieval and latent geometry."""

import sys
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import entropy
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    silhouette_score,
    roc_curve,
)
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.linear_model import RidgeClassifier
from .real import CFG, MODELS, cache
from .study import load, folds, paths, layer_ids


def verify(z, labels, prompt):
    enroll = prompt < prompt.max() // 2 + 1
    speakers = np.unique(labels)
    centroids = normalize(
        np.stack([z[enroll & (labels == s)].mean(0) for s in speakers])
    )
    scores = normalize(z[~enroll]) @ centroids.T
    match = labels[~enroll, None] == speakers[None]
    far, tpr, _ = roc_curve(match.ravel(), scores.ravel())
    fnr = 1 - tpr
    ix = np.argmin(abs(far - fnr))
    return dict(
        eer=(far[ix] + fnr[ix]) / 2,
        genuine=scores[match].mean(),
        impostor=scores[~match].mean(),
    )


def two_nn(d):
    # TwoNN slope through the origin, excluding upper 10% of ratios
    a = np.sort(d, axis=1)[:, 1:3]
    r = np.sort(np.log(a[:, 1] / np.maximum(a[:, 0], 1e-12)))
    t = -np.log1p(-np.arange(1, len(r) + 1) / (len(r) + 1))
    k = int(0.9 * len(r))
    return r[:k] @ t[:k] / (r[:k] @ r[:k])


def geometry(df, z, train, test):
    labels = df.language.to_numpy()
    speakers = df.speaker.to_numpy()
    a = z[train]
    d = cdist(a, a)
    lang = labels[train]
    sid = speakers[train]
    diff = sid[:, None] != sid
    same = lang[:, None] == lang
    # compare distinct speakers with matched sex and different prompts
    g = df.gender.to_numpy()[train]
    p = df.prompt.to_numpy()[train]
    match = (g[:, None] == g) & (p[:, None] != p)
    ev = np.linalg.eigvalsh(np.cov(a.T))[::-1].clip(min=0)
    return (
        dict(
            effective_rank=np.exp(entropy(ev)),
            twonn=two_nn(d),
            within_speaker=d[match & ~diff].mean(),
            within_l1=d[match & diff & same].mean(),
            between_l1=d[match & diff & ~same].mean(),
            speaker_silhouette=silhouette_score(a, sid),
            l1_silhouette=silhouette_score(a, lang),
            test_silhouette=silhouette_score(z[test], labels[test]),
        ),
        ev,
    )


def retrieve(z, labels):
    groups = np.unique(labels)
    ranks = []
    for i in groups:
        for j in groups:
            if i == j:
                continue
            d = cdist(z[labels == i], z[labels == j])
            ranks.extend(1 + (d < np.diag(d)[:, None]).sum(1))
    return np.mean(np.array(ranks) == 1), np.mean(1 / np.array(ranks))


def phones(df, key, layers):
    xs, ys, info = [], [], []
    for row in df[df.prompt < CFG["phone_prompts"]].itertuples():
        with np.load(cache(key) / (row.sha256 + ".npz")) as f:
            xs.append(f["frames"][list(layers)])
            ys.append(f["labels"])
            info.extend([(row.fold, row.prompt)] * len(ys[-1]))
    fold, pr = np.array(info).T
    y = np.concatenate(ys)
    for ix, layer in enumerate(layers):
        x = np.concatenate([a[ix] for a in xs]).astype(np.float32)
        for k in range(4):
            # Last half contains previously unseen texts and speakers
            tr = (fold != k) & (pr < 8)
            te = (fold == k) & (pr >= 8)
            scaler = StandardScaler().fit(x[tr])
            clf = RidgeClassifier(alpha=100.0, solver="cholesky").fit(
                scaler.transform(x[tr]), y[tr]
            )
            pred = clf.predict(scaler.transform(x[te]))
            yield dict(
                model=key,
                layer=layer,
                fold=k,
                phone_correct=int((pred == y[te]).sum()),
                phone_accuracy=np.mean(pred == y[te]),
                phone_f1=f1_score(y[te], pred, average="macro"),
                phone_n=te.sum(),
                phone_train_n=tr.sum(),
            )


def analyze(stage, key):
    folder = paths(stage)
    df, X = load(key, stage)
    layers = layer_ids(stage, key)
    base = []
    matrices = []
    predictions = []
    spectra = []
    labels = df.language.to_numpy()
    names = df.l1.unique()
    for layer in layers:
        unseen = {}
        for k, tr, te, z, clf in folds(df, X, layer, True):
            pred = clf.predict(z[te])
            unseen[k] = balanced_accuracy_score(labels[te], pred)
            predictions.append(
                df.loc[te, ["speaker", "utterance", "fold", "language"]].assign(
                    layer=layer, unseen=True, prediction=pred
                )
            )
        for k, tr, te, z, clf in folds(df, X, layer):
            spec = dict(model=key, layer=layer, fold=k)
            pred = clf.predict(z[te])
            predictions.append(
                df.loc[te, ["speaker", "utterance", "fold", "language"]].assign(
                    layer=layer, unseen=False, prediction=pred
                )
            )
            counts = confusion_matrix(labels[te], pred)
            for i, j in np.ndindex(counts.shape):
                matrices.append(
                    dict(**spec, true=names[i], predicted=names[j], n=counts[i, j])
                )
            geom, ev = geometry(df, z, tr, te)
            spectra.extend(
                dict(**spec, component=i + 1, variance=v) for i, v in enumerate(ev)
            )
            r, m = retrieve(z[te], labels[te])
            # Held-out queries against a different speaker from same L1
            pair = (df.fold == (k + 2) % 4).to_numpy()
            ranks = []
            for l in range(len(names)):
                d = cdist(z[te & (labels == l)], z[pair & (labels == l)])
                ranks.extend(1 + (d < np.diag(d)[:, None]).sum(1))
            base.append(
                dict(
                    **spec,
                    balanced_accuracy=balanced_accuracy_score(labels[te], pred),
                    macro_f1=f1_score(labels[te], pred, average="macro"),
                    unseen_accuracy=unseen[k],
                    cross_r1=r,
                    cross_mrr=m,
                    same_l1_r1=np.mean(np.array(ranks) == 1),
                    same_l1_mrr=np.mean(1 / np.array(ranks)),
                    **verify(
                        z[te], df.speaker.to_numpy()[te], df.prompt.to_numpy()[te]
                    ),
                    **geom,
                )
            )
    metrics = pd.DataFrame(base)
    if stage != "scale":
        metrics = metrics.merge(
            pd.DataFrame(phones(df, key, layers)), on=["model", "fold", "layer"]
        )
    else:
        previous = pd.read_csv(paths("extended") / f"{key}_probes.csv")
        metrics = metrics.merge(
            previous[
                ["model", "fold", "layer"]
                + [x for x in previous if x.startswith("phone_")]
            ],
            on=["model", "fold", "layer"],
        )
    pd.concat(predictions).to_csv(
        folder / f"{key}_predictions.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    metrics.to_csv(folder / f"{key}_probes.csv", index=False)
    pd.DataFrame(matrices).to_csv(folder / f"{key}_confusion.csv", index=False)
    pd.DataFrame(spectra).to_csv(folder / f"{key}_spectrum.csv", index=False)
    print(stage, key, "probes done", flush=True)


if __name__ == "__main__":
    for key in sys.argv[2:] or MODELS:
        analyze(sys.argv[1], key)
