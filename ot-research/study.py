"""Run the balanced speech experiment, writing tables only, except for a private bootstrap cache."""

import argparse
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from panel import ROOT, C, panel
from transport import gaps, maps, square, stats, value


def write(path, name, df):
    """Reproducible compressed and plain CSVs."""
    path.mkdir(parents=True, exist_ok=True)
    df.to_csv(
        path / name,
        index=False,
        float_format="%.12g",
        compression={"method": "gzip", "mtime": 0} if name.endswith("gz") else None,
    )


def geometry(out, fold, groups, arrays, n):
    """Balanced ANOVA by successive orthogonal projections."""
    z = np.stack(arrays).reshape(len(groups), 3, n, -1)
    z = z - z.mean((0, 1, 2))
    l = z.mean((1, 2), keepdims=True)
    s = z.mean(2, keepdims=True) - l
    t = z.mean((0, 1), keepdims=True)
    interaction = z.mean(1, keepdims=True) - l - t
    terms = [l, s, t, interaction, z - l - s - t - interaction]
    shares = [np.mean(v * v) / np.mean(z * z) for v in terms]
    assert np.isclose(sum(shares), 1)
    out["variance.csv"].append([fold, *shares])
    pooled = np.vstack(arrays)
    eps = C["epsilon"] * np.median(pdist(pooled, "sqeuclidean"))
    cells = []
    for i, (group, a) in enumerate(zip(groups, arrays)):
        same = np.arange(len(a))[:, None] // n == np.arange(len(a)) // n
        match = np.arange(len(a))[:, None] % n == np.arange(len(a)) % n
        D = cdist(a, a)
        m, S = stats(a, C["ridge"])
        w = np.linalg.eigvalsh(S)[::-1]
        raw = w - C["ridge"]
        p = raw / raw.sum()
        out["groups.csv"].append(
            [
                fold,
                group,
                np.exp(-p @ np.log(p)),
                np.linalg.cond(S),
                pdist(a).mean(),
                D[same & ~match].mean(),
                D[~same & match].mean(),
                D[~same & ~match].mean(),
            ]
        )
        for k in range(len(w)):
            out["moments.csv"].append([fold, group, k + 1, m[k], raw[k], w[k], *S[k]])
        cells.append((m, S))
    selfs = []
    for a in arrays:
        selfs.append(value(square(a, a), eps))
    for i, a in enumerate(arrays):
        for j, b in enumerate(arrays):
            if j < i:
                continue
            m, v = gaps(cells[i], cells[j])
            cross, it, err = value(square(a, b), eps) if i != j else selfs[i]
            div = cross - (selfs[i][0] + selfs[j][0]) / 2
            assert div >= -1e-7
            out["geometry.csv"].append(
                [
                    fold,
                    groups[i],
                    groups[j],
                    np.sqrt(m + v),
                    m,
                    v,
                    eps,
                    div,
                    it,
                    err,
                    cdist(a, b).mean(),
                    cdist(a, b)[match].mean(),
                ]
            )


def score(y, x, target, clf, index, centers, foil):
    """Query-level outputs plus cloud-level distances, with galleries fixed."""
    sim = normalize(y) @ normalize(centers).T
    true = sim[:, 0]
    impostor = sim[:, 1:]
    D = cdist(y, target)
    ranks = 1 + (D < D.diagonal()[:, None]).sum(1)
    q = np.stack(
        [
            clf.predict_proba(y)[:, index],
            ranks == 1,
            ranks,
            true,
            impostor.mean(1),
            (true[:, None] > impostor).mean(1),
            true > normalize(y) @ normalize(foil[None])[0],
            np.linalg.norm(y - x, axis=1),
        ],
        axis=1,
    )
    my = stats(y, C["ridge"])
    m, v = gaps(my, stats(target, C["ridge"]))
    us, vs = gaps(my, stats(x, C["ridge"]))
    return q, [
        np.sqrt(m + v),
        0.0 if np.array_equal(x, y) else np.sqrt(us + vs),
        np.sqrt(m),
        np.sqrt(v),
        np.trace(my[1]) - C["ridge"] * y.shape[1],
    ]


MEASURES = [
    "probability",
    "hit",
    "rank",
    "genuine",
    "impostor",
    "verification",
    "within_l1",
    "displacement",
]
CLOUD = ["target_w2", "source_w2", "mean_gap", "shape_gap", "trace"]
KEYS = ["fold", "source", "target", "speaker", "reference", "method", "strength"]


def run(pilot=False):
    d, X = panel()
    groups = sorted(d.l1.unique())
    fit, n_enrol, n_eval = (20, 4, 12) if pilot else (C["fit"], C["enrol"], C["test"])
    end = fit + n_enrol + n_eval
    assert end <= C["fit"] if pilot else end == 87
    path = ROOT / "pilot" if pilot else Path("results/tables")
    out = defaultdict(list)
    trials = []
    boot = []
    all_pred = []
    txt = d.drop_duplicates("prompt").sort_values("prompt").transcript[:end]
    text = HashingVectorizer(
        analyzer="char", ngram_range=(2, 4), alternate_sign=False, n_features=2**18
    ).transform(txt)
    cost = np.maximum(0, 1 - (text @ text.T).toarray())
    for fold in range(1 if pilot else 4):
        held = d.fold.eq(fold)
        fitrows = (~held) & (d.prompt < fit)
        queries = held & d.prompt.between(fit + n_enrol, end - 1)
        enroll = d.prompt.between(fit, fit + n_enrol - 1)
        split = d[["speaker", "l1", "gender", "utterance", "prompt"]].copy()
        split["outer"] = fold
        split["role"] = np.select(
            [
                fitrows,
                queries,
                enroll & held,
                enroll & ~held & (d.gender == d[held].gender.iloc[0]),
            ],
            ["fit", "query", "enrollment", "foil"],
            default="unused",
        )
        out["partitions.csv.gz"].append(split)
        assert set(d[fitrows].speaker).isdisjoint(d[queries].speaker)
        assert set(d[fitrows].prompt).isdisjoint(d[queries | enroll].prompt)
        pca = PCA(C["dimensions"], svd_solver="full").fit(X[fitrows])
        z = pca.transform(X) / np.sqrt(pca.explained_variance_.mean())
        clf = LogisticRegression(C=1, max_iter=2000).fit(z[fitrows], d[fitrows].l1)
        assert list(clf.classes_) == groups and clf.n_iter_.max() < 2000
        pred = clf.predict(z[queries])
        orig = d.loc[queries, ["fold", "l1", "speaker", "prompt"]].copy()
        orig["prediction"] = pred
        all_pred.append(orig)
        out["validation.csv"].append(
            [
                fold,
                pca.explained_variance_ratio_.sum(),
                (pred == orig.l1).mean(),
                len(pred),
            ]
        )

        def rows(mask, g):
            return d[mask & d.l1.eq(g)].sort_values(["fold", "prompt"])

        train = [rows(fitrows, g) for g in groups]
        test = [rows(queries, g) for g in groups]
        arrays = [z[t.index] for t in train]
        geometry(out, fold, groups, arrays, fit)
        centers = np.stack([z[rows(enroll & held, g).index].mean(0) for g in groups])
        for i, j in permutations(range(len(groups)), 2):
            if pilot and (i, j) != (0, 1):
                continue
            a, b = arrays[i], arrays[j]
            u, v = test[i], test[j]
            assert np.array_equal(u.prompt, v.prompt)
            x, target = z[u.index], z[v.index]
            src, ref = u.speaker.iloc[0], v.speaker.iloc[0]
            base = [fold, groups[i], groups[j], src, ref]
            foil = rows(enroll & ~held & (d.gender == u.gender.iloc[0]), groups[i])
            assert len(foil) == n_enrol and foil.speaker.nunique() == 1
            gallery = np.roll(centers, -i, axis=0)
            result, audit, plans = maps(
                a,
                b,
                x,
                cost[np.ix_(train[i].prompt, train[j].prompt)],
                cost[np.ix_(u.prompt, train[j].prompt)],
                C,
            )
            out["solvers.csv"].extend([dict(zip(KEYS, base), **r) for r in audit])
            example = fold == 0 and base[1:3] == C["example"]
            if example:
                for g, t in zip(groups, train):
                    for idx, r in t.iterrows():
                        out["projection.csv"].append(
                            [g, r.speaker, r.prompt, *z[idx, :2]]
                        )
                for name, p in plans.items():
                    if "=" in name:
                        continue
                    for k, h in np.ndindex(p.shape):
                        out["plans.csv.gz"].append(
                            [name, k // fit, k % fit, h // fit, h % fit, p[k, h]]
                        )
            for name, y in result.items():
                check = "=" in name
                if not check:
                    boot.append(np.stack([x, target, y]))
                    if example:
                        for prompt, xi, ti, yi in zip(u.prompt, x, target, y):
                            out["example.csv"].append(
                                [name, prompt, *xi[:2], *ti[:2], *yi[:2]]
                            )
                for lam in [1] if check else C["lambdas"]:
                    mapped = x + lam * (y - x)
                    q, cloud = score(
                        mapped, x, target, clf, j, gallery, z[foil.index].mean(0)
                    )
                    assert np.isfinite(q).all() and np.isfinite(cloud).all()
                    key = base + [name, lam]
                    out["directions.csv.gz"].append([*key, *q.mean(0), *cloud])
                    if not check:
                        trials.append(
                            pd.DataFrame(
                                dict(zip(KEYS, key))
                                | {"prompt": u.prompt.to_numpy()}
                                | dict(zip(MEASURES, q.T))
                            )
                        )
        print("Finished fold", fold, flush=True)
    pred = pd.concat(all_pred)
    write(path, "predictions.csv", pred)
    # Permute speaker blocks within sex-matched folds, conditional on fixed OOF scores.
    rng = np.random.default_rng(C["seed"])
    null = np.zeros(9999)
    for _, block in pred.groupby("fold"):
        labels = np.argsort(rng.random((len(null), 6)), axis=1)
        confusion = (
            pd.crosstab(block.l1, block.prediction)
            .reindex(index=groups, columns=groups, fill_value=0)
            .to_numpy()
        )
        null += confusion[np.arange(6), labels].sum(1)
    observed = (pred.l1 == pred.prediction).sum()
    print(
        "L1 accuracy",
        observed / len(pred),
        "conditional shuffled-label tail",
        (1 + (null >= observed).sum()) / (len(null) + 1),
    )
    write(
        path,
        "label_check.csv",
        pd.DataFrame(
            {
                "accuracy": [observed / len(pred)],
                "shuffled_mean": [null.mean() / len(pred)],
                "tail": [(1 + (null >= observed).sum()) / (len(null) + 1)],
            }
        ),
    )
    titles = {
        "variance.csv": "fold l1 speaker prompt l1_prompt residual",
        "geometry.csv": "fold source target w2 mean_sq shape_sq epsilon divergence iterations error between matched",
        "groups.csv": "fold l1 rank condition within text_change speaker_change both_change",
        "moments.csv": "fold l1 index centroid eigenvalue ridge_eigenvalue "
        + " ".join("cov" + str(k + 1) for k in range(C["dimensions"])),
        "validation.csv": "fold explained accuracy count",
        "projection.csv": "l1 speaker prompt pc1 pc2",
        "plans.csv.gz": "method source_block source_prompt target_block target_prompt mass",
        "example.csv": "method prompt x1 x2 t1 t2 y1 y2",
    }
    for name, records in out.items():
        cols = (
            KEYS + MEASURES + CLOUD
            if name == "directions.csv.gz"
            else titles[name].split()
            if name in titles
            else None
        )
        df = (
            pd.concat(records)
            if name == "partitions.csv.gz"
            else pd.DataFrame(records, columns=cols)
        )
        write(path, name, df)
    write(path, "trials.csv.gz", pd.concat(trials))
    np.save(ROOT / ("pilot.npy" if pilot else "bootstrap.npy"), np.array(boot))
    print("Paths", len(boot), "observations", len(trials) * n_eval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    run(parser.parse_args().pilot)
