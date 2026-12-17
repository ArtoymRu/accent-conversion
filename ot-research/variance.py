"""VP-01. Refit the original baselines and only the locked variance controls."""

import json
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import entr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from panel import ROOT, C, panel
from study import CLOUD, KEYS, MEASURES, score, write
from transport import gaussian, maps, stats

V = json.loads(Path("variance.json").read_text())
BASE = ["Identity", "Centroid", "Gaussian", "Entropic"]
CORRECTIONS = ["Covariance"] + [f"Residual {a:g}" for a in V["alphas"]]
METHODS = BASE + CORRECTIONS + ["Shrinkage"]
OLD = Path("results/tables")
OUT = Path("results/variance/tables")
CACHE = ROOT / "vp01.npz"
ALL = MEASURES + CLOUD + ["effective_rank"]


def rank_of(cov):
    """Exponential Shannon entropy of raw eigenvalue shares, with no ridge."""
    w = np.linalg.eigvalsh(cov).clip(min=0)
    assert (w.sum(-1) > 0).all()
    return np.exp(entr(w / w.sum(-1, keepdims=True)).sum(-1))


def residual(x, b, ms, mb, alpha):
    return b + alpha * ((x - ms) - (b - mb))


def endpoints(a, b, x):
    """a, b are the two training clouds. x contains unseen source queries only."""
    settings = {**C, "beta": [], "ridge_check": [], "epsilon_check": []}
    # Zero text costs, no text variants. The original solver fits its plan on a,b only.
    edits, audit, plans = maps(
        a, b, x, np.zeros((len(a), len(b))), np.zeros((len(x), len(b))), settings
    )
    assert list(edits) == BASE
    plan = plans["Entropic"]
    weights = plan * len(a)
    train_bary = weights @ b
    ms, S = stats(a, 0)
    mt, T = stats(b, 0)
    mb, H = stats(train_bary, 0)
    ridge = C["ridge"] * np.eye(a.shape[1])
    A = gaussian(H + ridge, T + ridge)
    err = np.max(abs(A @ (H + ridge) @ A.T - (T + ridge)))
    scale = np.sqrt(np.trace(H) / np.trace(S))
    # Check total covariance in population units using conditional second moments.
    centered = b[None, :, :] - train_bary[:, None, :]
    conditional = np.einsum("ij,ijk,ijl->kl", plan, centered, centered)
    # Measure the identity under the actual numerical coupling. The uniform
    # target discrepancy is separate, since the column tolerance is nonzero.
    target_cov = ((b - mb).T * plan.sum(0)) @ (b - mb)
    total_err = abs(target_cov - H * (len(a) - 1) / len(a) - conditional).max()
    bary = edits["Entropic"]
    edits["Covariance"] = mt + (bary - mb) @ A
    for alpha in V["alphas"]:
        edits[f"Residual {alpha:g}"] = residual(x, bary, ms, mb, alpha)
    edits["Shrinkage"] = mt + scale * (x - ms)
    info = {
        "epsilon": audit[1]["epsilon"],
        "iterations": audit[1]["iterations"],
        "marginal_error": audit[1]["error"],
        "source_trace": np.trace(S),
        "target_trace": np.trace(T),
        "bary_trace": np.trace(H),
        "corrected_trace": np.trace(A @ H @ A.T),
        "shrinkage_trace": np.trace(scale**2 * S),
        "conditional_trace_population": np.trace(conditional),
        "scale": scale,
        "raw_bary_condition": np.linalg.cond(H),
        "ridge_bary_condition": np.linalg.cond(H + ridge),
        "ridge_target_condition": np.linalg.cond(T + ridge),
        "correction_condition": np.linalg.cond(A),
        "max_stretch": np.linalg.eigvalsh(A).max(),
        "regularized_error": err,
        "total_cov_error": total_err,
        "target_cov_error": abs(target_cov - T * (len(b) - 1) / len(b)).max(),
        "mean_error": np.max(abs(mb - mt)),
        "symmetry_error": np.max(abs(A - A.T)),
    }
    assert (
        max(err, total_err, info["mean_error"], info["symmetry_error"]) < V["tolerance"]
    )
    assert np.linalg.eigvalsh(A).min() > 0 and np.isclose(
        info["shrinkage_trace"], info["bary_trace"]
    )
    assert (
        np.isfinite(list(info.values())).all()
        and np.isfinite(list(edits.values())).all()
    )
    assert list(edits) == METHODS
    return edits, info


def deletions(a, b, sa, sb):
    """Remove one training speaker at a time, keeping the original PCA fixed."""
    delta = b.mean(0) - a.mean(0)
    length = np.linalg.norm(delta)
    for side, labels in [("source", sa), ("target", sb)]:
        for person in np.unique(labels):
            short = b[sb != person].mean(0) - a[sa != person].mean(0)
            norm = np.linalg.norm(short)
            cosine = np.clip(delta @ short / (length * norm), -1, 1)
            yield [
                side,
                person,
                length,
                norm,
                norm / length,
                cosine,
                np.degrees(np.arccos(cosine)),
            ]


def folds():
    """Use the frozen partition as a key, never import centroids, transforms or statistics."""
    d, X = panel()
    archive = pd.read_csv(OLD / "partitions.csv.gz")
    cols = ["speaker", "l1", "gender", "utterance", "prompt"]
    for f in range(4):
        rows = archive[archive.outer == f].reset_index(drop=True)
        pd.testing.assert_frame_equal(d[cols].reset_index(drop=True), rows[cols])
        fit = rows.role == "fit"
        test = rows.role == "query"
        assert fit.equals((d.fold != f) & (d.prompt < C["fit"]))
        assert test.equals((d.fold == f) & (d.prompt >= C["fit"] + C["enrol"]))
        assert set(d[fit].speaker).isdisjoint(d[test].speaker)
        assert set(d[fit].prompt).isdisjoint(d[test].prompt)
        assert set(d[rows.role.isin(["foil", "enrollment"])].prompt) == set(
            range(48, 55)
        )
        pca = PCA(C["dimensions"], svd_solver="full").fit(X[fit])
        z = pca.transform(X) / np.sqrt(pca.explained_variance_.mean())
        clf = LogisticRegression(C=1, max_iter=2000).fit(z[fit], d[fit].l1)
        assert clf.n_iter_.max() < 2000

        def groups(role, rows=rows, clf=clf):
            return [
                d[rows.role.eq(role) & d.l1.eq(g)].sort_values(["fold", "prompt"])
                for g in clf.classes_
            ]

        train = groups("fit")
        query = groups("query")
        centers = np.array([z[t.index].mean(0) for t in groups("enrollment")])
        foils = np.array([z[t.index].mean(0) for t in groups("foil")])
        for i, j in permutations(range(len(train)), 2):
            u, v = query[i], query[j]
            assert np.array_equal(u.prompt, v.prompt)
            key = [
                f,
                clf.classes_[i],
                clf.classes_[j],
                u.speaker.iloc[0],
                v.speaker.iloc[0],
            ]
            yield (
                key,
                z[train[i].index],
                z[train[j].index],
                train[i].speaker.to_numpy(),
                train[j].speaker.to_numpy(),
                z[u.index],
                z[v.index],
                (clf, j, np.roll(centers, -i, axis=0), foils[i]),
            )


def check_baselines(df, which, cols):
    old = pd.read_csv(OLD / (which + ".csv.gz"))
    keys = KEYS + (["prompt"] if which == "trials" else [])

    def block(frame):
        return frame[frame.method.isin(BASE)].set_index(keys).sort_index()[cols]

    observed, reference = block(df), block(old)
    assert observed.index.equals(reference.index) and observed.index.is_unique
    error = (observed - reference).abs().to_numpy().max()
    print(
        which,
        len(reference),
        "original baseline rows, maximum absolute discrepancy",
        error,
        flush=True,
    )
    assert error < V["tolerance"]


def main():
    diag, stability, example, keys, paths, scores, directions = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for base, a, b, sa, sb, x, t, args in folds():
        edits, info = endpoints(a, b, x)
        keys.append(base)
        diag.append(dict(zip(KEYS[:5], base)) | info)
        stability.extend([*base, *r] for r in deletions(a, b, sa, sb))
        paths.append([x, t, *edits.values()])
        if base[0] == 0 and base[1:3] == C["example"]:
            for name in [
                "Identity",
                "Entropic",
                "Covariance",
                f"Residual {V['pca_example_alpha']:g}",
            ]:
                for prompt, (y, ref) in enumerate(
                    zip(edits[name], t), start=C["fit"] + C["enrol"]
                ):
                    example.append([name, prompt, *y[:2], *ref[:2]])
        for name, end in edits.items():
            for lam in C["lambdas"]:
                y = x + lam * (end - x)
                q, cloud = score(y, x, t, *args)
                scores.append(q)
                directions.append(
                    [*base, name, lam, *q.mean(0), *cloud, rank_of(stats(y, 0)[1])]
                )
        if len(keys) % 30 == 0:
            print(len(keys), "directions", flush=True)
    directions = pd.DataFrame(directions, columns=KEYS + ALL)
    q = np.array(scores)
    assert np.isfinite(q).all() and np.isfinite(directions[ALL]).all().all()
    trials = (
        directions[KEYS].loc[directions.index.repeat(C["test"])].reset_index(drop=True)
    )
    trials["prompt"] = np.tile(np.arange(55, 87), len(directions))
    trials[MEASURES] = q.reshape(-1, len(MEASURES))
    check_baselines(directions, "directions", MEASURES + CLOUD)
    check_baselines(trials, "trials", MEASURES)
    write(OUT, "directions.csv.gz", directions)
    write(OUT, "new_trials.csv.gz", trials[~trials.method.isin(BASE)])
    write(OUT, "fit.csv", pd.DataFrame(diag))
    write(
        OUT,
        "centroid_stability.csv",
        pd.DataFrame(
            stability,
            columns=KEYS[:5]
            + [
                "side",
                "omitted",
                "full_length",
                "reduced_length",
                "ratio",
                "cosine",
                "degrees",
            ],
        ),
    )
    write(
        OUT,
        "projection.csv",
        pd.DataFrame(
            example, columns=["method", "prompt", "pc1", "pc2", "target1", "target2"]
        ),
    )
    np.savez(
        CACHE,
        paths=np.array(paths),
        scores=q.reshape(len(keys), len(METHODS), len(C["lambdas"]), C["test"], -1),
        keys=np.array(keys),
    )
    print("All folds complete", len(trials), "query scores", flush=True)


if __name__ == "__main__":
    main()
