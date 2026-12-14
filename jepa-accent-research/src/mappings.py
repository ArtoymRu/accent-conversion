"""Inductive Gaussian and entropic transport. Units are train-scaled PCA scores."""

import sys
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import softmax
from sklearn.preprocessing import normalize
from .real import CFG, MODELS
from .study import folds, load, paths, layer_ids
from .transport import gaussian_map


def entropic(a, b, u):
    cost = cdist(a, b, "sqeuclidean")
    eps = CFG["epsilon_fraction"] * np.median(cost)
    if eps <= 0:
        raise ValueError("Degenerate transport cost")
    # Uniform marginals. Row shifts cancel after normalizing each Gibbs row.
    kernel = np.exp(-(cost - cost.min(1, keepdims=True)) / eps)
    v = np.ones(len(b))
    for i in range(1000):
        weight = 1 / (len(a) * (kernel @ v))
        v = 1 / (len(b) * (kernel.T @ weight))
        err = np.max(abs(weight * (kernel @ v) - 1 / len(a)))
        if err < 1e-9:
            break
    dual = np.log(v)
    if not np.isfinite(dual).all():
        dual = np.zeros(len(b))
    if not np.isfinite(err) or err >= 1e-9:
        # Small disconnected-looking clusters can stall scaling. Solve the
        # same uniform-marginal dual in log coordinates, fixing one gauge.
        from scipy.special import logsumexp

        log_kernel = -cost / eps
        dual -= dual[-1]
        for _ in range(100):
            logits = log_kernel + dual
            p = softmax(logits, axis=1)
            residual = p.mean(0) - 1 / len(b)
            err = np.abs(residual).max()
            if err < 1e-9:
                break
            hess = np.diag(p.mean(0)) - p.T @ p / len(a)
            step = np.linalg.lstsq(hess[:-1, :-1], residual[:-1], rcond=1e-13)[0]
            scale = 1.0
            obj = logsumexp(logits, axis=1).mean() - dual.mean()
            while scale > 1e-10:
                candidate = dual.copy()
                candidate[:-1] -= scale * step
                loss = (
                    logsumexp(log_kernel + candidate, axis=1).mean() - candidate.mean()
                )
                if loss <= obj + 1e-14:
                    break
                scale *= 0.5
            dual = candidate
        if not np.isfinite(err) or err >= 1e-9:
            raise ValueError("Entropic dual marginal error", err)
    probs = softmax(dual - cdist(u, b, "sqeuclidean") / eps, axis=1)
    return probs @ b, eps, err


def maps(a, b, u):
    source = a.mean(0)
    target = b.mean(0)
    shift = target - source
    M = gaussian_map(a, b, CFG["ridge"])
    ot = (u - source) @ M + target
    diff = M - np.eye(len(M))
    reg = np.cov(a.T) + CFG["ridge"] * np.eye(len(M))
    w2 = np.sqrt(shift @ shift + np.trace(diff @ reg @ diff))
    bary, eps, error = entropic(a, b, u)
    return (
        {"Identity": u, "Centroid": u + shift, "Gaussian OT": ot, "Entropic OT": bary},
        w2,
        eps,
        error,
    )


def scores(x, u, v, bandwidth, ref_d):
    d = cdist(x, v)
    self_d = cdist(x, x)

    def k(dist):
        return np.exp(-(dist**2) / (2 * bandwidth**2)).mean()

    ranks = 1 + (d < np.diag(d)[:, None]).sum(1)
    second = np.arange(len(u)) >= len(u) // 2
    enrollment = np.where(second[:, None], u[~second].mean(0), u[second].mean(0))
    return dict(
        energy=2 * d.mean() - self_d.mean() - ref_d.mean(),
        mmd2=k(self_d) + k(ref_d) - 2 * k(d),
        retrieval=(ranks == 1).mean(),
        mrr=(1 / ranks).mean(),
        paired_rmse=np.mean((x - v) ** 2) ** 0.5,
        displacement=np.mean((x - u) ** 2) ** 0.5,
        source_cosine=(normalize(enrollment) * normalize(x)).sum(1).mean(),
    )


def experiment(stage, key):
    df, X = load(key, stage)
    names = df.l1.unique()
    labels = df.language.to_numpy()
    out = paths(stage)
    records = []
    geometry = []
    for layer in layer_ids(stage, key):
        for f, tr, te, z, clf in folds(df, X, layer):
            for i, j in np.ndindex(len(names), len(names)):
                if i == j:
                    continue
                a, b = [z[tr & (labels == k)] for k in (i, j)]
                u, v = [z[te & (labels == k)] for k in (i, j)]
                methods, w2, eps, err = maps(a, b, u)
                base = dict(
                    model=key, layer=layer, fold=f, source=names[i], target=names[j]
                )
                geometry.append(
                    dict(**base, w2_reg=w2, epsilon=eps, marginal_error=err)
                )
                bw = (eps / CFG["epsilon_fraction"]) ** 0.5
                ref = cdist(v, v)
                cases = [
                    (m, t, u + t * (y - u))
                    for m, y in methods.items()
                    for t in ([0.0] if m == "Identity" else CFG["strengths"])
                ]
                predictions = clf.predict(np.vstack([x for _, _, x in cases])).reshape(
                    len(cases), -1
                )
                for (method, t, mapped), pred in zip(cases, predictions):
                    records.append(
                        dict(
                            **base,
                            method=method,
                            strength=t,
                            target_rate=np.mean(pred == j),
                            **scores(mapped, u, v, bw, ref),
                        )
                    )
    pd.DataFrame(geometry).to_csv(out / f"{key}_wasserstein.csv", index=False)
    pd.DataFrame(records).to_csv(
        out / f"{key}_pairs.csv.gz",
        index=False,
        float_format="%.9g",
        compression={"method": "gzip", "mtime": 0},
    )
    print(stage, key, len(records), "mappings", flush=True)


if __name__ == "__main__":
    for key in sys.argv[2:] or MODELS:
        experiment(sys.argv[1], key)
