"""Full-space endpoint maps in the coordinates delivered by the speaker encoder."""
import numpy as np
from scipy.special import logsumexp, softmax
from scipy.spatial.distance import cdist

from common import C


def root(a):
    w, v = np.linalg.eigh((a + a.T) / 2)
    assert w.min() > 0
    return (v * np.sqrt(w)) @ v.T


def trace(x):
    return x.var(axis=0, ddof=1).sum()


def fit(x, y):
    """Fit on balanced training observations only. Return callable endpoints and diagnostics."""
    ms, mt = x.mean(0), y.mean(0)
    ridge = C["ridge_trace_fraction"] * (trace(x) + trace(y)) / 2
    eye = np.eye(x.shape[1])
    s = np.cov(x.T) + ridge * eye
    t = np.cov(y.T) + ridge * eye
    h = root(s)
    inv = np.linalg.inv(h)
    a = inv @ root(h @ t @ h) @ inv
    residual = np.max(abs(a @ s @ a.T - t))
    assert residual < 1e-9

    cost = cdist(x, y, "sqeuclidean")
    eps = C["epsilon_median_fraction"] * np.median(cost)
    k = -cost / eps
    v = np.zeros(len(y))
    for iteration in range(1, 10001):
        u = -np.log(len(x)) - logsumexp(k + v, axis=1)
        v = -np.log(len(y)) - logsumexp(k + u[:, None], axis=0)
        plan = np.exp(k + u[:, None] + v)
        gap = max(abs(plan.sum(1) - 1/len(x)).max(), abs(plan.sum(0) - 1/len(y)).max())
        if gap < C["marginal_tolerance"]:
            break
    else:
        raise ArithmeticError("Sinkhorn failed to converge")

    def bary(z):
        return softmax(v - cdist(z, y, "sqeuclidean")/eps, axis=1) @ y

    b = bary(x)
    scale = np.sqrt(trace(b)/trace(x))
    endpoints = {
        "identity": lambda z: z,
        "centroid": lambda z: z + (mt - ms),
        "gaussian": lambda z: mt + (z - ms) @ a.T,
        "entropic": bary,
        "shrinkage": lambda z: mt + scale * (z - ms),
    }
    diagnostics = dict(ridge=ridge, covariance_error=residual, epsilon=eps, iterations=iteration,
                       marginal_error=gap, train_source_trace=trace(x), train_target_trace=trace(y),
                       train_bary_trace=trace(b), train_shrink_trace=trace(endpoints["shrinkage"](x)),
                       mean_error=np.max(abs(b.mean(0) - mt)), scale=scale)
    return endpoints, diagnostics


def paths(endpoints, z):
    yield "identity", 0, endpoints["identity"](z)
    for name, f in endpoints.items():
        if name != "identity":
            endpoint = f(z)
            for strength in C["strengths"]:
                if strength:
                    yield name, strength, (1-strength)*z + strength*endpoint


def describe(x, original, target):
    """Unregularized empirical moments. Nuclear norm avoids a singular 512-D square root."""
    f = (x - x.mean(0)) / np.sqrt(len(x)-1)
    g = (target - target.mean(0)) / np.sqrt(len(target)-1)
    w = np.linalg.svd(f, compute_uv=False)**2
    p = w[w > 0] / w.sum()
    rank = np.exp(-p @ np.log(p))
    cross = np.linalg.svd(f @ g.T, compute_uv=False).sum()
    shape2 = max(0, trace(x) + trace(target) - 2*cross)
    gap = np.linalg.norm(x.mean(0) - target.mean(0))
    return dict(trace=trace(x), effective_rank=rank, mean_norm=np.linalg.norm(x, axis=1).mean(),
                displacement=np.linalg.norm(x-original, axis=1).mean(), mean_gap=gap,
                shape_gap=np.sqrt(shape2), w2=np.sqrt(gap**2 + shape2))
