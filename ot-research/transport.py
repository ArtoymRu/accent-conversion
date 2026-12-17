"""Uniform discrete OT and Gaussian maps. All computations use float64."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax, xlogy


def square(x, y):
    return cdist(x, y, "sqeuclidean")


def power(a, p):
    """Symmetric matrix power, following the previous src/transport.py."""
    w, v = np.linalg.eigh((a + a.T) / 2)
    if w.min() <= 0:
        raise ValueError("Covariance not positive definite")
    return (v * w**p) @ v.T


def stats(x, ridge):
    return x.mean(0), np.atleast_2d(np.cov(x.T)) + ridge * np.eye(x.shape[1])


def gaussian(a, b):
    s = power(a, 0.5)
    inv = power(a, -0.5)
    return inv @ power(s @ b @ s, 0.5) @ inv


def gaps(x, y):
    """Batched squared mean and Bures terms. Use Cholesky for similarity."""
    a, S = x
    b, T = y
    L = np.linalg.cholesky(S)
    e = np.linalg.eigvalsh(L.swapaxes(-2, -1) @ T @ L)
    assert np.all(e > 0)
    m = ((a - b) ** 2).sum(-1)
    v = np.trace(S + T, axis1=-2, axis2=-1) - 2 * np.sqrt(e).sum(-1)
    assert np.min(v) > -1e-8
    return m, np.maximum(0, v)


def solve(cost, eps):
    """Row shifts cancel in the normalized Gibbs probabilities."""
    assert eps > 0
    n, m = cost.shape
    k = np.exp((cost.min(1, keepdims=True) - cost) / eps)
    v = np.ones(m)
    for i in range(1, 5001):
        u = 1 / (n * (k @ v))
        v = 1 / (m * (k.T @ u))
        if np.max(abs(u * (k @ v) - 1 / n)) < 1e-10:
            p = softmax(np.log(v) - cost / eps, axis=1) / n
            err = max(abs(p.sum(1) - 1 / n).max(), abs(p.sum(0) - 1 / m).max())
            if err < 1e-9:
                return p, np.log(v), i, err
    # Ill-conditioned kernels can stall. Newton refinement of the same
    # column dual, last potential fixed, as in the prior src/mappings.py.
    dual = np.log(v / v[-1])
    for j in range(1, 101):
        q = softmax(dual - cost / eps, axis=1)
        residual = q.mean(0) - 1 / m
        err = np.max(abs(residual))
        if err < 1e-10:
            return q / n, dual, i + j, err
        h = np.diag(q.mean(0)) - q.T @ q / n
        step = np.linalg.lstsq(h[:-1, :-1], residual[:-1], rcond=1e-13)[0]
        dual[:-1] -= step / max(1, np.max(abs(step)) / 2)
    raise ArithmeticError("Sinkhorn did not converge")


def value(cost, eps):
    p, _, i, err = solve(cost, eps)
    return (p * cost + eps * xlogy(p, p * p.size)).sum(), i, err


def extend(dual, cost, eps, b):
    return softmax(dual - cost / eps, axis=1) @ b


def maps(a, b, x, fit_text, new_text, c):
    """Maps see no target query. fit_text and new_text are cosine costs to training texts."""
    ma, mb = a.mean(0), b.mean(0)
    result = {"Identity": x, "Centroid": x + mb - ma}
    audit = []
    plans = {}
    for r in [c["ridge"], *c["ridge_check"]]:
        S, T = stats(a, r)[1], stats(b, r)[1]
        A = gaussian(S, T)
        name = "Gaussian" if r == c["ridge"] else f"ridge={r}"
        result[name] = (x - ma) @ A + mb
        residual = np.max(abs(A @ S @ A.T - T))
        assert residual < 1e-8 and np.linalg.eigvalsh(A).min() > 0
        audit.append(
            {
                "method": name,
                "ridge": r,
                "condition": max(np.linalg.cond(S), np.linalg.cond(T)),
                "residual": residual,
            }
        )
    D, Q = square(a, b), square(x, b)
    scale = np.median(D)
    for f, beta in [(c["epsilon"], v) for v in [0, *c["beta"]]] + [
        (v, 0) for v in c["epsilon_check"]
    ]:
        name = (
            f"Text {beta:g}"
            if beta
            else ("Entropic" if f == c["epsilon"] else f"eps={f}")
        )
        eps = f * scale
        p, dual, it, err = solve(D + beta * scale * fit_text, eps)
        result[name] = extend(dual, Q + beta * scale * new_text, eps, b)
        plans[name] = p
        audit.append(
            {
                "method": name,
                "epsilon": eps,
                "beta": beta,
                "iterations": it,
                "error": err,
                "matched_mass": p[fit_text < 1e-10].sum(),
                "effective_neighbors": np.exp(-xlogy(p, len(a) * p).sum()),
            }
        )
    assert np.isfinite(list(result.values())).all()
    return result, audit, plans
