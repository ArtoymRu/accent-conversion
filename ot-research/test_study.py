import numpy as np

from panel import C
from transport import extend, gaps, gaussian, maps, solve, square, stats, value


def test_noncommuting():
    r = np.random.default_rng(7)
    x = r.normal(size=(40, 3))
    y = x @ np.array([[3, 0, 0], [2, 1, 1], [1, 0, 1]]) + 1
    m, s = stats(x, 0.1)
    n, t = stats(y, 0.1)
    a = gaussian(s, t)
    assert np.allclose(a, a.T) and np.allclose(a @ s @ a, t)
    u, v = gaps((m, s), (n, t))
    assert np.isclose(v, np.trace((a - np.eye(3)) @ s @ (a - np.eye(3))))
    assert np.isclose(u, np.linalg.norm(m - n) ** 2)
    assert np.allclose(gaussian(t, s) @ a, np.eye(3))


def test_translation_and_debias():
    a = np.arange(8.0).reshape(4, 2)
    b = a + 2
    d = square(a, b)
    p, v, _, err = solve(d, 10.0)
    assert err < 1e-9 and np.allclose(extend(v, d, 10, b), 4 * p @ b)
    assert np.isclose(value(d, 10)[0] - value(square(a, a), 10)[0], 8)
    assert np.allclose(gaussian(stats(a, 0.1)[1], stats(b, 0.1)[1]), np.eye(2))
    z = 1 - np.eye(4)
    out, _, plans = maps(a, b, a, z, z, C)
    assert np.allclose(out["Gaussian"], out["Centroid"])
    assert np.trace(plans["Text 1"]) > np.trace(plans["Entropic"])
    for name, p in plans.items():
        assert np.allclose(out[name], 4 * p @ b)
        assert np.allclose(out[name].mean(0), b.mean(0))


def test_rectangular():
    a = np.array([[0.0, 2.0, 1.0], [1.0, 0.0, 4.0]])
    p, *_ = solve(a, 1)
    assert np.allclose(p.sum(0), 1 / 3) and np.allclose(p.sum(1), 0.5)


def test_weighted_moments():
    from bootstrap import moments

    rng = np.random.default_rng(123)
    x = rng.normal(size=(15, 4))
    counts = rng.multinomial(15, [1 / 15] * 15, 10)
    m, s = moments(counts, x)
    for i, c in enumerate(counts):
        a, b = stats(np.repeat(x, c, axis=0), C["ridge"])
        assert np.allclose(m[i], a) and np.allclose(s[i], b)


def test_first_crossing():
    from bootstrap import METRICS
    from summarize import match

    x = np.zeros((3, 2, 11, len(METRICS)))
    x[:, :, :, 0] = [0, 0.3, 0.6, 0.2, 0.1, 0, 0, 0, 0, 0, 0]
    x[:, 1, :, 0] *= 0.5
    x[-1, 0, :, 0] = 0
    got = match(x, "probability")
    assert got.shape[0] == 2
    assert np.allclose(got[:, :, 0], 0.15)
    assert np.allclose(got[:, :, -1], [0.05, 0.1])
