import numpy as np

from transport import gaussian, stats
from variance import METHODS, C, V, deletions, endpoints, rank_of, residual


def test_corrections_and_train_only():
    rng = np.random.default_rng(22)
    a = rng.normal(size=(36, 4))
    b = rng.normal(size=(36, 4)) @ np.diag([0.4, 1, 2, 3]) + 2
    x = rng.normal(size=(6, 4))
    y, info = endpoints(a, b, a)
    assert list(y) == METHODS
    assert info["total_cov_error"] < 1e-9 and info["regularized_error"] < 1e-9
    assert info["bary_trace"] < info["target_trace"]
    assert np.isclose(np.trace(np.cov(y["Shrinkage"].T)), info["bary_trace"])
    for name, z in y.items():
        if name != "Identity":
            assert np.allclose(z.mean(0), b.mean(0))
    B = y["Entropic"]
    A = gaussian(stats(B, C["ridge"])[1], stats(b, C["ridge"])[1])
    assert np.allclose(y["Covariance"], (B - B.mean(0)) @ A + b.mean(0))
    novel, other = endpoints(a, b, x)
    together, again = endpoints(a, b, np.vstack([x, 60 * x]))
    assert info == other == again
    for name in METHODS:
        assert np.allclose(novel[name], together[name][: len(x)])
    for alpha in V["alphas"]:
        assert np.allclose(
            novel[f"Residual {alpha:g}"],
            alpha * novel["Centroid"] + (1 - alpha) * novel["Entropic"],
        )


def test_residual_endpoints_and_rank():
    x = np.array([[2.0, 0.0], [0.0, 2.0]])
    b = x / 4 + 5
    assert np.allclose(residual(x, b, x.mean(0), b.mean(0), 0), b)
    assert np.allclose(
        residual(x, b, x.mean(0), b.mean(0), 1), x - x.mean(0) + b.mean(0)
    )
    assert np.allclose(rank_of(np.array([np.eye(2), np.diag([1, 0])])), [2, 1])


def test_speaker_deletions():
    a = np.arange(6.0)[:, None]
    b = a + 10
    rows = list(deletions(a, b, np.repeat(list("abc"), 2), np.repeat(list("def"), 2)))
    assert len(rows) == 6
    assert np.allclose([r[-1] for r in rows], 0)
    assert np.allclose([r[3] for r in rows], [9, 10, 11, 11, 10, 9])


def test_bootstrap_cloud():
    from bootstrap import moments
    from transport import gaps
    from variance_bootstrap import cloud

    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(2, 32, 12))
    counts = rng.multinomial(32, np.full(32, 1 / 32), 5)
    result = cloud(x, moments(counts, y), counts)
    for row, c in zip(result, counts):
        a, b = (np.repeat(t, c, axis=0) for t in (x, y))
        w = np.sqrt(sum(gaps(stats(a, C["ridge"]), stats(b, C["ridge"]))))
        assert np.allclose(row, [w, np.trace(np.cov(a.T)), rank_of(np.cov(a.T))])


def test_common_support_first_crossing():
    from summarize import match
    from variance_bootstrap import METRICS
    from variance_summary import crossing

    z = np.zeros((4, 3, 11, len(METRICS)))
    z[:, :, :, 0] = np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.4, 0.3, 0.2, 0.1, 0])
    z[:, 2, :, 0] *= 0.5
    z[3, 2, :, 0] = 0
    z[:, :, :, METRICS.index("target_w2")] = 2 - z[:, :, :, 0]
    for axis in ["probability", "target_w2"]:
        _, _, ok, y = crossing(z, axis, 0.5)
        assert np.array_equal(ok, [True, True, True, False])
        assert np.allclose(y, match(z[:, 1:], axis))
        _, _, _, high = crossing(z, axis, 0.9)
        assert np.allclose(high[:, :, -1], [0.225, 0.45])


def test_locked_decision_cases():
    import pandas as pd

    from variance import CORRECTIONS
    from variance_summary import assess

    def case(gain, lo, hi):
        rows = []
        for name in CORRECTIONS:
            for base in ("Entropic", "Centroid", "Shrinkage"):
                for axis, col in [
                    ("primary", "hit"),
                    ("probability", "target_w2"),
                    ("primary", "within_l1"),
                    ("probability", "hit"),
                ]:
                    triple = (gain, lo, hi) if col == "hit" else (0, -0.01, 0.01)
                    rows.append([axis, name, base, col, *triple])
        return pd.DataFrame(
            rows,
            columns=["comparison", "method", "relative_to", "metric", "estimate", "low", "high"],
        )

    assert assess(case(0.04, 0.02, 0.06), True)[1] == "GO"
    assert assess(case(0.02, 0.01, 0.029), True)[1] == "NO-GO"
    assert assess(case(0.02, 0.01, 0.04), True)[1] == "INCONCLUSIVE"
    assert assess(case(0.04, 0.02, 0.06), False)[1] == "INCONCLUSIVE"
