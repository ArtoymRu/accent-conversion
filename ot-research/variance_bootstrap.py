"""Paired speaker × prompt bootstrap, same draws as the original analysis."""

import numpy as np
import pandas as pd

from bootstrap import moments
from panel import ROOT, C
from study import MEASURES
from transport import gaps
from variance import CACHE, METHODS, OUT, rank_of

DRAWS = ROOT / "vp01_draws.npy"
METRICS = MEASURES + ["target_w2", "trace", "effective_rank"]


def weights(keys):
    rng = np.random.default_rng(C["seed"])
    speakers, index = np.unique(keys[:, 3:5], return_inverse=True)
    assert len(speakers) == 24
    sw = rng.exponential(size=(C["draws"], len(speakers)))
    dyad = sw[:, index.reshape(-1, 2)].prod(axis=-1)
    dyad /= dyad.sum(1, keepdims=True)
    n = C["test"]
    counts = rng.multinomial(n, np.full(n, 1 / n), C["draws"])
    return np.vstack([np.full(len(keys), 1 / len(keys)), dyad]), np.vstack(
        [np.ones(n), counts]
    )


def cloud(y, ref, counts):
    m, s = moments(counts, y)
    w2 = np.sqrt(sum(gaps((m, s), ref)))
    raw = s - C["ridge"] * np.eye(y.shape[1])
    return np.column_stack((w2, np.trace(raw, axis1=1, axis2=2), rank_of(raw)))


def main():
    with np.load(CACHE, allow_pickle=False) as data:
        paths, scores, keys = data["paths"], data["scores"], data["keys"]
    df = pd.read_csv(OUT / "directions.csv.gz")
    assert len(keys) == 120 and np.array_equal(
        df.iloc[:: len(C["lambdas"]) * len(METHODS), :5].astype(str), keys
    )
    assert (
        list(df.method.unique()) == METHODS
        and list(df.strength.unique()) == C["lambdas"]
    )
    dyad, counts = weights(keys)
    samples = np.zeros((len(counts), len(METHODS), len(C["lambdas"]), len(METRICS)))
    original = df[METRICS].to_numpy().reshape(len(keys), *samples.shape[1:])
    for k, (x, target, *ends) in enumerate(paths):
        ref = moments(counts, target)
        initial = cloud(x, ref, counts)
        for i, end in enumerate(ends):
            for j, lam in enumerate(C["lambdas"]):
                values = (
                    initial
                    if i == 0 or j == 0
                    else cloud(x + lam * (end - x), ref, counts)
                )
                all_scores = np.column_stack(
                    (counts @ scores[k, i, j] / C["test"], values)
                )
                assert np.allclose(
                    all_scores[0], original[k, i, j], atol=1e-9, rtol=1e-9
                )
                samples[:, i, j] += dyad[:, k, None] * all_scores
        if (k + 1) % 15 == 0:
            print("resampled", k + 1, "of 120 paths per method", flush=True)
    assert np.isfinite(samples).all() and np.allclose(samples[0], original.mean(0))
    np.save(DRAWS, samples)
    print("Verified all original-sample estimates", samples.shape)


if __name__ == "__main__":
    main()
