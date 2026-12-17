"""Paired dyad and prompt resampling. Never uses new data for map fitting."""

from pathlib import Path

import numpy as np
import pandas as pd

from panel import ROOT, C
from study import KEYS, MEASURES, write
from transport import gaps

TABLE = Path("results/tables")
METRICS = MEASURES + ["target_w2"]


def moments(counts, x):
    """Rows of counts are multinomial multiplicities, plus original panel first."""
    n, d = x.shape
    m = counts @ x / n
    ss = counts @ (x[:, :, None] * x[:, None, :]).reshape(n, -1)
    return m, (ss.reshape(-1, d, d) - n * m[:, :, None] * m[:, None, :]) / (n - 1) + C[
        "ridge"
    ] * np.eye(d)


def bootstrap():
    d = pd.read_csv(TABLE / "directions.csv.gz")
    d = d[~d.method.str.contains("=")].reset_index(drop=True)
    q = pd.read_csv(TABLE / "trials.csv.gz")
    n = C["test"]
    assert q.iloc[::n][KEYS].reset_index(drop=True).equals(d[KEYS])
    assert np.array_equal(
        q.prompt.to_numpy().reshape(-1, n), np.tile(np.arange(87 - n, 87), (len(d), 1))
    )
    scores = q[MEASURES].to_numpy().reshape(len(d), n, -1)
    assert np.allclose(scores.mean(1), d[MEASURES])
    coords = np.load(ROOT / "bootstrap.npy", mmap_mode="r")
    methods = d.method.unique().tolist()
    paths = d[d.strength == 0].reset_index(drop=True)
    assert len(paths) == len(coords) == 120 * len(methods)
    rng = np.random.default_rng(C["seed"])
    speakers, idx = np.unique(paths[["speaker", "reference"]], return_inverse=True)
    assert len(speakers) == 24
    sw = rng.exponential(size=(C["draws"], len(speakers)))
    dyad = np.prod(sw[:, idx.reshape(-1, 2)], axis=-1)
    dyad /= dyad[:, :: len(methods)].sum(1, keepdims=True)
    dyad = np.vstack([np.full(len(paths), 1 / 120), dyad])
    counts = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), C["draws"])])
    samples = np.zeros((len(counts), len(methods), len(C["lambdas"]), len(METRICS)))
    for k, (x, target, y) in enumerate(coords):
        method = k % len(methods)
        assert methods[method] == paths.method[k]
        if method == 0:
            ref = moments(counts, target)
            base = np.sqrt(sum(gaps(moments(counts, x), ref)))
        for h, lam in enumerate(C["lambdas"]):
            row = k * len(C["lambdas"]) + h
            w = (
                base
                if method == 0 or h == 0
                else np.sqrt(sum(gaps(moments(counts, x + lam * (y - x)), ref)))
            )
            assert np.isclose(w[0], d.target_w2[row], atol=1e-9)
            res = np.column_stack((counts @ scores[row] / n, w))
            samples[:, method, h] += dyad[:, k, None] * res
        if (k + 1) % 120 == 0:
            print(k + 1, "of", len(coords), "paths resampled", flush=True)
    assert np.isfinite(samples).all()
    assert np.allclose(
        samples[0].reshape(-1, len(METRICS)),
        d.groupby(["method", "strength"], sort=False)[METRICS].mean(),
    )
    np.save(ROOT / "draws.npy", samples)
    print("Crossed draws verified against point estimates", samples.shape)
    write(TABLE, "draw_index.csv", pd.DataFrame({"method": methods}))


if __name__ == "__main__":
    bootstrap()
