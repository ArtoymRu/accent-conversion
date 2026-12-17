"""Reduce the locked paths, including paired contrasts and first-crossing matches."""

import numpy as np
import pandas as pd

from bootstrap import METRICS, TABLE
from panel import ROOT, C
from study import CLOUD, KEYS, write


def interval(x):
    return [x[0], *np.quantile(x[1:], [0.025, 0.975])]


def match(x, axis):
    """Draw-wise common half-gain on the first increasing branch. No extrapolation."""
    j = METRICS.index(axis)
    sign = -1 if axis == "target_w2" else 1
    gain = sign * (x[:, :, :, j] - x[:, :, :1, j])
    level = gain.max(2).min(1) / 2
    valid = level > 1e-10
    assert valid[0]
    a, b = np.indices(gain[valid].shape[:2])
    g = gain[valid]
    h = (g >= level[valid, None, None]).argmax(2)
    w = (level[valid, None] - g[a, b, h - 1]) / (g[a, b, h] - g[a, b, h - 1])
    y = x[valid]
    result = y[a, b, h - 1] * (1 - w[:, :, None]) + y[a, b, h] * w[:, :, None]
    assert np.allclose(result[:, :, j], result[:, 0:1, j])
    return np.concatenate([result, ((h - 1 + w) / 10)[:, :, None]], axis=2)


def main():
    x = np.load(ROOT / "draws.npy")
    methods = pd.read_csv(TABLE / "draw_index.csv").method.tolist()
    assert methods[:2] == ["Identity", "Centroid"]
    d = pd.read_csv(TABLE / "directions.csv.gz")
    write(
        TABLE,
        "endpoints.csv",
        d[d.strength == 1]
        .groupby("method")[list(dict.fromkeys(METRICS + CLOUD))]
        .mean()
        .reset_index(),
    )
    d = d[d.method.isin(methods)]
    write(
        TABLE,
        "pairs.csv",
        d.groupby(["source", "target", "method", "strength"])[
            list(dict.fromkeys(METRICS + CLOUD))
        ]
        .mean()
        .reset_index(),
    )
    curves = []
    monotone = []
    for i, name in enumerate(methods):
        f = d[d.method == name]
        for h, lam in enumerate(C["lambdas"]):
            row = {"method": name, "strength": lam}
            for j, col in enumerate(METRICS):
                row.update(
                    zip([col, col + "_low", col + "_high"], interval(x[:, i, h, j]))
                )
            row.update(f[f.strength == lam][CLOUD[1:]].mean().to_dict())
            curves.append(row)
        for col, sign in [
            ("probability", 1),
            ("target_w2", -1),
            ("source_w2", 1),
            ("hit", -1),
            ("verification", -1),
            ("displacement", 1),
        ]:
            a = f.pivot(index=KEYS[:3], columns="strength", values=col).to_numpy()
            diff = sign * np.diff(a, axis=1)
            monotone.append(
                [
                    name,
                    col,
                    (diff >= -1e-9).all(1).sum(),
                    (diff.mean(0) < -1e-9).sum(),
                    (sign * (a[:, -1] - a[:, 0]) > 1e-9).sum(),
                    np.argmax(sign * a.mean(0)) / 10,
                ]
            )
    write(TABLE, "curves.csv", pd.DataFrame(curves))
    write(
        TABLE,
        "monotonicity.csv",
        pd.DataFrame(
            monotone,
            columns=["method", "metric", "monotone_paths", "macro_reversals", "signed_endpoint_improvements", "best_grid_strength"],
        ),
    )
    rows = []
    for label, y, names, cols in [
        ("endpoint", x[:, :, -1], methods, METRICS),
        ("midpoint", x[:, :, 5], methods, METRICS),
        *[
            (axis, match(x[:, 1:], axis), methods[1:], METRICS + ["strength"])
            for axis in ("probability", "target_w2")
        ],
    ]:
        for i, name in enumerate(names):
            for base in [None, "Centroid", "Identity", "Entropic"]:
                if base == name or (base and base not in names):
                    continue
                vals = y[:, i] if base is None else y[:, i] - y[:, names.index(base)]
                for j, col in enumerate(cols):
                    rows.append(
                        [
                            label,
                            name,
                            base or "absolute",
                            col,
                            len(vals) - 1,
                            *interval(vals[:, j]),
                        ]
                    )
    write(
        TABLE,
        "contrasts.csv",
        pd.DataFrame(
            rows,
            columns=["comparison", "method", "relative_to", "metric", "draws", "estimate", "low", "high"],
        ),
    )


if __name__ == "__main__":
    main()
