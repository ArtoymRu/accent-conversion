"""First crossings, uncertainty, and the locked VP-01 decision table."""

import numpy as np
import pandas as pd

from panel import C
from study import write
from summarize import interval
from variance import CORRECTIONS, METHODS, OUT, V
from variance_bootstrap import DRAWS, METRICS


def crossing(samples, metric, fraction):
    """Exclude identity. Return first interpolated crossing in every supported draw."""
    values = samples[:, 1:]
    j = METRICS.index(metric)
    sign = -1 if metric == "target_w2" else 1
    gains = sign * (values[:, :, :, j] - values[:, :, :1, j])
    peaks = gains.max(2)
    shared = peaks.min(1)
    valid = shared > 1e-10
    goals = values[:, 0, 0, j] + sign * fraction * shared
    if not valid[0]:
        return peaks, goals, valid, None
    g = gains[valid]
    threshold = shared[valid, None] * fraction
    step = (g >= threshold[:, :, None]).argmax(2)
    assert (step > 0).all()
    r, i = np.indices(step.shape)
    a = g[r, i, step - 1]
    w = (threshold - a) / (g[r, i, step] - a)
    assert np.all((w >= 0) & (w <= 1))
    y = values[valid]
    interp = y[r, i, step - 1] * (1 - w[:, :, None]) + y[r, i, step] * w[:, :, None]
    assert np.allclose(interp[:, :, j], goals[valid, None])
    grid = np.asarray(C["lambdas"])
    strength = (1 - w) * grid[step - 1] + w * grid[step]
    return peaks, goals, valid, np.concatenate([interp, strength[:, :, None]], axis=2)


def assess(frame, supported):
    if not supported:
        return pd.DataFrame(), "INCONCLUSIVE"
    index = frame.set_index(["comparison", "method", "relative_to", "metric"])
    rows = []
    for name in CORRECTIONS:

        def contrast(axis, col, base="Entropic", candidate=name):
            return index.loc[(axis, candidate, base, col)]

        hit = contrast("primary", "hit")
        align = contrast("probability", "target_w2")
        same = contrast("primary", "within_l1")
        enough = hit.estimate >= V["retrieval_gain"] and hit.low > 0
        aligned = align.high <= V["w2_tolerance"]
        safe = same.high >= 0
        misses = []
        if hit.high < V["retrieval_gain"]:
            misses.append("retrieval")
        if align.low > V["w2_tolerance"]:
            misses.append("W2")
        if not safe:
            misses.append("same-L1")
        advantages = []
        for other in ["Centroid", "Shrinkage"]:
            text = contrast("primary", "hit", other)
            w = contrast("probability", "target_w2", other)
            probe_text = contrast("probability", "hit", other)
            advantages.append(
                text.low > 0
                or (w.high < 0 and probe_text.estimate >= 0 and probe_text.high >= 0)
            )
            if text.high < 0 and (probe_text.high < 0 or w.low > 0):
                misses.append(other)
        passed = enough and aligned and safe and all(advantages)
        rows.append(
            [name, enough, aligned, safe, *advantages, passed, "|".join(misses)]
        )
    gates = pd.DataFrame(
        rows,
        columns=["method", "retrieval", "alignment", "same_l1", "vs_centroid", "vs_shrinkage", "passes", "clear_misses"],
    )
    decision = (
        "GO"
        if gates.passes.any()
        else ("NO-GO" if gates.clear_misses.ne("").all() else "INCONCLUSIVE")
    )
    return gates, decision


def comparisons(label, y, names, columns):
    for i, name in enumerate(names):
        for base in ["absolute", "Entropic", "Centroid", "Shrinkage"]:
            if base == name:
                continue
            z = y[:, i] if base == "absolute" else y[:, i] - y[:, names.index(base)]
            for j, col in enumerate(columns):
                yield [label, name, base, col, len(z) - 1, *interval(z[:, j])]


def main():
    s = np.load(DRAWS)
    assert s.shape == (C["draws"] + 1, len(METHODS), len(C["lambdas"]), len(METRICS))
    curves = []
    for i, name in enumerate(METHODS):
        for h, lam in enumerate(C["lambdas"]):
            row = {"method": name, "strength": lam}
            for j, metric in enumerate(METRICS):
                row.update(
                    zip(
                        [metric, metric + "_low", metric + "_high"],
                        interval(s[:, i, h, j]),
                    )
                )
            curves.append(row)
    write(OUT, "curves.csv", pd.DataFrame(curves))
    support = []
    contrasts = []
    supported = True
    for label, axis, fraction in [
        ("primary", "target_w2", V["primary_fraction"]),
        ("half_w2", "target_w2", V["reference_fraction"]),
        ("probability", "probability", V["reference_fraction"]),
    ]:
        peaks, goals, valid, y = crossing(s, axis, fraction)
        count = int(valid[1:].sum())
        supported &= valid[0] and count >= V["min_support"] * C["draws"]
        start = s[0, 0, 0, METRICS.index(axis)]
        sign = -1 if axis == "target_w2" else 1
        for name, peak in zip(METHODS[1:] + ["Common"], [*peaks[0], peaks[0].min()]):
            support.append(
                [
                    label,
                    axis,
                    name,
                    start,
                    peak,
                    start + sign * peak,
                    fraction,
                    goals[0],
                    count,
                ]
            )
        if y is not None and count > 0:
            contrasts.extend(comparisons(label, y, METHODS[1:], METRICS + ["strength"]))
    for h, label in [(5, "midpoint"), (10, "endpoint")]:
        contrasts.extend(comparisons(label, s[:, :, h], METHODS, METRICS))
    tab = pd.DataFrame(
        contrasts,
        columns=["comparison", "method", "relative_to", "metric", "draws", "estimate", "low", "high"],
    )
    write(OUT, "contrasts.csv", tab)
    write(
        OUT,
        "support.csv",
        pd.DataFrame(
            support,
            columns=["comparison", "axis", "method", "start", "peak_gain", "limit", "fraction", "match", "valid_draws"],
        ),
    )
    checks, decision = assess(tab, supported)
    write(OUT, "criteria.csv", checks)
    print(checks.to_string(index=False))
    print("VP-01", decision)


if __name__ == "__main__":
    main()
