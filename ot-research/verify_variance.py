"""Verify published VP-01 scores, matches and figures without private artifacts."""

import numpy as np
import pandas as pd
from PIL import Image
from pypdf import PdfReader

from panel import C
from study import CLOUD, KEYS, MEASURES
from variance import BASE, METHODS, OLD, OUT, V, check_baselines
from variance_bootstrap import METRICS
from variance_summary import assess


def read(file):
    df = pd.read_csv(OUT / file, keep_default_na=False)
    assert np.isfinite(df.select_dtypes("number")).all().all()
    return df


def same(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=V["tolerance"])


def scores():
    old = pd.read_csv(OLD / "trials.csv.gz")
    q = pd.concat([old[old.method.isin(BASE)], read("new_trials.csv.gz")])
    d = read("directions.csv.gz")
    assert len(d) == 120 * len(METHODS) * 11 and len(q) == len(d) * 32
    assert not q.duplicated(KEYS + ["prompt"]).any()
    assert set(q.prompt) == set(range(55, 87))
    assert not d.duplicated(KEYS).any() and set(d.method) == set(METHODS)
    assert sorted(d.strength.unique()) == C["lambdas"]
    assert d.groupby(KEYS[:5]).size().eq(len(METHODS) * 11).all()
    check_baselines(d, "directions", MEASURES + CLOUD)
    grouped = q.groupby(KEYS)[MEASURES].mean()
    index = d.set_index(KEYS).sort_index()
    assert grouped.index.equals(index.index)
    same(grouped, index[MEASURES])
    same(d.target_w2**2, d.mean_gap**2 + d.shape_gap**2)
    same(d[d.strength == 0].groupby(KEYS[:5])[METRICS].std(), 0)
    assert d.effective_rank.between(1, C["dimensions"]).all()
    axes = ["method", "strength"]
    curves = read("curves.csv").set_index(axes).sort_index()
    macro = d.groupby(axes)[METRICS].mean()
    assert macro.index.equals(curves.index)
    same(macro, curves[METRICS])
    original = pd.read_csv(OLD / "curves.csv").set_index(axes)
    shared = original.columns.intersection(curves.columns)
    baseline = curves.loc[BASE]
    same(baseline[shared], original.loc[baseline.index, shared])
    print(
        len(q), "trials, direction means, macro curves and archived intervals verified"
    )
    return curves


def matches(curves):
    support = read("support.csv")
    c = read("contrasts.csv")
    assert c.draws.eq(C["draws"]).all() and support.valid_draws.eq(C["draws"]).all()
    assert (c.low <= c.high).all()
    observed = c.set_index(
        ["comparison", "method", "relative_to", "metric"]
    ).sort_index()
    assert observed.index.is_unique
    for label, table in support.groupby("comparison"):
        common = table[table.method == "Common"].iloc[0]
        axis = common.axis
        sign = -1 if axis == "target_w2" else 1
        gains = sign * (curves[axis] - curves.loc[("Identity", 0), axis])
        peaks = gains.groupby(level=0).max().loc[METHODS[1:]]
        same(peaks, table.set_index("method").loc[peaks.index, "peak_gain"])
        threshold = peaks.min() * common.fraction
        same(common.peak_gain, peaks.min())
        same(common.match, common.start + sign * threshold)
        for method in METHODS[1:]:
            path = curves.loc[method, METRICS].reset_index()
            g = gains.loc[method].to_numpy()
            k = np.flatnonzero(g >= threshold)[0]
            assert k > 0
            t = (threshold - g[k - 1]) / (g[k] - g[k - 1])
            expected = (1 - t) * path.iloc[k - 1] + t * path.iloc[k]
            actual = observed.loc[(label, method, "absolute"), "estimate"]
            same(expected, actual.loc[expected.index])
    for row in c[c.relative_to != "absolute"].itertuples():

        def point(name, row=row):
            return observed.at[
                (row.comparison, name, "absolute", row.metric), "estimate"
            ]

        same(row.estimate, point(row.method) - point(row.relative_to))
    gates, decision = assess(c, True)
    pd.testing.assert_frame_equal(gates, read("criteria.csv"))
    report = (OUT.parents[1] / "VARIANCE_PRESERVATION_REPORT.md").read_text()
    assert report.strip().splitlines()[-1].startswith(decision + ":")
    print("First crossings, paired differences, support and decision verified")


def diagnostics():
    f = read("fit.csv")
    assert len(f) == 120 and not f.duplicated(KEYS[:5]).any()
    assert f.filter(regex="_error$").max().max() < V["tolerance"]
    same(f.shrinkage_trace, f.bary_trace)
    same(f.scale**2 * f.source_trace, f.bary_trace)
    same(f.conditional_trace_population, (f.target_trace - f.bary_trace) * 143 / 144)
    s = read("centroid_stability.csv")
    assert (
        len(s) == 720 and s.groupby(KEYS[:5] + ["side"]).omitted.nunique().eq(3).all()
    )
    same(s.reduced_length / s.full_length, s.ratio)
    same(np.cos(np.radians(s.degrees)), s.cosine)
    p = read("projection.csv")
    assert len(p) == 128 and p.groupby("method").prompt.nunique().eq(32).all()
    same(p.groupby("prompt")[["target1", "target2"]].std(), 0)
    files = list((OUT.parent / "figures").glob("*.pdf"))
    assert len(files) == len(list((OUT.parent / "figures").glob("*.png"))) == 4
    for path in files:
        pdf = PdfReader(path)
        assert len(pdf.pages) == 1 and len(pdf.pages[0].extract_text()) > 80
        assert not list(pdf.pages[0].images)
        with Image.open(path.with_suffix(".png")) as im:
            assert im.width >= 2000
            im.verify()
    print(
        "Training diagnostics, 720 deletions, projection, four vector PDFs and PNGs verified"
    )


if __name__ == "__main__":
    diagnostics()
    matches(scores())
