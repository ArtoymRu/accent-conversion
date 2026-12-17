"""Check study artifacts without any private inputs."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pypdf import PdfReader

from panel import C
from study import KEYS, MEASURES


def verify():
    root = Path("results")

    def read(name):
        return pd.read_csv(root / "tables" / name)

    q = read("trials.csv.gz")
    d = read("directions.csv.gz")
    d = d[~d.method.str.contains("=")]
    assert len(q) == 24 * 5 * 32 * 6 * 11 and len(d) == 120 * 6 * 11
    assert not q.duplicated(KEYS + ["prompt"]).any()
    assert q.groupby("method").speaker.nunique().eq(24).all()
    assert (
        q.groupby(["source", "target"]).ngroups == 30 and (q.source != q.target).all()
    )
    assert sorted(q.strength.unique()) == C["lambdas"]
    assert np.isfinite(q[MEASURES]).all().all()
    assert np.allclose(
        q.groupby(KEYS)[MEASURES].mean(), d.set_index(KEYS).sort_index()[MEASURES]
    )
    starts = d[d.strength == 0].groupby(KEYS[:3])[MEASURES + ["target_w2"]].std()
    assert starts.max().max() < 1e-10
    assert d[d.method == "Identity"].displacement.eq(0).all()
    assert np.allclose(d.target_w2**2, d.mean_gap**2 + d.shape_gap**2)
    assert np.allclose(
        d[d.method == "Centroid"].trace.to_numpy().reshape(-1, 11).std(1), 0
    )
    splits = read("partitions.csv.gz")
    for f, b in splits.groupby("outer"):
        tr = b[b.role == "fit"]
        te = b[b.role == "query"]
        en = b[b.role == "enrollment"]
        assert (len(tr), len(te), len(en)) == (864, 192, 42)
        assert set(tr.speaker).isdisjoint(te.speaker) and set(en.speaker) == set(
            te.speaker
        )
        assert set(tr.utterance).isdisjoint(te.utterance) and set(
            en.utterance
        ).isdisjoint(set(tr.utterance) | set(te.utterance))
        assert (
            set(q[q.fold == f].speaker)
            == set(q[q.fold == f].reference)
            == set(te.speaker)
        )
    print("Trial means, folds, geometry and paths verified", len(q), "scores")
    g = read("geometry.csv")
    assert len(g) == 84 and g.error.max() < 1e-9 and (g.divergence >= -1e-8).all()
    s = read("solvers.csv")
    assert len(s) == 960 and s.error.max() < 1e-9 and s.residual.max() < 1e-8
    plans = read("plans.csv.gz")
    assert len(plans) == 3 * 144 * 144
    for side in ["source", "target"]:
        assert np.allclose(
            plans.groupby(["method", side + "_block", side + "_prompt"]).mass.sum(),
            1 / 144,
            atol=1e-9,
            rtol=0,
        )
    curves = read("curves.csv").set_index(["method", "strength"]).sort_index()
    assert np.allclose(
        curves[MEASURES + ["target_w2"]],
        d.groupby(["method", "strength"])[MEASURES + ["target_w2"]].mean(),
    )
    assert read("contrasts.csv").draws.eq(C["draws"]).all()
    print("Solver audits, couplings and summary curves verified")
    for md in Path(".").glob("**/*.md"):
        if md.parts[0].startswith("."):
            continue
        for url in re.findall(r"\]\(([^)]+)\)", md.read_text()):
            if not url.startswith("http"):
                assert (md.parent / url.split("#")[0]).exists(), url
    files = list((root / "figures").glob("*.pdf"))
    assert len(files) == 8
    for path in files:
        pdf = PdfReader(path)
        assert len(pdf.pages) == 1 and len(pdf.pages[0].extract_text()) > 80
        assert not list(pdf.pages[0].images)
        with Image.open(path.with_suffix(".png")) as im:
            assert im.width >= 2000
            im.verify()
    doc = PdfReader(root / "OT_REPORT.pdf")
    assert len(doc.pages) == 9 and all(len(p.extract_text()) > 700 for p in doc.pages)
    print("Checked local links, eight vector PDFs, eight PNGs and nine report pages")


if __name__ == "__main__":
    verify()
