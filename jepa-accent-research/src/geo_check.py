"""Independent checks of score reductions, balanced folds and decision rules."""

import numpy as np
import pandas as pd
from .geo_extract import OUT, C, load, save
from .geo_stats import KEY, summary, GRID


def get(f):
    return pd.read_csv(OUT / (f + ".csv"))


def means():
    rows = []
    for model in C["models"]:
        d, x = load(model)
        mu = np.stack([a[:13].mean(1, dtype=np.float64) for a in x])
        for r in d.itertuples():
            tr = (d.speaker != r.speaker) & (d.utterance != r.utterance)
            a = mu[tr].transpose(1, 0, 2)
            a -= a.mean(1, keepdims=True)
            p = np.maximum(np.linalg.eigvalsh(a @ a.transpose(0, 2, 1))[:, ::-1], 0)
            p /= p.sum(1, keepdims=True)
            for l, v in enumerate(p):
                rank = np.exp(-v @ np.log(np.maximum(v, 1e-30)))
                rows.append([model, r.speaker, r.utterance, l, rank, *v])
    save(
        pd.DataFrame(rows, columns=["model", *KEY, "layer", "rank", *range(1, 34)]),
        "mean_covariance",
    )


def checks():
    meta = pd.read_csv("results/dataset_manifest.csv").merge(GRID[KEY + ["l1", "fold"]])
    assert (
        len(meta) == 48
        and meta.groupby("fold").gender.nunique().max() == 1
        and meta.groupby("utterance").transcript.nunique().max() == 1
    )
    d = get("readouts")
    s = d.query("task=='speaker'")
    p = get("verification_pairs")
    assert len(p) == len(s) * 3 and (p.utterance != p.enrollment).all()
    assert len(d) == 48 * 4 * 2 * 2 * (4 + 6 + 6)
    other = p[sorted(GRID.speaker.unique())].to_numpy()
    assert (np.isfinite(other).sum(1) == 6).all()
    genuine = p.genuine.to_numpy()[:, None]
    scores = ((other < genuine).sum(1) + 0.5 * ((other == genuine).sum(1) - 1)) / 5
    assert np.allclose(scores, p.score)
    keys = ["model", "mode", "layer", "component", *KEY]
    np.testing.assert_allclose(
        p.groupby(keys).score.mean(), s.set_index(keys).score.sort_index()
    )
    a = d.query("task=='phone'")
    assert np.allclose(a.score, a.correct / a.n) and (a.correct <= a.n - a.unseen).all()
    l = d.query("task=='l1'").merge(GRID[KEY + ["l1"]])
    assert np.array_equal(l.predicted == l.l1, l.score)
    by = ["model", "task", "mode", "layer", "component"]
    src = get("information").query("metric=='score'").set_index(by).sort_index()
    np.testing.assert_allclose(d.groupby(by).score.mean(), src.value)
    b = get("geometry").query("mode=='full'")
    assert np.allclose(b.rho, b.G + b.U + b.X) and np.allclose(b.q, b.U / (b.U + b.W))
    for model in C["models"]:
        eig = pd.read_csv(OUT / f"spectra_{model}.csv.gz")
        assert len(eig) == 48 * 13 * 3
        v = eig.iloc[:, 6:].to_numpy()
        assert np.allclose(v.sum(1), 1)
        rank = np.exp(-(v * np.log(np.maximum(v, 1e-30))).sum(1))
        check = eig.assign(r=rank).pivot(
            index=KEY + ["layer"], columns="spectrum", values="r"
        )
        np.testing.assert_allclose(
            check[["cov", "raw", "corpus"]],
            b[b.model == model]
            .set_index(KEY + ["layer"])
            .sort_index()[["rank_cov", "rank_raw", "rank_corpus"]],
            rtol=1e-8,
        )
    print(
        "Verified grid, labels/counts, pair aggregation, L1 predictions, energy identities and ranks",
        flush=True,
    )


def gate():
    g = get("geometry_contrasts")
    i = get("information_contrasts").query("layer==12")
    z = get("information").query("layer==12 and mode=='full' and metric=='skill'")
    out = []

    def test(task, d, thr, controls):
        row = d.query("metric=='excess' and mode=='full'").iloc[0]
        sign = 1 if task == "geometry" or row.value > 0 else -1
        peers = d[(d["mode"] == "full") & d.metric.str.startswith("vs_")]
        assert len(peers) == 3
        crit = dict(
            size=sign * row.value >= thr,
            ci=min(sign * row.lo, sign * row.hi) > 0,
            peers=(sign * peers.value > 0).all(),
            controls=(sign * controls >= thr).all(),
        )
        if task != "geometry":
            vals = z[(z.task == task) & z.component.isin(["C", "D"])].pivot(
                index="model", columns="component", values="value"
            )
            crit["floor"] = (
                min(vals.loc["jepa"].max(), vals.drop("jepa").mean().max()) >= thr
            )
        out.append(
            dict(
                task=task,
                excess=row.value,
                lo=row.lo,
                hi=row.hi,
                **crit,
                passed=all(crit.values()),
            )
        )

    test(
        "geometry",
        g,
        C["geometry_min"],
        g.query("metric=='excess'")
        .set_index("mode")
        .loc[["s16", "s64", "pre", "l2", "pc", "white"], "value"],
    )
    for task in ["phone", "speaker"]:
        a = i[i.task == task]
        test(
            task,
            a[a.local == "D"],
            C["skill_min"],
            a.query("metric=='excess' and (mode=='pre' or local=='MAD')").value,
        )
    save(out, "gates")
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    checks()
    gate()
    means()
