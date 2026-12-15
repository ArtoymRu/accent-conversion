"""Paired crossed bootstrap, holding observed reference pools fixed."""

import sys, json
from functools import lru_cache
import numpy as np, pandas as pd
from .inv_audio import C, R, sha, Path, panel


@lru_cache(None)
def weights(s, p):
    rng = np.random.default_rng(C["seed"])

    def resample(n):
        ids = rng.integers(n, size=(C["bootstrap"], n))
        return np.eye(n)[ids].mean(1)

    return (resample(s)[:, :, None] * resample(p)[:, None, :]).reshape(
        C["bootstrap"], -1
    )


def estimate(table, key):
    a = table.pivot(index="speaker", columns="utterance", values=key).to_numpy()
    assert np.isfinite(a).all()
    v = weights(*a.shape) @ a.ravel()
    l, h = np.percentile(v, [2.5, 97.5])
    return dict(mean=a.mean(), low=l, high=h)


def summary(df, groups, metrics):
    for names, d in df.groupby(groups):
        for m in metrics:
            if d[m].isna().all():
                continue
            yield {**dict(zip(groups, names)), "metric": m, **estimate(d, m)}


def diff(d, by, one, two, key):
    a = d.pivot(index=["speaker", "utterance"], columns=by, values=key)
    return estimate((a[one] - a[two]).rename("delta").reset_index(), "delta")


def check(mode, stage, key):
    name = R / f"{mode}_{stage}_{key}"
    a = pd.read_csv(str(name) + "_inventory.csv")
    assert len(a) == len(panel(stage))
    for r in a.itertuples():
        assert sha(r.file) == r.sha256
    return a, pd.read_csv(str(name) + ".csv")


def static(stage):
    d = pd.concat([check("static", stage, k)[1] for k in C["models"]])
    assert len(d) == len(panel(stage)) * 4 * 13 * 9
    assert d.query('view=="identity"').distance.max() == 0
    out = pd.DataFrame(
        summary(
            d,
            ["model", "view", "layer"],
            [
                "score",
                "ce",
                "printed",
                "S",
                "scaled",
                "cosine",
                "rank",
                "variance",
                "between",
            ],
        )
    )
    out.to_csv(R / f"layers_{stage}.csv", index=False)
    rows = []
    for model, g in d.groupby("model"):
        for key, v in g.groupby("view"):
            for metric in ["score", "S"]:
                rows.append(
                    dict(
                        model=model,
                        view=key,
                        metric=metric,
                        **diff(v, "layer", 12, 6, metric),
                    )
                )
        gap = g.pivot(
            index=["speaker", "utterance", "layer"], columns="view", values="score"
        )
        rows.append(
            dict(
                model=model,
                view="noise_minus_identity",
                metric="score",
                **diff(
                    (gap.noise - gap.identity).rename("z").reset_index(),
                    "layer",
                    12,
                    6,
                    "z",
                ),
            )
        )
    pd.DataFrame(rows).to_csv(R / f"late_{stage}.csv", index=False)
    print(
        out.query("view=='noise' and layer in [6,12] and metric=='score'").to_string(
            index=False
        )
    )


def prediction(stage):
    inv, d = check("predict", stage, "jepa")
    assert len(d) == len(inv) * 12 * 12
    # The gallery excludes the same speaker and the same utterance ID.
    refs = []
    uids = d.uid.unique()
    z = {k: [] for k in uids}
    for r in inv.itertuples():
        with np.load(r.file) as f:
            for k in z:
                z[k].append(f[k])
            for L in C["lengths"]:
                p = f[f"{L}_full_predictor_noise"].astype(float)
                t = f[f"{L}_full_target_noise"].astype(float)
                a = d[
                    (d.speaker == r.speaker)
                    & (d.utterance == r.utterance)
                    & (d.space == "predictor")
                    & (d["view"] == "noise")
                    & (d.geometry == "full")
                    & (d.length == L)
                ]
                assert (
                    abs(a.A_nmse.item() - ((p - t) ** 2).sum() / (t * t).sum()) < 1e-8
                )
    for k in z:
        arr = np.stack(z[k]).astype(float)
        for i, r in enumerate(inv.itertuples()):
            sel = (inv.speaker != r.speaker) & (inv.utterance != r.utterance)
            between = np.sqrt(((arr[sel] - arr[i]) ** 2).sum(-1).mean(-1)).mean()
            refs.append(
                dict(uid=k, speaker=r.speaker, utterance=r.utterance, between=between)
            )
    d = d.merge(pd.DataFrame(refs), validate="many_to_one")
    d["S"] = d.distance / d.between
    d.loc[d.no_fidelity, [k for k in d if k.startswith(("A_", "B_"))]] = np.nan
    d.loc[d.space == "constant", "scaled"] = np.nan
    d["A_minus_B"] = d.A_nmse - d.B_nmse
    d.to_csv(R / f"gaps_{stage}.csv", index=False)
    summ = pd.DataFrame(
        summary(
            d,
            ["geometry", "length", "view", "space"],
            [
                "S",
                "scaled",
                "cosine",
                "rank",
                "variance",
                "speed",
                "speed_after",
                "between",
                "A_nmse",
                "B_nmse",
                "A_minus_B",
                "A_velocity",
                "A_variance",
                "B_velocity",
                "B_variance",
            ],
        )
    )
    summ.to_csv(R / f"prediction_{stage}.csv", index=False)
    rows = []
    for (g, l), group in d.groupby(["geometry", "length"]):
        clean = group[group["view"] == "clean"].groupby("space").A_nmse.mean()
        mismatch = (
            clean[["target" + str(w) for w in C["smooth"]]] - clean.predictor
        ).abs()
        match = mismatch.idxmin()
        for view, a in group.groupby("view"):
            for k in ["target", "ema", "student", "visible", "constant", match]:
                for m in ["S", "scaled", "cosine"]:
                    if m == "scaled" and k == "constant":
                        continue
                    rows.append(
                        dict(
                            geometry=g,
                            length=l,
                            view=view,
                            metric=m,
                            against=k,
                            closest=match,
                            mismatch=mismatch.min(),
                            **diff(a, "space", "predictor", k, m),
                        )
                    )
    effects = pd.DataFrame(rows)
    effects.to_csv(R / f"effects_{stage}.csv", index=False)
    print(
        effects.query("view=='noise' and metric=='S'").round(4).to_string(index=False)
    )
    print(
        summ.query(
            "geometry=='full' and space=='predictor' and view=='clean' and metric in ['A_velocity','A_variance','A_nmse']"
        )
        .round(4)
        .to_string(index=False)
    )


def temporal(stage):
    inv, d = check("temporal", stage, "jepa")
    d.loc[d.short_gap, "harmonic"] = np.nan
    out = pd.DataFrame(
        summary(
            d, ["space", "rate", "family"], ["S", "harmonic", "cosine", "local_drive"]
        )
    )
    out.to_csv(R / f"profiles_{stage}.csv", index=False)
    rows = [
        dict(space=s, family=f, **diff(a, "rate", 8, 0.5, "S"))
        for (s, f), a in d.groupby(["space", "family"])
    ]
    pd.DataFrame(rows).to_csv(R / f"rates_{stage}.csv", index=False)
    print(pd.DataFrame(rows).round(5).to_string(index=False))


if __name__ == "__main__":
    {"static": static, "predict": prediction, "temporal": temporal}[sys.argv[1]](
        sys.argv[2]
    )
