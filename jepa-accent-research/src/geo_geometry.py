"""Within-file covariance, common direction and held-out translation diagnostics."""

import numpy as np
import pandas as pd
from .geo_extract import C, OUT, OLD, load, sparse, save, sample
from .geo_stats import KEY, summary, contrast
from .inv_run import unit, nce


def energy(x):
    return (x * x).sum(-1).mean()


def decomp(z, g):
    mu = z.mean(0)
    b = z - g
    u = mu - g
    r = z - mu
    e = energy(z)
    a = dict(
        rho=energy(mu) / e,
        G=energy(g) / e,
        U=energy(u) / e,
        X=2 * (g @ u) / e,
        W=energy(r) / e,
        q=energy(u) / energy(b),
        total=e,
        within=energy(r),
        between=energy(u),
        projection=energy((z @ unit(g))[:, None]) / e,
        g_top1=max(g * g) / max(energy(g), 1e-20),
        g_top5=np.sort(g * g)[-5:].sum() / max(energy(g), 1e-20),
    )
    assert (
        abs(a["G"] + a["U"] + a["X"] - a["rho"]) < 1e-9
        and abs(a["rho"] + a["W"] - 1) < 1e-9
    )
    for name, x in zip(["raw", "corpus", "residual"], [z, b, r]):
        a[name] = nce(x, x)["score"]
    return a


def spectrum(x):
    p = np.maximum(np.linalg.eigvalsh(x @ x.T)[::-1], 0)
    p /= p.sum()
    nz = p[p > 0]
    return np.exp(-nz @ np.log(nz)), p


def cosines(train, z, g):
    for key, offset, ref in [
        ("raw", 0, train),
        ("corpus", g, train - g),
        ("residual", z.mean(0), train - train.mean(1, keepdims=True)),
    ]:
        x = unit(z - offset)
        yield key, "within", (x @ x.T)[np.triu_indices(len(x), 1)]
        yield key, "between", (unit(ref) * x).sum(-1).ravel()
        if key != "residual":
            yield key, "means", unit(ref.mean(1)) @ unit(z.mean(0) - offset)


def controls(x, g, train):
    v = unit(g)
    yield "project", x - np.outer(x @ v, v), np.zeros_like(g)
    for k in (1, 5):
        keep = np.ones(len(g))
        keep[np.argsort(g * g)[-k:]] = 0
        yield "drop" + str(k), x * keep, g * keep
    # 16 equally spaced samples per training utterance, anchored at full mean.
    a = train.reshape(-1, len(g)) - g
    lam, U = np.linalg.eigh(a @ a.T / len(a))
    pos = lam > 1e-12 * lam[-1]
    lam = lam[pos]
    V = (a.T @ U[:, pos]) / np.sqrt(lam * len(a))
    y = x - g
    yield "pc", y - np.outer(y @ V[:, -1], V[:, -1]), np.zeros_like(g)
    ridge = C["whiten_ridge"] * lam.sum() / len(g)
    yield "white", y + (
        (y @ V) * (np.sqrt(ridge / (lam + ridge)) - 1)
    ) @ V.T, np.zeros_like(g)


def run(model):
    d, xs = load(model)
    ref = np.stack([sparse(r) for r in d.itertuples()]).astype(float)
    geom = []
    cos = []
    eig = []
    for l in range(13):
        full = [x[l].astype(float) for x in xs]
        views = {"full": full, "s16": ref[:, l], "s64": [sample(x, 64) for x in full]}
        if l in C["layers"]:
            views.update(
                l2=[unit(x) for x in full],
                pre=[x[13 + C["layers"].index(l)].astype(float) for x in xs],
            )
        for mode, states in views.items():
            means = np.stack([z.mean(0) for z in states])
            for i, r in enumerate(d.itertuples()):
                sel = ((d.speaker != r.speaker) & (d.utterance != r.utterance)).values
                assert sel.sum() == 33
                g = means[sel].mean(0)
                z = states[i]
                key = dict(
                    model=model, speaker=r.speaker, utterance=r.utterance, layer=l
                )
                a = dict(**key, mode=mode, **decomp(z, g))
                if mode == "s16":
                    for view, kind, v in cosines(states[sel], z, g):
                        quant = np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95])
                        cos.append(
                            dict(
                                **key,
                                view=view,
                                kind=kind,
                                n=len(v),
                                mean=v.mean(),
                                sd=v.std(),
                                **dict(
                                    zip(["p05", "p25", "median", "p75", "p95"], quant)
                                ),
                            )
                        )
                if mode == "full":
                    a["mean_pair_d2"] = energy(means[sel] - means[i])
                    for label, y in [
                        ("raw", z),
                        ("corpus", z - g),
                        ("cov", z - means[i]),
                    ]:
                        rank, p = spectrum(y)
                        a["rank_" + label] = rank
                        a["top_" + label] = p[0]
                        eig.append([*key.values(), label, len(z), *p])
                    if l in C["layers"]:
                        for name, y, h in controls(z, g, ref[sel, l]):
                            geom.append(dict(**key, mode=name, **decomp(y, h)))
                geom.append(a)
        print(model, l, flush=True)
    save(cos, "cosines_" + model)
    k = max(len(row) - 6 for row in eig)
    table = pd.DataFrame(
        eig, columns=[*key, "spectrum", "n"] + [str(i + 1) for i in range(k)]
    ).fillna(0)
    path = OUT / f"spectra_{model}.csv.gz"
    tmp = path.with_suffix(".tmp")
    table.to_csv(
        tmp, index=False, compression=dict(method="gzip", mtime=0), float_format="%.10g"
    )
    tmp.replace(path)
    return pd.DataFrame(geom)


def verify(d):
    keys = ["model", *KEY, "layer"]
    old = pd.read_csv(OLD / "geometry_dev.csv").set_index(keys).sort_index()
    s = d.query("mode=='s16'").set_index(keys).sort_index()
    full = d.query("mode=='full'").set_index(keys).sort_index()
    inv = (
        pd.concat(
            [
                pd.read_csv(OLD / f"static_dev_{m}.csv").query("view=='identity'")
                for m in C["models"]
            ]
        )
        .set_index(keys)
        .sort_index()
    )
    assert old.index.equals(s.index) and full.index.equals(inv.index)
    checks = []
    for name, x, y in [
        ("rho", s.rho, old.mean_fraction),
        ("raw", s.raw, old.raw),
        ("corpus", s.corpus, old.gallery_centered),
        ("residual", s.residual, old.centered),
        ("rank", full.rank_cov, inv["rank"]),
        ("full_score", full.raw, inv.score),
    ]:
        err = (x - y).abs().max()
        checks.append(dict(metric=name, n=len(x), max_abs=err))
        assert err < (1e-6 if name == "full_score" else 1e-8), (name, err)
    save(checks, "replay")


def main():
    d = pd.concat([run(m) for m in C["models"]])
    save(d, "geometry")
    verify(d)
    fields = [
        "rho",
        "G",
        "U",
        "X",
        "W",
        "q",
        "projection",
        "raw",
        "corpus",
        "residual",
        "g_top1",
        "g_top5",
        "within",
        "between",
        "total",
    ]
    a = d.query("mode=='full'").copy()
    a["gain"] = a.corpus - a.raw
    save(
        summary(
            a,
            ["model", "layer"],
            fields
            + [
                "rank_cov",
                "rank_raw",
                "rank_corpus",
                "top_cov",
                "gain",
                "mean_pair_d2",
            ],
        ),
        "layers",
    )
    b = d[d.layer.isin(C["layers"])].copy()
    b["gain"] = b.corpus - b.raw
    save(summary(b, ["model", "layer", "mode"], fields + ["gain"]), "sensitivity")
    q = b.pivot(index=KEY + ["model", "mode"], columns="layer", values="q")
    q["delta"] = q[12] - q[6]
    c = contrast(q.reset_index(), ["mode"], "delta")
    save(c, "geometry_contrasts")
    print(c.query("metric=='excess'").to_string(index=False))


if __name__ == "__main__":
    main()
