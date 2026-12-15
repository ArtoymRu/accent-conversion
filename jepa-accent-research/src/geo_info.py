"""Held-out mid-phone probes, L1 transfer and cross-prompt speaker verification."""

import numpy as np, pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
from .geo_extract import C, OUT, Path, sha, save, load
from .geo_stats import KEY, summary, contrast
from .corpus import CHECKS
from .inv_run import unit

CHANCE = {"phone": 1 / 39, "speaker": 0.5, "l1": 1 / 6}


def labels(d):
    intervals = {}
    for split, rows in d.groupby("source_split"):
        p = Path("cache/raw") / (split + ".parquet")
        assert sha(p) == CHECKS[split]
        files = set(zip(rows.speaker, rows.utterance))
        for row in pq.read_table(
            p, columns=["speaker_id", "utterance_id", "phonemes"]
        ).to_pylist():
            k = row["speaker_id"], row["utterance_id"]
            if k in files:
                assert k not in intervals
                intervals[k] = row["phonemes"]
    assert len(intervals) == 48
    ix = []
    ys = []
    counts = []
    for r in d.itertuples():
        ph = pd.DataFrame(intervals[r.speaker, r.utterance])
        j = (
            np.rint(((ph.start + ph.end) * 0.5 - 0.0125) / 0.02)
            .astype(int)
            .clip(0, r.frames - 1)
        )
        center = 0.0125 + 0.02 * j
        ok = ph.phoneme != "Y_"
        valid = ok & (center >= ph.start) & (center < ph.end)
        ix.append(j[valid].to_numpy())
        ys.append(ph.phoneme[valid].to_numpy())
        counts.append(
            dict(
                speaker=r.speaker,
                utterance=r.utterance,
                source=len(ph),
                malformed=sum(~ok),
                outside=sum(ok & ~valid),
                kept=sum(valid),
            )
        )
    assert len(set(np.concatenate(ys))) == 39
    return ix, ys, counts


def split(d, fold, q, enroll=None):
    tr = d.index[(d.fold != fold) & ~d.utterance.isin([q, enroll])].to_numpy()
    te = d.index[(d.fold == fold) & (d.utterance == q)].to_numpy()
    assert len(tr) == (18 if enroll is None else 12) and len(te) == 6
    assert not set(d.speaker[tr]) & set(d.speaker[te])
    assert set(d.l1[tr]) == set(d.l1[te])
    return tr, te


def components(mu, sd, mad, tr):
    g = mu[tr].mean(0)

    def norm(x):
        return StandardScaler().fit(x[tr]).transform(x)

    c = norm(mu - g)
    r = norm(sd)
    signs = np.random.default_rng(C["seed"]).choice([-1, 1], size=r.shape[1])
    return dict(
        A=np.c_[norm(mu), r],
        B=np.c_[c, r],
        C=c,
        D=r,
        E=(c + signs * r) / np.sqrt(2),
        MAD=norm(mad),
    )


def phones(tr, te, mu, frames, ys):
    g = mu[tr].mean(0)

    def stack(A, ii):
        return np.concatenate([A[i] for i in ii])

    yt = stack(ys, tr)
    vals, n = np.unique(yt, return_counts=True)
    out = []
    for part in "ABCD":

        def x(i):
            a = frames[i]
            return dict(
                A=a, B=a - g, C=np.broadcast_to(mu[i] - g, a.shape), D=a - mu[i]
            )[part]

        train = np.concatenate([x(i) for i in tr])
        z = StandardScaler().fit(train)
        fit = RidgeClassifier(alpha=C["ridge"], solver="cholesky").fit(
            z.transform(train), yt
        )
        for i in te:
            y = ys[i]
            pred = fit.predict(z.transform(x(i)))
            out.append(
                dict(
                    i=i,
                    task="phone",
                    component=part,
                    score=np.mean(y == pred),
                    n=len(y),
                    correct=sum(y == pred),
                    unseen=sum(~np.isin(y, vals)),
                    majority=np.mean(y == vals[n.argmax()]),
                )
            )
    return out


def evaluate(d, xs, ix, ys):
    mu = np.stack([x.mean(0) for x in xs])
    sd = np.stack([x.std(0) for x in xs])
    mad = np.stack([abs(x - m).mean(0) for x, m in zip(xs, mu)])
    frames = [x[j] for x, j in zip(xs, ix)]
    rows = []
    comparisons = []
    for fold in sorted(d.fold.unique()):
        for q in sorted(d.utterance.unique()):
            tr, te = split(d, fold, q)
            rows.extend(phones(tr, te, mu, frames, ys))
            for part, z in components(mu, sd, mad, tr).items():
                l1 = np.unique(d.l1[tr])
                centers = np.stack(
                    [z[tr[d.l1[tr].values == label]].mean(0) for label in l1]
                )
                pred = l1[cdist(z[te], centers).argmin(1)]
                for i, p in zip(te, pred):
                    rows.append(
                        dict(
                            i=i,
                            task="l1",
                            component=part,
                            score=float(p == d.l1[i]),
                            predicted=p,
                        )
                    )
            for e in sorted(set(d.utterance) - {q}):
                tr, te = split(d, fold, q, e)
                en = d.index[(d.fold == fold) & (d.utterance == e)].to_numpy()
                assert len(en) == 6 and set(d.speaker[en]) == set(d.speaker[te])
                for part, z in components(mu, sd, mad, tr).items():
                    sim = unit(z[te]) @ unit(z[en]).T
                    for i, s in zip(te, sim):
                        genuine = d.speaker[en].values == d.speaker[i]
                        a = s[genuine].item()
                        b = s[~genuine]
                        comparisons.append(
                            dict(
                                i=i,
                                task="speaker",
                                component=part,
                                enrollment=e,
                                genuine=a,
                                **{d.speaker[j]: v for j, v in zip(en, s)},
                                score=((a > b) + 0.5 * (a == b)).mean()
                            )
                        )
    pairs = pd.DataFrame(comparisons)
    sp = pairs.groupby(["i", "task", "component"], as_index=False).score.mean()
    a = pd.concat([pd.DataFrame(rows), sp], ignore_index=True)
    a["chance"] = a.task.map(CHANCE)
    a["skill"] = (a.score - a.chance) / (1 - a.chance)
    check = a.pivot(index=["i", "task"], columns="component", values="score")
    assert np.array_equal(check.A, check.B) and len(check) == 144
    return a.join(d[KEY], on="i").drop(columns="i"), pairs.join(d[KEY], on="i").drop(
        columns="i"
    )


def main():
    rows = []
    sims = []
    for m in C["models"]:
        d, xs = load(m)
        if m == C["models"][0]:
            ix, ys, counts = labels(d)
            save(counts, "labels")
            orig = d[KEY + ["frames"]]
        assert orig.equals(d[KEY + ["frames"]])
        for j, l in enumerate(C["layers"]):
            for mode, k in [("full", l), ("pre", 13 + j)]:
                a, b = evaluate(d, [x[k].astype(float) for x in xs], ix, ys)
                rows.append(a.assign(model=m, layer=l, mode=mode))
                sims.append(b.assign(model=m, layer=l, mode=mode))
                print(m, l, mode, flush=True)
    data = pd.concat(rows, ignore_index=True)
    save(data, "readouts")
    save(pd.concat(sims, ignore_index=True), "verification_pairs")
    by = ["task", "model", "layer", "mode", "component"]
    s = []
    effects = []
    for task, d in data.groupby("task"):
        s.append(summary(d, by, ["skill", "score"]))
        for local in ["D"] + ([] if task == "phone" else ["MAD"]):
            a = d.pivot(
                index=KEY + ["task", "model", "layer", "mode"],
                columns="component",
                values="skill",
            )
            a["gap"] = (a.C - a[local]) * (-1 if task == "phone" else 1)
            effects.append(
                contrast(a.reset_index(), ["task", "layer", "mode"], "gap").assign(
                    local=local
                )
            )
    save(pd.concat(s), "information")
    c = pd.concat(effects)
    save(c, "information_contrasts")
    print(c.query("metric=='excess' and layer==12").to_string(index=False))


if __name__ == "__main__":
    main()
