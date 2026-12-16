"""Check saved tensors independently, plus paired contrasts and display data."""

import sys
import torch, numpy as np, pandas as pd, soundfile as sf
from .voe_select import OUT, CACHE, sha, save
from .voe_extract import HIDDEN, A, SIZE, layout, erase, digest
from .voe_score import records
from .voe_reduce import weights, CELL


def main(stage):
    folder = OUT / stage
    e, bank = records(stage)
    d = pd.read_csv(folder / "scores.csv")
    inv = pd.read_csv(folder / "inventory.csv")
    p = pd.read_csv(folder / "paired.csv")
    assert not e.duplicated(["speaker", "utterance"]).any()
    assert e.groupby(CELL).side.nunique().eq(2).all()
    assert e.groupby(CELL).phones.nunique().eq(1).all()
    assert e.groupby(CELL).gender.nunique().eq(1).all()
    assert e.groupby("speaker").pair.nunique().eq(1).all()
    assert e.agreement.min() >= 7
    for row in inv.itertuples():
        if row.mode != "reference":
            assert (
                row.input_sha == row.substitution_sha and row.tensor_sha == row.sham_sha
            )
    checks = []
    envelope = []
    features = []
    for r in e.itertuples():
        f = CACHE / "audio" / (r.sha256 + ".flac")
        assert sha(f) == r.sha256
        x, s = sf.read(f, dtype="float32")
        start = (r.a - A) * 320
        clip = x[start : start + SIZE]
        assert s == 16000 and len(clip) == SIZE
        ref = bank[r.speaker, r.utterance, "reference"]
        for mode in ["primary", "guard"]:
            src = bank[r.speaker, r.utterance, mode]
            g = 3 if mode == "guard" else 0
            ids = np.r_[
                np.arange(r.a - 17 - g, r.a - 1 - g),
                np.arange(r.a + 9 + g, r.a + 25 + g),
            ]
            expected = np.zeros(len(x), bool)
            for j in ids:
                expected[320 * j : 320 * j + 400] = True
            assert not expected[r.a * 320 : r.a * 320 + 2640].any()
            keep, valid, _ = layout(mode)
            assert np.array_equal(expected[start : start + SIZE], keep)
            assert np.array_equal(ids, np.flatnonzero(valid.numpy()[0]) + r.a - A)
            assert digest(np.where(keep, clip, np.float32(0))) == src["input_sha"]
            checks.append(
                dict(
                    mode=mode,
                    speaker=r.speaker,
                    utterance=r.utterance,
                    first=r.a,
                    first_sample=r.a * 320,
                    end_exclusive=r.a * 320 + 2640,
                    original_visible=" ".join(map(str, ids)),
                    overlap=0,
                    visible_samples=keep.sum(),
                    erasure_equal=True,
                    sham_equal=True,
                    patch_sha=digest(clip[HIDDEN]),
                )
            )
            features.append(
                dict(
                    mode=mode,
                    speaker=r.speaker,
                    utterance=r.utterance,
                    target_f0=float(ref["f0"]),
                    context_f0=float(src["f0"]),
                    target_log_rms=float(ref["energy"]),
                    context_log_rms=float(src["energy"]),
                )
            )
            if r.pair == "p1" and r.text == 0 and mode == "primary":
                for label, signal in [
                    ("original", clip),
                    ("visible", erase(clip, keep)),
                ]:
                    for n, v in enumerate(np.array_split(signal, 198)):
                        envelope.append(
                            dict(
                                side=r.side,
                                signal=label,
                                ms=(n + 0.5) * 7.5 - 742.5,
                                rms=np.sqrt(np.mean(v.astype(float) ** 2)),
                            )
                        )
    save(checks, stage + "/verification")
    save(envelope, stage + "/envelope")
    save(features, stage + "/acoustic")
    err = []
    for r in d[
        d.method.isin(["head", "linear", "nearest", "zero", "local"])
    ].itertuples():
        target = bank[r.target, r.utterance, "reference"][r.reference]
        source = bank[r.context, r.context_text, r.mode]
        assert digest(target) == r.target_sha and digest(source["head"]) == r.donor_sha
        y = torch.tensor(target, dtype=torch.float64)
        q = torch.tensor(source["proxy"], dtype=torch.float64)
        left, right = source["indices"][3:5]
        t = (torch.arange(33, 41, dtype=torch.float64) - left) / (right - left)
        pred = {
            "head": torch.tensor(
                source["sham" if r.condition == "sham" else "head"], dtype=torch.float64
            ),
            "linear": q[3] + t[:, None] * (q[4] - q[3]),
            "nearest": torch.where(t[:, None] < 0.5, q[3], q[4]),
            "zero": torch.zeros_like(y),
            "local": q.mean(0).expand_as(y),
        }[r.method]
        diff = pred - y
        err.append(abs((diff.norm() / y.norm()).item() ** 2 - r.score))
        err.append(
            abs(
                (diff.diff(dim=0).norm() / y.diff(dim=0).norm()).item() ** 2
                - r.derivative
            )
        )
        if r.method != "zero":
            err.append(
                abs(
                    1
                    - torch.nn.functional.cosine_similarity(pred, y).mean().item()
                    - r.cosine_error
                )
            )
        frame = diff.square().mean(1) / y.square().mean()
        err.append(
            abs(
                frame.numpy() - np.array([getattr(r, "f" + str(j)) for j in range(8)])
            ).max()
        )
    assert max(err) < 1e-10
    print(
        "Numeric comparisons",
        len(err),
        "max absolute error",
        max(err),
        "substitutions",
        len(checks),
    )
    c = p.query("mode=='primary' and reference=='clean'").sort_values(CELL)
    head = c[c.method == "head"]
    w = weights(head)
    rows = []
    for name, tab in c.groupby("method"):
        for metric in ["win", "delta", "matched"]:
            if metric != "win" and name not in ["zero", "linear", "nearest", "local"]:
                continue
            a = head[metric].values - tab[metric].values
            lo, hi = np.quantile(w @ a, [0.025, 0.975])
            rows.append(
                dict(
                    method=name, metric=metric, head_minus_method=a.mean(), lo=lo, hi=hi
                )
            )
    save(rows, stage + "/comparisons")
    stats = []
    for label, sub in [
        ("all", head),
        ("exact", head[head.agreement == 8]),
        ("same_l1", head[head.same_l1]),
        ("cross_l1", head[~head.same_l1]),
    ]:
        stats.append(
            dict(
                subset=label,
                n=len(sub),
                delta=sub.delta.mean(),
                win=sub.win.mean(),
                positive=sum(sub.delta > 0),
            )
        )
    save(stats, stage + "/subsets")
    print(pd.DataFrame(stats).round(4))
    primary = d.query(
        "mode=='primary' and method=='head' and reference=='clean' and condition in ['matched','speaker']"
    )
    pivot = primary.pivot(index=CELL + ["target"], columns="condition", values="score")
    delta = (pivot.speaker - pivot.matched).groupby(level=[0, 1]).mean()
    np.testing.assert_allclose(delta, head.delta)
    assert np.isclose((pivot.speaker > pivot.matched).mean(), head.win.mean())
    print("Score reconstruction, dyad matches, support and reference reuse verified")


if __name__ == "__main__":
    main(sys.argv[1])
