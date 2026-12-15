"""Score the factorial donor matrix against a single fixed reference per target."""

from pathlib import Path
import sys, itertools
import pandas as pd, numpy as np
from .voe_extract import A, B, L, OUT, C, sha, save, checked, digest, contract


def cosine(x, y):
    return (x * y).sum(-1) / np.maximum(
        np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1), 1e-15
    )


def loss(x, y):
    x = x.astype(float)
    frame = np.square(x - y).mean(1) / np.square(y).mean()
    vel = np.square(np.diff(x - y, axis=0)).sum() / np.square(np.diff(y, axis=0)).sum()
    return dict(
        score=frame.mean(),
        cosine_error=1 - cosine(x, y).mean() if x.any() else np.nan,
        derivative=vel,
        **{f"f{i}": f for i, f in enumerate(frame)},
    )


def latent(donor):
    z = donor["proxy"].astype(float)
    positions = donor["indices"]
    gap = np.arange(A, B)
    closest = np.abs(gap[:, None] - positions).argmin(1)
    linear = np.stack([np.interp(gap, positions, c) for c in z.T], axis=1)
    return {
        "head": donor["head"],
        "zero": np.zeros((L, 768)),
        "nearest": z[closest],
        "linear": linear,
        "local": np.repeat(z.mean(0, keepdims=True), L, axis=0),
    }


def distance(t, d):
    v = {
        k: 1 - cosine(t[k].astype(float), d[k].astype(float))
        for k in ["mfcc", "student", "hubert"]
    }
    v["energy"] = abs(t["energy"] - d["energy"])
    a, b = t["f0"].item(), d["f0"].item()
    v["f0"] = abs(np.log(a / b)) if a * b > 0 else float(a != b)
    v["acoustic"] = np.mean([v[k] for k in ["mfcc", "energy", "f0"]])
    return v


def records(stage, direction=False):
    folder = OUT / stage
    events = pd.read_csv(folder / "events.csv")
    inv = pd.read_csv(
        folder / ("direction_inventory.csv" if direction else "inventory.csv")
    )
    code = contract(stage)
    assert len(inv) == len(events) * 3
    store = {}
    for r in inv.itertuples():
        assert code in r.path and sha(r.path) == r.sha256
        val = checked(Path(r.path))
        assert digest(val["clean" if r.mode == "reference" else "head"]) == r.tensor_sha
        store[r.speaker, r.utterance, r.mode] = val
    return events, store


def compare(events, store, modes):
    rows = []
    for pair, g in events.groupby("pair"):
        for a, b in itertools.product(g.itertuples(), repeat=2):
            ref = store[a.speaker, a.utterance, "reference"]
            same = a.speaker == b.speaker
            text = a.utterance == b.utterance
            cond = {
                (True, True): "matched",
                (False, True): "speaker",
                (True, False): "text",
                (False, False): "both",
            }[same, text]
            for mode in modes:
                d = store[b.speaker, b.utterance, mode]
                meta = dict(
                    pair=pair,
                    same_l1=a.same_l1,
                    gender=a.gender,
                    text=a.text,
                    utterance=a.utterance,
                    target=a.speaker,
                    side=a.side,
                    agreement=a.agreement,
                    context=b.speaker,
                    context_text=b.utterance,
                    mode=mode,
                    condition=cond,
                    donor_sha=digest(d["head"]),
                )
                for name in ["clean", "isolated"]:
                    y = ref[name].astype(float)
                    row = dict(**meta, reference=name, target_sha=digest(ref[name]))
                    preds = latent(d)
                    for key, x in preds.items():
                        rows.append(dict(**row, method=key, **loss(x, y)))
                    if cond == "matched":
                        rows.append(
                            dict(
                                **{**row, "condition": "sham"},
                                method="head",
                                **loss(d["sham"], y),
                            )
                        )
                    rows.append(
                        dict(
                            **row,
                            method="ema_cos",
                            score=1
                            - cosine(y.mean(0), d["proxy"].astype(float).mean(0)),
                        )
                    )
                    if name == "clean":
                        for k, v in distance(ref, d).items():
                            rows.append(dict(**row, method=k, score=v))
    return pd.DataFrame(rows)


def main(stage, direction=False):
    events, store = records(stage, direction)
    d = compare(events, store, ["left", "right"] if direction else ["primary", "guard"])
    assert (
        d.groupby(["target", "utterance", "reference"]).target_sha.nunique().max() == 1
    )
    assert d.groupby(["context", "context_text", "mode"]).donor_sha.nunique().max() == 1
    assert np.isfinite(d.score).all()
    a = d[d.method == "head"].pivot_table(
        index=["target", "utterance", "mode", "reference"],
        columns="condition",
        values="score",
    )
    assert np.array_equal(a.matched, a.sham)
    assert np.allclose(d[d.method == "zero"].score, 1)
    save(d, stage + ("/direction_scores" if direction else "/scores"))
    print(
        "Rows",
        len(d),
        "unique clean reference hashes",
        d[d.reference == "clean"].target_sha.nunique(),
    )
    print(
        d.query("method=='head'")
        .groupby(["mode", "reference", "condition"])[
            ["score", "cosine_error", "derivative"]
        ]
        .mean()
        .round(5)
    )


if __name__ == "__main__":
    main(sys.argv[1], "direction" in sys.argv)
