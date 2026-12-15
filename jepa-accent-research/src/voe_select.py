"""Deterministic manual-interval alignment. No waveform features or model scores."""

import sys, itertools, json
from pathlib import Path
import pandas as pd, numpy as np
import pyarrow.parquet as pq
from .corpus import CHECKS
from .inv_audio import sha

C = json.load(open("configs/voe.json"))
OUT = Path("results/surprise")
CACHE = Path("cache/voe")
KEY = ["speaker", "utterance"]


def save(rows, name):
    p = OUT / (name + ".csv")
    p.parent.mkdir(exist_ok=True, parents=True)
    t = p.with_suffix(".part")
    pd.DataFrame(rows).to_csv(t, index=False)
    t.replace(p)


def source(d, field):
    for split, g in d.groupby("source_split"):
        p = Path("cache/raw") / (split + ".parquet")
        assert sha(p) == CHECKS[split]
        keys = set(zip(g.speaker, g.utterance))
        for batch in pq.ParquetFile(p).iter_batches(
            batch_size=48, columns=["speaker_id", "utterance_id", field]
        ):
            for r in batch.to_pylist():
                k = r["speaker_id"], r["utterance_id"]
                if k in keys:
                    keys.remove(k)
                    yield k, r[field]
        assert not keys


def patterns(ph, duration):
    # Require a unique contiguous perceived triphone at the same relative location.
    labels = [i["phoneme"] for i in ph]
    out = {}
    for j in range(1, len(ph) - 1):
        block = ph[j - 1 : j + 2]
        key = tuple(labels[j - 1 : j + 2])
        if (
            any(not s.isalpha() for s in key)
            or sum(tuple(labels[k : k + 3]) == key for k in range(len(ph) - 2)) != 1
        ):
            continue
        if any(abs(a["end"] - b["start"]) > 0.002 for a, b in zip(block, block[1:])):
            continue
        center = (ph[j]["start"] + ph[j]["end"]) / 2
        a = round((center - 0.0825) / 0.02)
        start = a * 0.02
        end = start + 0.165
        if (
            a < 33
            or end + 0.66 > duration
            or start < block[0]["start"] - 0.001
            or end > block[2]["end"] + 0.001
        ):
            continue
        sig = []
        for i in range(8):
            t = start + 0.0125 + i * 0.02
            sig.append(
                next((s["phoneme"] for s in block if s["start"] <= t < s["end"]), "-")
            )
        if "-" in sig:
            continue
        out[key] = dict(
            a=a,
            phone_index=j,
            phase=center / duration,
            phone_phase=(j + 0.5) / len(ph),
            start=start,
            end=end,
            phones=" ".join(key),
            centers=" ".join(sig),
            triphone=block[-1]["end"] - block[0]["start"],
            boundaries=" ".join(str(v["start"]) for v in block)
            + " "
            + str(block[-1]["end"]),
        )
    return out


def ratio(a, b):
    return max(a, b) / min(a, b)


def select(stage):
    assert (
        sha("results/dataset_manifest.csv")
        == json.load(open("configs/tlp01.json"))["manifest"]
    )
    assert (
        sha("results/tlp07/manifest.csv")
        == json.load(open("configs/tlp07.json"))["manifest_sha256"]
    )
    d = pd.read_csv("results/dataset_manifest.csv")
    d = d[~d.utterance.isin(pd.read_csv("results/tlp07/manifest.csv").utterance)]
    pairs = C[stage]
    assert len(set(itertools.chain(*C["pilot"], *C["held"]))) == 24
    if stage == "held":
        d = d[~d.utterance.isin(pd.read_csv(OUT / "pilot/events.csv").utterance)]
    d = d[d.speaker.isin(list(itertools.chain(*pairs)))]
    assert d.groupby("prompt").transcript.nunique().max() == 1
    phones = dict(source(d, "phonemes"))
    lookup = {
        (r.speaker, r.utterance): patterns(phones[r.speaker, r.utterance], r.duration)
        for r in d.itertuples()
    }
    audit = []
    choices = {}
    for u, g in d.groupby("utterance"):
        meta = g.set_index("speaker", drop=False)
        for j, (a, b) in enumerate(pairs):
            x, y = meta.loc[a], meta.loc[b]
            assert x.gender == y.gender
            m, n = lookup[a, u], lookup[b, u]
            dr = ratio(x.duration, y.duration)
            opts = []
            for tri in sorted(m.keys() & n.keys()):
                t, v = m[tri], n[tri]
                tr = ratio(t["triphone"], v["triphone"])
                gap = abs(t["phase"] - v["phase"])
                correct = sum(
                    i == k for i, k in zip(t["centers"].split(), v["centers"].split())
                )
                if (
                    dr > C["max_duration_ratio"]
                    or tr > C["max_triphone_ratio"]
                    or max(gap, abs(t["phone_phase"] - v["phone_phase"]))
                    > C["max_phase_gap"]
                    or correct < C["min_phone_matches"]
                ):
                    continue
                cost = (
                    (8 - correct)
                    + gap
                    + 0.2 * (tr - 1)
                    + 0.2 * (dr - 1)
                    + 0.1 * abs(t["phase"] + v["phase"] - 1)
                )
                opts.append((cost, tri, correct, tr, gap))
            pair = f"{stage[0]}{j+1}"
            audit.append(
                dict(
                    utterance=u,
                    pair=pair,
                    common=len(m.keys() & n.keys()),
                    eligible=len(opts),
                    duration_ratio=dr,
                )
            )
            if not opts:
                continue
            cost, tri, correct, tr, gap = min(opts)
            base = dict(
                pair=pair,
                gender=x.gender,
                same_l1=x.l1 == y.l1,
                agreement=correct,
                phase_gap=gap,
                duration_ratio=dr,
                tri_ratio=tr,
                cost=cost,
            )
            choices[u, j] = [
                dict(
                    **base,
                    side=side,
                    **p[tri],
                    **{
                        k: r[k]
                        for k in KEY
                        + ["l1", "duration", "source_split", "sha256", "prompt"]
                    },
                )
                for side, p, r in zip("AB", [m, n], [x, y])
            ]
    save(audit, stage + "/candidates")
    complete = [
        u
        for u in d.utterance.unique()
        if all((u, j) in choices for j in range(len(pairs)))
    ]
    print("complete texts", len(complete), "of", d.utterance.nunique(), flush=True)
    limit = C["texts"][stage]
    if stage == "pilot":
        assert len(complete) >= limit

    def priority(u):
        costs = [
            choices[u, j][0]["cost"] for j in range(len(pairs)) if (u, j) in choices
        ]
        return (-len(costs), sum(costs) / len(costs), u)

    order = sorted({u for u, j in choices}, key=priority)
    rows = []
    for j in range(len(pairs)):
        texts = [u for u in order if (u, j) in choices][:limit]
        assert len(texts) == limit
        rows.extend(
            dict(text=k, **r) for k, u in enumerate(texts) for r in choices[u, j]
        )
    save(rows, stage + "/events")
    e = pd.DataFrame(rows)
    assert e.sha256.is_unique
    print(
        e.query("side=='A'")[
            [
                "pair",
                "text",
                "utterance",
                "phones",
                "agreement",
                "phase_gap",
                "duration_ratio",
                "tri_ratio",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


def prepare(stage):
    d = pd.read_csv(OUT / stage / "events.csv")
    lookup = d.set_index(KEY).sha256.to_dict()
    for key, src in source(d, "audio"):
        h = lookup[key]
        dest = CACHE / "audio" / (h + ".flac")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            orig = Path("cache/invariance/audio") / dest.name
            t = dest.with_suffix(".part")
            t.write_bytes(orig.read_bytes() if orig.exists() else src["bytes"])
            assert sha(t) == h
            t.replace(dest)
        assert sha(dest) == h
    print("verified files", len(d))


if __name__ == "__main__":
    stage = sys.argv[1]
    select(stage)
    prepare(stage)
