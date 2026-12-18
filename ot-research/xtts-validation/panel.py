"""Construct the fixed speaker-disjoint panel from the three scripted shards."""
from io import BytesIO
import re

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from common import C, P, key, write, hash_array


def words(t):
    return re.findall("[a-z]+", t.lower())


def main():
    people = {sp: name for name, g in C["groups"].items() for sp in g["fit"] + [g["held"]]}
    assert len(people) == 8
    by_sp = {s: {} for s in people}
    columns = ["speaker_id", "native_language", "utterance_id", "gender", "transcript",
               "audio_duration_sec", "audio", "corpus_split"]
    files = sorted((P / "data").glob("*.parquet"))
    assert len(files) == 3
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(64, columns=columns):
            for r in batch.to_pylist():
                sp, u = r["speaker_id"], r["utterance_id"]
                if sp in by_sp and r["audio_duration_sec"] >= C["shared_min_seconds"]:
                    assert r["native_language"] == people[sp] and u not in by_sp[sp]
                    assert words(r["transcript"]) not in list(map(words, C["texts"]))
                    by_sp[sp][u] = r
    shared = sorted(set.intersection(*(set(d) for d in by_sp.values())))
    print("Eligible shared prompts", len(shared))
    assert len(shared) >= sum(C["prompt_counts"].values())
    out = P / "real"
    out.mkdir(exist_ok=True)
    panel = []
    offset = 0
    for role, count in C["prompt_counts"].items():
        for idx, u in enumerate(shared[offset:offset + count]):
            for s, name in people.items():
                if (role == "fit") != (s in C["groups"][name]["fit"]):
                    continue
                r = by_sp[s][u]
                audio = r["audio"]["bytes"]
                wave, sr = sf.read(BytesIO(audio), dtype="float32")
                assert sr == 16000 and wave.ndim == 1 and np.isfinite(wave).all() and wave.std() > 0
                row = dict(group=name, speaker=s, gender=r["gender"], shard=r["corpus_split"],
                           role=role, index=idx, prompt=u, seconds=len(wave)/sr, pcm_sha256=hash_array(wave))
                (out / (key(row) + ".flac")).write_bytes(audio)
                panel.append(row)
        offset += count
    assert len(set(r["pcm_sha256"] for r in panel)) == len(panel)
    write("panel.csv", panel)
    print("Selected unique recordings", len(panel))


if __name__ == "__main__":
    main()
