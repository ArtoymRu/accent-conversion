"""Apply the four fitted edits, sharing one identity and one GPT realization per pair."""
import numpy as np
import soundfile as sf

from common import C, P, directions, hash_array, read, refs, write
from fetch import digest
from transport import describe, fit, paths


def clouds():
    vectors = np.load(P / "vectors.npz")
    ids = refs()
    train, held = {}, {}
    for name, group in C["groups"].items():
        def stack(speakers, role):
            return np.stack([vectors[ids[s, role, j]] for s in speakers
                             for j in range(C["prompt_counts"][role])]).astype(float)
        train[name] = stack(group["fit"], "fit")
        held[name] = stack([group["held"]], "condition")
    return train, held


def geometry():
    train, held = clouds()
    pooled = np.vstack(list(train.values()))
    center = pooled.mean(0)
    # Display only. No projection enters the maps.
    axes = np.linalg.svd(pooled - center, full_matrices=False)[2][:2].T
    records, fits, projected = [], [], []
    edits = {}
    for src, tgt, sp in directions():
        models, diag = fit(train[src], train[tgt])
        fits.append(dict(source=src, target=tgt, **diag))
        edits[sp] = {}
        for method, strength, z in paths(models, held[src]):
            injection = z.astype(np.float32)
            edits[sp][method, strength] = injection
            info = dict(source=src, target=tgt, speaker=sp, method=method, strength=strength)
            for stage, values in [("path", z), ("injected", injection.astype(float))]:
                records.append(dict(**info, stage=stage, **describe(values, held[src], held[tgt])))
            for i, (a, b) in enumerate((injection-center) @ axes):
                projected.append(dict(**info, index=i, pc1=a, pc2=b, sha256=hash_array(injection[i])))
    write("fits.csv", fits)
    write("geometry.csv", records)
    write("projection.csv", projected)
    return edits


def grid(model):
    from synth import meta, render, save
    edits = geometry()
    ids = refs()
    pilot = {r["id"]: r for r in read("pilot.csv")}
    cache, styles = np.load(P/"pilot_latents.npz"), np.load(P/"styles.npz")
    rows = []
    for src, tgt, sp in directions():
        for i in range(len(C["texts"])):
            k = ids[sp, "condition", i]
            latent = cache[k] if k in cache else None
            for (method, strength), cloud in edits[sp].items():
                row = meta(src, tgt, sp, i, method, strength)
                if row["id"] in pilot:
                    row = pilot[row["id"]]
                    path = P/"audio"/(row["id"]+".wav")
                    assert digest(path) == row["wav_sha256"]
                else:
                    wave, latent = render(model, row, styles[k], cloud[i], latent)
                    save(row, wave)
                assert row["latent_sha256"] == hash_array(latent)
                assert row["prefix_sha256"] == hash_array(styles[k])
                assert row["injection_sha256"] == hash_array(cloud[i])
                pcm, sr = sf.read(P/"audio"/(row["id"]+".wav"))
                if method == "identity":
                    original = pcm
                row["delta_rms"] = np.sqrt(np.mean((pcm-original)**2))
                assert sr == C["sample_rate"] and (method == "identity" or row["delta_rms"] > 0)
                rows.append(row)
    assert len(set(r["wav_sha256"] for r in rows)) == len(rows) == 90
    write("audio.csv", rows)
