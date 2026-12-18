"""XTTS extraction, benchmark and fixed-prefix decoding. Run pilot before transport."""
import argparse
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import soundfile as sf
import torch
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts, _legacy_safe_globals, load_audio

from common import C, P, directions, hash_array, key, read, refs, write
from fetch import digest


class FrozenXtts(Xtts):
    def _load_checkpoint(self, model_path):
        # Coqui's legacy migration otherwise rewrites the original on disk.
        with _legacy_safe_globals():
            return torch.load(model_path, mmap=True, map_location="cpu", weights_only=True)["model"]


def load():
    t = perf_counter()
    directory = P / "xtts"
    if digest(directory / "model.pth") != "c7ea20001c6a0a841c77e252d8409f6a74fb423e79b3206a0771ba5989776187":
        raise ValueError("Wrong checkpoint")
    cfg = XttsConfig()
    cfg.load_json(str(directory / "config.json"))
    model = FrozenXtts(cfg)
    model.load_checkpoint(cfg, checkpoint_dir=directory, eval=True, strict=True)
    model.eval()
    print("XTTS loaded in", perf_counter()-t, "s")
    return model


@torch.inference_mode()
def extract(model):
    spk, styles, records = {}, {}, []
    for r in read("panel.csv"):
        if r["role"] not in ("condition", "fit"):
            continue
        k = key(r)
        path = str(P / "real" / (k + ".flac"))
        style_hash = ""
        if r["role"] == "condition" and int(r["index"]) < len(C["texts"]):
            style, d = model.get_conditioning_latents(path, load_sr=16000, gpt_cond_len=30,
                                                      gpt_cond_chunk_len=C["gpt_chunk_seconds"])
            assert style.shape == (1, 32, 1024) and torch.isfinite(style).all()
            styles[k] = style.numpy()
            style_hash = hash_array(styles[k])
        else:
            d = model.get_speaker_embedding(load_audio(path, 16000), 16000)
        assert d.shape == (1, 512, 1) and abs(d.norm().item()-1) < 1e-5
        spk[k] = d.flatten().numpy()
        records.append(dict(id=k, norm=d.norm().item(), d_sha256=hash_array(spk[k]), style_sha256=style_hash))
    print("Extracted", len(spk), "speaker vectors and", len(styles), "prefixes")
    write("extraction.csv", records)
    np.savez(P / "vectors.npz", **spk)
    np.savez(P / "styles.npz", **styles)


@torch.inference_mode()
def render(model, row, style, vector, latent=None):
    """Verify the exact inputs of all five learned conditioning projections."""
    g = torch.tensor(vector, dtype=torch.float32).view(1, 512, 1)
    decoder = model.hifigan_decoder
    voc = decoder.waveform_decoder
    received = []
    layers = [voc.cond_layer, *voc.conds]
    assert len(layers) == 5

    def check(module, inputs):
        assert module is layers[len(received)] and torch.equal(inputs[0], g)
        received.append(inputs[0].clone())

    hooks = [layer.register_forward_pre_hook(check) for layer in layers]
    idx = row["text_id"]
    seed = C["seed_base"] + idx
    torch.manual_seed(seed)
    start = perf_counter()
    try:
        if latent is None:
            result = model.inference(text=C["texts"][idx], gpt_cond_latent=torch.from_numpy(style),
                                     speaker_embedding=g, **C["generation"])
            wave, latent = result["wav"], result["gpt_latents"]
            mode = "full"
        else:
            wave = decoder(torch.from_numpy(latent), g=g).squeeze().numpy()
            mode = "decoder"
    finally:
        for h in hooks:
            h.remove()
    elapsed = perf_counter() - start
    assert len(received) == 5
    duration = wave.size / C["sample_rate"]
    rms, peak = np.sqrt(np.mean(wave**2)), np.max(abs(wave))
    assert wave.ndim == 1 and np.isfinite(wave).all() and 0.6 < duration < 12
    assert 0.001 < rms < 0.5 and peak <= 1
    row.update(seed=seed, mode=mode, seconds=duration, elapsed_s=elapsed, peak=peak, rms=rms,
               clipped=int((abs(wave) >= 0.999).sum()), hooks=len(received),
               norm=g.norm().item(), injection_sha256=hash_array(received[0].numpy()),
               prefix_sha256=hash_array(style), latent_sha256=hash_array(latent))
    print(row["id"], mode, f"{duration:.3f}s, elapsed {elapsed:.3f}s, RMS {rms:.4f}, peak {peak:.4f}")
    return wave, latent


def save(row, wave):
    path = P / "audio" / (row["id"] + ".wav")
    path.parent.mkdir(exist_ok=True)
    sf.write(path, wave, C["sample_rate"], subtype="PCM_16")
    back, sr = sf.read(path, dtype="float32")
    assert sr == C["sample_rate"] and np.max(abs(back - wave)) <= 1/32768
    row["wav_sha256"] = digest(path)


def meta(source, target, speaker, i, method, strength):
    uid = f"{speaker}_{i}_{method}_{int(strength*100)}"
    return dict(id=uid, source=source, target=target, speaker=speaker, text_id=i,
                method=method, strength=strength)


def pilot(model):
    vectors, styles = np.load(P / "vectors.npz"), np.load(P / "styles.npz")
    ids = refs()
    means = {}
    for name, group in C["groups"].items():
        means[name] = np.mean([vectors[ids[sp, "fit", i]] for sp in group["fit"]
                               for i in range(C["prompt_counts"]["fit"])], axis=0, dtype=np.float64)
    rows, cache = [], {}
    for direction, i in C["pilot_pairs"]:
        source, target, speaker = list(directions())[direction]
        k = ids[speaker, "condition", i]
        x = vectors[k].astype(float)
        for strength in C["strengths"]:
            method = "centroid" if strength else "identity"
            row = meta(source, target, speaker, i, method, strength)
            vector = x + strength * (means[target] - means[source])
            wave, latent = render(model, row, styles[k], vector)
            if not strength:
                original = wave
                cache[k] = latent
                repeat, repeat_latent = render(model, row.copy(), styles[k], vector)
                assert np.array_equal(wave, repeat) and np.array_equal(latent, repeat_latent)
                print("Bit-identical full synthesis repeat", row["id"])
            else:
                assert np.array_equal(cache[k], latent) and not np.array_equal(original, wave)
                replay, _ = render(model, row.copy(), styles[k], vector, latent)
                assert np.array_equal(replay, wave)
            row["delta_rms"] = np.sqrt(np.mean((wave-original)**2))
            save(row, wave)
            rows.append(row)
    write("pilot.csv", rows)
    np.savez(P / "pilot_latents.npz", **cache)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot", "grid"])
    args = parser.parse_args()
    start = perf_counter()
    torch.manual_seed(C["seed_base"])
    model = load()
    if args.stage == "pilot":
        extract(model)
        pilot(model)
    else:
        from grid import grid
        grid(model)
    print("Total s", perf_counter()-start, "peak RSS KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
