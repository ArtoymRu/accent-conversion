"""Independent audio scoring. Validate the accent readout before opening grid scores."""
import argparse
from time import perf_counter

import jiwer
import numpy as np
import soundfile as sf
import torch
import torchaudio
from speechbrain.lobes.features import Fbank
from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
from speechbrain.processing.features import InputNormalization

from common import C, GROUPS, P, key, read, write
from fetch import digest


def load(path):
    wave, rate = sf.read(path, dtype="float32")
    return torchaudio.functional.resample(torch.from_numpy(wave), rate, 16000).unsqueeze(0)


def unit(v):
    norm = np.linalg.norm(v)
    assert np.isfinite(norm) and norm > 0
    return v / norm


class Encoder:
    """Follow each model's hyperparams.yaml, without executing downloaded code."""
    def __init__(self, name):
        self.feats = Fbank(n_mels=80).eval()
        self.norm = InputNormalization(norm_type="sentence", std_norm=False).eval()
        self.model = ECAPA_TDNN(80, channels=[1024]*4 + [3072],
                                activation=torch.nn.LeakyReLU if name == "accent" else torch.nn.ReLU)
        state = torch.load(P / name / "embedding_model.ckpt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()

    def __call__(self, audio):
        lengths = torch.ones(1)
        x = self.norm(self.feats(audio), lengths)
        return unit(self.model(x, lengths).flatten().numpy().astype(float))


def real():
    enc = Encoder("accent")
    spk = Encoder("speaker")
    panel = read("panel.csv")
    vec = {key(r): (spk if r["role"] == "enroll" else enc)(load(P/"real"/(key(r)+".flac")))
           for r in panel if r["role"] != "condition"}
    means = {}
    for name in GROUPS:
        for role in ("fit", "enroll"):
            samples = [vec[key(r)] for r in panel if r["group"] == name and r["role"] == role]
            means[name+role] = unit(np.mean(samples, axis=0))
    rows = []
    for r in panel:
        if r["role"] == "check":
            src = r["group"]
            other = next(g for g in GROUPS if g != src)
            margin = vec[key(r)] @ (means[src+"fit"] - means[other+"fit"])
            rows.append(dict(id=key(r), speaker=r["speaker"], group=src,
                             true_margin=margin, correct=int(margin > 0)))
    write("real_check.csv", rows)
    for group in GROUPS:
        sub = [r for r in rows if r["group"] == group]
        print(group, sum(r["correct"] for r in sub), "/", len(sub),
              "mean true margin", np.mean([r["true_margin"] for r in sub]))
    np.savez(P/"means.npz", **means)


class Recognizer:
    def __init__(self):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.proc = WhisperProcessor.from_pretrained(P/"asr", local_files_only=True)
        self.model = WhisperForConditionalGeneration.from_pretrained(P/"asr", local_files_only=True).eval()

    def __call__(self, wave, text):
        x = self.proc(wave[0].numpy(), sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        ids = self.model.generate(**x, do_sample=False, num_beams=1, max_new_tokens=64)
        pred = self.proc.batch_decode(ids, skip_special_tokens=True)[0]
        norm = self.proc.tokenizer.normalize
        s = jiwer.process_words(norm(text), norm(pred))
        return dict(reference=norm(text), hypothesis=norm(pred), words=len(norm(text).split()),
                    errors=s.substitutions+s.deletions+s.insertions, wer=s.wer)


def score(pilot=False):
    asr = Recognizer()
    if not pilot:
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        quality = ort.InferenceSession(str(P/"mos"/"utmos22_strong.onnx"), options,
                                       providers=["CPUExecutionProvider"])
        means = np.load(P/"means.npz")
        enc, spk = Encoder("accent"), Encoder("speaker")
        checks = read("real_check.csv")
        valid = all(np.mean([int(r["correct"]) for r in checks if r["group"] == group])
                    >= C["accent_min_accuracy_each"] for group in GROUPS)
        print("Accent validity screen passed", valid)
    rows = []
    for r in read("pilot.csv" if pilot else "audio.csv"):
        path = P/"audio"/(r["id"]+".wav")
        assert digest(path) == r["wav_sha256"]
        wave = load(path)
        stats = asr(wave, C["texts"][int(r["text_id"])])
        if not pilot:
            src, tgt = r["source"], r["target"]
            stats.update(target_margin=enc(wave) @ (means[tgt+"fit"] - means[src+"fit"]),
                         screen_pass=int(valid), speaker_cos=spk(wave) @ means[src+"enroll"],
                         utmos=float(quality.run(["mos"], {"wave": wave.numpy()})[0].item()))
        rows.append({**{k:r[k] for k in ["id","source","target","speaker","text_id","method","strength"]},
                     **stats})
        print(r["id"], stats["hypothesis"], stats["errors"])
    write("pilot_asr.csv" if pilot else "scores.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["real", "pilot", "grid"])
    args = parser.parse_args()
    t = perf_counter()
    with torch.inference_mode():
        if args.stage == "real":
            real()
        else:
            score(args.stage == "pilot")
    print("Elapsed s", perf_counter()-t)
