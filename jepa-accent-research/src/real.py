"""Resumable frozen inference, one model per process."""

import argparse, hashlib, json, os, resource, time
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.fft import dct
from .encoders import load_encoder
from .corpus import CFG

OUT = Path("results")
MODELS = json.load(open("configs/models.json"))
MODELS["mfcc"] = {"revision": "mfcc-v1"}
LOG = OUT / "logs"


def panel(stage):
    df = pd.read_csv(OUT / "dataset_manifest.csv")
    n, p = CFG["stages"][stage]
    return df[(df.language < n) & (df.prompt < p)].reset_index(drop=True)


def cache(key):
    return Path("cache/features") / key / MODELS[key]["revision"] / "mean16k-v1"


def mfcc(wave):
    frames = np.lib.stride_tricks.sliding_window_view(wave, 400)[::320]
    power = abs(np.fft.rfft(frames * np.hanning(400), n=512)) ** 2
    f = np.linspace(0, 8000, 257)
    edges = 700 * (np.geomspace(1, 1 + 8000 / 700, 42) - 1)
    h = np.diff(edges)
    left = (f[None] - edges[:-2, None]) / h[:-1, None]
    right = (edges[2:, None] - f[None]) / h[1:, None]
    filters = np.maximum(0, np.minimum(left, right))
    return dct(np.log(np.maximum(power @ filters.T, 1e-10)), norm="ortho", axis=1)[
        :, :13
    ].astype("f")[None]


def build(key, trust, *, components=False):
    if key == "mfcc":
        return mfcc, False
    import torch
    from huggingface_hub import snapshot_download

    torch.manual_seed(CFG["seed"])
    spec = MODELS[key].copy()
    weights = "model.safetensors" if key == "jepa" else "pytorch_model.bin"
    if key == "jepa" and not trust:
        raise ValueError("Review code, then pass --trust-jepa")
    folder = (
        Path(os.environ["SNAPSHOTS"]) / key
        if "SNAPSHOTS" in os.environ
        else Path(
            snapshot_download(
                spec["repo"],
                revision=spec["revision"],
                allow_patterns=[
                    weights,
                    "config.json",
                    "preprocessor_config.json",
                    "*.py",
                ],
            )
        )
    )
    checks = {weights: spec["sha256"]}
    if key == "jepa":
        checks.update(
            {
                "configuration_speech_jepa.py": "898b12f9d8af6b5ef810455285c75e0314d220d5d488d1afad1c58dddc8dfa47",
                "modeling_speech_jepa.py": "d22107ced7770cd46131fea56fa7e2be6ea7cc782493e2886ac6739f368b626b",
            }
        )
    for path, sha in checks.items():
        with (folder / path).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(path)
    spec["repo"] = str(folder.resolve())
    proc, model = load_encoder(spec, key == "jepa", "cpu")
    if components:
        return proc, model

    @torch.inference_mode()
    def forward(x):
        data = proc(x, sampling_rate=16000, return_tensors="pt")
        return torch.stack(
            model(**data, output_hidden_states=True, return_dict=True).hidden_states
        )[:, 0].numpy()

    return forward, proc.do_normalize


def run(key, stage, trust):
    rows = panel("pilot" if stage == "smoke" else stage)
    if stage == "smoke":
        rows = rows.sample(10, random_state=17)
    folder = cache(key)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = LOG / (key + "_benchmark.csv")
    smoke = stage == "smoke"
    if smoke and stamp.exists() and os.getenv("RECOMPUTE") != "1":
        return
    started = time.monotonic()
    net = None
    count = 0
    means = []
    samples = []
    for row in rows.itertuples():
        dest = folder / (row.sha256 + ".npz")
        if dest.exists() and not smoke:
            continue
        if net is None:
            net, norm = build(key, trust)
            load = time.monotonic() - started
            errors = []
            run_time = 0.0
        x, rate = sf.read(row.audio_path, dtype="float32")
        assert rate == 16000 and x.ndim == 1 and x.std() > 0
        begin = time.monotonic()
        y = net(x)
        elapsed = time.monotonic() - begin
        run_time += elapsed
        if not np.isfinite(y).all() or y.shape[1] != (len(x) - 400) // 320 + 1:
            raise ValueError(row)
        if smoke:
            errors.append(abs(y - net(x)).max())
            if errors[-1] > 1e-5:
                raise ValueError(errors)
        values = {"mean": y.mean(1)}
        if row.prompt < CFG["phone_prompts"]:
            ph = json.load(open(row.phones_path))
            idx = np.rint(
                [(0.5 * (r["start"] + r["end"]) - 0.0125) / 0.02 for r in ph]
            ).astype(int)
            idx = idx.clip(0, y.shape[1] - 1)
            valid = [
                i
                for i, r in enumerate(ph)
                if r["start"] <= idx[i] * 0.02 + 0.0125 < r["end"]
            ]
            values.update(
                frames=y[:, idx[valid]].astype("float16"),
                labels=np.array([ph[i]["phoneme"] for i in valid]),
            )
        if smoke:
            samples.append(
                dict(
                    model=key,
                    speaker=row.speaker,
                    utterance=row.utterance,
                    forward_s=elapsed,
                    frames=y.shape[1],
                    repeat_max_abs=errors[-1],
                )
            )
        if smoke and dest.exists():
            with np.load(dest) as stored:
                for k, v in values.items():
                    np.testing.assert_array_equal(stored[k], v)
        else:
            temp = dest.with_suffix(".tmp.npz")
            np.savez(temp, **values)
            temp.replace(dest)
        means.append(values["mean"])
        count += 1
        if count % 25 == 0:
            print(key, count, round(time.monotonic() - started, 2), flush=True)
    if smoke:
        sd = np.stack(means).std(0).mean(1).min()
        assert sd > 1e-6
        rec = dict(
            model=key,
            n=count,
            load_s=load,
            forward_s=run_time / count,
            peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            states=y.shape[0],
            channels=y.shape[2],
            sample_rate=16000,
            normalize=norm,
            min_state_sd=sd,
            max_repeat_error=max(errors),
            revision=MODELS[key]["revision"],
        )
        pd.DataFrame(samples).to_csv(LOG / (key + "_timings.csv"), index=False)
        print(rec)
        pd.DataFrame([rec]).to_csv(stamp, index=False)
    print("done", stage, key, count, round(time.monotonic() - started, 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["smoke", *CFG["stages"]])
    ap.add_argument("key", choices=list(MODELS))
    ap.add_argument("--trust-jepa", action="store_true")
    args = ap.parse_args()
    run(args.key, args.stage, args.trust_jepa)
