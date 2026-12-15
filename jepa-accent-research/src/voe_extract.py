"""Cache immutable original teacher slices separately from donor-only predictions."""

from pathlib import Path
import hashlib, sys, time, resource, json, os, importlib.metadata as md
import soundfile as sf, parselmouth, torch
import numpy as np, pandas as pd
from scipy.fft import dct
from .voe_select import C, CACHE, OUT, save, sha
from .inv_predict import load, inputs
from .temporal import stack, decode
from .real import build

N = C["canvas"]
L = C["length"]
A = (N - L) // 2
B = A + L
SIZE = (N - 1) * 320 + 400
HIDDEN = slice(320 * A, 320 * (B - 1) + 400)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def contract(stage):
    files = [
        Path("configs") / f
        for f in ["models.json", "real.json", "tlp01.json", "voe.json"]
    ]
    files += [
        Path("src") / (f + ".py")
        for f in [
            "voe_select",
            "voe_extract",
            "temporal",
            "inv_predict",
            "real",
            "encoders",
        ]
    ]
    files += [OUT / stage / "events.csv"]
    for m in ["jepa", "hubert"]:
        files.extend(sorted((Path(os.environ["SNAPSHOTS"]) / m).glob("*.json")))
    versions = {
        k: md.version(k)
        for k in [
            "torch",
            "transformers",
            "numpy",
            "scipy",
            "soundfile",
            "praat-parselmouth",
        ]
    }
    return hashlib.sha256(
        json.dumps(([sha(p) for p in files], versions)).encode()
    ).hexdigest()


def layout(mode):
    gap = C["guard"] if mode == "guard" else 0
    n = C["per_side"]
    r = C["near"]
    left = (
        np.arange(A - 1 - gap - (n if mode != "left" else n * 2), A - 1 - gap)
        if mode != "right"
        else np.array([], int)
    )
    right = (
        np.arange(B + 1 + gap, B + 1 + gap + (n if mode != "right" else n * 2))
        if mode != "left"
        else np.array([], int)
    )
    valid = np.zeros(N, bool)
    valid[np.r_[left, right]] = True
    keep = np.zeros(SIZE, bool)
    for k in np.flatnonzero(valid):
        keep[k * 320 : k * 320 + 400] = True
    assert np.array_equal(
        valid, [keep[k * 320 : k * 320 + 400].all() for k in range(N)]
    )
    assert valid.sum() == 32 and not keep[HIDDEN].any()
    if mode == "left":
        assert not keep[HIDDEN.start :].any()
    if mode == "right":
        assert not keep[: HIDDEN.stop].any()
    near = [i for i in [left[-r:], right[:r]] if len(i)]
    return keep, torch.from_numpy(valid)[None], near


def erase(crop, keep, sham=False):
    if not sham:
        return np.where(keep, crop, np.float32(0))
    out = np.zeros_like(crop)
    edges = np.diff(np.r_[0, keep.astype(int), 0])
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        out[a:b] = crop[a:b]
    return out


def acoustic(blocks):
    # Each block is contiguous. No spectrum or pitch window crosses a join.
    fr = np.concatenate(
        [np.lib.stride_tricks.sliding_window_view(x, 400)[::320] for x in blocks]
    )
    spec = abs(np.fft.rfft(fr * np.hanning(400), 512)) ** 2
    hz = np.linspace(0, 8000, 257)
    m = np.geomspace(1, 1 + 8000 / 700, 28)
    ramp = (1 + hz[:, None] / 700 - m[:-1]) / np.diff(m)
    mel = np.maximum(0, np.minimum(ramp[:, :-1], 1 - ramp[:, 1:]))
    cep = dct(np.log(np.maximum(spec @ mel, 1e-12)), norm="ortho")[:, 1:13].mean(0)
    rms = np.sqrt(np.mean(np.concatenate(blocks).astype(float) ** 2))
    pitch = np.concatenate(
        [
            parselmouth.Sound(x.astype(float), 16000)
            .to_pitch(time_step=0.005, pitch_floor=65, pitch_ceiling=450)
            .selected_array["frequency"]
            for x in blocks
        ]
    )
    return dict(
        mfcc=cep,
        energy=np.log(max(rms, 1e-10)),
        f0=np.median(pitch[pitch > 0]) if (pitch > 0).any() else 0.0,
    )


def hubert(wave, hub, valid, idx):
    proc, net = hub
    y = proc(wave, sampling_rate=16000, return_tensors="pt").input_values
    h = net.feature_projection(net.feature_extractor(y).transpose(1, 2))
    return (
        net.encoder(h, attention_mask=valid.clone())
        .last_hidden_state[0, idx]
        .mean(0)
        .numpy()
    )


def shifted(enc, offset):
    # Use the actual original contiguous RoPE rows, even though the input canvas is fixed.
    def shift(mod, args, out):
        c, s = mod.forward(N + offset, args[1])
        return c[offset:], s[offset:]

    return enc.rotary.register_forward_hook(shift)


def reference(x, a, model, hub):
    h = inputs(x, model)
    valid = torch.ones(h.shape[:2], dtype=torch.bool)
    _, teacher = stack(model[2], h, valid)
    out = dict(clean=teacher[0, a : a + L].numpy())
    patch = x[a * 320 : (a + L - 1) * 320 + 400].copy()
    assert len(patch) == 2640
    z = np.zeros(SIZE, np.float32)
    z[HIDDEN] = patch
    h = inputs(z, model)
    valid = torch.ones((1, N), dtype=torch.bool)
    _, isolated = stack(model[2], h, valid)
    out["isolated"] = isolated[0, A:B].numpy()
    valid = torch.ones((1, L), dtype=torch.bool)
    out["student"] = (
        model[1]
        .encoder(inputs(patch, model), attention_mask=valid)
        .last_hidden_state[0]
        .mean(0)
        .numpy()
    )
    out["hubert"] = hubert(patch, hub, valid, slice(None))
    return dict(**out, **acoustic([patch]))


def infer(y, offset, model, hub, valid, near):
    h = inputs(y, model)
    _, net, tea, head = model
    hooks = [shifted(e, offset) for e in [net.encoder, tea]]
    try:
        student = net.encoder(h, attention_mask=valid).last_hidden_state
        pred = decode(student, ~valid, head)[0, A:B].numpy()
        _, target = stack(tea, h, valid)
    finally:
        for hook in hooks:
            hook.remove()
    idx = np.concatenate(near)
    blocks = [y[i[0] * 320 : i[-1] * 320 + 400] for i in near]
    return dict(
        head=pred,
        proxy=target[0, idx].numpy(),
        indices=idx,
        student=student[0, idx].mean(0).numpy(),
        hubert=hubert(y, hub, valid, idx),
        **acoustic(blocks),
    )


def donor(x, a, mode, model, hub):
    offset = a - A
    crop = x[offset * 320 : offset * 320 + SIZE].copy()
    assert offset >= 0 and crop.size == SIZE
    keep, valid, near = layout(mode)
    u = erase(crop, keep)
    altered = crop.copy()
    altered[~keep] = np.random.default_rng(C["seed"]).uniform(-1, 1, (~keep).sum())
    v = erase(altered, keep, True)
    assert np.array_equal(u, v) and not np.array_equal(crop[HIDDEN], altered[HIDDEN])
    q = infer(u, offset, model, hub, valid, near)
    sham = infer(v, offset, model, hub, valid, near)
    for key in q:
        assert np.array_equal(q[key], sham[key]), key
    return dict(
        **q,
        sham=sham["head"],
        input_sha=digest(u),
        substitution_sha=digest(v),
        visible_samples=keep.sum(),
        visible_frames=valid.sum().item(),
    )


def checked(p):
    check = p.with_suffix(".sha256")
    assert sha(p) == check.read_text()
    with np.load(p, allow_pickle=False) as f:
        return dict(f)


def extract(stage, modes):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    model = load()
    hub = build("hubert", False, components=True)
    root = CACHE / "features" / stage / contract(stage)
    root.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(OUT / stage / "events.csv")
    rows = []
    for r in d.itertuples():
        f = CACHE / "audio" / (r.sha256 + ".flac")
        assert sha(f) == r.sha256
        x, sr = sf.read(f, dtype="float32")
        assert sr == 16000 and x.ndim == 1 and len(x) == round(16000 * r.duration)
        for mode in ["reference", *modes]:
            t = time.monotonic()
            p = root / (r.sha256 + f"-{r.a}-{mode}.npz")
            check = p.with_suffix(".sha256")
            reuse = p.exists() and check.exists() and sha(p) == check.read_text()
            if not reuse:
                obj = (
                    reference(x, r.a, model, hub)
                    if mode == "reference"
                    else donor(x, r.a, mode, model, hub)
                )
                assert all(
                    np.isfinite(v).all() for v in obj.values() if not isinstance(v, str)
                )
                tmp = p.with_suffix(".tmp.npz")
                np.savez(tmp, **obj)
                sig = sha(tmp)
                tmp.replace(p)
                tmp = check.with_suffix(".part")
                tmp.write_text(sig)
                tmp.replace(check)
            val = checked(p)
            key = "clean" if mode == "reference" else "head"
            assert val[key].shape == (8, 768)
            extra = {}
            if mode != "reference":
                assert (
                    np.array_equal(val["sham"], val["head"])
                    and val["input_sha"] == val["substitution_sha"]
                )
                extra = {
                    k: val[k].item()
                    for k in [
                        "input_sha",
                        "substitution_sha",
                        "visible_samples",
                        "visible_frames",
                    ]
                }
                extra.update(
                    sham_sha=digest(val["sham"]),
                    indices=" ".join(str(i + r.a - A) for i in val["indices"]),
                )
            else:
                extra.update(isolated_sha=digest(val["isolated"]))
            rows.append(
                dict(
                    speaker=r.speaker,
                    utterance=r.utterance,
                    mode=mode,
                    path=str(p),
                    sha256=sha(p),
                    tensor_sha=digest(val[key]),
                    bytes=p.stat().st_size,
                    reused=reuse,
                    seconds=time.monotonic() - t,
                    rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    **extra,
                )
            )
        print(
            r.Index,
            r.speaker,
            r.utterance,
            round(sum(v["seconds"] for v in rows[-len(modes) - 1 :]), 2),
            flush=True,
        )
    save(rows, stage + ("/direction_inventory" if "left" in modes else "/inventory"))


if __name__ == "__main__":
    with torch.inference_mode():
        extract(
            sys.argv[1],
            ["left", "right"] if "direction" in sys.argv else ["primary", "guard"],
        )
