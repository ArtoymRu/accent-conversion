"""Leakage-controlled single-record extraction, frozen checkpoint heads."""

from pathlib import Path
import os, json, copy, time, resource, sys, subprocess
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
import soundfile as sf
import pandas as pd
import numpy as np
from .real import build
from .clp_prepare import digest, atomic

C = json.load(open("configs/tlp01.json"))
ROOT = Path(os.environ.get("JEPA_ROOT", "cache/jepa"))
R = Path("results/tlp01")
CACHE = Path("cache/tlp01")
MAN = Path("results/dataset_manifest.csv")


def panel():
    assert digest(MAN) == C["manifest"]
    d = pd.read_csv(MAN)

    def subset(role):
        return d[
            d.fold.isin(C[role + "_folds"]) & d.prompt.isin(C[role + "_prompts"])
        ].assign(role=role)

    a, b = subset("train"), subset("test")
    assert set(a.speaker).isdisjoint(b.speaker) and set(a.transcript).isdisjoint(
        b.transcript
    )
    z = pd.concat([a, b]).reset_index(drop=True)
    assert z.groupby(["role", "speaker"]).size().eq(8).all() and len(z) == 192
    return z


def extras(net):
    assert (
        digest(ROOT / "extras") == C["extras"]
        and digest(ROOT / "train.json") == C["training"]
    )
    w = load_file(ROOT / "extras")
    mapping = {
        "attn.output_proj": "attention.out_proj",
        "attn.": "attention.",
        "mlp.0": "feed_forward.intermediate_dense",
        "mlp.3": "feed_forward.output_dense",
        "norm_sa": "layer_norm",
        "norm_mlp": "final_layer_norm",
    }
    state = {}
    for k, v in w.items():
        if k.startswith("teacher_encoder."):
            k = k.removeprefix("teacher_encoder.")
            for a, b in mapping.items():
                k = k.replace(a, b)
            state[k] = v
    tea = copy.deepcopy(net.encoder)
    tea.load_state_dict(state, strict=True)
    tea.eval()
    return tea, w


def decode(z, mask, w):
    # One target group with all non-context tokens marked as targets, no pad.
    x = torch.where(mask[..., None], w["mask_token"], z).transpose(1, 2)
    visible = torch.ones_like(mask).unsqueeze(1).type_as(x)
    counts = F.conv1d(visible, x.new_ones(1, 1, 7), padding=3)
    scale = torch.where(counts > 0, 7 / (counts + 1e-8), torch.zeros_like(counts))
    for i in range(4):
        k = f"decoder.blocks.{i}.conv.conv."
        y = F.conv1d(x * visible, w[k + "weight"], w[k + "bias"], padding=3, groups=16) * scale
        y = F.gelu(F.layer_norm(y.transpose(1, 2), (384,))).transpose(1, 2)
        x = y if i == 0 else y + x
    return F.linear(x.transpose(1, 2), w["decoder.proj.weight"], w["decoder.proj.bias"])


def features(net, x):
    return net.feature_projection(net.feature_extractor(x).transpose(1, 2))


def stack(enc, x, valid):
    # Pre-residual FFNs, as in the authors' _forward_teacher.
    blocks = []
    hooks = [
        layer.feed_forward.register_forward_hook(lambda m, i, o: blocks.append(o))
        for layer in enc.layers[-8:]
    ]
    try:
        final = enc(x, attention_mask=valid).last_hidden_state
    finally:
        for h in hooks:
            h.remove()
    v = torch.stack(blocks)
    assert len(v) == 8
    mask = valid[None, :, :, None]
    mean = (v * mask).sum(2, keepdim=True) / mask.sum(2, keepdim=True)
    var = ((v - mean).square() * mask).sum(2, keepdim=True) / mask.sum(2, keepdim=True)
    return final, ((v - mean) / (var + 1e-5).sqrt()).mean(0)


def waveform(row):
    assert digest(row.audio_path) == row.sha256
    x, rate = sf.read(row.audio_path, dtype="float32")
    assert rate == 16000 and x.ndim == 1
    return x


def hole(x):
    n = (len(x) - 400) // 320 + 1
    a = (n - C["length"]) // 2
    b = a + C["length"]
    return n, a, b, slice(320 * a, 320 * (b - 1) + 400)


def prepare(x, proc, missing):
    n, a, b, h = hole(x)
    valid = torch.ones(1, n, dtype=torch.bool)
    values = x.copy()
    if missing:
        values[h] = 0
        valid[:, a - 1 : b + 1] = False
    return proc(values, sampling_rate=16000, return_tensors="pt").input_values, valid


def run_context(x, proc, net, w):
    signal, valid = prepare(x, proc, True)
    z, proxy = stack(net.encoder, features(net, signal), valid)
    return proxy, decode(z, ~valid, w) if w else None, z, valid


@torch.inference_mode()
def one(row, proc, net, teacher, w, check=False):
    x = waveform(row)
    n, a, b, h = hole(x)
    t = time.perf_counter()
    proxy, pred, z, valid = run_context(x, proc, net, w)
    context_s = time.perf_counter() - t
    if check:
        changed = x.copy()
        changed[h] = 0.8
        for l, r in zip((proxy, pred, z), run_context(changed, proc, net, w)[:3]):
            if l is not None:
                torch.testing.assert_close(l, r, atol=0, rtol=0)
    t = time.perf_counter()
    signal, all_valid = prepare(x, proc, False)
    _, clean = stack(teacher, features(net, signal), all_valid)
    target_s = time.perf_counter() - t
    obs = torch.cat(
        [
            proxy[:, a - 1 - C["neighbors"] : a - 1],
            proxy[:, b + 1 : b + 1 + C["neighbors"]],
        ],
        1,
    )
    payload = dict(context=obs[0].numpy(), target=clean[0].numpy())
    if pred is not None:
        payload["pretrained"] = pred[0, a:b].numpy()
    assert len(clean[0]) == n and all(np.isfinite(y).all() for y in payload.values())
    return payload, dict(
        frames=n,
        start=a,
        end=b,
        left=h.start,
        right=h.stop,
        context_s=context_s,
        target_s=target_s,
        perturbation_checked=check,
    )


def audit(net, w):
    repo = ROOT / "code"
    assert (
        subprocess.check_output(
            ["git", "-C", repo, "rev-parse", "HEAD"], text=True
        ).strip()
        == C["source"]
    )
    path = repo / "speech_jepa/modules.py"
    assert digest(path) == C["modules"]
    # Load only the hash-pinned decoder definitions. Exclude torchtune imports.
    scope = dict(torch=torch, nn=nn, F=F, dataclass=dataclass)
    exec(path.read_text()[path.read_text().index("def LayerNorm(") :], scope)
    decoder = scope["Decoder1d"](scope["D2vDecoderConfig"](), 768).eval()
    decoder.load_state_dict(
        {k[8:]: v for k, v in w.items() if k.startswith("decoder.")}, strict=True
    )
    z = torch.randn(1, 37, 768)
    mask = torch.zeros(1, 37, dtype=torch.bool)
    mask[:, 12:22] = True
    expected = decoder(
        torch.where(mask[..., None], w["mask_token"], z), torch.ones_like(mask)
    )
    actual = decode(z, mask, w)
    torch.testing.assert_close(expected, actual, rtol=1e-5, atol=1e-6)
    print("author decoder maximum error", float((expected - actual).abs().max()))
    entries = []
    for name, state in [("base", net.state_dict()), ("extras", w)]:
        for k, v in state.items():
            entries.append(
                dict(file=name, key=k, shape=str(list(v.shape)), parameters=v.numel())
            )
    pd.DataFrame(entries).to_csv(R / "checkpoint.csv", index=False)
    print(
        "decoder parameters",
        sum(v.numel() for k, v in w.items() if k.startswith("decoder.")),
    )
    print("teacher tensors", sum(k.startswith("teacher_encoder.") for k in w))


def main(mode, key):
    assert mode in ["smoke", "extract"]
    torch.manual_seed(C["seeds"][0])
    torch.set_num_threads(2)
    R.mkdir(exist_ok=True)
    manifest = panel()
    if mode == "smoke":
        manifest = manifest.iloc[:2]
    else:
        assert (
            digest(R / "manifest.csv") == Path("configs/tlp01.lock").read_text().strip()
        )
        assert (
            manifest.sha256.tolist() == pd.read_csv(R / "manifest.csv").sha256.tolist()
        )
    root = CACHE / key
    root.mkdir(exist_ok=True, parents=True)
    with torch.inference_mode():
        proc, net = build(key, True, components=True)
        teacher, w = extras(net) if key == "jepa" else (net.encoder, None)
        if w and mode == "smoke":
            audit(net, w)
        records = []
        for idx, row in enumerate(manifest.itertuples()):
            name = root / (row.sha256 + ".npz")
            meta = name.with_suffix(".json")
            if not (name.exists() and meta.exists()):
                values, info = one(row, proc, net, teacher, w, idx < 2)
                atomic(name, lambda p: np.savez(p, **values))
                info.update(sha256=row.sha256, cache=digest(name), encoder=key)
                atomic(meta, lambda p: p.write_text(json.dumps(info)))
            info = json.loads(meta.read_text())
            assert digest(name) == info["cache"] and info["sha256"] == row.sha256
            records.append(info)
            if idx < 2 or idx % 16 == 15:
                print(
                    idx + 1,
                    info["frames"],
                    round(info["context_s"] + info["target_s"], 4),
                    flush=True,
                )
        pd.DataFrame(records).to_csv(R / f"{mode}_{key}.csv", index=False)
    print("peak_rss_KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    main(*sys.argv[1:])
