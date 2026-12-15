"""Verified frozen trajectories. Resume by clip under a content-addressed contract."""

import hashlib, json, resource, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from .inv_audio import audio, sha, panel
from .inv_run import contract
from .real import build

C = json.load(open("configs/geo.json"))
OUT = Path("results/geometry")
OLD = Path("results/invariance")


def sample(x, n):
    return x[np.linspace(0, len(x) - 1, n).astype(int)]


def save(rows, name):
    OUT.mkdir(exist_ok=True)
    p = OUT / (name + ".csv")
    t = p.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(t, index=False)
    t.replace(p)


def reference(model):
    files = pd.read_csv(OLD / f"static_dev_{model}_inventory.csv").rename(
        columns={"sha256": "ref_sha"}
    )
    d = panel("dev").merge(
        files[["speaker", "utterance", "file", "ref_sha"]], validate="1:1"
    )
    assert len(d) == 48
    return d


def sparse(r):
    assert sha(r.file) == r.ref_sha
    with np.load(r.file) as f:
        return f["frames"]


def load(model):
    inv = pd.read_csv(OUT / f"private_{model}.csv")
    rows = reference(model).merge(inv, validate="1:1")
    assert len(rows) == 48
    xs = []
    for r in rows.itertuples():
        assert sha(r.path) == r.digest
        x = np.load(r.path, mmap_mode="r")
        assert x.shape == (15, r.frames, 768)
        xs.append(x)
    return rows, xs


@torch.inference_mode()
def main(model):
    assert model in C["models"]
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    spec = [contract("static", model), sha(__file__), sha("configs/geo.json")]
    root = (
        Path("cache/geo")
        / model
        / hashlib.sha256(json.dumps(spec).encode()).hexdigest()
    )
    root.mkdir(exist_ok=True, parents=True)
    proc, net = build(model, model == "jepa", components=True)
    pre, outputs = {}, {}

    def hook(l):
        def capture(m, args, out):
            pre[l] = torch.nn.functional.layer_norm(
                args[0], m.normalized_shape, eps=m.eps
            )
            outputs[l] = out

        return capture

    arch = []
    for l, b in enumerate(net.encoder.layers, 1):
        m = b.final_layer_norm
        if l in C["layers"]:
            m.register_forward_hook(hook(l))
        arch.append(
            dict(
                model=model,
                layer=l,
                processor_norm=proc.do_normalize,
                block=type(b).__name__,
                eps=m.eps,
                bias_norm=m.bias.norm().item(),
                scale_min=m.weight.min().item(),
                scale_max=m.weight.max().item(),
                scale_norm=m.weight.norm().item(),
            )
        )
    save(arch, "architecture_" + model)
    rows = []
    for r in reference(model).itertuples():
        tick = time.monotonic()
        wav = audio(r)
        p = root / (r.sha256 + ".npy")
        check = p.with_suffix(".sha256")
        reuse = p.exists() and check.exists() and sha(p) == check.read_text()
        if not reuse:
            states = net(
                **proc(wav, sampling_rate=16000, return_tensors="pt"),
                output_hidden_states=True,
                return_dict=True,
            ).hidden_states
            for l in C["layers"]:
                assert torch.equal(states[l], outputs[l])
                m = net.encoder.layers[l - 1].final_layer_norm
                torch.testing.assert_close(
                    pre[l] * m.weight + m.bias, states[l], atol=1e-5, rtol=1e-5
                )
            z = torch.stack([*states, *[pre[l] for l in C["layers"]]])[:, 0].numpy()
            assert np.isfinite(z).all() and z.shape == (
                15,
                (len(wav) - 400) // 320 + 1,
                768,
            )
            assert np.array_equal(np.stack([sample(x, 16) for x in z[:13]]), sparse(r))
            t = p.with_suffix(".tmp.npy")
            np.save(t, z)
            h = sha(t)
            t.replace(p)
            t = check.with_suffix(".tmp")
            t.write_text(h)
            t.replace(check)
        a = np.load(p, mmap_mode="r")
        assert np.array_equal(np.stack([sample(x, 16) for x in a[:13]]), sparse(r))
        rows.append(
            dict(
                model=model,
                speaker=r.speaker,
                utterance=r.utterance,
                sha256=r.sha256,
                path=p,
                digest=sha(p),
                bytes=p.stat().st_size,
                frames=a.shape[1],
                reused=reuse,
                elapsed=time.monotonic() - tick,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        )
        print(
            len(rows), r.speaker, r.utterance, a.shape, rows[-1]["elapsed"], flush=True
        )
    save(rows, "private_" + model)


if __name__ == "__main__":
    main(sys.argv[1])
