"""File-atomic development runs. Store only reduced moments and sparse reference frames."""

import sys, time, resource, os, json, hashlib, importlib.metadata as md
import numpy as np, pandas as pd, torch
from .inv_audio import C, R, K, sha, audio, panel, view, Path
from .real import build


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def rms(x):
    return np.sqrt((x * x).sum(-1).mean())


def stats(x):
    x = x.astype(float)
    c = x - x.mean(0)
    eig = np.linalg.eigvalsh(c @ c.T)
    p = eig[eig > 0]
    p = p / max(p.sum(), 1e-30)
    return dict(
        variance=float(np.mean(c * c)),
        rank=np.exp(-p @ np.log(p)) if len(p) else 0.0,
        spread=rms(c),
        speed=rms(np.diff(x, axis=0)),
    )


def pair(x, y):
    a, b = x.astype(float), y.astype(float)
    return dict(distance=rms(a - b), cosine=1 - (unit(a) * unit(b)).sum(-1).mean())


def nce(x, y):
    a = unit(x).astype(float)
    b = unit(y).astype(float)
    m = a @ b.T / C["temperature"]
    positive = m.diagonal().copy()

    def loss():
        return (np.log(np.exp(m).sum(1)) - positive).mean()

    ce = loss()
    np.fill_diagonal(m, -np.inf)
    return dict(
        ce=ce,
        loss_norm=ce / np.log(len(x)),
        score=1 - ce / np.log(len(x)),
        printed=loss(),
    )


def static(r, model):
    x = audio(r)

    def run(k):
        z = model(view(x, k, r.sha256))
        assert z.shape == (13, (len(x) - 400) // 320 + 1, 768) and np.isfinite(z).all()
        return z

    z = run("clean")
    assert np.array_equal(z, run("clean"))
    rows = []
    out = {}
    base = [stats(v) for v in z]

    def compare(key, u, v):
        for l, (a, b) in enumerate(zip(u, v)):
            ref = rms(a.astype(float) - np.roll(a, len(a) // 2, 0))
            st = base[l] if u is z else stats(a)
            d = pair(a, b)
            rows.append(
                dict(
                    layer=l,
                    view=key,
                    n=len(a),
                    **nce(a, b),
                    **st,
                    **d,
                    ref=ref,
                    S=d["distance"] / ref,
                    scaled=d["distance"] / st["spread"]
                )
            )

    compare("identity", z, z)
    out["frames"] = z[:, np.linspace(0, z.shape[1] - 1, 16).astype(int)]
    for k in ["noise", "gain", "pitch"]:
        a = run(k)
        b = run(k + "2")
        compare(k, z, a)
        compare(k + "_two", a, b)
        if k == "pitch":
            s = run("sham")
            compare("sham", z, s)
            compare("pitch_controlled", s, a)
    return rows, out


def contract(mode, key):
    files = [
        "configs/" + x
        for x in ("inv.json", "inv_panel.csv", "real.json", "models.json", "tlp01.json")
    ]
    files += [
        "src/" + x + ".py"
        for x in (
            "inv_run",
            "inv_audio",
            "real",
            "encoders",
            "temporal",
            "context_intervention",
            "inv_predict",
        )
        if Path("src/" + x + ".py").exists()
        and (mode != "static" or x != "inv_predict")
    ]
    files += list((Path(os.environ["SNAPSHOTS"]) / key).glob("*.json"))
    return hashlib.sha256(
        json.dumps(
            [
                mode,
                key,
                [sha(p) for p in sorted(files, key=str)],
                [
                    md.version(p)
                    for p in (
                        "torch",
                        "numpy",
                        "transformers",
                        "scipy",
                        "praat-parselmouth",
                        "soundfile",
                    )
                ],
            ]
        ).encode()
    ).hexdigest()


@torch.inference_mode()
def main(mode, stage, key):
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    d = panel(stage)
    code = contract(mode, key)
    root = K / mode / key / code
    root.mkdir(parents=True, exist_ok=True)
    if mode == "static":
        model, norm = build(key, key == "jepa")
        process = static
        print("normalize", norm, flush=True)
    else:
        from .inv_predict import load, predict, temporal

        model = load()
        process = {"predict": predict, "temporal": temporal}[mode]
    log = []
    rows = []
    for r in d.itertuples():
        p = root / (r.sha256 + ".npz")
        check = p.with_suffix(".sha256")
        tic = time.monotonic()
        reuse = p.exists() and check.exists()
        if not reuse:
            data, out = process(r, model)
            tmp = p.with_suffix(".tmp.npz")
            np.savez(tmp, rows=json.dumps(data), **out)
            h = sha(tmp)
            tmp.replace(p)
            temp = check.with_suffix(".tmp")
            temp.write_text(h)
            temp.replace(check)
        assert sha(p) == check.read_text()
        with np.load(p, allow_pickle=False) as f:
            rows.extend(
                dict(model=key, speaker=r.speaker, utterance=r.utterance, **a)
                for a in json.loads(str(f["rows"]))
            )
        item = dict(
            speaker=r.speaker,
            utterance=r.utterance,
            file=str(p),
            sha256=sha(p),
            bytes=p.stat().st_size,
            reused=reuse,
            seconds=time.monotonic() - tic,
            rss_kib=resource.getrusage(0).ru_maxrss,
        )
        log.append(item)
        print(
            len(log),
            r.speaker,
            r.utterance,
            "reused",
            reuse,
            "s",
            round(item["seconds"], 3),
            "RSS KiB",
            item["rss_kib"],
            flush=True,
        )
    name = mode + "_" + stage + "_" + key
    pd.DataFrame(log).to_csv(R / (name + "_inventory.csv"), index=False)
    table = pd.DataFrame(rows)
    if mode == "static":
        z = np.stack([np.load(a["file"])["frames"] for a in log]).astype(float)
        refs = []
        for i, row in enumerate(d.itertuples()):
            sel = (d.speaker != row.speaker) & (d.utterance != row.utterance)
            refs.extend(
                dict(speaker=row.speaker, utterance=row.utterance, layer=l, between=v)
                for l, v in enumerate(
                    np.sqrt(((z[sel] - z[i]) ** 2).sum(-1).mean(-1)).mean(0)
                )
            )
        table = table.merge(pd.DataFrame(refs))
    assert np.isfinite(table.select_dtypes("number")).all().all()
    table.to_csv(R / (name + ".csv"), index=False)
    print(
        "wall",
        time.monotonic() - start,
        "cpu",
        time.process_time(),
        "peak_kib",
        resource.getrusage(0).ru_maxrss,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
