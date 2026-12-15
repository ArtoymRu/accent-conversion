"""Short-gap frozen predictor. No unmasked representations enter prediction."""

import torch
import numpy as np
from scipy.ndimage import uniform_filter1d
from .inv_audio import C, audio, view
from .temporal import stack, features, load_decoder, extras, decode, build
from .context_intervention import support, quality


def load():
    proc, net = build("jepa", True, components=True)
    teacher, w = extras(net)
    return proc, net, teacher, load_decoder(w)


def inputs(x, model):
    proc, net, _, _ = model
    return features(net, proc(x, sampling_rate=16000, return_tensors="pt").input_values)


def whole(x, model):
    _, net, teacher, _ = model
    h = inputs(x, model)
    valid = torch.ones(h.shape[:2], dtype=torch.bool)
    e = net.encoder(h, attention_mask=valid).last_hidden_state
    t, y = stack(teacher, h, valid)
    return {k: v[0].numpy() for k, v in [("student", e), ("ema", t), ("target", y)]}


def deleted(x, model, a, b, geometry, k, h):
    _, net, _, decoder = model
    n = (len(x) - 400) // 320 + 1
    keep, valid = support(len(x), n, a, b, geometry)

    def erase(u):
        z = u.copy()
        z[~keep] = 0
        z = view(z, k, h)
        z[~keep] = 0
        return z

    def infer(v):
        z = net.encoder(inputs(v, model), attention_mask=valid).last_hidden_state
        pred = decode(z, ~valid, decoder)[0, a:b]
        m = (b - a) // 2
        return (
            pred.numpy(),
            torch.cat([z[0, a - 1 - m : a - 1], z[0, b + 1 : b + 1 + m]]).numpy(),
        )

    u = erase(x)
    changed = x.copy()
    changed[~keep] = 0.8
    v = erase(changed)
    assert np.array_equal(u, v)
    p, c = infer(u)
    # Verify decoder determinism on counterfactuals, beyond identical erased inputs.
    if k == "clean":
        q, _ = infer(v)
        assert np.array_equal(p, q)
    return p, c


def compare(ref, z):
    from .inv_run import stats, pair

    out = pair(ref, z)
    st = stats(ref)
    out.update(st)
    out["scaled"] = out["distance"] / max(st["spread"], 1e-12)
    out["speed_after"] = stats(z)["speed"]
    return out


def score(p, t):
    return quality(p.astype(float), t.astype(float))


def predict(r, model):
    x = audio(r)
    h = r.sha256
    states = {
        k: whole(view(x, k, h), model)
        for k in ["clean", "sham", "pitch", "gain", "noise"]
    }
    n = len(states["clean"]["target"])
    assert n == (len(x) - 400) // 320 + 1
    rows = []
    out = {}
    for L, geo in [(l, "full") for l in C["lengths"]] + [(8, "bilateral")]:
        a = (n - L) // 2
        b = a + L
        gaps = {}
        for k, s in states.items():
            if geo != "full" and k not in ["clean", "noise"]:
                continue
            p, c = deleted(x, model, a, b, geo, k, h)
            g = {name: z[a:b] for name, z in s.items()}
            for name in ["student", "target"]:
                for width in C["smooth"]:
                    g[name + str(width)] = uniform_filter1d(
                        s[name], size=width, axis=0
                    )[a:b]
            g.update(
                predictor=p,
                visible=c,
                constant=np.repeat(g["target"].mean(0, keepdims=True), L, axis=0),
            )
            gaps[k] = g
        for k, g in gaps.items():
            ref = gaps["sham" if k == "pitch" else "clean"]
            for name, v in g.items():
                uid = f'{L}_{geo}_{name}_{"sham" if k=="pitch" else "clean"}'
                out[uid] = ref[name]
                vals = compare(ref[name], v)
                # A uses the full transformed EMA, B fixes the baseline EMA.
                row = dict(length=L, geometry=geo, view=k, space=name, uid=uid, **vals)
                if not name.startswith("student") and name not in ["visible", "ema"]:
                    for cond, t in [("A", g["target"]), ("B", ref["target"])]:
                        row.update({cond + "_" + m: y for m, y in score(v, t).items()})
                else:
                    row.update(
                        {
                            cond + "_" + m: 0.0
                            for cond in ["A", "B"]
                            for m in ("velocity", "variance", "center_cosine", "nmse")
                        }
                    )
                    row["no_fidelity"] = True
                row.setdefault("no_fidelity", False)
                rows.append(row)
                out[f"{L}_{geo}_{name}_{k}"] = v
    return rows, out


def temporal(r, model):
    from .inv_audio import R
    from .inv_run import pair, rms
    import pandas as pd

    x = audio(r)
    h = r.sha256
    rows = []
    for family in ["FM", "AM"]:
        if not pd.read_csv(R / "gate.csv").set_index("family").loc[family, "passed"]:
            continue
        k = "sham" if family == "FM" else "clean"
        base = whole(view(x, k, h), model)
        n = len(base["target"])
        t = (320 * np.arange(n) + 199.5) / 16000
        a = (n - 8) // 2
        b = a + 8
        p0, _ = deleted(x, model, a, b, "full", k, h)
        for f in C["rates"]:
            key = family + str(f)
            y = view(x, key, h)
            v = whole(y, model)
            p, _ = deleted(x, model, a, b, "full", key, h)
            for name in [
                "student",
                "ema",
                "target",
                "predictor",
                "target_gap",
                "student_gap",
            ]:
                gap = name == "predictor" or name.endswith("_gap")
                if name == "predictor":
                    u, w = p0, p
                elif gap:
                    u, w = base[name[:-4]][a:b], v[name[:-4]][a:b]
                else:
                    u, w = base[name], v[name]
                d = pair(u, w)
                ref = rms(u.astype(float) - np.roll(u, len(u) // 2, 0))
                X = np.stack(
                    [np.ones(n), np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t)],
                    1,
                )
                fit = (
                    0
                    if gap
                    else np.linalg.norm(
                        np.linalg.lstsq(X, w.astype(float) - u, rcond=None)[0][1:]
                    )
                    / ref
                )
                rows.append(
                    dict(
                        family=family,
                        rate=f,
                        space=name,
                        S=d["distance"] / ref,
                        ref=ref,
                        harmonic=fit,
                        short_gap=gap,
                        local_drive=np.sqrt(np.mean(X[a:b, 1] ** 2)),
                        **d,
                    )
                )
    return rows, {}
