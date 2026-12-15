"""Post-hoc noise control. Choose smoother interpolation using other speakers AND prompts."""

import numpy as np, pandas as pd
from .inv_reduce import R, check, estimate
from .context_intervention import quality


def run():
    inv, d = check("predict", "dev", "jepa")
    keys = [
        f"8_full_{s}_{k}"
        for s in ["target", "target7", "target13", "predictor", "student3"]
        for k in ["noise", "clean"]
    ]
    z = {k: [] for k in keys}
    for r in inv.itertuples():
        with np.load(r.file) as file:
            for k in z:
                z[k].append(file[k])
    z = {k[7:]: np.stack(v).astype(float) for k, v in z.items()}

    def energy(v):
        return (v**2).sum((1, 2))

    def dist(x, y):
        return np.sqrt(energy(x - y) / 8)

    t = z["target_clean"]
    p = z["predictor_clean"]
    a = z["target7_clean"] - t
    b = z["target13_clean"] - z["target7_clean"]
    # roots of mean NMSE(mix) - mean NMSE(predictor) = 0
    poly = np.stack(
        [energy(b), 2 * (a * b).sum((1, 2)), energy(a) - energy(p - t)]
    ) / energy(t)
    rows = []
    for i, r in enumerate(inv.itertuples()):
        gallery = (
            (inv.speaker != r.speaker) & (inv.utterance != r.utterance)
        ).to_numpy()
        roots = np.roots(poly[:, gallery].mean(1))
        ok = [x.real for x in roots if x.imag == 0 and 0 <= x.real <= 1]
        assert len(ok) == 1
        w = ok[0]

        def mix(k):
            return (1 - w) * z["target7_" + k] + w * z["target13_" + k]

        def sens(x, y):
            return dist(x[i : i + 1], y[i : i + 1])[0] / dist(x[gallery], x[i]).mean()

        s = sens(mix("clean"), mix("noise"))
        sp = sens(p, z["predictor_noise"])
        se = sens(z["student3_clean"], z["student3_noise"])
        q = quality(mix("clean")[i], t[i])
        qp = quality(p[i], t[i])
        rows.append(
            dict(
                speaker=r.speaker,
                utterance=r.utterance,
                weight13=w,
                mix_S=s,
                predictor_S=sp,
                delta=sp - s,
                student3_delta=sp - se,
                mix_nmse=q["nmse"],
                nmse_delta=qp["nmse"] - q["nmse"],
                mix_velocity=q["velocity"],
                mix_variance=q["variance"],
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(R / "match.csv", index=False)
    out = pd.DataFrame([dict(metric=k, **estimate(df, k)) for k in df.columns[2:]])
    print(out.round(5).to_string(index=False))
    out.to_csv(R / "match_effects.csv", index=False)


if __name__ == "__main__":
    run()
