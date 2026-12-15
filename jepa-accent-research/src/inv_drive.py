"""Post-hoc check of realized drive after deletion. No neural inference."""

from .inv_audio import C, R, panel, audio, view, f0, harmonic, S
import pandas as pd, numpy as np


def drive(r):
    x = audio(r)
    n = (len(x) - 400) // 320 + 1
    a = (n - 8) // 2
    b = a + 8
    left, right = a * 320, (b - 1) * 320 + 400
    x[left:right] = 0
    t, v = f0(x)
    for family in ["AM", "FM"]:
        for f in C["rates"]:
            z = view(x, family + str(f), r.sha256)
            z[left:right] = 0
            if family == "FM":
                _, w = f0(z)
                ok = (w > 0) & (v > 0) & ((t * S < left) | (t * S >= right))
                u = t[ok]
                delta = 12 * np.log2(w[ok] / v[ok])
            else:
                ii = np.flatnonzero(abs(x) > 1e-5)[::16]
                u = ii / S
                delta = z[ii] / x[ii] - 1
            near = (u * S >= (a - 12) * 320) & (u * S < (b + 11) * 320 + 400)
            amp, res = harmonic(u, delta, f)
            yield dict(
                speaker=r.speaker,
                utterance=r.utterance,
                family=family,
                rate=f,
                amplitude=amp,
                resid=res,
                visible_rms=np.mean(delta**2) ** 0.5,
                near_rms=np.mean(delta[near] ** 2) ** 0.5 if near.any() else np.nan,
                near_n=near.sum(),
            )


if __name__ == "__main__":
    d = pd.DataFrame(row for r in panel("pilot").itertuples() for row in drive(r))
    d.to_csv(R / "drive.csv", index=False)
    print(d.groupby(["family", "rate"]).median(numeric_only=True).round(4).to_string())
    print("missing near", d.near_rms.isna().sum())
