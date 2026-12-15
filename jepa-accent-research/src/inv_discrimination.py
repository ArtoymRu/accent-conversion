"""Exploratory same-speaker, different-prompt target discrimination with time controls."""

from .inv_reduce import R, check, estimate
import numpy as np, pandas as pd


def velocity(x):
    v = np.diff(x, axis=1).reshape(len(x), -1)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def run():
    inv, _ = check("predict", "dev", "jepa")
    rows = []
    for L in [4, 8]:
        for view in ["clean", "noise"]:
            arr = []
            for r in inv.itertuples():
                with np.load(r.file) as f:
                    arr.append(
                        [f[f"{L}_full_predictor_{view}"], f[f"{L}_full_target_clean"]]
                    )
            p, t = np.stack(arr).astype(float).transpose(1, 0, 2, 3)
            for label, u in [
                ("actual", p),
                ("reverse", p[:, ::-1]),
                ("mean", np.repeat(p.mean(1, keepdims=True), L, axis=1)),
            ]:
                sim = velocity(u) @ velocity(t).T
                for i, r in enumerate(inv.itertuples()):
                    other = np.flatnonzero(
                        (inv.speaker == r.speaker) & (inv.utterance != r.utterance)
                    )
                    assert len(other) == 3
                    ids = np.r_[i, other]
                    dist = ((u[i] - t[ids]) ** 2).sum((1, 2))
                    values = sim[i, ids]
                    rows.append(
                        dict(
                            length=L,
                            view=view,
                            method=label,
                            speaker=r.speaker,
                            utterance=r.utterance,
                            hit=float(dist[0] < min(dist[1:])),
                            velocity_hit=float(values[0] == values.max())
                            / (values == values.max()).sum(),
                            velocity_margin=values[0] - values[1:].mean(),
                        )
                    )
    d = pd.DataFrame(rows)
    d.to_csv(R / "discrimination.csv", index=False)
    out = pd.DataFrame(
        [
            dict(length=l, view=v, method=k, metric=m, **estimate(a, m))
            for (l, v, k), a in d.groupby(["length", "view", "method"])
            for m in ["hit", "velocity_hit", "velocity_margin"]
        ]
    )
    out.to_csv(R / "discrimination_summary.csv", index=False)
    print(out.query("length==8").round(4).to_string(index=False))


if __name__ == "__main__":
    run()
