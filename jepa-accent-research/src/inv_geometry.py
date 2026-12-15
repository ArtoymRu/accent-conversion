"""Post-hoc clean self-identification on the same 16 relative frames before/after centering."""

import sys
import numpy as np, pandas as pd
from .inv_run import nce, unit
from .inv_reduce import summary, check, C, R


def run(stage):
    rows = []
    for model in C["models"]:
        inv, _ = check("static", stage, model)
        z = np.stack([np.load(r.file)["frames"] for r in inv.itertuples()]).astype(
            float
        )
        for i, r in enumerate(inv.itertuples()):
            gallery = z[
                (inv.speaker != r.speaker) & (inv.utterance != r.utterance)
            ].mean((0, 2))
            for l, x in enumerate(z[i]):
                u = x - x.mean(0)
                v = x - gallery[l]
                rows.append(
                    dict(
                        model=model,
                        speaker=r.speaker,
                        utterance=r.utterance,
                        layer=l,
                        raw=nce(x, x)["score"],
                        centered=nce(u, u)["score"],
                        gallery_centered=nce(v, v)["score"],
                        mean_fraction=(x.mean(0) ** 2).sum() / (x * x).sum(1).mean(),
                        offdiag=((unit(x) @ unit(x).T).sum() - 16) / 240,
                    )
                )
    d = pd.DataFrame(rows)
    d["gain"] = d.gallery_centered - d.raw
    d.to_csv(R / f"geometry_{stage}.csv", index=False)
    a = pd.DataFrame(
        summary(
            d,
            ["model", "layer"],
            ["raw", "centered", "gallery_centered", "mean_fraction", "offdiag", "gain"],
        )
    )
    a.to_csv(R / f"geometry_summary_{stage}.csv", index=False)
    print(a.query("layer in [6,12] and model=='jepa'").round(4).to_string(index=False))


if __name__ == "__main__":
    run(sys.argv[1])
