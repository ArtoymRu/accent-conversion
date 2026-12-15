"""Exploratory readout-only intervention on Speech-JEPA output LayerNorm."""

import os
from safetensors import safe_open
from .geo_extract import C, load, save, Path, sha
from .geo_geometry import decomp, unit
from .geo_stats import summary
from .real import MODELS
import numpy as np
import pandas as pd


def main():
    d, xs = load("jepa")
    path = Path(os.environ["SNAPSHOTS"]) / "jepa/model.safetensors"
    assert sha(path) == MODELS["jepa"]["sha256"]
    rows = []
    for j, l in enumerate(C["layers"]):
        prefix = f"encoder.layers.{l-1}.final_layer_norm."
        with safe_open(path, framework="numpy") as f:
            gamma = f.get_tensor(prefix + "weight").astype(float)
            beta = f.get_tensor(prefix + "bias").astype(float)
        pre = [x[13 + j].astype(float) for x in xs]
        for name, m, b in [
            ("pre", 1, 0),
            ("scale", gamma, 0),
            ("bias", 1, beta),
            ("both", gamma, beta),
        ]:
            states = [x * m + b for x in pre]
            means = np.stack([x.mean(0) for x in states])
            for i, r in enumerate(d.itertuples()):
                z = states[i]
                if name == "both":
                    np.testing.assert_allclose(z, xs[i][l], rtol=1e-5, atol=1e-5)
                sel = (d.speaker != r.speaker) & (d.utterance != r.utterance)
                g = means[sel].mean(0)
                k = np.argmax(g * g)
                angles = unit(z) @ unit(z).T
                np.fill_diagonal(angles, -np.inf)
                rows.append(
                    dict(
                        speaker=r.speaker,
                        utterance=r.utterance,
                        layer=l,
                        affine=name,
                        channel=k,
                        scale_at_channel=gamma[k],
                        g_norm=np.linalg.norm(g),
                        mean_margin=1 - angles.max(1).mean(),
                        strict_top1=(angles.max(1) < 1 - 1e-10).mean(),
                        **decomp(z, g),
                    )
                )
    a = pd.DataFrame(rows)
    save(a, "affine")
    save(
        summary(
            a,
            ["layer", "affine"],
            [
                "rho",
                "G",
                "q",
                "raw",
                "corpus",
                "g_top1",
                "g_top5",
                "g_norm",
                "strict_top1",
                "mean_margin",
            ],
        ),
        "affine_summary",
    )
    print(
        a.groupby(["layer", "affine"])[
            [
                "rho",
                "G",
                "q",
                "raw",
                "corpus",
                "g_top1",
                "g_top5",
                "g_norm",
                "strict_top1",
                "mean_margin",
            ]
        ]
        .mean()
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
