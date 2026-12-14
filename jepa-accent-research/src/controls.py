"""Within-L1 verification with sex-matched impostors and no gallery in PCA fit."""

import sys
import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist
from .study import paths, load, layer_ids, project
from .real import MODELS
from .representation import verify


def controls(stage):
    rows = []
    for key in MODELS:
        df, X = load(key, stage)
        for layer in layer_ids(stage, key):
            for gender in ("M", "F"):
                held = (df.gender == gender).to_numpy()
                z = project(X[:, layer].astype(float), ~held)
                for lang in df.l1.unique():
                    mask = held & (df.l1 == lang).to_numpy()
                    group = df[mask]
                    metrics = verify(
                        z[mask], group.speaker.to_numpy(), group.prompt.to_numpy()
                    )
                    a, b = np.split(z[mask], 2)
                    d = cdist(a, b)
                    ranks = np.concatenate(
                        [1 + (x < np.diag(x)[:, None]).sum(1) for x in (d, d.T)]
                    )
                    rows.append(
                        dict(
                            model=key,
                            layer=layer,
                            gender=gender,
                            l1=lang,
                            **metrics,
                            r1=(ranks == 1).mean(),
                            mrr=(1 / ranks).mean()
                        )
                    )
    pd.DataFrame(rows).to_csv(paths(stage) / "matched_speaker_trials.csv", index=False)


if __name__ == "__main__":
    controls(sys.argv[1])
