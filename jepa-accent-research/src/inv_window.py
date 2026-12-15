"""Exploratory nested-window diagnostic. Center four targets held identical."""

import sys
import pandas as pd, numpy as np
from .inv_reduce import check, R, estimate
from .context_intervention import quality


def run(stage):
    inv, _ = check("predict", stage, "jepa")
    rows = []
    for r in inv.itertuples():
        with np.load(r.file) as z:
            for k in ["clean", "noise", "pitch", "sham", "gain"]:
                t = z["4_full_target_" + k].astype(float)
                assert np.array_equal(t, z["8_full_target_" + k][2:6])
                a = quality(z["4_full_predictor_" + k].astype(float), t)
                b = quality(z["8_full_predictor_" + k][2:6].astype(float), t)
                for metric in a:
                    rows.append(
                        dict(
                            speaker=r.speaker,
                            utterance=r.utterance,
                            view=k,
                            metric=metric,
                            L4=a[metric],
                            L8center=b[metric],
                            delta=b[metric] - a[metric],
                        )
                    )
    d = pd.DataFrame(rows)
    d.to_csv(R / f"window_{stage}.csv", index=False)
    out = pd.DataFrame(
        [
            dict(
                view=k,
                metric=m,
                L4=a.L4.mean(),
                L8center=a.L8center.mean(),
                **estimate(a, "delta"),
            )
            for (k, m), a in d.groupby(["view", "metric"])
        ]
    )
    out.to_csv(R / f"window_effects_{stage}.csv", index=False)
    print(out.query("view=='clean'").to_string(index=False))


if __name__ == "__main__":
    run(sys.argv[1])
