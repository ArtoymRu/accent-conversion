"""Training-only cross-voice feasibility before any TLP-02 test prediction."""

import json, time, resource
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from .temporal import CACHE, R as P, panel, digest

C = json.load(open("configs/tlp02.json"))
R = Path("results/tlp02")


def sequences(role):
    assert json.load(open(P / "gate.json"))["jepa/Released"]
    assert digest(P / "manifest.csv") == Path("configs/tlp01.lock").read_text().strip()
    d = (
        panel()
        .query("role==@role")
        .sort_values(["speaker", "prompt"])
        .reset_index(drop=True)
    )
    logs = pd.read_csv(P / "extract_jepa.csv").set_index("sha256")
    data = []
    for key in d.sha256:
        path = CACHE / "jepa" / (key + ".npz")
        assert digest(path) == logs.loc[key, "cache"]
        with np.load(path) as f:
            a = f["target"].astype(float)
            assert len(a) >= C["bins"]
            data.append(np.stack([v.mean(0) for v in np.array_split(a, C["bins"])]))
    return d, np.stack(data)


def stats(x):
    return np.column_stack([x.std(1), abs(np.diff(x, axis=1)).mean(1)])


def probe(x, y):
    return make_pipeline(
        StandardScaler(), LogisticRegression(C=C["probe_C"], max_iter=2000)
    ).fit(stats(x), y)


def screen():
    R.mkdir(exist_ok=True)
    d, z = sequences("train")
    assert set(d.fold) == set(C["folds"])
    out = []
    pairs = []
    for fold in C["folds"]:
        for half in np.array_split(sorted(d.prompt.unique()), 2):
            test = (d.fold == fold) & d.prompt.isin(half)
            fit = (d.fold != fold) & ~d.prompt.isin(half)
            assert set(d[fit].speaker).isdisjoint(d[test].speaker) and set(
                d[fit].transcript
            ).isdisjoint(d[test].transcript)
            clf = probe(z[fit], d[fit].language)
            out.append(
                d.loc[test, ["sha256", "speaker", "language", "prompt", "fold"]].assign(
                    predicted=clf.predict(stats(z[test]))
                )
            )
    for sp, src in d.groupby("speaker"):
        for ref, dst in d.groupby("speaker"):
            if (
                src.fold.iloc[0] == dst.fold.iloc[0]
                or src.language.iloc[0] == dst.language.iloc[0]
            ):
                continue
            assert np.array_equal(src.prompt, dst.prompt)
            a, b = z[src.index], z[dst.index]
            flat = lambda x: x.reshape(len(x), -1)
            matches = cdist(flat(a), flat(b), "sqeuclidean")
            cos = 1 - cdist(
                flat(np.diff(a, axis=1)), flat(np.diff(b, axis=1)), "cosine"
            )
            for i, p in enumerate(src.prompt):
                for j, q in enumerate(dst.prompt):
                    pairs.append(
                        dict(
                            fold=src.fold.iloc[0],
                            speaker=sp,
                            target=ref,
                            prompt=p,
                            candidate=q,
                            distance=matches[i, j],
                            velocity=cos[i, j],
                        )
                    )
    obs = pd.concat(out)
    obs.to_csv(R / "screen_probe.csv", index=False)
    trials = pd.DataFrame(pairs)
    trials.to_csv(
        R / "screen_pairs.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    grouped = trials.groupby(["fold", "speaker", "target", "prompt"])
    best = trials.loc[grouped.distance.idxmin()]
    correct = best.prompt == best.candidate
    valid = trials.prompt == trials.candidate
    scores = pd.DataFrame(
        dict(
            retrieval=correct.groupby(best.fold).mean(),
            matched=trials[valid].groupby("fold").velocity.mean(),
            wrong=trials[~valid].groupby("fold").velocity.mean(),
            probe=(obs.predicted == obs.language).groupby(obs.fold).mean(),
        )
    )
    scores["gap"] = scores.matched - scores.wrong
    scores.to_csv(R / "screen.csv")
    print(scores.to_string())
    print("peak_rss_KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    screen()
