"""Acoustic gates, model inventory and independent metric check."""

import sys, json, os, runpy
from pathlib import Path
import numpy as np, pandas as pd, torch
from .inv_audio import C, R, sha, panel
from .inv_run import nce


def gate():
    a = pd.read_csv(R / "acoustic_dev.csv")
    assert (
        len(a) == 13 * 48 and not a.duplicated(["view", "speaker", "utterance"]).any()
    )
    rows = []
    for family, goal, tol in [("AM", C["am"], 0.01), ("FM", C["pitch"], 0.10)]:
        d = a[a["view"].str.startswith(family)]
        g = d.groupby("view")
        amp = g.amplitude.median()
        freq = g.frequency.median()
        spread = g.rms.median().max() / g.rms.median().min()
        err = max(abs(f - float(k[2:])) for k, f in freq.items())
        retention = g.retained.mean().min()
        good = bool(
            len(g) == 5
            and g.size().min() == 48
            and (d.samples_delta == 0).all()
            and (abs(amp / goal - 1) <= tol).all()
            and err <= 0.1
            and (family == "AM" or retention >= 0.9)
            and spread <= 1.15
        )
        rows.append(
            dict(
                family=family,
                passed=good,
                min_amp=amp.min(),
                max_amp=amp.max(),
                max_freq_err=err,
                min_retained=retention,
                rms_ratio=spread,
            )
        )
    print(rows)
    pd.DataFrame(rows).to_csv(R / "gate.csv", index=False)


def verify(path):
    import subprocess

    assert (
        subprocess.check_output(
            ["git", "-C", path, "rev-parse", "HEAD"], text=True
        ).strip()
        == "aa4123f4330f5184c6835f41d705dbc1077cbba9"
    )
    p = Path(path) / "insideSSL/utils.py"
    assert p.read_bytes() == subprocess.check_output(
        ["git", "-C", path, "show", "HEAD:insideSSL/utils.py"]
    )
    compute = runpy.run_path(str(p))["compute_infonce"]
    rng = np.random.default_rng(123)
    x, y = rng.normal(size=(2, 47, 768)).astype("f")
    ref = compute(
        torch.nn.functional.normalize(torch.tensor(np.stack([x, y])[None]), dim=-1)
    )
    z = nce(x, y)
    print("official", ref, "local", z)
    assert abs(ref["raw"][0] - z["ce"]) < 1e-6
    for a, b in [(x, x), (x, np.roll(x, 1, 0)), (x * 0, y * 0)]:
        print(nce(a, b))
    assert (
        abs(nce(x * 0, y * 0)["score"]) < 1e-10
        and nce(x, x)["score"] > nce(x, np.roll(x, 1, 0))["score"]
    )
    p = Path(os.environ["SNAPSHOTS"]) / "data2vec/pytorch_model.bin"
    w = torch.load(p, map_location="meta", weights_only=True)
    print("data2vec", sha(p), len(w), "keys", sorted(set(k.split(".")[0] for k in w)))
    print(
        "prediction keys",
        [
            k
            for k in w
            if any(s in k for s in ["predictor", "ema", "decoder", "final_proj"])
        ],
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        verify(sys.argv[1])
    gate()
