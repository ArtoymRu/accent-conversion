"""Verify old index presence and new caches. Write portable SHA manifests."""

import csv, sys, json, importlib.metadata as md, platform, shlex, os, subprocess
from pathlib import Path
import pandas as pd
from .inv_audio import R, K, sha, panel, audio


def main():
    prior = pd.read_csv("results/tlp07/artifact_inventory.csv")
    partial = pd.read_csv(R / "partial.csv")
    rows = []
    for r in prior[prior.private].itertuples():
        f = K / "partial/PREDICTIVE-01ba54851e83" / r.path
        if Path(r.path).exists():
            f = Path(r.path)
        if f.exists():
            assert sha(f) == r.sha256
        rows.append(
            dict(
                prior_path=r.path,
                sha256=r.sha256,
                experiment=r.experiment,
                present=f.exists(),
                verified_copy=str(f) if f.exists() else "",
            )
        )
    a = pd.DataFrame(rows)
    assert a.present.sum() >= len(partial)
    a.to_csv(R / "historical_availability.csv", index=False)
    print(a.groupby("experiment").present.agg(["sum", "size"]))
    inputs = []
    for r in panel("dev").itertuples():
        audio(r)
        inputs.append(K / "audio" / (r.sha256 + ".flac"))
    for line in (R / "restore.log").read_text().splitlines():
        if line.startswith("cache/"):
            name, h, n = line.split()
            f = Path(name)
            assert sha(f) == h and f.stat().st_size == int(n)
            inputs.append(f)
    for p in (K / "JEPA-f440cf3/SHA256SUMS", K / "jepa/code/speech_jepa/modules.py"):
        inputs.append(p)
    for r in partial.itertuples():
        f = K / "partial/PREDICTIVE-01ba54851e83" / r.path
        assert sha(f) == r.sha256
        inputs.append(f)
    for inv in R.glob("*_inventory.csv"):
        for r in pd.read_csv(inv).itertuples():
            f = Path(r.file)
            assert sha(f) == r.sha256 and f.stat().st_size == r.bytes
            inputs.append(f)
    paths = sorted(set(inputs))
    pd.DataFrame(
        [dict(path=str(f), sha256=sha(f), bytes=f.stat().st_size) for f in paths]
    ).to_csv(R / "private_files.csv", index=False)
    print("cache inventory", len(paths), sum(f.stat().st_size for f in paths))
    runs = []
    for p in sorted(Path("results/logs/runs").glob("inv-*/run.json")):
        meta = json.load(p.open())
        if "elapsed_s" not in meta:
            continue
        runs.append(
            dict(
                run=p.parent.name,
                **{
                    k: meta[k]
                    for k in [
                        "started",
                        "finished",
                        "elapsed_s",
                        "exit_code",
                        "git_sha",
                        "command",
                    ]
                }
            )
        )
    d = pd.DataFrame(runs).sort_values("started")
    d.to_csv(R / "execution.csv", index=False)
    print(d[["run", "elapsed_s", "exit_code"]].round(2).to_string(index=False))
    with open(R / "environment.txt", "w") as f:
        print(
            platform.platform(),
            sys.version,
            "logical available",
            len(os.sched_getaffinity(0)),
            file=f,
        )
        for key in ["cpu.max", "memory.max"]:
            print(key, Path("/sys/fs/cgroup", key).read_text().strip(), file=f)
        for (
            k
        ) in "numpy scipy matplotlib scikit-learn pandas torch torchaudio transformers huggingface_hub tokenizers safetensors soundfile pyarrow praat-parselmouth".split():
            print(k + "==" + md.version(k), file=f)


if __name__ == "__main__":
    main()
