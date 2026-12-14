"""Verify every original cache against Git and export only the required means."""

import hashlib, json, os, platform, sys
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd

OUT = Path("results/conditional")
CFG = json.loads(Path("configs/clp01.json").read_text())
MAN = Path("results/dataset_manifest.csv")
ROOT = Path("cache/clp01")
PANEL = ROOT / "state6.npz"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic(path, fn):
    temp = path.with_suffix(".tmp" + path.suffix)
    fn(temp)
    temp.replace(path)


def split():
    df = pd.read_csv(MAN)
    assert df.sha256.is_unique and df.groupby("prompt").transcript.nunique().max() == 1
    assert df.groupby("transcript").prompt.nunique().max() == 1
    p = CFG["train_prompts"]
    q = p + CFG["validation_prompts"]
    assert df.prompt.nunique() == q + 2 * CFG["gallery"]
    parts = []
    for fold in range(4):
        s = df[["speaker", "l1", "language", "prompt", "utterance", "sha256"]].copy()
        s["outer"] = fold
        s["speaker_split"] = np.select(
            [df.fold == fold, df.fold == (fold + 1) % 4],
            ["test", "validation"],
            "train",
        )
        s["prompt_split"] = np.select(
            [df.prompt < p, df.prompt < q], ["train", "validation"], "test"
        )
        s["role"] = s.speaker_split.where(s.speaker_split == s.prompt_split, "excluded")
        s["block"] = np.where(s.role == "test", (s.prompt - q) // CFG["gallery"], 0)
        for col in ["speaker", "prompt", "utterance"]:
            assert s[s.role != "excluded"].groupby(col).role.nunique().max() == 1
        parts.append(s)
    return pd.concat(parts, ignore_index=True)


def prepare():
    import torch

    ROOT.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True)
    rows = pd.read_csv(MAN)
    payload = {"audio": rows.sha256.to_numpy(dtype="U64")}
    audit = []
    for key in CFG["models"]:
        source = Path(f"results/scale/{key}_hashes.csv")
        expected = pd.read_csv(source).set_index("audio")
        assert set(rows.sha256) == set(expected.index)
        vectors = []
        for r in expected.loc[rows.sha256].itertuples():
            if digest(Path(r.file)) != r.feature:
                raise ValueError(r.file)
            with np.load(r.file, allow_pickle=False) as f:
                v = f["mean"][CFG["layer"]]
                if v.shape != (768,) or not np.isfinite(v).all():
                    raise ValueError(r.file)
                vectors.append(v)
        payload[key] = np.stack(vectors)
        print(key, len(vectors), "hash matches", flush=True)
        audit.append(
            dict(
                model=key,
                verified=len(vectors),
                source=digest(source),
                matrix=hashlib.sha256(payload[key].tobytes()).hexdigest(),
            )
        )
    atomic(PANEL, lambda p: np.savez_compressed(p, **payload))
    atomic(OUT / "splits.csv", lambda p: split().to_csv(p, index=False))
    pd.DataFrame(audit).to_csv(OUT / "cache_audit.csv", index=False)
    meta = dict(
        manifest=digest(MAN),
        splits=digest(OUT / "splits.csv"),
        panel=digest(PANEL),
        config=digest("configs/clp01.json"),
        python=sys.version,
        host=platform.platform(),
        cpus=os.cpu_count(),
        cuda=torch.cuda.is_available(),
        cpu_max=Path("/sys/fs/cgroup/cpu.max").read_text().strip(),
        memory_max=Path("/sys/fs/cgroup/memory.max").read_text().strip(),
        packages={
            p: version(p)
            for p in ("numpy", "pandas", "torch", "scipy", "scikit-learn", "matplotlib")
        },
    )
    (OUT / "inputs.json").write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == "__main__":
    prepare()
