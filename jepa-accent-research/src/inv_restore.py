"""Restore only pinned model inputs, no private writes. Download verified public shards."""

import hashlib, os, subprocess, time
from pathlib import Path
from huggingface_hub import HfApi
from .corpus import CFG, CHECKS
from .real import MODELS
from .temporal import C


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(p, url=None, sha=None, remote=None):
    p.parent.mkdir(exist_ok=True, parents=True)
    if not p.exists():
        temp = p.with_suffix(p.suffix + ".partial")
        if remote:
            try:
                HfApi(token=os.environ["HF_TOKEN"]).download_bucket_files(
                    "ArtemRu/jepa-accent-artifacts",
                    files=[("JEPA-f440cf3/" + remote, temp)],
                    raise_on_missing_files=True,
                )
            except Exception as exc:
                raise RuntimeError(type(exc).__name__) from None
        else:
            subprocess.run(
                ["curl", "-fsSL", "--retry", "3", "-C", "-", url, "-o", temp],
                check=True,
            )
        if sha:
            assert digest(temp) == sha
        temp.replace(p)
    h = digest(p)
    if sha:
        assert h == sha
    print(p, h, p.stat().st_size, flush=True)


if __name__ == "__main__":
    root = Path("cache/invariance")
    m = root / "JEPA-f440cf3/SHA256SUMS"
    assert (
        digest(m) == "b7074b8f1b3659663ce2d87248fffc3469a2190b62ece8e86bf8d29bd4364dcb"
    )
    dest = root / "jepa/code"
    if not dest.exists():
        subprocess.run(
            ["git", "clone", "-q", "https://github.com/labhamlet/SpeechJEPA.git", dest],
            check=True,
        )
    if (
        subprocess.check_output(
            ["git", "-C", dest, "rev-parse", "HEAD"], text=True
        ).strip()
        != C["source"]
    ):
        subprocess.run(
            ["git", "-C", dest, "switch", "--detach", C["source"]], check=True
        )
    for line in m.read_text().splitlines():
        h, k = line.split(maxsplit=1)
        if k.startswith(("pretraining/", "snapshots/")):
            path = {
                "pretraining/jepa_pretraining_extras.safetensors": "jepa/extras",
                "pretraining/training_config.json": "jepa/train.json",
            }.get(k, k)
            fetch(root / path, sha=h, remote=k)
    for part, h in CHECKS.items():
        fetch(
            Path("cache/raw") / (part + ".parquet"),
            f"https://huggingface.co/datasets/{CFG['dataset']}/resolve/{CFG['revision']}/data/{part}-00000-of-00001.parquet",
            h,
        )
    for key in ["wavlm", "data2vec"]:
        spec = MODELS[key]
        for name in ["config.json", "preprocessor_config.json", "pytorch_model.bin"]:
            fetch(
                root / "snapshots" / key / name,
                f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{name}",
                spec["sha256"] if name.endswith(".bin") else None,
            )
