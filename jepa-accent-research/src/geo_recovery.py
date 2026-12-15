"""Read-only bucket check and integrity audit of the exact INV inputs."""

from pathlib import Path
import csv, hashlib, os, collections
from huggingface_hub import HfApi
import numpy as np


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def audit():
    d = Path("results/invariance")
    rows = list(csv.DictReader(open(d / "private_files.csv")))
    assert len(rows) == 414
    for r in rows:
        assert sha(r["path"]) == r["sha256"], r["path"]
    hist = list(csv.DictReader(open(d / "historical_availability.csv")))
    print("INV verified", len(rows), "bytes", sum(int(r["bytes"]) for r in rows))
    print(
        "Earlier private objects missing at original paths",
        sum(not Path(r["prior_path"]).exists() for r in hist),
        "of",
        len(hist),
    )
    print(
        "Missing including recovered copies",
        sum(
            not r["verified_copy"] and not Path(r["prior_path"]).exists() for r in hist
        ),
    )
    for k in ["jepa", "hubert", "data2vec", "wavlm"]:
        inv = list(csv.DictReader(open(d / f"static_dev_{k}_inventory.csv")))
        assert len(inv) == 48
        for r in inv:
            with np.load(r["file"]) as a:
                assert a["frames"].shape == (13, 16, 768)
        print(k, len(inv), "sparse", a.files)
    api = HfApi(token=os.environ["HF_TOKEN"])
    bucket = "ArtemRu/jepa-accent-artifacts"
    assert api.bucket_info(bucket).private
    files = {
        f.path: f.size
        for f in api.list_bucket_tree(bucket, recursive=True)
        if f.type == "file"
    }
    print(
        "private remote inventory", collections.Counter(k.split("/")[0] for k in files)
    )
    print(
        "completion objects",
        [k for k in files if k.endswith(("/SHA256SUMS", "/COMPLETE"))],
    )
    prefix = "PREDICTIVE-01ba54851e83/"
    partial = list(csv.DictReader(open(d / "partial.csv")))
    print(
        "partial entries matching names/sizes",
        sum(files.get(prefix + r["path"]) == int(r["bytes"]) for r in partial),
    )
    target = Path("cache/geo/remote/SHA256SUMS")
    target.parent.mkdir(exist_ok=True, parents=True)
    api.download_bucket_files(
        bucket, files=[("JEPA-f440cf3/SHA256SUMS", target)], raise_on_missing_files=True
    )
    assert (
        sha(target)
        == "b7074b8f1b3659663ce2d87248fffc3469a2190b62ece8e86bf8d29bd4364dcb"
    )
    print("JEPA remote manifest verified", sha(target))


if __name__ == "__main__":
    try:
        audit()
    except Exception as exc:
        raise RuntimeError(type(exc).__name__ + " (remote details withheld)") from None
