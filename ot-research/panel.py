"""Restore a checksum-pinned pooled panel without reading unrelated members."""

import io
import json
import os
import subprocess
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

C = json.loads(Path("config.json").read_text())
ROOT = Path(os.environ.get("OT_CACHE", ".cache"))
KEY = "cache/clp01/state6.npz"


def verify(raw, digest):
    if sha256(raw).hexdigest() != digest:
        raise ValueError("SHA-256 mismatch")
    return raw


def restore():
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    bucket = "ArtemRu/jepa-accent-artifacts"
    prefix = "JEPA-f440cf3/"
    if not api.bucket_info(bucket).private:
        raise ValueError("Expected private storage")
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, digest in [
        ("SHA256SUMS", C["snapshot_sha256"]),
        (KEY, C["panel_sha256"]),
    ]:
        path = ROOT / Path(name).name
        if not path.exists():
            tmp = path.with_suffix(".part")
            api.download_bucket_files(
                bucket, files=[(prefix + name, tmp)], raise_on_missing_files=True
            )
            verify(tmp.read_bytes(), digest)
            tmp.replace(path)
        raw = verify(path.read_bytes(), digest)
        if name == "SHA256SUMS":
            assert C["panel_sha256"] + "  " + KEY in raw.decode().splitlines()
        print(path.name, digest, flush=True)


def panel():
    data = subprocess.check_output(
        [
            "git",
            "show",
            C["prior_commit"] + ":jepa-accent-research/results/dataset_manifest.csv",
        ]
    )
    d = pd.read_csv(io.BytesIO(verify(data, C["metadata_sha256"])))
    raw = verify((ROOT / "state6.npz").read_bytes(), C["panel_sha256"])
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        assert d.sha256.is_unique and np.array_equal(d.sha256, f["audio"])
        x = f["hubert"]
    verify(x.tobytes(), C["matrix_sha256"])
    assert x.shape == (2088, 768) and np.isfinite(x).all()
    assert d.groupby(["speaker", "prompt"]).size().eq(1).all()
    assert d.groupby("speaker").prompt.nunique().eq(87).all()
    assert d.groupby(["fold", "l1"]).speaker.nunique().eq(1).all()
    assert d.groupby("fold").gender.nunique().eq(1).all()
    assert d.groupby("prompt").transcript.nunique().eq(1).all()
    assert (
        d.transcript.str.lower().str.replace(r"[^a-z0-9]", "", regex=True).nunique()
        == 87
    )
    assert (
        d.groupby("prompt").utterance.nunique().eq(1).all()
        and d.utterance.nunique() == 87
    )
    print("Verified matrix", C["matrix_sha256"], x.shape, "and all audio keys")
    return d, x.astype(float)


if __name__ == "__main__":
    os.umask(0o077)
    try:
        restore()
    except Exception as exc:  # noqa: BLE001 (redact signed URLs)
        raise RuntimeError(
            "Private cache restore failed: " + type(exc).__name__
        ) from None
    panel()
