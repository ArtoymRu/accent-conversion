"""Download only the pinned private experiment snapshot. No secrets in source."""

import argparse
import hashlib
import os
from pathlib import Path
from huggingface_hub import HfApi

BUCKET = "ArtemRu/jepa-accent-artifacts"
PREFIX = "JEPA-f440cf3/"
PIN = "b7074b8f1b3659663ce2d87248fffc3469a2190b62ece8e86bf8d29bd4364dcb"
COMPACT = {
    "cache/clp01/state6.npz",
    "exports/TLP01-gaps.npz",
    "README.txt",
    "FILES.csv",
}


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def restore(api, output, mode):
    if not api.bucket_info(BUCKET).private:
        raise RuntimeError("Expected private bucket")
    root = Path(output).resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    remote = {
        r.path[len(PREFIX) :]: r
        for r in api.list_bucket_tree(BUCKET, prefix=PREFIX, recursive=True)
        if r.type == "file" and r.path.startswith(PREFIX)
    }

    def download(paths):
        missing = []
        for name, sha in paths.items():
            p = root / name
            if not p.resolve().is_relative_to(root) or p.is_symlink():
                raise ValueError("Unexpected path")
            if p.exists():
                if not p.is_file() or digest(p) != sha:
                    raise FileExistsError(
                        "Existing file differs. Use a fresh output folder: " + name
                    )
                continue
            p.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            temp = p.with_name(p.name + ".part")
            if temp.is_symlink() or temp.exists():
                raise FileExistsError(temp)
            missing.append((remote[name], temp, p, sha))
        for start in range(0, len(missing), 64):
            group = missing[start : start + 64]
            api.download_bucket_files(
                BUCKET,
                files=[(r, t) for r, t, p, h in group],
                raise_on_missing_files=True,
            )
            for r, t, p, h in group:
                if digest(t) != h:
                    raise ValueError("SHA-256 mismatch: " + str(p))
                t.rename(p)

    download({"SHA256SUMS": PIN})
    index = {
        k: v
        for v, k in (
            line.split("  ", 1)
            for line in (root / "SHA256SUMS").read_text().splitlines()
        )
    }
    selection = {
        k: v
        for k, v in index.items()
        if mode == "all"
        or k in COMPACT
        or (mode == "predictor" and (k.startswith("snapshots/jepa/") or k.startswith("pretraining/")))
        or k.startswith("records/")
        or (mode == "cache" and k.startswith("cache/"))
    }
    download(selection)
    print("Verified by SHA-256:", len(selection) + 1, "files at", root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["compact", "cache", "predictor", "all"], default="compact"
    )
    parser.add_argument("--out", default="JEPA-f440cf3")
    args = parser.parse_args()
    if not os.getenv("HF_TOKEN"):
        raise SystemExit("Bind HF_TOKEN as a runtime secret before running.")
    restore(
        HfApi(endpoint="https://huggingface.co", token=os.environ["HF_TOKEN"]),
        args.out,
        args.mode,
    )
