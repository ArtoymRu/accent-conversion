"""Copy only licensed inputs and numerical caches into a private offline folder.

The default copy is independent. Optional hard links save temporary workspace space
but are not independent backups. Use only with immutable source files.
"""

import argparse, errno
import hashlib
import os
from pathlib import Path
import shutil

from .corpus import CHECKS
from .real import MODELS, cache, panel, OUT


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def files(stage):
    for split, checksum in CHECKS.items():
        p = Path("cache/raw") / (split + ".parquet")
        yield p, p, checksum
    for key, spec in MODELS.items():
        if key != "mfcc":
            from huggingface_hub import snapshot_download

            folder = (
                Path(os.environ["SNAPSHOTS"]) / key
                if "SNAPSHOTS" in os.environ
                else Path(
                    snapshot_download(
                        spec["repo"], revision=spec["revision"], local_files_only=True
                    )
                )
            )
            weights = "model.safetensors" if key == "jepa" else "pytorch_model.bin"
            names = [weights, "config.json", "preprocessor_config.json"]
            if key == "jepa":
                names += ["modeling_speech_jepa.py", "configuration_speech_jepa.py"]
            for name in names:
                yield folder / name, Path("snapshots") / key / name, (
                    spec["sha256"] if name == weights else None
                )
        for sha in panel(stage).sha256:
            p = cache(key) / (sha + ".npz")
            yield p, p, None


def export(stage, folder, link):
    if folder.resolve().is_relative_to(Path.cwd().parent.resolve()):
        raise ValueError("Use a destination outside the Git repository")
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    lines = []
    for src, relative, expected in files(stage):
        dest = folder / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        actual = digest(src)
        if expected and actual != expected:
            raise ValueError(src)
        if not dest.exists():
            if link:
                try:
                    os.link(src.resolve(), dest)
                except OSError as exc:
                    if exc.errno != errno.EXDEV:
                        raise
                    shutil.copyfile(src, dest)
            else:
                shutil.copyfile(src, dest)
        if digest(dest) != actual:
            raise ValueError(f"Conflicting contents: {dest}")
        lines.append(f"{actual}  {relative}\n")
    sums = "".join(lines)
    (folder / "SHA256SUMS").write_text(sums)
    for name in ["REPRODUCE.md", "SOURCES.md"]:
        shutil.copyfile(name, folder / name)
    print(len(lines), "files verified", hashlib.sha256(sums.encode()).hexdigest())


def verify(folder, manifest):
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ", 1)
        if digest(folder / name) != expected:
            raise ValueError(name)
    print("Verified", manifest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pilot", "extended", "scale", "verify"])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--hardlink", action="store_true")
    a = ap.parse_args()
    if a.stage == "verify":
        verify(a.folder, a.folder / "SHA256SUMS")
    else:
        export(a.stage, a.folder, a.hardlink)
