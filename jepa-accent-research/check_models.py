"""Verify frozen checkpoints with a deterministic 44.1 kHz test signal."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download
from src.encoders import encode, load_encoder
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--local", type=Path, help="Offline snapshots under <dir>/<model key>"
    )
    parser.add_argument("--trust-jepa", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows = []
    for name, spec in json.loads(Path("configs/models.json").read_text()).items():
        if name == "jepa" and not args.trust_jepa:
            print("Skipping JEPA until --trust-jepa is set")
            continue
        filename = "model.safetensors" if name == "jepa" else "pytorch_model.bin"
        if args.local:
            spec["repo"] = str(args.local / name)
            path = args.local / name / filename
        else:
            path = Path(
                hf_hub_download(spec["repo"], filename, revision=spec["revision"])
            )
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != spec["sha256"]:
                raise ValueError(f"Checksum failed for {name}")
        processor, model = load_encoder(spec, name == "jepa", "cpu")
        with tempfile.TemporaryDirectory() as d:
            wave = Path(d) / "tone.wav"
            sf.write(wave, np.sin(np.arange(44100) * 0.17), 44100)
            states = encode(wave, model, processor, "cpu")
        if states.shape != (13, 768) or not np.isfinite(states).all():
            raise ValueError(name)
        rows.append(
            dict(
                model=name,
                revision=spec["revision"],
                sha256=spec["sha256"],
                input="synthetic tone",
                device="cpu",
                torch=torch.__version__,
                states=len(states),
                width=states.shape[1],
                finite=True,
            )
        )
        print(name, states.shape, flush=True)
        del model
    with Path(
        "results/checkpoints.csv" if args.trust_jepa else "results/baselines.csv"
    ).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
