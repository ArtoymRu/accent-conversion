"""Restore only public GEO source inputs at previously recorded byte hashes."""

from pathlib import Path
import pandas as pd
from .corpus import CFG, CHECKS
from .real import MODELS
from .inv_audio import prepare, panel
from .inv_restore import fetch

if __name__ == "__main__":
    for part, h in CHECKS.items():
        fetch(
            Path("cache/raw") / (part + ".parquet"),
            f"https://huggingface.co/datasets/{CFG['dataset']}/resolve/{CFG['revision']}/data/{part}-00000-of-00001.parquet",
            h,
        )
    prepare(panel("dev"))
    inv = pd.read_csv("results/invariance/private_files.csv")
    for r in inv[inv.path.str.startswith("cache/invariance/snapshots/")].itertuples():
        p = Path(r.path)
        spec = MODELS[p.parent.name]
        fetch(
            p,
            f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{p.name}",
            r.sha256,
        )
