"""Reconstruct the paired manual panel. No raw data under version control."""

from pathlib import Path
import json, hashlib, io, subprocess
import numpy as np
import soundfile as sf
import pandas as pd
import pyarrow.parquet as pq
from .datasets import SPEAKERS

CFG = json.load(open("configs/real.json"))
CHECKS = {
    "train": "eba42243b45ca79eed72a853d6b69db20639e0ff78db4fb0ef8ba7f5b17c964c",
    "validation": "d32d420a56b6631ce19a9172a8ee9678582fb4536714add3253f380cb3dd93ec",
    "test": "4fc5580acb1318793e9a929ce71279058bc2ef33dba8288517c423acb94b23dd",
}


def prepare():
    root = Path("cache/raw")
    root.mkdir(exist_ok=True, parents=True)
    meta = []
    for part, sha in CHECKS.items():
        path = root / (part + ".parquet")
        if not path.exists():
            url = f"https://huggingface.co/datasets/{CFG['dataset']}/resolve/{CFG['revision']}/data/{part}-00000-of-00001.parquet"
            tmp = path.with_suffix(".part")
            subprocess.run(
                ["curl", "-fsSL", "--retry", "3", "-C", "-", url, "-o", tmp], check=True
            )
            tmp.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(path)
        file = pq.ParquetFile(path)
        meta.extend(
            file.read(columns=["utterance_id", "speaker_id", "transcript"]).to_pylist()
        )
    df = pd.DataFrame(meta)
    assert not df.duplicated().any()
    ids = sorted(
        set.intersection(*(set(x.utterance_id) for _, x in df.groupby("speaker_id")))
    )
    ids = [p for p in ids if df.loc[df.utterance_id == p, "transcript"].nunique() == 1]
    order = list(np.random.default_rng(CFG["seed"]).permutation(ids))
    rows = []
    for part in CHECKS:
        for batch in pq.ParquetFile(root / (part + ".parquet")).iter_batches(
            batch_size=64
        ):
            for r in batch.to_pylist():
                p, s = r["utterance_id"], r["speaker_id"]
                if p not in ids:
                    continue
                folder = root / s
                folder.mkdir(exist_ok=True)
                audio = folder / (p + ".flac")
                annotations = folder / (p + ".json")
                raw = r["audio"]["bytes"]
                info = sf.info(io.BytesIO(raw))
                assert info.samplerate == 16000 and info.channels == 1
                audio.write_bytes(raw)
                annotations.write_text(json.dumps(r["phonemes"]))
                lang = r["native_language"].replace("Chinese", "Mandarin")
                fold = SPEAKERS[lang].split().index(s)
                assert r["gender"] == "MFMF"[fold]
                rows.append(
                    dict(
                        speaker=s,
                        l1=lang,
                        gender=r["gender"],
                        fold=fold,
                        utterance=p,
                        prompt=order.index(p),
                        language=list(SPEAKERS).index(lang),
                        duration=info.duration,
                        transcript=r["transcript"],
                        audio_path=audio,
                        phones_path=annotations,
                        n_phones=len(r["phonemes"]),
                        source_split=part,
                        sha256=hashlib.sha256(raw).hexdigest(),
                    )
                )
    rows = pd.DataFrame(rows).sort_values(["language", "fold", "prompt"])
    assert len(rows) == len(ids) * 24 == rows.sha256.nunique()
    rows.to_csv("results/dataset_manifest.csv", index=False)
    print(len(rows), len(ids))


if __name__ == "__main__":
    prepare()
