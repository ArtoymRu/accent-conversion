from pathlib import Path
import numpy as np

# Index in each tuple identifies the held-out fold. Sex matched across L1s.
SPEAKERS = dict(
    Arabic="ABA SKA YBAA ZHAA",
    Mandarin="BWC LXC TXHC NCC",
    Hindi="ASI SVBI RRBI TNI",
    Korean="HKK HJK YKWK YDCK",
    Spanish="EBVS MBMPS ERMS NJS",
    Vietnamese="HQTV PNV TLV THV",
)


def manifest(root, cfg):
    speakers = [s for language in cfg["accents"] for s in SPEAKERS[language].split()]
    files = {}
    for speaker in speakers:
        folder = Path(root) / speaker / "wav"
        files[speaker] = {p.stem: p for p in folder.glob("*.wav")}
        if not files[speaker]:
            raise FileNotFoundError(folder)
    common = sorted(set.intersection(*(set(d) for d in files.values())))
    if len(common) < cfg["prompts"]:
        raise ValueError(f"Only {len(common)} shared prompts")
    ids = np.random.default_rng(cfg["seed"]).choice(
        common, cfg["prompts"], replace=False
    )
    return [files[s][p] for s in speakers for p in ids]


def synthetic(cfg):
    rng = np.random.default_rng(cfg["seed"])
    n, p, k = len(cfg["accents"]), cfg["prompts"], len(cfg["layers"])
    content = rng.normal(size=(1, 1, p, 1, 24))
    accent = rng.normal(size=(n, 1, 1, k, 24))
    speaker = rng.normal(size=(n, 4, 1, 1, 24))
    return (
        content * np.exp(0.3 * accent)
        + 0.5 * accent
        + 0.3 * speaker
        + 0.1 * rng.normal(size=(n, 4, p, k, 24))
    )


def acoustic(cfg):
    """Balanced unpaired MFCC sample from the existing repository."""
    import pandas as pd
    import hashlib

    path = Path(
        "../accent_l2/outputs/exploratory_analysis/acoustic/acoustic_features_raw.csv"
    )
    data = pd.read_csv(path)
    columns = [f"mfcc_{i}" for i in range(1, 14)]
    rng = np.random.default_rng(cfg["seed"])
    records, values = [], []
    for label in cfg["accents"]:
        for speaker in SPEAKERS[label].split():
            pool = data[
                (data.speaker == speaker) & (data.accent == label.lower())
            ].dropna(subset=columns)
            idx = rng.choice(pool.index, cfg["prompts"], replace=False)
            values.append(data.loc[idx, columns].to_numpy())
            records.extend(dict(speaker=speaker, row_index=int(i)) for i in idx)
    return np.stack(values).reshape(
        len(cfg["accents"]), 4, cfg["prompts"], 1, 13
    ), dict(
        model="mfcc",
        source=str(path),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        files=records,
    )
