import hashlib
import json
from pathlib import Path
import numpy as np
from .datasets import manifest


def load_encoder(spec, trust, device):
    from transformers import AutoModel, Wav2Vec2FeatureExtractor

    args = dict(revision=spec["revision"])
    processor = Wav2Vec2FeatureExtractor.from_pretrained(spec["repo"], **args)
    model = AutoModel.from_pretrained(spec["repo"], trust_remote_code=trust, **args)
    return processor, model.eval().to(device)


def encode(path, model, processor, device):
    import torch
    import soundfile as sf
    from scipy.signal import resample_poly

    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    audio = resample_poly(audio.mean(axis=1), 16000, rate)
    if len(audio) < 400 or not np.isfinite(audio).all() or audio.std() == 0:
        raise ValueError(f"Invalid waveform {path}")
    batch = processor(audio, sampling_rate=16000, return_tensors="pt")
    with torch.inference_mode():
        states = model(
            **batch.to(device), output_hidden_states=True, return_dict=True
        ).hidden_states
        return torch.stack([state[0].mean(0) for state in states]).cpu().numpy()


def extract(root, cfg, spec, cache, trust=False):
    import torch, transformers

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = False
    paths = manifest(root, cfg)
    context = dict(
        model=spec,
        preprocessing="mono-poly16k-processor-mean-v1",
        torch=torch.__version__,
        transformers=transformers.__version__,
        device=device,
    )
    prefix = json.dumps(context, sort_keys=True).encode()
    records, rows = [], []
    model = None
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        key = hashlib.sha256(prefix + digest.encode()).hexdigest()
        dest = cache / (key + ".npy")
        if not dest.exists():
            if model is None:
                processor, model = load_encoder(spec, trust, device)
            matrix = encode(path, model, processor, device)
            if not np.isfinite(matrix).all():
                raise ValueError(path)
            tmp = dest.with_suffix(".tmp.npy")
            np.save(tmp, matrix)
            tmp.replace(dest)
        rows.append(np.load(dest, allow_pickle=False)[cfg["layers"]])
        records.append(dict(path=str(path.relative_to(root)), sha256=digest, key=key))
    context["files"] = records
    return (
        np.stack(rows).reshape(
            len(cfg["accents"]), 4, cfg["prompts"], len(cfg["layers"]), -1
        ),
        context,
    )
