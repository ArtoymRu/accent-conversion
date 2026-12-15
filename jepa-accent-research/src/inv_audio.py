"""Deterministic acoustic views and fit-only acoustic checks."""

from pathlib import Path
import hashlib, json, sys, time, resource
import numpy as np, pandas as pd, soundfile as sf
import pyarrow.parquet as pq
import parselmouth as pm
from parselmouth.praat import call
from scipy.signal import stft
from .corpus import CHECKS

C = json.load(open("configs/inv.json"))
K = Path("cache/invariance")
R = Path("results/invariance")
S = 16000


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def panel(stage):
    d = pd.read_csv("configs/inv_panel.csv")
    src = pd.read_csv(C["source"]).query("role=='fit'")
    assert (
        len(d) == len(d.merge(src)) == 48
        and d.sha256.nunique() == 48
        and (d.groupby("speaker").size() == 4).all()
    )
    assert stage in ("pilot", "dev")
    return d[d.pilot] if stage == "pilot" else d


def audio(row):
    path = K / "audio" / (row.sha256 + ".flac")
    assert sha(path) == row.sha256
    x, s = sf.read(path, dtype="float32")
    assert s == S and x.ndim == 1 and len(x) == round(row.duration * S)
    return x


def prepare(d):
    for part, grp in d.groupby("source_split"):
        p = Path("cache/raw") / (part + ".parquet")
        assert sha(p) == CHECKS[part]
        lookup = {(r.speaker, r.utterance): r.sha256 for r in grp.itertuples()}
        for batch in pq.ParquetFile(p).iter_batches(
            batch_size=32, columns=["speaker_id", "utterance_id", "audio"]
        ):
            for r in batch.to_pylist():
                h = lookup.get((r["speaker_id"], r["utterance_id"]))
                if h:
                    f = K / "audio" / (h + ".flac")
                    f.parent.mkdir(parents=True, exist_ok=True)
                    if not f.exists():
                        t = f.with_suffix(".part")
                        t.write_bytes(r["audio"]["bytes"])
                        assert sha(t) == h
                        t.replace(f)


def pitch(x, amp, f=0):
    m = call(pm.Sound(x, S), "To Manipulation", 0.005, C["floor"], C["ceiling"])
    t = call(m, "Extract pitch tier")
    for i in range(1, call(t, "Get number of points") + 1):
        u = call(t, "Get time from index", i)
        v = call(t, "Get value at index", i)
        shift = amp * np.sin(2 * np.pi * f * u + C["phase"]) if f else amp
        call(t, "Remove point", i)
        call(t, "Add point", u, v * 2 ** (shift / 12))
    call([t, m], "Replace pitch tier")
    y = call(m, "Get resynthesis (overlap-add)").values[0].astype("f")
    assert y.shape == x.shape and np.isfinite(y).all()
    return y


def view(x, k, h):
    if k == "clean":
        return x.copy()
    if k.startswith("noise"):
        return x + np.random.default_rng(
            int(h[:12], 16) + C["seed"] + int(k.endswith("2"))
        ).normal(0, C["std"], len(x)).astype("f")
    if k.startswith("gain"):
        return x * 10 ** (C["gain"] * (-1 if k == "gain" else 1) / 20)
    if k.startswith("AM"):
        return x * (
            1
            + C["am"]
            * np.sin(2 * np.pi * float(k[2:]) * np.arange(len(x)) / S + C["phase"])
        ).astype("f")
    if k.startswith("FM"):
        return pitch(x, C["pitch"], float(k[2:]))
    return pitch(x, {"sham": 0, "pitch": C["pitch"], "pitch2": -C["pitch"]}[k])


def f0(x):
    p = pm.Sound(x, S).to_pitch_ac(
        time_step=0.005, pitch_floor=C["floor"], pitch_ceiling=C["ceiling"]
    )
    return p.xs(), p.selected_array["frequency"]


def spectrum(x):
    # 250 Hz bands, frame-wise log RMS envelope
    z = abs(stft(x, S, nperseg=512, noverlap=352)[2][1:]) ** 2
    return 10 * np.log10(1e-9 + z.reshape(32, 8, -1).sum(1))


def harmonic(t, y, f):
    a = 2 * np.pi * f * t
    X = np.stack([np.ones(len(t)), np.sin(a), np.cos(a)], 1)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return np.linalg.norm(b[1:]), np.mean((X @ b - y) ** 2) ** 0.5


def validate(r):
    x = audio(r)
    t, v = f0(x)
    sx = spectrum(x)
    for k in (
        ["sham", "pitch", "pitch2"]
        + ["FM" + str(f) for f in C["rates"]]
        + ["AM" + str(f) for f in C["rates"]]
    ):
        y = view(x, k, r.sha256)
        assert len(y) == len(x)
        _, w = f0(y)
        ok = (v > 0) & (w > 0)
        u = t[ok]
        delta = 12 * np.log2(w[ok] / v[ok])
        row = dict(
            speaker=r.speaker,
            utterance=r.utterance,
            view=k,
            n=len(x),
            samples_delta=len(y) - len(x),
            coverage=ok.mean(),
            retained=ok.sum() / (v > 0).sum(),
            st=np.median(delta),
            mae=np.mean(abs(delta)),
            spectral_db=np.abs(spectrum(y) - sx).mean(),
            relative_rms=np.linalg.norm(y - x) / np.linalg.norm(x),
            peak=abs(y).max(),
        )
        if k.startswith(("FM", "AM")):
            f = float(k[2:])
            if k.startswith("AM"):
                idx = np.flatnonzero(abs(x) > 1e-5)[::16]
                u = idx / S
                delta = y[idx] / x[idx] - 1
            amp, resid = harmonic(u, delta, f)
            grid = np.arange(0.25, 8.26, 0.05)
            row.update(
                amplitude=amp,
                resid=resid,
                frequency=grid[np.argmin([harmonic(u, delta, g)[1] for g in grid])],
                rms=np.mean(delta**2) ** 0.5,
            )
        yield row


if __name__ == "__main__":
    start = time.monotonic()
    d = panel(sys.argv[1])
    prepare(d)
    a = pd.DataFrame(row for r in d.itertuples() for row in validate(r))
    a.to_csv(R / ("acoustic_" + sys.argv[1] + ".csv"), index=False)
    print(a.groupby("view").mean(numeric_only=True).round(4).to_string())
    print(
        "seconds", time.monotonic() - start, "rss_kib", resource.getrusage(0).ru_maxrss
    )
