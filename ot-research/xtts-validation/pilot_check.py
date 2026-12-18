"""Summarize audio checks and estimate the remaining cost before OT."""
import re
from itertools import groupby
from pathlib import Path

import numpy as np
import soundfile as sf

from common import C, P, read, write


def main():
    pilot = read("pilot.csv")
    transcriptions = read("pilot_asr.csv")
    assert len(pilot) == len(transcriptions) == 6
    rows = []
    for r, s in zip(pilot, transcriptions, strict=True):
        assert r["id"] == s["id"] and int(r["hooks"]) == 5
        y, sr = sf.read(P/"audio"/(r["id"]+".wav"))
        frames = y[:len(y)//240*240].reshape(-1, 240)
        active = np.sqrt((frames**2).mean(axis=1)) > 0.005
        pauses = [len(list(run)) for flag, run in groupby(active) if not flag]
        row = dict(id=r["id"], active_fraction=active.mean(), longest_quiet_s=max(pauses, default=0)*0.01,
                   max_step=np.abs(np.diff(y)).max(), dc=y.mean(), wer=s["wer"])
        print(row)
        rows.append(row)
    write("pilot_qc.csv", rows)
    log = Path("logs/pilot.log").read_text()
    full = np.mean([float(r["elapsed_s"]) for r in pilot])
    cached = np.mean([float(t) for t in re.findall(r"decoder .+?elapsed ([.0-9]+)s", log)])
    asr = float(Path("logs/pilot_asr.log").read_text().split("Elapsed s")[-1])/6
    assert np.isfinite(cached) and log.count("Bit-identical") == 2
    n = 2*len(C["texts"])
    print(f"Mean full {full:.3f}s, decoder only {cached:.3f}s, ASR including startup {asr:.3f}s/clip")
    print(f"Remaining generation {(n-2)*full+(8*n-4)*cached:.1f}s, all ASR {9*n*asr:.1f}s")
    print("Allow 10 extra minutes for loading, other metrics, geometry and I/O.")


if __name__ == "__main__":
    main()
