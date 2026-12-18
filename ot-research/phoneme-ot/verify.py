"""Read every waveform and verify coverage, decoded sample counts and levels."""
from collections import defaultdict

import numpy as np
import soundfile as sf

from panel import P, read, selected, sha, save


def main():
    data=defaultdict(list)
    features={r["key"]:int(r["frames"]) for r in read("features")}
    utterances={r["key"]:r for r in selected("test")}
    audio=read("audio")
    assert len(audio)==len({a["sha256"] for a in audio})==176
    for row in audio:
        f=P/"audio"/(row["id"]+".wav")
        assert sha(f)==row["sha256"]
        y,sr=sf.read(f)
        assert y.ndim==1 and np.isfinite(y).all() and sr==16000
        assert len(y)==features[row["key"]]*320
        assert abs(len(y)/sr-float(utterances[row["key"]]["seconds"]))<.025
        rms=np.sqrt(np.mean(y**2))
        assert abs(rms-float(row["rms"]))<1/32768
        data[row["source"],row["method"],row["strength"]].append(rms)
    table=[]
    for (src,m,l),levels in data.items():
        assert len(levels)==8
        ref=data[src,"identity","0"]
        table.append(dict(source=src,method=m,strength=l,rms=np.mean(levels),
                          mean_db_change=np.mean(20*np.log10(np.array(levels)/ref))))
    save("levels",table)
    print("Verified",len(audio),"files;",sum(float(r["seconds"]) for r in audio),"seconds")
    print("Peak",max(float(r["peak"]) for r in audio),"max clipped fraction",
          max(float(r["clipped_fraction"]) for r in audio))


if __name__=="__main__":
    main()
