"""Decode the entire grid once. The output manifest also serves as a resume ledger."""
import csv
from time import perf_counter

import numpy as np
import soundfile as sf
from otaccent.features import Vocoder

from channel import audio, check
from maps import banks, endpoints, geometry, load_frames, offset, paths
from panel import C, P, T, read, save, selected, sha


def generate():
    start=perf_counter()
    assert "pass True" in (T.parent/"logs/gate.log").read_text()
    voc=Vocoder("cpu",False)
    bank=banks()
    folder=P/"audio"
    folder.mkdir(exist_ok=True)
    ledger=T/"audio.csv"
    existing={r["id"]:r for r in read("audio")} if ledger.exists() else {}
    stats,solvers=[],[]
    for src,sp in C["held"].items():
        tgt=next(g for g in bank if g!=src)
        rows=[r for r in selected("test") if r["speaker"]==sp]
        pairs=[load_frames(r) for r in rows]
        x=np.vstack([v for v,c in pairs])
        c=np.concatenate([c for v,c in pairs])
        ends,fit=endpoints(x,c,offset(sp,"enroll"),bank[src],bank[tgt],src)
        solvers.extend(fit)
        fallback=~np.isin(c,list(bank[src]))
        for method,lam,z in paths(x,ends):
            assert np.array_equal(z[fallback],x[fallback]) and np.isfinite(z).all()
            info=dict(source=src,target=tgt,speaker=sp,method=method,strength=lam)
            stats.append(dict(**info,**geometry(z,x,c)))
            j=0
            for r,(v,_) in zip(rows,pairs,strict=True):
                clip=z[j:j+len(v)]
                j+=len(v)
                uid=f'{r["key"]}_{method}_{int(100*lam)}'
                path=folder/(uid+".wav")
                if uid in existing:
                    assert sha(path)==existing[uid]["sha256"]
                    continue
                y=voc(clip)
                qc=check(y,audio(r))
                sf.write(path,y,16000,subtype="PCM_16")
                row=dict(id=uid,key=r["key"],**info,**qc,sha256=sha(path))
                new=not ledger.exists()
                with ledger.open("a",newline="") as f:
                    writer=csv.DictWriter(f,list(row),lineterminator="\n")
                    if new:
                        writer.writeheader()
                    writer.writerow(row)
            print(info,"elapsed",perf_counter()-start)
    save("geometry",stats)
    save("solvers",solvers)
    assert len(read("audio"))==176


if __name__=="__main__":
    generate()
