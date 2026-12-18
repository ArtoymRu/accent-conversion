"""Frozen layer-six channel and isolated feasibility probe."""
import json
import sys
from time import perf_counter

import numpy as np
import soundfile as sf
from otaccent.features import Encoder, Vocoder, frame_labels, load_audio

from panel import C, P, selected, sha, save, read


def audio(r):
    return load_audio(P/"real"/(r["key"]+".flac"))


def check(wave, original):
    peak = float(abs(wave).max())
    rms = float(np.sqrt(np.mean(wave**2)))
    assert wave.ndim==1 and np.isfinite(wave).all() and 0.002<rms<0.6
    assert abs(len(wave)-len(original))<400 and peak<=1
    clipped = np.mean(abs(wave)>=.999)
    assert clipped < .001
    return dict(seconds=len(wave)/16000,peak=peak,rms=rms,clipped_fraction=clipped)


def extract(pilot):
    encoder = Encoder("cpu")
    voc = Vocoder("cpu",False) if pilot else None
    seq=json.loads((P/"intervals.json").read_text())
    roles=["pilot"] if pilot else ["fit","calibrate","enroll","test"]
    folder=P/("pilot" if pilot else "frames")
    folder.mkdir(exist_ok=True)
    rows=[]
    for i,r in enumerate(selected(*roles)):
        k=r["key"]
        y=audio(r)
        x=encoder(y)[6]
        assert x.shape==(1+(len(y)-400)//320,1024) and np.isfinite(x).all()
        c=frame_labels(seq[k],len(x))
        if not pilot:
            path=folder/(k+".npz")
            np.savez(path,x=x,c=c)
            rows.append(dict(key=k,role=r["role"],frames=len(x),sha256=sha(path)))
            if i%20==0:
                print("encoded",i+1,k)
            continue
        z=voc(x)
        qc=check(z,y)
        path=folder/(k+".wav")
        sf.write(path,z,16000,subtype="PCM_16")
        # Mechanism check only. Replace a short same-utterance span without fitting any map.
        runs=[(a,b,p) for a,b,p in seq[k] if p>=0 and b-a>=.08]
        a,b,p=min(runs,key=lambda m:abs((m[0]+m[1])/2-len(y)/32000))
        j=next(u for u,v,q in runs if q!=p)
        start=int(a*50+.5)
        other=int(j*50+.5)
        probe=x.copy()
        probe[start:start+3]=x[other:other+3]
        d=voc(probe)-z
        t=np.arange(len(d))/16000
        near=np.sqrt(np.mean(d[(t>=start*.02)&(t<(start+3)*.02)]**2))
        far=np.sqrt(np.mean(d[np.abs(t-(start+1.5)*.02)>.3]**2))
        rows.append(dict(key=k,**qc,first_frame=start,donor=other,local_rms=near,far_rms=far,
                         ratio=near/max(1e-10,far),sha256=sha(path)))
        print(k,rows[-1])
    save("pilot_channel" if pilot else "features",rows)


def gate():
    import torch
    from evaluators import Recognizer, Encoder as ECAPA
    asr=Recognizer()
    encoder=ECAPA("speaker")
    rows=[]
    with torch.inference_mode():
        for r,q in zip(selected("pilot"),read("pilot_channel"),strict=True):
            assert q["key"]==r["key"]
            a=torch.from_numpy(audio(r))[None]
            b=torch.from_numpy(load_audio(P/"pilot"/(r["key"]+".wav")))[None]
            orig,identity=[asr(w,r["text"]) for w in (a,b)]
            rows.append(dict(key=r["key"],words=orig["words"],ref=orig["reference"],
                             original=orig["hypothesis"],identity=identity["hypothesis"],
                             raw_errors=orig["errors"],identity_errors=identity["errors"],
                             same_clip_cos=encoder(a)@encoder(b),local_rms=q["local_rms"],ratio=q["ratio"]))
            print(rows[-1])
    save("pilot",rows)
    words=sum(r["words"] for r in rows)
    raw,ident=[sum(r[k] for r in rows)/words for k in ("raw_errors","identity_errors")]
    sim=np.mean([r["same_clip_cos"] for r in rows])
    g=C["gate"]
    ok=bool(ident<=g["max_wer"] and ident-raw<=g["max_wer_increase"] and sim>=g["min_same_clip_cos"]
            and all(float(r["ratio"])>=g["min_local_ratio"] and float(r["local_rms"])>=g["min_local_rms"] for r in rows))
    print("words", words,"raw WER",raw,"identity WER",ident,"speaker cosine",sim,"pass",ok)
    if not ok:
        raise SystemExit("Feasibility gate failed")


if __name__=="__main__":
    t=perf_counter()
    stage=sys.argv[1]
    if stage=="gate":
        gate()
    elif stage in ("pilot","extract"):
        extract(stage=="pilot")
    print("Elapsed",perf_counter()-t)
