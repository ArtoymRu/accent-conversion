"""Independent raw and decoded audio measurements, one observation per file."""
import csv
import sys
from time import perf_counter

import numpy as np
import torch

from channel import audio
from evaluators import Encoder, Recognizer, unit
from otaccent.features import load_audio
from panel import C, P, T, read, save, selected, sha


def prepare():
    accent,speaker=Encoder("accent"),Encoder("speaker")
    data={}
    for role,enc in [("fit",accent),("enroll",speaker)]:
        for g in C["held"]:
            rows=[r for r in selected(role) if r["group"]==g]
            means=[]
            for r in rows:
                means.append(enc(torch.from_numpy(audio(r))[None]))
            data[g+role]=unit(np.mean(means,axis=0))
            print(g,role,len(rows))
    np.savez(P/"means.npz",**data)
    rows=[]
    for r in selected("test"):
        src=r["group"]
        tgt=next(k for k in C["held"] if k!=src)
        w=torch.from_numpy(audio(r))[None]
        margin=accent(w)@(data[tgt+"fit"]-data[src+"fit"])
        rows.append(dict(key=r["key"],source=src,target=tgt,speaker=r["speaker"],
                         margin=margin,correct=int(margin<0),cosine=speaker(w)@data[src+"enroll"]))
    save("natural",rows)
    for g in C["held"]:
        sub=[r for r in rows if r["source"]==g]
        print(g,"correct",sum(r["correct"] for r in sub),"of",len(sub),"mean margin",np.mean([r["margin"] for r in sub]))


def samples():
    for r in read("natural"):
        yield dict(id=r["key"]+"_raw",key=r["key"],speaker=r["speaker"],source=r["source"],
                   target=r["target"],method="raw",strength="0"),audio(r)
    for r in read("audio"):
        file=P/"audio"/(r["id"]+".wav")
        assert sha(file)==r["sha256"]
        yield {k:r[k] for k in ("id","key","speaker","source","target","method","strength")},load_audio(file)


def append(name,row):
    path=T/(name+".csv")
    new=not path.exists()
    with path.open("a",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(row),lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow(row)


def score():
    import onnxruntime as ort
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    quality=ort.InferenceSession(str(P/"mos"/"utmos22_strong.onnx"),options,providers=["CPUExecutionProvider"])
    accent,speaker,asr=Encoder("accent"),Encoder("speaker"),Recognizer()
    means=np.load(P/"means.npz")
    raw={r["key"]:r for r in read("natural")}
    texts={r["key"]:r["text"] for r in selected("test")}
    done={r["id"] for r in read("scores")} if (T/"scores.csv").exists() else set()
    for i,(r,wav) in enumerate(samples()):
        if r["id"] in done:
            continue
        w=torch.from_numpy(wav)[None]
        stats=asr(w,texts[r["key"]])
        g,t=r["source"],r["target"]
        if r["method"]=="raw":
            margin,cos=[float(raw[r["key"]][k]) for k in ("margin","cosine")]
        else:
            margin=accent(w)@(means[t+"fit"]-means[g+"fit"])
            cos=speaker(w)@means[g+"enroll"]
        mos=float(quality.run(["mos"],{"wave":w.numpy()})[0].item())
        assert np.isfinite([margin,cos,mos]).all()
        append("scores",dict(**r,**stats,margin=margin,cosine=cos,mos=mos))
        if (i+1)%8==0:
            print("Scored",i+1,r["id"],"elapsed",perf_counter()-start)
    assert len(read("scores"))==192


if __name__=="__main__":
    start=perf_counter()
    with torch.inference_mode():
        {"prepare":prepare,"score":score}[sys.argv[1]]()
    print("Elapsed",perf_counter()-start)
