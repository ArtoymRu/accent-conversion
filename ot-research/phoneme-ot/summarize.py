"""Aggregate within source, and evaluate only the prespecified comparisons."""
from collections import Counter, defaultdict
import json

import numpy as np

from panel import C, T, read, save


def profile(tokens):
    n=Counter(t["predicted"] for t in tokens)
    return {p:v/len(tokens) for p,v in n.items()}


def tv(a,b):
    return .5*sum(abs(a.get(k,0)-b.get(k,0)) for k in sorted(set(a)|set(b)))


def aggregate():
    clips=read("scores")
    by_id={r["id"]:r for r in clips}
    data=defaultdict(list)
    tokens=defaultdict(lambda:defaultdict(list))
    for r in clips:
        data[r["source"],r["method"],float(r["strength"])].append(r)
    for t in read("local"):
        r=by_id[t["id"]]
        tokens[r["source"],r["method"],float(r["strength"])][t["canonical"]].append(t)
    phones=[r["phone"] for r in read("coverage") if int(r["diagnostic"])]
    vowel={}
    for k,z in tokens.items():
        def centre(ph):
            return np.median([[np.log(float(t["f1"])),np.log(float(t["f2"]))]
                              for t in z[ph] if t["f1"]],axis=0)
        vowel[k]=centre("AH")-centre("IH")
    summary,local=[],[]
    for k,rows in data.items():
        assert len(rows)==8
        src,method,strength=k
        tgt=rows[0]["target"]
        target=tgt,"raw",0
        identity=src,"identity",0
        base=dict(source=src,target=tgt,speaker=C["held"][src],method=method,strength=strength)
        distances=[]
        for p in phones:
            z=tokens[k][p]
            a=profile(z)
            b=profile(tokens[target][p])
            d=tv(a,b)
            distances.append(d)
            aligned={(by_id[t["id"]]["key"],t["index"]):t["predicted"] for t in tokens[identity][p]}
            changes=sum(aligned[by_id[t["id"]]["key"],t["index"]]!=t["predicted"] for t in z)
            local.append(dict(**base,phone=p,n=len(z),predicted_canonical=a.get(p,0),target_tv=d,
                              changed_vs_identity=changes,formants=sum(bool(t["f1"]) for t in z),
                              prediction_mix=json.dumps(Counter(t["predicted"] for t in z),sort_keys=True)))
        errors=sum(int(r["errors"]) for r in rows)
        words=sum(int(r["words"]) for r in rows)
        summary.append(dict(**base,words=words,errors=errors,wer=errors/words,
                            **{f:np.mean([float(r[f]) for r in rows]) for f in ("margin","cosine","mos")},
                            phone_tv=np.mean(distances),log_f1=vowel[k][0],log_f2=vowel[k][1],
                            formant_gap=np.linalg.norm(vowel[k]-vowel[target])))
    save("summary",summary)
    save("phone_summary",local)
    return summary


METRICS=["margin","cosine","wer","mos","phone_tv","formant_gap"]


def crossing(curve,goal):
    for left,right in zip(curve,curve[1:]):
        if left["margin"]<=goal<=right["margin"] and left["margin"]<right["margin"]:
            s=(goal-left["margin"])/(right["margin"]-left["margin"])
            return {k:left[k]+s*(right[k]-left[k]) for k in METRICS+["strength"]}
    raise ValueError("No observed support")


def compare(curve,base):
    h=C["criteria"]
    ref=curve[0]
    gain=min(max(r["margin"] for r in z) for z in (curve,base))-ref["margin"]
    out=[]
    for mode in ("full","match"):
        if mode=="match" and gain<=0:
            continue
        a,b=(z[-1] if mode=="full" else crossing(z,ref["margin"]+gain/2) for z in (curve,base))
        delta={k:a[k]-b[k] for k in METRICS}
        use=(gain/2>=h["minimum_gain"])==(mode=="match")
        win=(delta["cosine"]>=h["matched_cos_gain"] if mode=="match" else
             delta["margin"]>=h["minimum_gain"] and delta["cosine"]>=-h["cos_tolerance"])
        win=win and delta["wer"]<=h["wer_tolerance"] and delta["mos"]>=-h["mos_tolerance"]
        win=win and delta["phone_tv"]<0 and a["phone_tv"]<ref["phone_tv"]
        out.append(dict(source=ref["source"],method=curve[-1]["method"],versus=base[-1]["method"],
                        mode=mode,used=int(use),common_peak_gain=gain,strength=a["strength"],
                        baseline_strength=b["strength"],margin=a["margin"],**{"delta_"+k:v for k,v in delta.items()},
                        phone_vs_identity=a["phone_tv"]-ref["phone_tv"],win=int(win)))
    return out


def decide(summary):
    comparisons=[]
    checks=[]
    h=C["criteria"]
    for src in C["held"]:
        subset=[r for r in summary if r["source"]==src]
        identity=next(r for r in subset if r["method"]=="identity")
        def path(name):
            return [identity]+sorted([r for r in subset if r["method"]==name],key=lambda r:r["strength"])
        for test,base in [("phone_centroid","global_centroid"),("phone_ot","global_ot"),
                          ("phone_ot","phone_centroid"),("phone_ot","phone_shrink")]:
            comparisons.extend(compare(path(test),path(base)))
        ot,sh=path("phone_ot")[-1],path("phone_shrink")[-1]
        close=all(ot[m]-sh[m]<=h[t] for m,t in [("margin","minimum_gain"),("cosine","cos_tolerance"),
                                               ("mos","mos_tolerance")]) and sh["wer"]-ot["wer"]<=h["wer_tolerance"]
        acc=np.mean([int(r["correct"]) for r in read("natural") if r["source"]==src])
        checks.append(dict(source=src,real_accuracy=acc,identity_margin=identity["margin"],
                           valid=int(acc>=.7 and identity["margin"]<0),shrink_close=int(close)))
    save("comparisons",comparisons)
    save("screens",checks)
    wins=Counter((r["method"],r["versus"]) for r in comparisons if r["used"] and r["win"])
    cond=any(wins["phone_"+f,"global_"+f]==2 for f in ["ot","centroid"])
    ot=all(wins["phone_ot",m]==2 for m in ("phone_centroid","phone_shrink"))
    valid=all(t["valid"] for t in checks)
    for label,passed in [("condition",cond),("higher_order",ot)]:
        print(label,"INCONCLUSIVE" if not valid else ("GO" if passed else "NO-GO"))
    print("Shrinkage endpoint criterion",all(t["shrink_close"] for t in checks))


if __name__=="__main__":
    decide(aggregate())
