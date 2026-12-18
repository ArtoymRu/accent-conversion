"""Audit canonical forced tiers against independent manual corrections."""
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from otaccent.corpus import PHONES, phone_id

P, T = Path("private"), Path("tables")
C = json.loads(Path("settings.json").read_text())


def save(name, rows):
    with (T / (name+".csv")).open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(name):
    with (T / (name+".csv")).open() as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse(path, sec, transcript, events):
    import textgrid
    from rapidfuzz.distance import Levenshtein
    tg = textgrid.TextGrid.fromFile(str(path))
    assert [t.name.lower() for t in tg] == ["words", "phones"]
    words, phones = tg.tiers
    norm = lambda s: re.sub("[^a-z]", "", s.lower())
    aligned = norm(" ".join(i.mark for i in words))
    mismatch = Levenshtein.normalized_distance(aligned,norm(transcript))
    assert abs(tg.maxTime-sec) < 0.025
    assert min(i.maxTime-i.minTime for i in phones)>0
    assert abs(phones[0].minTime)<1e-4 and abs(phones[-1].maxTime-sec)<0.025
    assert all(abs(a.maxTime-b.minTime)<1e-4 for a,b in zip(phones, list(phones)[1:]))
    seq = [(i.minTime,i.maxTime,phone_id(i.mark)) for i in phones]
    unknown = [i.mark for i in phones if phone_id(i.mark)<0 and i.mark.lower() not in {"","sil","sp","spn"}]
    forced = [p for p in seq if p[2]>=0]
    manual = [(e["start"],e["end"],phone_id(e["canonical_phoneme"])) for e in events if e["canonical_phoneme"]]
    a,b = [[p[2] for p in u] for u in (forced,manual)]
    errors = [abs(np.mean(forced[i][:2])-np.mean(manual[j][:2]))
              for tag,i,x,j,y in Levenshtein.opcodes(a,b).as_list() if tag=="equal"
              for i,j in zip(range(i,x),range(j,y))]
    return seq, dict(word_char_error=mismatch, unknown=" ".join(unknown),
                     phone_error=Levenshtein.normalized_distance(a,b),
                     duration_error=abs(tg.maxTime-sec), matches=len(errors),
                     within_40ms=sum(e<=.040001 for e in errors),
                     median_mid_ms=np.median(errors)*1000)


def selected(*roles):
    return [r for r in read("alignment") if int(r["keep"]) and r["role"] in roles]


def main():
    import pyarrow.parquet as pq
    import soundfile as sf
    from otaccent.features import frame_labels
    from io import BytesIO
    from otaccent.corpus import SEX
    data = {s:{} for group in C["fit"] for s in C["fit"][group]+[C["held"][group]]}
    cols = ["speaker_id","native_language","gender","utterance_id","audio_duration_sec",
            "audio","transcript","manual_events"]
    for f in sorted((P/"data").glob("*.parquet")):
        for batch in pq.ParquetFile(f).iter_batches(32,columns=cols):
            for row in batch.to_pylist():
                s = row["speaker_id"]
                if s in data and row["audio_duration_sec"]>=2:
                    data[s][row["utterance_id"]]=row
    ids=sorted(set.intersection(*(set(x) for x in data.values())))
    print("Common prompts >=2 seconds",len(ids))
    out=P/"real"
    out.mkdir(exist_ok=True)
    panel, allseq, counts, tokens=[],{}, {}, {}
    for role,(lo,hi) in C["ranges"].items():
        for group, fit in C["fit"].items():
            speakers=fit if role in ("fit","calibrate","pilot") else [C["held"][group]]
            for s in speakers:
                if role=="pilot" and s not in C["pilot_speakers"]:
                    continue
                for u in ids[lo:hi]:
                    row=data[s][u]
                    assert row["gender"]==SEX[s] and row["native_language"]==group
                    key=s+"_"+u
                    raw=row["audio"]["bytes"]
                    y,sr=sf.read(BytesIO(raw),dtype="float32")
                    assert y.ndim==1 and sr==16000 and np.isfinite(y).all()
                    f=P/"forced"/s/(u+".TextGrid")
                    seq,qc=parse(f,len(y)/sr,row["transcript"],row["manual_events"])
                    allseq[key]=seq
                    (out/(key+".flac")).write_bytes(raw)
                    panel.append(dict(key=key,role=role,speaker=s,group=group,prompt=u,text=row["transcript"],
                                     seconds=len(y)/sr,pcm_sha256=hashlib.sha256(y.tobytes()).hexdigest(),
                                     grid_sha256=sha(f),**qc))
    excluded={r["prompt"] for r in panel if r["word_char_error"]>0 or r["within_40ms"]<.8*r["matches"]}
    print("Exclude whole prompt",sorted(excluded))
    for r in panel:
        r["keep"]=int(r["prompt"] not in excluded)
    save("alignment",panel)
    counts.clear()
    tokens.clear()
    for r in panel:
        if not r["keep"]:
            continue
        seq=allseq[r["key"]]
        labels=frame_labels(seq,1+(round(r["seconds"]*16000)-400)//320)
        counts.setdefault((r["role"],r["speaker"]),Counter()).update(labels)
        tokens.setdefault((r["role"],r["speaker"]),Counter()).update(p for a,b,p in seq if b-a>=.04-1e-6)
    (P/"intervals.json").write_text(json.dumps(allseq))
    coverage=[]
    for i,p in enumerate(PHONES):
        fit={s:v[i] for (role,s),v in counts.items() if role=="fit"}
        test={s:v[i] for (role,s),v in tokens.items() if role=="test"}
        usable=min(fit.values())>=C["minimum_frames_per_fit_speaker"]
        coverage.append(dict(phone=p,**fit,**test,min_test=min(test.values()),supported=int(usable)))
    eligible=[r for r in coverage if r["supported"] and r["min_test"]>=C["minimum_token_count"]]
    chosen=sorted(eligible,key=lambda r:(-r["min_test"],r["phone"]))[:C["diagnostic_phones"]]
    for r in coverage:
        r["diagnostic"]=int(r in chosen)
    save("coverage",coverage)
    print("Selected",sum(r["keep"] for r in panel),"supported",sum(r["supported"] for r in coverage),
          "diagnostics",[r["phone"] for r in chosen])
    print("unknown",Counter(r["unknown"] for r in panel))
    for k in ["word_char_error","phone_error","median_mid_ms","duration_error"]:
        print(k,np.quantile([r[k] for r in panel],[0,.5,.95,1]))
    print("Matched midpoints within 40 ms",sum(r["within_40ms"] for r in panel)/sum(r["matches"] for r in panel))
    for role in ["fit","test"]:
        v=sum((v for (r,s),v in counts.items() if r==role),Counter())
        print(role,"supported speech frames",sum(v[i] for i,r in enumerate(coverage) if r["supported"]),
              "of",v.total()-v[-1])


if __name__=="__main__":
    main()
