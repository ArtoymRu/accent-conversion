"""Independent CTC predictions and a within-voice acoustic vowel contrast."""
import json
from time import perf_counter

import numpy as np
import parselmouth
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2FeatureExtractor

from otaccent.metrics import IPA, align_phones, ctc_greedy, DELETION
from panel import P,T,PHONES,read
from scoring import samples,append

# TIMIT has explicit affricate and diphthong symbols. Keep the flap as a separate prediction.
TOKENS={**IPA,"ʧ":"CH","ʤ":"JH","ɾ":"DX"}


def predictions(wav,model,processor,vocab):
    x=processor(wav,sampling_rate=16000,return_tensors="pt")
    ids=model(**x).logits[0].argmax(-1).tolist()
    tokens=[vocab.get(i,"?") for i in ctc_greedy(ids,model.config.pad_token_id)]
    return [TOKENS.get(t,"?") for t in tokens if t not in ("|"," ")]


def formants(wav,seconds):
    # Praat Burg, same settings for both held-out women and all methods.
    f=parselmouth.Sound(wav,sampling_frequency=16000).to_formant_burg(
        time_step=.005,maximum_formant=5500,max_number_of_formants=5,window_length=.025)
    return [[f.get_value_at_time(i,t) for i in (1,2)] for t in seconds]


@torch.inference_mode()
def main():
    start=perf_counter()
    model=Wav2Vec2ForCTC.from_pretrained(P/"phone",local_files_only=True).eval()
    processor=Wav2Vec2FeatureExtractor.from_pretrained(P/"phone",local_files_only=True)
    vocab={i:k for k,i in json.loads((P/"phone"/"vocab.json").read_text()).items()}
    assert model.config.pad_token_id==vocab_inv(vocab,"[PAD]")
    seq=json.loads((P/"intervals.json").read_text())
    chosen=[r["phone"] for r in read("coverage") if int(r["diagnostic"])]
    done={r["id"] for r in read("ctc")} if (T/"ctc.csv").exists() else set()
    for i,(r,wav) in enumerate(samples()):
        if r["id"] in done:
            continue
        intervals=[(a,b,PHONES[p]) for a,b,p in seq[r["key"]] if p>=0]
        canonical=[p for a,b,p in intervals]
        pred=predictions(wav,model,processor,vocab)
        pairs=align_phones(canonical,pred)
        assert len(pairs)==len(intervals)
        local=[(n,a,b,p,"DEL" if q==DELETION else q)
               for n,((a,b,p),(_,q)) in enumerate(zip(intervals,pairs))
               if p in chosen and b-a>=.04-1e-6]
        freqs=formants(wav,[(a+b)/2 for _,a,b,_,_ in local])
        for (idx,a,b,p,q),(f1,f2) in zip(local,freqs,strict=True):
            vowel=p in ("AH","IH") and 150<f1<1200 and max(500,f1)<f2<3500
            append("local",dict(id=r["id"],index=idx,start=a,end=b,canonical=p,predicted=q,
                                f1=f1 if vowel else "",f2=f2 if vowel else ""))
        append("ctc",dict(**r,canonical=" ".join(canonical),predicted=" ".join(pred),
                          unknown=pred.count("?")))
        if (i+1)%8==0:
            print("Decoded",i+1,r["id"],"elapsed",perf_counter()-start)


def vocab_inv(vocab,token):
    return next(i for i,t in vocab.items() if t==token)


if __name__=="__main__":
    main()
