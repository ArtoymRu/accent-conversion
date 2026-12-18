"""Canonical SAA alignment. CTC peaks anchor intervals. Long inter-phone gaps stay unedited."""
from pathlib import Path
import json
from time import perf_counter

import numpy as np
from rapidfuzz.distance import Levenshtein
import soundfile as sf
import torch
from torchaudio.functional import forced_align, merge_tokens
from transformers import Wav2Vec2ForCTC, Wav2Vec2FeatureExtractor

from otaccent.metrics import IPA, ctc_greedy
from panel import PHONES, P, read, save, sha

def transcript():
    blocks = [b.strip().splitlines() for b in Path('stella.txt').read_text().split('|')]
    texts=[' '.join(w.split()[0] for w in block) for block in blocks]
    phones=[[p for word in b for p in word.split()[1:]] for b in blocks]
    return texts, phones

def align(logits,labels,blank):
    path,_=forced_align(logits.log_softmax(-1),torch.tensor([labels],dtype=torch.int32),blank=blank)
    spans=merge_tokens(path[0],logits.log_softmax(-1)[0].amax(-1),blank=blank)
    assert [s.token for s in spans]==labels
    anchors=np.array([(s.start+s.end-1)//2 for s in spans])
    pred=logits[0].argmax(-1).tolist()
    greedy=[t for t in ctc_greedy(pred,blank) if t not in (0,16)]
    hits=np.array([s.token in pred[s.start:s.end] for s in spans])
    return anchors,hits,Levenshtein.normalized_distance(labels,greedy)

@torch.inference_mode()
def main():
    start=perf_counter()
    texts,parts=transcript()
    vocab=json.loads((P/'phone/vocab.json').read_text())
    lookup={IPA.get(k,k):v for k,v in vocab.items()}
    lookup.update(CH=vocab['ʧ'],JH=vocab['ʤ'],AO=vocab['ɑ'],T=vocab['t'])
    phones=sum(parts,[])
    ids=[lookup[p] for p in phones]
    blank=vocab['[PAD]']
    split=np.cumsum([0]+list(map(len,parts)))
    model=Wav2Vec2ForCTC.from_pretrained(P/'phone',local_files_only=True).eval()
    proc=Wav2Vec2FeatureExtractor.from_pretrained(P/'phone',local_files_only=True)
    alignments,rows=[],[]
    (P/'labels').mkdir(exist_ok=True)
    pool=read('archive')
    for lang in ['English','Russian','French','Spanish']:
        for sex in ['F','M']:
            count=0
            for r in sorted([r for r in pool if r['group']==lang and r['sex']==sex],
                            key=lambda x:int(x['speaker'][len(lang):])):
                sp=r['speaker']
                if not (16<=float(r['seconds'])<=37 and .008<float(r['rms'])<.3 and float(r['clip'])<.001):
                    continue
                f=P/'archive'/(sp+'.flac')
                assert sha(f)==r['sha256']
                y,sr=sf.read(f,dtype='float32')
                assert sr==16000
                cache=P/'labels'/(sp+'.npz')
                if not cache.exists():
                    inp=proc(y,return_tensors='pt',sampling_rate=sr)
                    logits=model(**inp).logits
                    a,hits,per=align(logits,ids,blank)
                    np.savez(cache,a=a,hits=hits,per=per)
                data=np.load(cache)
                a,hits,per=data['a'],data['hits'],float(data['per'])
                edges=[max(0,int(a[0])-6)]+[int(a[j]+a[j-1]+1)//2 for j in split[1:-1]]+[min(len(y)//320,int(a[-1])+9)]
                # Divide at the midpoint of adjacent anchors. Avoid spanning long silences.
                n=len(y)//320
                near=np.abs(np.arange(n)[:,None]-a).argmin(1)
                labels=np.array([PHONES.index(p) for p in phones])[near]
                labels[np.abs(np.arange(n)-a[near])>4]=-1
                support=[hits[i:j].mean() for i,j in zip(split,split[1:])]
                accept=per<=.55 and min(support)>=.42 and 3<=(edges[-1]-edges[-2])/50<=13
                status=dict(speaker=sp,group=lang,sex=sex,greedy_error=per,
                            first=support[0],middle=support[1],last=support[2],keep=int(accept))
                alignments.append(status)
                print(status,round(perf_counter()-start,2))
                save('anchors',alignments)
                if not accept: continue
                held=count==2
                for i,role in enumerate(['enroll','unused','test'] if held else ['calibrate','fit','unused']):
                    if role=='unused': continue
                    key=sp+'_'+role
                    lo,hi=edges[i:i+2]
                    z=y[lo*320:hi*320]
                    dest=P/'real'/(key+'.flac')
                    sf.write(dest,z,16000,subtype='PCM_16')
                    lab=labels[lo:hi-1]
                    assert len(lab)==1+(len(z)-400)//320
                    np.save(P/'labels'/(key+'.npy'),lab)
                    rows.append(dict(key=key,speaker=sp,group=lang,sex=sex,speakerid=r['speakerid'],
                                     role=role,prompt='passage'+str(i),text=texts[i],start=lo/50,end=hi/50,
                                     seconds=len(z)/16000,sha256=sha(dest),speech_frames=sum(lab>=0)))
                count+=1
                if count==3: break
            assert count==3,(lang,sex)
    save('passages',rows)

if __name__=='__main__': main()
