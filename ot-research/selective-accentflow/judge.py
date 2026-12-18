"""Frozen independent evaluators. Compute each recording once and reuse its embedding across targets."""
from time import perf_counter
import sys

import numpy as np
import onnxruntime as ort
import torch
from otaccent.features import load_audio
from channel import audio
from evaluators import Encoder, Recognizer, unit
from panel import P,T,read,save,sha
from scoring import append
from transfer import panel


def tensor(y):
    return torch.from_numpy(y)[None]


def averages(rows,encoder,role):
    means={}
    for s in sorted({r['speaker'] for r in rows if r['role']==role}):
        sub=[r for r in rows if r['speaker']==s and r['role']==role]
        values=[encoder(tensor(audio(r))) for r in sub]
        means[s]=unit(np.mean(values,axis=0))
    return means


@torch.inference_mode()
def reference(domain):
    rows=panel(domain)
    groups={r['speaker']:r['group'] for r in rows}
    voices=averages(rows,Encoder('speaker'),'enroll')
    train=averages(rows,Encoder('accent'),'fit')
    assert set(voices).isdisjoint(train)
    prototypes={lang:unit(np.mean([x for s,x in train.items() if groups[s]==lang],axis=0))
                for lang in set(groups.values())}
    print('Enroll',list(voices),'fit',list(train))
    np.savez(P/(domain+'_refs.npz'),**voices,**prototypes)


def repeat(text):
    a=text.split()
    return int(any(a[i:i+3]==a[i+3:i+6] for i in range(len(a)-5)))


@torch.inference_mode()
def score(domain):
    start=perf_counter()
    name=domain+'_scores'
    refs=np.load(P/(domain+'_refs.npz'))
    options=ort.SessionOptions()
    options.intra_op_num_threads=1
    quality=ort.InferenceSession(str(P/'mos/utmos22_strong.onnx'),options,providers=['CPUExecutionProvider'])
    accent,speaker,asr=Encoder('accent'),Encoder('speaker'),Recognizer()
    rows={r['key']:r for r in panel(domain) if r['role']=='test'}
    files=[dict(key=k,id=k+'_raw') for k in rows]+read(domain+'_audio')
    done={r['id'] for r in read(name)} if (T/(name+'.csv')).exists() else set()
    for i,item in enumerate(files):
        uid,k=item['id'],item['key']
        if uid in done: continue
        row=rows[k]
        if uid.endswith('_raw'):
            y=audio(row)
        else:
            path=P/'audio'/(uid+'.wav')
            assert sha(path)==item['sha256']
            y=load_audio(path)
        wave=tensor(y)
        code=accent(wave)
        metrics={g:float(code@refs[g]) for g in sorted({r['group'] for r in rows.values()})}
        cos=float(speaker(wave)@refs[row['speaker']])
        mos=float(quality.run(['mos'],{'wave':wave.numpy()})[0].item())
        result=asr(wave,row['text'])
        assert np.isfinite([cos,mos,*metrics.values()]).all()
        append(name,dict(id=uid,key=k,speaker=row['speaker'],group=row['group'],**result,
                         repeated=repeat(result['hypothesis']),voice=cos,mos=mos,**metrics))
        if i%5==0 or i==len(files)-1: print(i+1,len(files),uid,round(perf_counter()-start,2))
    assert len(read(name))==len(files)


if __name__=='__main__':
    with torch.inference_mode():
        {'reference':reference,'score':score}[sys.argv[1]](sys.argv[2])
