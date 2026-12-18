"""Lossless offline listening set. The downloaded recording always retains measured PCM."""
import base64
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
import torch
import torchaudio
from panel import C,P,T,read,sha,PHONES
from transfer import panel,frames
from summarize import groupby


def pack(path,score):
    x,sr=sf.read(path,dtype='int16')
    assert sr==16000 and x.ndim==1
    buf=BytesIO()
    sf.write(buf,x,sr,format='FLAC',subtype='PCM_16')
    assert np.array_equal(sf.read(BytesIO(buf.getvalue()),dtype='int16')[0],x)
    y=x.astype(np.float32)/32768
    lufs=float(torchaudio.functional.loudness(torch.from_numpy(y)[None],sr))
    assert np.isfinite(lufs)
    peaks=np.array([np.max(np.abs(z)) for z in np.array_split(y,180)])
    return dict(blob=base64.b64encode(buf.getvalue()).decode(),seconds=len(y)/sr,
                lufs=round(lufs,2),peaks=np.round(100*peaks/peaks.max()).astype(int).tolist(),metrics=score)


def collect(preview):
    sounds,sets={},[]
    checks=[] if preview else read('screen')
    for domain in C['directions']:
        if preview and not (T/(domain+'_grid.csv')).exists(): continue
        test={r['key']:r for r in panel(domain) if r['role']=='test'}
        weights=read(domain+'_weights')
        scores={} if preview else {r['id']:r for r in read(domain+'_scores')}
        files={r['id']:r for r in read(domain+'_audio')}
        grid=read(domain+'_grid')
        for (src,tgt,sp,key),group in groupby(grid,'source','target','speaker','key').items():
            row=test[key]
            refs=[r for r in test.values() if r['group']==tgt and r['prompt']==row['prompt']]
            assert all(r['text']==row['text'] for r in refs) and len(group)==17 and refs
            refs.sort(key=lambda r:r['sex']!=row['sex'])
            for r in [row]+refs:
                uid=r['key']+'_raw'
                if uid not in sounds:
                    path=P/'real'/(r['key']+'.flac')
                    sounds[uid]=pack(path,None if preview else scores[uid])
            tracks={}
            for q in group:
                uid=q['id']
                path=P/'audio'/(uid+'.wav')
                if uid not in sounds:
                    assert sha(path)==files[uid]['sha256']
                    sounds[uid]=pack(path,None if preview else scores[uid])
                name=q['method']+'_'+str(round(float(q['strength'])*100))
                tracks[name]=uid
            chosen=[r['phone'] for r in weights if r['source']==src and r['target']==tgt and int(r['weight'])]
            labels=frames(row)[1]
            breaks=np.r_[0,np.flatnonzero(np.diff(labels))+1,len(labels)]
            phones=[[PHONES[labels[i]],int(i),int(j)] for i,j in zip(breaks,breaks[1:]) if labels[i]>=0]
            valid=preview or any(q['speaker']==sp and q['target']==tgt and int(q['valid']) for q in checks)
            sets.append(dict(domain=domain,src=src,tgt=tgt,sp=sp,key=key,prompt=row['prompt'],valid=valid,
                             text=row['text'],source=key+'_raw',targets=[r['key']+'_raw' for r in refs],
                             tracks=tracks,chosen=chosen,phones=phones))
            if preview: return sets,sounds
    return sets,sounds


def main():
    preview='--preview' in sys.argv
    torch.set_num_threads(1)
    sets,sounds=collect(preview)
    if not preview: assert len(sets)==15 and len(sounds)==268
    data=json.dumps(dict(sets=sets,sounds=sounds),allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    dest=P/'preview.html' if preview else Path('listening.html')
    dest.write_text(Path('template.html').read_text().replace('/*BUNDLE*/',data))
    print(dest,len(sets),'comparisons',len(sounds),'lossless tracks',dest.stat().st_size,'bytes',sha(dest))


if __name__=='__main__': main()
