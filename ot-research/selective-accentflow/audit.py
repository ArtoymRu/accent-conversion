"""Validate partitions, signal levels, coverage and exact channel inputs without scoring outputs."""
import hashlib
import sys
from collections import Counter

import numpy as np
import soundfile as sf
from panel import read, save, sha, PHONES, P, C
from transfer import panel, frames
from summarize import groupby


def main(domain):
    rows=panel(domain)
    test={'test','enroll'}
    fit={'fit','calibrate'}
    def ids(roles,field): return {r[field] for r in rows if r['role'] in roles}
    assert not ids(test,'speaker') & ids(fit,'speaker')
    for role in test|fit:
        for other in (test|fit)-{role}:
            for k in ('prompt','text'):
                if domain=='SAA' and {role,other}=={'calibrate','enroll'}:
                    assert ids({role},k)==ids({other},k)  # first passage, distinct voices
                else:
                    assert not ids({role},k)&ids({other},k)
    assert ids({'test'},'speaker')==ids({'enroll'},'speaker')
    assert ids({'fit'},'speaker')==ids({'calibrate'},'speaker')
    if domain=='SAA':
        assert len({r['speakerid'] for r in rows})==len({r['speaker'] for r in rows})==24
    digests=set()
    counts={}
    quality=[]
    for row in rows:
        path=P/'real'/(row['key']+'.flac')
        x,sr=sf.read(path,dtype='float32')
        assert sr==16000 and x.ndim==1 and np.isfinite(x).all()
        pcm=hashlib.sha256(x.tobytes()).hexdigest()
        if domain=='L2':
            assert pcm==row['pcm_sha256']
            assert sha(P/'forced'/row['speaker']/(row['prompt']+'.TextGrid'))==row['grid_sha256']
        else: assert sha(path)==row['sha256']
        assert pcm not in digests
        digests.add(pcm)
        z,c=frames(row)
        assert z.shape==(1+(len(x)-400)//320,1024) and len(c)==len(z)
        counts[row['key']]=Counter(c.tolist())
        quality.append(dict(key=row['key'],speaker=row['speaker'],role=row['role'],
                            rms=np.sqrt(np.mean(x*x)),peak=np.max(abs(x)),clip=np.mean(abs(x)>=.999),
                            seconds=len(x)/sr,pcm_sha256=pcm))
    save(domain+'_inputs',quality)
    print('Groups',sorted({r['group'] for r in rows}))
    print('Train',sorted(ids(fit,'speaker')),'held',sorted(ids(test,'speaker')))
    print('Total',len(rows),'RMS',min(r['rms'] for r in quality),max(r['rms'] for r in quality),
          'maximum clipped',max(r['clip'] for r in quality))
    coverage=[]
    for (sp,g,role),subset in groupby(rows,'speaker','group','role').items():
        c=sum([counts[r['key']] for r in subset],Counter())
        coverage.append(dict(speaker=sp,group=g,role=role,clips=len(subset),speech=c.total()-c[-1],
                             **{p:c[i] for i,p in enumerate(PHONES)}))
    save(domain+'_coverage',coverage)
    for src,tgt in C['directions'][domain]:
        bank=[r for r in coverage if r['role']=='fit' and r['group'] in (src,tgt)]
        eligible=[p for p in PHONES if min(r[p] for r in bank)>=(6 if domain=='L2' else 2)]
        for v in coverage:
            if v['role']=='test' and v['group']==src:
                print(src,tgt,v['speaker'],len(eligible),'supported',sum(v[p] for p in eligible),'of',v['speech'])


if __name__=='__main__': main(sys.argv[1])
