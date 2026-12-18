"""Generate the single frozen sweep. Reuse exactly one identity per input."""
import sys
from time import perf_counter

import numpy as np
from numpy.linalg import norm
import soundfile as sf
from otaccent.features import Vocoder
from panel import P,T,PHONES,read,save,sha
from scoring import append
from channel import audio,check
from transfer import train,frames,panel,paths,edits


def pilot(voc,model,rows):
    r=next(r for r in rows if r['role']=='calibrate' and r['group']=='English')
    x,c=frames(r)
    diff=edits(model,c)[0]['selective']
    assert norm(diff)>0
    base,edit=voc(x),voc((x+diff).astype(np.float32))
    for a in (base,edit): print('pilot',r['key'],check(a,audio(r)))
    print('wave change',np.sqrt(np.mean((base-edit)**2)))
    assert norm(base-edit)>0


def main(domain):
    start=perf_counter()
    assert 'pass True' in open('logs/gate.log').read()
    voc=Vocoder('cpu',False)
    models=train(domain)
    rows=panel(domain)
    if domain=='SAA': pilot(voc,models['English','Spanish'],rows)
    folder=P/'audio'
    folder.mkdir(exist_ok=True)
    name=domain+'_audio'
    done={r['id']:r for r in read(name)} if (T/(name+'.csv')).exists() else {}
    out=[]
    for (src,tgt),model in models.items():
        for r in rows:
            if r['role']!='test' or r['group']!=src: continue
            x,c=frames(r)
            k=r['key']
            support=norm(model[0][c],axis=1)>0
            for method,strength,z,scale in paths(x,c,model):
                assert np.array_equal(x[~support],z[~support])
                uid=k+('_identity' if method=='identity' else f'_{tgt}_{method}_{int(strength*100)}')
                f=folder/(uid+'.wav')
                if uid not in done:
                    wave=voc(z)
                    check(wave,audio(r))
                    sf.write(f,wave,16000,subtype='PCM_16')
                    qc=check(sf.read(f,dtype='float32')[0],audio(r))
                    done[uid]=dict(id=uid,key=k,**qc,sha256=sha(f))
                    append(name,done[uid])
                assert sha(f)==done[uid]['sha256']
                mask=c>=0
                delta=(z[mask]-x[mask]).astype(float)
                out.append(dict(id=uid,domain=domain,source=src,target=tgt,speaker=r['speaker'],key=k,
                                method=method,strength=strength,scale=scale,speech=sum(mask),
                                eligible=sum(support),moved=sum(norm(delta,axis=1)>0),
                                mean_step=norm(delta,axis=1).mean(),rms_step=norm(delta)/np.sqrt(len(delta)),
                                drift=norm(delta.mean(0))))
            print(k,tgt,len(done),'unique',perf_counter()-start)
            save(domain+'_grid',out)
    assert len(done)==len({r['id'] for r in out})
    print(domain,len(out),'conditions',len(done),'unique files')

if __name__=='__main__': main(sys.argv[1])
