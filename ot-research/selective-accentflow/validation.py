"""Secondary check of training contrasts against centered natural speech from unseen voices."""
import sys
import numpy as np
from panel import read,save,PHONES,C
from transfer import train,frames,panel,cosine


def main(domain):
    models=train(domain)
    rows=panel(domain)
    holders={r['speaker']:r['group'] for r in rows if r['role']=='test'}
    test={}
    for s in holders:
        def load(role):
            xs,cs=zip(*(frames(r) for r in rows if r['speaker']==s and r['role']==role))
            return np.vstack(xs).astype(float),np.concatenate(cs)
        enroll,ids=load('enroll')
        x,c=load('test')
        test[s]=x-enroll[ids>=0].mean(0),c
    out=[]
    for (src,tgt),(d,w,_) in models.items():
        for i,p in enumerate(PHONES):
            if not np.linalg.norm(d[i]): continue
            speakers=[s for s,g in holders.items() if g in [src,tgt]]
            pools={s:test[s][0][test[s][1]==i] for s in speakers}
            n=min(len(x) for x in pools.values())
            if n<3: continue
            def group(g):
                return np.mean([x.mean(0) for s,x in pools.items() if holders[s]==g],axis=0)
            out.append(dict(source=src,target=tgt,phone=p,selected=int(w[i]),min_frames=n,
                            held_cos=cosine(d[i],group(tgt)-group(src))))
        for v in (1,0):
            z=[r['held_cos'] for r in out if r['source']==src and r['target']==tgt and r['selected']==v]
            print(src,tgt,'selected',v,'n',len(z),'positive',sum(a>0 for a in z),'mean',np.mean(z) if z else None)
    save(domain+'_held',out)


if __name__=='__main__': main(sys.argv[1])
