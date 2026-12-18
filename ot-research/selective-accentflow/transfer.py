"""Speaker-balanced centroid contrasts in fixed L2 or SAA domains."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
from numpy.linalg import norm
from otaccent.corpus import SEX
from panel import C,P,PHONES,read,save,selected,sha


def panel(domain):
    if domain=='L2':
        return [dict(r,sex=SEX[r['speaker']]) for r in selected('calibrate','fit','enroll','test')]
    return read('passages')


def frames(r):
    with np.load(P/'frames'/(r['key']+'.npz')) as f:
        return f['x'],f['c']


def cosine(x,y):
    return float(x@y/max(1e-12,norm(x)*norm(y)))


def contrast(x,y):
    """Rows are speaker means ordered by sex then ID in each group."""
    a,b=x.mean(0),y.mean(0)
    d=b-a
    subsets=[b-np.delete(x,i,0).mean(0) for i in range(len(x))]
    subsets+=[np.delete(y,i,0).mean(0)-a for i in range(len(y))]
    jack=[cosine(q,d) for q in subsets]
    rms=np.sqrt(((x-a)**2+(y-b)**2).sum()/(2*len(x)))
    effect=norm(d)/max(1e-12,rms)
    disjoint=[cosine(u,v) for u,v in combinations(y-x,2)]
    return d,dict(magnitude=norm(d),speaker_rms=rms,ratio=effect,loo_min=min(jack),
                  loo_mean=np.mean(jack),pair_cos=np.mean(disjoint),
                  pair_positive=np.mean(np.array(disjoint)>0),score=max(0,min(jack))*effect)


def train(domain):
    rows=panel(domain)
    hashes={r['key']:r['sha256'] for r in read(domain+'_features')}
    assert all(sha(P/'frames'/(r['key']+'.npz'))==hashes[r['key']] for r in rows)
    by_group={}
    centered={}
    for group in sorted({r['group'] for r in rows}):
        order=sorted({(r['sex'],r['speaker']) for r in rows if r['role']=='fit' and r['group']==group})
        by_group[group]=order
        for _,s in order:
            def get(role):
                x,c=zip(*(frames(r) for r in rows if r['speaker']==s and r['role']==role))
                return np.vstack(x).astype(float),np.concatenate(c)
            z,k=get('calibrate')
            x,c=get('fit')
            centered[s]=x-z[k>=0].mean(0),c
    stats=[]
    results={}
    for src,tgt in C['directions'][domain]:
        left,right=by_group[src],by_group[tgt]
        assert [s for s,_ in left]==[s for s,_ in right]
        people=[s for _,s in left+right]
        print(src,tgt,people)
        cells=[]
        d=np.zeros((len(PHONES)+1,1024))
        for p,name in enumerate(PHONES):
            banks=[x[c==p] for x,c in (centered[s] for s in people)]
            n=min(map(len,banks))
            if n<(6 if domain=='L2' else 2): continue
            x,y=np.split(np.stack([z.mean(0) for z in banks]),2)
            d[p],diag=contrast(x,y)
            cells.append(dict(domain=domain,source=src,target=tgt,phone=name,idx=p,
                              min_frames=n,**diag))
        cells.sort(key=lambda r:(-r['score'],r['phone']))
        for i,r in enumerate(cells):
            r.update(rank=i+1,weight=int(i<(len(cells)+2)//3 and r['score']>0))
        stats.extend(cells)
        w=np.zeros(len(d))
        for r in cells: w[r['idx']]=r['weight']
        good=norm(d,axis=1)>0
        assert sum(w)>0 and not good[-1]
        results[src,tgt]=d,w,good[:,None]*d[good].mean(0)
        print('supported',len(cells),'selected',' '.join(r['phone'] for r in cells if r['weight']))
    save(domain+'_weights',stats)
    return results


def edits(model,c):
    d,w,g=model
    all_phone=d[c]
    chosen=all_phone*w[c,None]
    scale=norm(chosen)/max(1e-12,norm(all_phone))
    return {'global':g[c],'phone':all_phone,'selective':chosen,'matched':scale*all_phone},scale


def paths(x,c,model):
    yield 'identity',0,x,0
    methods,scale=edits(model,c)
    for method,delta in methods.items():
        for strength in C['strengths']:
            z=(x+strength*delta).astype(np.float32)
            assert np.array_equal(z[c<0],x[c<0])
            yield method,strength,z,scale if method=='matched' else 1


if __name__=='__main__': train(sys.argv[1])
