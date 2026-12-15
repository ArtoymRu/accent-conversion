"""TLP-03: no encoder inference; SHA-pinned private gap tensors only."""
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path('results/tlp03')
METRICS = ['nmse', 'frame_cosine', 'velocity', 'variance', 'center_cosine', 'gap_hit', 'pooled_hit']


def cosine(a, b, axis):
    dot = np.sum(a*b, axis=axis)
    den = np.sqrt(np.sum(a*a, axis=axis)*np.sum(b*b, axis=axis))
    return np.divide(dot, den, out=np.zeros_like(dot), where=den > 1e-12)


def interventions(x):
    yield 'identity', 0, -1, x.copy()
    yield 'reverse', 1, -1, x[:, ::-1].copy()
    for seed in [17, 31, 47]:
        rng = np.random.default_rng(seed)
        yield 'permutation', 1, seed, np.stack([v[rng.permutation(len(v))] for v in x])
    for k in [1, 2, 4]:
        order = np.arange(x.shape[1])
        for j in range(k):
            order[2*j:2*j+2] = order[2*j:2*j+2][::-1]
        yield 'swaps', k, -1, x[:, order].copy()
    for a in [.25, .5, .75, 1.]:
        yield 'smoothing', a, -1, (1-a)*x + a*x.mean(1, keepdims=True)
    for a in [.1, .25, .5, 1.]:
        for seed in [17, 31, 47]:
            noise = np.random.default_rng(seed).normal(size=x.shape)
            noise /= np.sqrt(np.mean(noise**2, axis=(1,2), keepdims=True))
            yield 'noise', a, seed, x + a*np.sqrt(np.mean(x*x, axis=(1,2), keepdims=True))*noise
    for shift in [-2, -1, 1, 2]:
        yield 'displacement', shift, -1, x[:, np.clip(np.arange(x.shape[1])-shift, 0, x.shape[1]-1)].copy()


def measure(h, t, labels):
    hc, tc = h-h.mean(1, keepdims=True), t-t.mean(1, keepdims=True)
    dist = cdist(h.reshape(len(h), -1), t.reshape(len(t), -1), 'sqeuclidean')
    pooled = cdist(h.mean(1), t.mean(1), 'sqeuclidean')
    hits = []
    for d in [dist, pooled]:
        hits.append(np.array([int(np.flatnonzero(labels.speaker.to_numpy()==s)[np.argmin(d[i, labels.speaker.to_numpy()==s])]==i) for i,s in enumerate(labels.speaker)]))
    return pd.DataFrame(dict(nmse=np.sum((h-t)**2, axis=(1,2))/np.sum(t*t, axis=(1,2)),
        frame_cosine=cosine(h,t,2).mean(1), velocity=cosine(np.diff(h,axis=1),np.diff(t,axis=1),(1,2)),
        variance=np.sum(hc*hc,axis=(1,2))/np.sum(tc*tc,axis=(1,2)),
        center_cosine=cosine(hc,tc,(1,2)), gap_hit=hits[0],pooled_hit=hits[1]))


def main(path):
    started=time.perf_counter()
    OUT.mkdir(parents=True,exist_ok=True)
    expected=pd.read_csv('results/tlp01/export.csv').iloc[0]
    actual=hashlib.sha256(path.read_bytes()).hexdigest()
    assert actual==expected.sha256
    with np.load(path,allow_pickle=False) as z:
        pred=z['predicted'].astype(float); ref=z['reference'].astype(float); ids=z['sha256']
    assert pred.shape==ref.shape==(96,8,768)
    labels=pd.read_csv('results/tlp01/manifest.csv').query("role=='test'").reset_index(drop=True)
    assert np.array_equal(ids,labels.sha256.to_numpy())
    rows=[]; checks=[]
    original=pd.read_csv('results/tlp01/moments.csv.gz').query("encoder=='jepa' and method=='Released'").set_index('sha256')
    np.testing.assert_allclose(np.sum((pred-ref)**2,axis=(1,2)),original.loc[ids,'sse'],rtol=1e-12,atol=1e-12)
    for source,x in [('predicted',pred),('clean',ref)]:
        baseline=measure(x,ref,labels)
        for family,strength,seed,h in interventions(x):
            score=measure(h,ref,labels)
            if family in ['reverse','permutation','swaps']:
                np.testing.assert_allclose(h.mean(1),x.mean(1),rtol=1e-12,atol=1e-12)
                np.testing.assert_allclose(score.variance,baseline.variance,rtol=1e-12,atol=1e-12)
                assert np.array_equal(score.pooled_hit,baseline.pooled_hit)
            if family=='smoothing':
                np.testing.assert_allclose(score.variance,baseline.variance*(1-strength)**2,atol=1e-12)
            if source=='clean' and family=='identity':
                np.testing.assert_allclose(score.nmse,0,atol=0)
                np.testing.assert_allclose(score.velocity,1,atol=1e-12)
            checks.append(dict(source=source,family=family,strength=strength,seed=seed,finite=bool(np.isfinite(score).all().all())))
            assert checks[-1]['finite']
            for m in METRICS: score['delta_'+m]=score[m]-baseline[m]
            score=pd.concat([labels[['sha256','speaker','fold','prompt']],score],axis=1)
            score['source']=source;score['family']=family;score['strength']=strength;score['seed']=seed
            rows.append(score)
    raw=pd.concat(rows,ignore_index=True)
    raw.to_csv(OUT/'individual.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    groups=['source','family','strength']
    cols=METRICS+['delta_'+m for m in METRICS]
    speaker=raw.groupby(groups+['speaker'])[cols].mean().reset_index()
    speaker.to_csv(OUT/'speaker.csv',index=False)
    raw.groupby(groups+['fold'])[cols].mean().to_csv(OUT/'fold.csv')
    summaries=[]
    for key,g in speaker.groupby(groups):
        rng=np.random.default_rng(1703);values=g[cols].to_numpy()
        samples=values[rng.integers(0,len(values),size=(2000,len(values)))].mean(1)
        for j,m in enumerate(cols):
            lo,hi=np.quantile(samples[:,j],[.025,.975])
            summaries.append(dict(zip(groups,key),metric=m,mean=values[:,j].mean(),low=lo,high=hi))
    summary=pd.DataFrame(summaries);summary.to_csv(OUT/'summary.csv',index=False)
    pd.DataFrame(checks).to_csv(OUT/'verification.csv',index=False)
    fig,axes=plt.subplots(2,3,figsize=(12,7),constrained_layout=True)
    for ax,m in zip(axes.flat,['nmse','velocity','center_cosine','variance','gap_hit','pooled_hit']):
        for source in ['predicted','clean']:
            q=summary.query("family=='smoothing' and source==@source and metric==@m").sort_values('strength')
            ax.plot(q.strength,q['mean'],marker='o',label=source)
            ax.fill_between(q.strength,q.low,q.high,alpha=.15)
        ax.set(title=m,xlabel='mean shrinkage strength');ax.legend()
    fig.savefig(OUT/'strength.png',dpi=180);fig.savefig(OUT/'strength.pdf');plt.close(fig)
    info=dict(input_sha256=actual,examples=len(ids),shape=list(pred.shape),elapsed_s=time.perf_counter()-started,verification='PASS',inference=False)
    (OUT/'execution.txt').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info));print(summary.query("family in ['identity','reverse'] and metric in ['nmse','velocity','gap_hit']").to_string(index=False))


if __name__=='__main__':main(Path(sys.argv[1]))
