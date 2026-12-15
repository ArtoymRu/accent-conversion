"""Paired reductions and figures, never train/select on the test rows."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRICS=['nmse','velocity','center_cosine','variance']


def interval(values,seed=1704):
    x=np.asarray(values);r=np.random.default_rng(seed)
    b=x[r.integers(0,len(x),size=(2000,len(x)))].mean(1)
    return float(x.mean()),*np.quantile(b,[.025,.975]).tolist()


def context(root):
    d=pd.read_csv(root/'individual.csv')
    assert np.isfinite(d[METRICS]).all().all()
    d.groupby(['method','horizon','condition','speaker'])[METRICS].mean().to_csv(root/'speaker.csv')
    d.groupby(['method','horizon','condition','fold'])[METRICS].mean().to_csv(root/'fold.csv')
    rows=[]
    for keys,g in d.groupby(['method','horizon','condition']):
        speakers=g.groupby('speaker')[METRICS].mean()
        for m in METRICS:
            mean,lo,hi=interval(speakers[m]);rows.append(dict(zip(['method','horizon','condition'],keys),metric=m,mean=mean,low=lo,high=hi))
    pd.DataFrame(rows).to_csv(root/'summary.csv',index=False)
    effects=[]
    for method in d.method.unique():
        q=d[d.method==method]
        for horizon in q.horizon.unique():
            p=q[q.horizon==horizon]
            for lhs,rhs in [('bilateral','left'),('bilateral','right'),('left','right'),('full','bilateral')]:
                a=p[p.condition==lhs].set_index(['speaker','sha256'])[METRICS]
                b=p[p.condition==rhs].set_index(['speaker','sha256'])[METRICS]
                diff=(a-b).groupby('speaker').mean()
                for m in METRICS:
                    mean,lo,hi=interval(diff[m]);effects.append(dict(method=method,horizon=horizon,lhs=lhs,rhs=rhs,metric=m,mean=mean,low=lo,high=hi,positive_speakers=int((diff[m]>0).sum()),speakers=len(diff)))
    pd.DataFrame(effects).to_csv(root/'effects.csv',index=False)
    summary=pd.DataFrame(rows)
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
    for ax,m in zip(axes,METRICS[:3]):
        for cond in ['full','bilateral','left','right']:
            q=summary.query("method=='Released' and condition==@cond and metric==@m").sort_values('horizon')
            ax.plot(q.horizon*20,q['mean'],marker='o',label=cond);ax.fill_between(q.horizon*20,q.low,q.high,alpha=.12)
        ax.set(title=m,xlabel='predicted span (ms nominal)');ax.legend(fontsize=8)
    fig.savefig(root/'context.png',dpi=180);fig.savefig(root/'context.pdf');plt.close(fig)
    print(pd.DataFrame(effects).query("method=='Released' and metric in ['nmse','velocity']").to_string(index=False))


def corruption():
    root=Path('results/tlp03');d=pd.read_csv(root/'summary.csv')
    fig,axes=plt.subplots(4,3,figsize=(12,12),constrained_layout=True)
    for row,family in zip(axes,['swaps','smoothing','noise','displacement']):
        for ax,m in zip(row,['nmse','velocity','gap_hit']):
            for source in ['predicted','clean']:
                q=d.query('family==@family and metric==@m and source==@source').sort_values('strength')
                ax.plot(q.strength,q['mean'],marker='o',label=source);ax.fill_between(q.strength,q.low,q.high,alpha=.15)
            ax.set(title=family+' / '+m,xlabel='strength (protocol units)');ax.legend(fontsize=8)
    fig.savefig(root/'corruption_curves.png',dpi=180);fig.savefig(root/'corruption_curves.pdf');plt.close(fig)


if __name__=='__main__':
    import sys
    context(Path(sys.argv[1])) if len(sys.argv)>1 else corruption()
