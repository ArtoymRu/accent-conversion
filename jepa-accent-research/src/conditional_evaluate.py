"""Locked paired evaluation and stopping gate; no model/epoch selection."""
import hashlib,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .conditional_data import R,K,atomic_npz,sha
from .conditional_train import METHODS,head_create,decoder_load,prediction,select,load_data

METRICS=['nmse','velocity','center_cosine','variance']


def regional_quality(h,t,region):
    length=len(h);mask=np.ones(length,bool)
    if region=='inner':mask[:]=False;mask[11:length-11]=True
    if region=='boundary' and length>22:mask[11:length-11]=False
    assert mask.any()
    a=h[mask];b=t[mask];hc=a-a.mean(0);tc=b-b.mean(0)
    pairs=mask[1:]&mask[:-1];dh=np.diff(h,axis=0)[pairs];dt=np.diff(t,axis=0)[pairs]
    def cosine(x,y):
        den=np.linalg.norm(x)*np.linalg.norm(y)
        return float(np.sum(x*y)/den) if den>1e-12 else 0.
    return dict(nmse=float(np.sum((a-b)**2)/np.sum(b*b)),velocity=cosine(dh,dt),center_cosine=cosine(hc,tc),variance=float(np.sum(hc*hc)/np.sum(tc*tc)))


def interval(values):
    x=np.asarray(values,float);rng=np.random.default_rng(1707)
    samples=x[rng.integers(0,len(x),size=(2000,len(x)))].mean(1)
    low,high=np.quantile(samples,[.025,.975]);return float(x.mean()),float(low),float(high)


def reduce(raw,role):
    columns=['method','seed','horizon','region']
    speakers=raw.groupby(columns+['speaker'])[METRICS].mean().reset_index();speakers.to_csv(R/(role+'_speaker.csv'),index=False)
    summaries=[]
    pooled=raw.groupby(['method','horizon','region','speaker'])[METRICS].mean().reset_index();pooled['seed']=-1
    combined=pd.concat([speakers,pooled],ignore_index=True)
    for keys,g in combined.groupby(columns):
        for metric in METRICS:
            mean,low,high=interval(g[metric]);summaries.append(dict(zip(columns,keys),metric=metric,mean=mean,low=low,high=high))
    pd.DataFrame(summaries).to_csv(R/(role+'_summary.csv'),index=False)
    effects=[]
    for seed in sorted(raw.seed.unique()):
        for horizon,region in raw[['horizon','region']].drop_duplicates().itertuples(index=False,name=None):
            q=raw[(raw.seed==seed)&(raw.horizon==horizon)&(raw.region==region)]
            a=q[q.method=='correct'].set_index(['speaker','sha256'])
            for baseline in ['Original','Boundary','prior','shuffled','direct']:
                b=q[q.method==baseline].set_index(['speaker','sha256'])
                for metric in METRICS:
                    per_speaker=(a[metric]-b[metric]).groupby('speaker').mean()
                    mean,low,high=interval(per_speaker)
                    effects.append(dict(seed=int(seed),horizon=int(horizon),region=region,baseline=baseline,metric=metric,mean=mean,low=low,high=high,speakers=len(per_speaker),positive_speakers=int((per_speaker>0).sum())))
    e=pd.DataFrame(effects);e.to_csv(R/(role+'_effects.csv'),index=False)
    checks=[]
    for seed in sorted(raw.seed.unique()):
        for baseline in ['Original','Boundary','prior','shuffled']:
            q=e.query("seed==@seed and horizon==32 and region=='inner' and baseline==@baseline and metric=='nmse'").iloc[0]
            checks.append(dict(seed=int(seed),criterion='inner_nmse_vs_'+baseline,passed=bool(q['mean']<-.05 and q.high<0),mean=q['mean'],low=q.low,high=q.high))
        q=e.query("seed==@seed and horizon==32 and region=='inner' and baseline=='Original' and metric=='velocity'").iloc[0]
        checks.append(dict(seed=int(seed),criterion='inner_velocity_gain',passed=bool(q['mean']>.05),mean=q['mean'],low=q.low,high=q.high))
        for baseline in ['Original','Boundary']:
            q=e.query("seed==@seed and horizon==32 and region=='whole' and baseline==@baseline and metric=='nmse'").iloc[0]
            checks.append(dict(seed=int(seed),criterion='whole_long_guard_'+baseline,passed=bool(q['mean']<=.02),mean=q['mean'],low=q.low,high=q.high))
        q=e.query("seed==@seed and horizon==8 and region=='whole' and baseline=='Original' and metric=='nmse'").iloc[0]
        checks.append(dict(seed=int(seed),criterion='short_guard',passed=bool(q['mean']<=.02 and q.high<=.02),mean=q['mean'],low=q.low,high=q.high))
        q=e.query("seed==@seed and horizon==32 and region=='inner' and baseline=='direct' and metric=='nmse'").iloc[0]
        checks.append(dict(seed=int(seed),criterion='decoder_retention_vs_direct',passed=bool(q['mean']<-.02 and q.high<0),mean=q['mean'],low=q.low,high=q.high))
    gate=pd.DataFrame(checks);gate.to_csv(R/(role+'_gate_checks.csv'),index=False)
    info=dict(passed=bool(gate.passed.all()),failed_checks=int((~gate.passed).sum()),total_checks=len(gate),test_evaluation_authorized=bool(gate.passed.all()),selection='No model/seed/epoch selection; all fixed variants evaluated',bootstrap='2000 paired speaker resamples, seed1707')
    (R/(role+'_gate.txt')).write_text(json.dumps(info,indent=2)+'\n')
    print(gate.to_string(index=False));print(json.dumps(info))
    return pd.DataFrame(summaries)


@torch.inference_mode()
def evaluate(role):
    start=time.perf_counter();torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if role=='test':assert json.load(open(R/'validation_gate.txt'))['passed']
    fits=pd.read_csv(R/'fits.csv');c=json.load(open('configs/tlp07_training.json'));assert len(fits)==12 and fits.complete.all()
    data,index_sha=load_data(role);decoder,mask=decoder_load();rows=[]
    for seed in c['seeds']:
        predictions={}
        for method in METHODS:
            path=K/'heads'/f'{method}-{seed}.pt';record=torch.load(path,weights_only=True);assert record['complete'] and record['epoch']==c['epochs']
            assert record['config_sha256']==sha('configs/tlp07_training.json')
            head=head_create(method,seed);head.load_state_dict(record['head']);head.eval()
            for length,a in data.items():
                cache=K/'predictions'/f'{role}-{method}-{seed}-{length}.npz'
                contract=dict(head_sha256=sha(path),cache_index_sha256=index_sha,inference_source_sha256=sha('src/conditional_train.py'),decoder_sha256=record['frozen_decoder_sha256'])
                pin=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()
                if cache.exists():
                    with np.load(cache) as z:assert str(z['contract'])==pin;y=z['prediction']
                else:
                    outputs=[]
                    for offset in range(0,len(a['B']),c['batch']):
                        batch=select(a,torch.arange(offset,min(offset+c['batch'],len(a['B']))),method);out,_=prediction(head,method,batch,decoder);outputs.append(out.numpy())
                    y=np.concatenate(outputs);atomic_npz(cache,prediction=y,sha256=a['labels'].sha256.to_numpy(dtype='U64'),contract=np.array(pin))
                predictions[(method,length)]=y
        for length,a in data.items():
            target=a['target'].numpy().astype(float)
            for method in ['Original','Boundary']+METHODS:
                y=a['original'].numpy() if method=='Original' else a['Boundary'].numpy() if method=='Boundary' else predictions[(method,length)]
                for i,row in enumerate(a['labels'].itertuples()):
                    for region in ['whole','boundary']+(['inner'] if length==32 else []):
                        rows.append(dict(role=role,method=method,seed=seed,horizon=length,region=region,speaker=row.speaker,utterance=row.utterance,sha256=row.sha256,**regional_quality(y[i].astype(float),target[i],region)))
        print(role,'seed',seed,'completed',round(time.perf_counter()-start,2),flush=True)
    raw=pd.DataFrame(rows);assert np.isfinite(raw[METRICS]).all().all()
    raw.to_csv(R/(role+'_individual.csv.gz'),index=False,compression=dict(method='gzip',mtime=0));s=reduce(raw,role);figures(s,role)
    print('evaluation_elapsed_s',time.perf_counter()-start)


def figures(summary,role):
    methods=['Original','Boundary','prior','shuffled','correct','direct'];colors=['.6','.3','#9467bd','#ff7f0e','#1f77b4','#2ca02c']
    fig,axes=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
    for row,metric in zip(axes,['nmse','velocity']):
        for ax,(horizon,region) in zip(row,[(8,'whole'),(32,'whole'),(32,'inner')]):
            q=summary.query('seed==-1 and metric==@metric and horizon==@horizon and region==@region').set_index('method').loc[methods]
            ax.bar(methods,q['mean'],color=colors,yerr=[q['mean']-q.low,q.high-q['mean']],capsize=3)
            ax.tick_params(axis='x',rotation=30);ax.set_title(f'{horizon} frames / {region} / {metric}')
    fig.savefig(R/(role+'_readouts.png'),dpi=180);fig.savefig(R/(role+'_readouts.pdf'));plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True)
    for method in METHODS:
        curves=[]
        for path in R.glob('learning_'+method+'_*.csv'):curves.append(pd.read_csv(path).nmse.to_numpy())
        if curves:
            a=np.stack(curves);x=np.arange(1,a.shape[1]+1);ax.plot(x,a.mean(0),label=method);ax.fill_between(x,a.min(0),a.max(0),alpha=.15)
    ax.set(xlabel='epoch',ylabel='fit normalized prediction error',title='Fixed schedule; shading is seed range');ax.legend()
    fig.savefig(R/'learning_curves.png',dpi=180);fig.savefig(R/'learning_curves.pdf');plt.close(fig)


if __name__=='__main__':
    import sys
    evaluate(sys.argv[1])
