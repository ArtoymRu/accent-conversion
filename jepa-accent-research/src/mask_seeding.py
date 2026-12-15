"""TLP-06 developmental falsifier: frozen decoder, context-conditioned mask queries."""
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from .context_intervention import support,quality,sha
from .temporal import extras,load_decoder,features,stack,decode
from .real import build
from .predictive_reduce import interval

R=Path('results/tlp06');K=Path('cache/tlp06')


@torch.inference_mode()
def main():
    start=time.perf_counter();torch.set_num_threads(2);torch.manual_seed(17);torch.use_deterministic_algorithms(True)
    R.mkdir(exist_ok=True);K.mkdir(exist_ok=True,parents=True)
    config=json.load(open('configs/tlp04.json'));assert sha('results/tlp04/manifest.csv')==config['manifest_sha256']
    d=pd.read_csv('results/tlp04/manifest.csv');proc,net=build('jepa',True,components=True);teacher,w=extras(net);w=load_decoder(w)
    rows=[];checks=[]
    for row in d.itertuples():
        assert sha(row.audio_path)==row.sha256
        x,rate=sf.read(row.audio_path,dtype='float32');assert rate==16000
        n=(len(x)-400)//320+1;a=(n-32)//2;b=a+32;keep,valid=support(len(x),n,a,b,'full')
        path=K/(row.sha256+'.npz')
        if path.exists():
            with np.load(path) as f: payload={k:f[k] for k in f.files}
        else:
            clean=proc(x,sampling_rate=16000,return_tensors='pt').input_values
            _,t=stack(teacher,features(net,clean),torch.ones(1,n,dtype=torch.bool));t=t[0,a:b].numpy().astype(float)
            def context(v):
                v=v.copy();v[~keep]=0
                signal=proc(v,sampling_rate=16000,return_tensors='pt').input_values
                return stack(net.encoder,features(net,signal),valid)
            z,proxy=context(x);changed=x.copy();changed[~keep]=.8;zz,pp=context(changed)
            torch.testing.assert_close(z,zz,atol=0,rtol=0);torch.testing.assert_close(proxy,pp,atol=0,rtol=0)
            left=a-2;right=b+1;u=(torch.arange(32)+2)/35
            base=(1-u[:,None])*z[0,left]+u[:,None]*z[0,right]
            mask=w[1];base=base/base.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-8)*mask.square().mean().sqrt()
            payload=dict(reference=t,Boundary=((1-u[:,None])*proxy[0,left]+u[:,None]*proxy[0,right]).numpy().astype(float),exclusion_error=np.array(0.))
            for gamma in [0.,.25,1.]:
                queries=torch.where((~valid)[...,None],mask,z).clone();queries[:,a:b]+=gamma*base[None]
                pred=w[0](queries,torch.ones_like(valid))[0,a:b]
                if gamma==0:torch.testing.assert_close(pred,decode(z,~valid,w)[0,a:b],atol=0,rtol=0)
                payload['gamma'+str(gamma)]=pred.numpy().astype(float)
            temp=path.with_suffix('.part.npz');np.savez_compressed(temp,**payload);temp.replace(path)
        for method in ['Boundary','gamma0.0','gamma0.25','gamma1.0']:
            for region,sl in [('whole',slice(None)),('inner',slice(11,21))]:
                rows.append(dict(sha256=row.sha256,speaker=row.speaker,fold=row.fold,prompt=row.prompt,method=method,region=region,**quality(payload[method][sl],payload['reference'][sl])))
        checks.append(dict(sha256=row.sha256,exclusion_error=float(payload['exclusion_error']),cache_sha256=sha(path)))
        pd.DataFrame(rows).to_csv(R/'individual.csv',index=False);pd.DataFrame(checks).to_csv(R/'checks.csv',index=False)
        print(row.speaker,row.prompt,'done',round(time.perf_counter()-start,2),flush=True)
        if time.perf_counter()-start>600:raise TimeoutError('Budget; partials preserved')
    raw=pd.DataFrame(rows);raw.groupby(['method','region','speaker'])[['nmse','velocity','center_cosine','variance']].mean().to_csv(R/'speaker.csv')
    summaries=[];effects=[]
    for (method,region),g in raw.groupby(['method','region']):
        for m in ['nmse','velocity','center_cosine','variance']:
            mean,low,high=interval(g.groupby('speaker')[m].mean(),1706);summaries.append(dict(method=method,region=region,metric=m,mean=mean,low=low,high=high))
    for region in ['whole','inner']:
        for method in ['gamma0.25','gamma1.0']:
            for baseline in ['gamma0.0','Boundary']:
                q=raw[raw.region==region];a=q[q.method==method].set_index(['speaker','sha256']);b=q[q.method==baseline].set_index(['speaker','sha256'])
                for m in ['nmse','velocity','center_cosine']:
                    mean,low,high=interval((a[m]-b[m]).groupby('speaker').mean(),1706);effects.append(dict(method=method,baseline=baseline,region=region,metric=m,mean=mean,low=low,high=high))
    pd.DataFrame(summaries).to_csv(R/'summary.csv',index=False);e=pd.DataFrame(effects);e.to_csv(R/'effects.csv',index=False)
    q=e.query("method=='gamma1.0' and region=='inner'");nm=q[q.metric=='nmse'];vel=q.query("metric=='velocity' and baseline=='gamma0.0'").iloc[0]
    passed=bool(nm['mean'].lt(-.05).all() and nm.high.lt(0).all() and vel['mean']>0)
    (R/'gate.txt').write_text(json.dumps(dict(feasible=passed,elapsed_s=time.perf_counter()-start),indent=2)+'\n')
    print(e.query("region=='inner'").to_string(index=False));print('feasible',passed)


if __name__=='__main__':main()
