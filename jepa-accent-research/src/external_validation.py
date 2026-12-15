"""TLP-05: single-use external retrieval saturation falsifier."""
import hashlib,io,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch
from .context_intervention import support,sha
from .temporal import extras,load_decoder,features,stack,decode
from .real import build
from .temporal_corruption import measure

R=Path('results/tlp05');K=Path('cache/tlp05')


def prepare():
    p=Path('cache/external/test-clean.parquet')
    assert p.stat().st_size==350452636
    existing=set(pd.read_csv('results/dataset_manifest.csv').transcript.str.upper().str.replace(r'[^A-Z0-9 ]','',regex=True).str.split().str.join(' '))
    table=pq.read_table(p).to_pandas().sort_values(['speaker_id','id'])
    R.mkdir(exist_ok=True,parents=True);K.mkdir(exist_ok=True,parents=True)
    rows=[]
    for speaker,g in table.groupby('speaker_id',sort=True):
        candidates=[]
        for row in g.itertuples():
            raw=row.audio['bytes'];info=sf.info(io.BytesIO(raw))
            text=' '.join(''.join(c for c in row.text.upper() if c.isalnum() or c==' ').split())
            if not (2<=info.duration<=6 and info.samplerate==16000 and info.channels==1 and text not in existing):continue
            x,rate=sf.read(io.BytesIO(raw),dtype='float32')
            if np.sqrt(np.mean(x*x))==0:continue
            candidates.append(dict(speaker=str(speaker),id=row.id,transcript=row.text,duration=info.duration,sha256=hashlib.sha256(raw).hexdigest(),raw=raw))
            if len(candidates)==8:break
        if len(candidates)!=8:continue
        for i,row in enumerate(candidates):
            raw=row.pop('raw');path=K/(row['sha256']+'.flac');path.write_bytes(raw)
            rows.append(dict(**row,audio_path=str(path),prompt=i,fold=-1))
        if len(rows)==64:break
    assert len(rows)==64
    pd.DataFrame(rows).to_csv(R/'manifest.csv',index=False)
    (R/'data_checks.txt').write_text(json.dumps(dict(shard_bytes=p.stat().st_size,shard_sha256=sha(p),selected=len(rows),speakers=8,license='CC BY 4.0',revision='71cacbfb7e2354c4226d01e70d77d5fca3d04ba1'),indent=2)+'\n')
    print('Selected 64 external files without model evaluation')


@torch.inference_mode()
def run():
    start=time.perf_counter();torch.set_num_threads(2);torch.manual_seed(17);torch.use_deterministic_algorithms(True)
    d=pd.read_csv(R/'manifest.csv',dtype={'speaker':str})
    lock=Path('configs/tlp05.lock').read_text().strip();assert sha(R/'manifest.csv')==lock
    proc,net=build('jepa',True,components=True);teacher,w=extras(net);w=load_decoder(w)
    refs=[];preds=[];checks=[]
    for row in d.itertuples():
        assert sha(row.audio_path)==row.sha256
        x,rate=sf.read(row.audio_path,dtype='float32');assert rate==16000
        n=(len(x)-400)//320+1;a=(n-8)//2;b=a+8
        path=K/(row.sha256+'.npz')
        if path.exists():
            with np.load(path) as z:t=z['reference'];h=z['predicted'];err=float(z['exclusion_error'])
        else:
            allvalid=torch.ones(1,n,dtype=torch.bool)
            signal=proc(x,sampling_rate=16000,return_tensors='pt').input_values
            _,target=stack(teacher,features(net,signal),allvalid)
            keep,valid=support(len(x),n,a,b,'full')
            def forward(v):
                v=v.copy();v[~keep]=0
                signal=proc(v,sampling_rate=16000,return_tensors='pt').input_values
                z,_=stack(net.encoder,features(net,signal),valid)
                return decode(z,~valid,w)[0,a:b]
            h=forward(x);changed=x.copy();changed[~keep]=.8;other=forward(changed)
            torch.testing.assert_close(h,other,atol=0,rtol=0);err=float((h-other).abs().max())
            t=target[0,a:b].numpy().astype(float);h=h.numpy().astype(float)
            temp=path.with_suffix('.part.npz');np.savez_compressed(temp,predicted=h,reference=t,exclusion_error=err);temp.replace(path)
        refs.append(t);preds.append(h);checks.append(dict(sha256=row.sha256,exclusion_error=err,cache_sha256=sha(path)))
        pd.DataFrame(checks).to_csv(R/'checks.csv',index=False)
        print(len(refs),'of 64',round(time.perf_counter()-start,2),flush=True)
        if time.perf_counter()-start>1800:raise TimeoutError('Budget; caches preserved')
    ref=np.stack(refs);pred=np.stack(preds);rows=[]
    for source,x in [('predicted',pred),('clean',ref)]:
        base=measure(x,ref,d)
        for family,h in [('identity',x),('constant',np.broadcast_to(x.mean(1,keepdims=True),x.shape))]:
            q=measure(h,ref,d)
            for m in q.columns:q['delta_'+m]=q[m]-base[m]
            q=pd.concat([d[['sha256','speaker','prompt']],q],axis=1);q['source']=source;q['family']=family;rows.append(q)
    raw=pd.concat(rows,ignore_index=True);raw.to_csv(R/'individual.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    metrics=['nmse','velocity','center_cosine','gap_hit'];allmetrics=metrics+['delta_'+m for m in metrics]
    speaker=raw.groupby(['source','family','speaker'])[allmetrics].mean().reset_index();speaker.to_csv(R/'speaker.csv',index=False)
    out=[]
    for (source,family),g in speaker.groupby(['source','family']):
        r=np.random.default_rng(1705);values=g[allmetrics].to_numpy();boot=values[r.integers(0,len(values),size=(2000,len(values)))].mean(1)
        for j,m in enumerate(allmetrics):
            lo,hi=np.quantile(boot[:,j],[.025,.975]);out.append(dict(source=source,family=family,metric=m,mean=values[:,j].mean(),low=lo,high=hi))
    summary=pd.DataFrame(out);summary.to_csv(R/'summary.csv',index=False)
    q=summary.query("source=='predicted' and family=='constant'").set_index('metric')
    passed=bool(q.loc['delta_gap_hit','low']>-.05 and q.loc['delta_velocity','mean']<-.1)
    (R/'gate.txt').write_text(json.dumps(dict(retrieval_saturation_transferred=passed,criterion='lower95_delta_gap_hit > -0.05 and mean_delta_velocity < -0.1',elapsed_s=time.perf_counter()-start),indent=2)+'\n')
    print(summary.to_string(index=False));print('transferred',passed)


if __name__=='__main__':prepare() if sys.argv[1]=='prepare' else run()
