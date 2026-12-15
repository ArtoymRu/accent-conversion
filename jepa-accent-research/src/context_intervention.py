"""TLP-04: fixed acoustic support interventions; no neural fitting."""
import hashlib,io,json,os,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import soundfile as sf
from .temporal import features, stack, extras, load_decoder, decode
from .real import build
from .temporal_corruption import cosine

R=Path('results/tlp04'); K=Path('cache/tlp04')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare_data():
    import pyarrow.parquet as pq
    from .corpus import CHECKS
    d=pd.read_csv('results/tlp01/manifest.csv').query("role=='test'").groupby('speaker',sort=False).head(2).reset_index(drop=True)
    for part in d.source_split.unique():
        path=Path('cache/raw')/(part+'.parquet');assert sha(path)==CHECKS[part]
        needed=d[d.source_split==part].set_index(['speaker','utterance'])
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
            for r in batch.to_pylist():
                key=(r['speaker_id'],r['utterance_id'])
                if key not in needed.index:continue
                row=needed.loc[key];raw=r['audio']['bytes']
                assert hashlib.sha256(raw).hexdigest()==row.sha256
                p=Path(row.audio_path);p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
    assert all(Path(p).exists() for p in d.audio_path)
    R.mkdir(exist_ok=True,parents=True)
    d.to_csv(R/'manifest.csv',index=False)
    print('Prepared',len(d),'SHA-verified audio files')


def support(length,n,a,b,condition):
    keep=np.zeros(length,bool)
    if condition=='full':
        keep[:]=True;keep[320*a:320*(b-1)+400]=False
    else:
        left=range(a-17,a-1) if condition=='bilateral' else range(a-33,a-1) if condition=='left' else []
        right=range(b+1,b+17) if condition=='bilateral' else range(b+1,b+33) if condition=='right' else []
        for i in list(left)+list(right):
            assert 0<=i<n
            keep[320*i:320*i+400]=True
    valid=np.array([keep[320*i:320*i+400].all() for i in range(n)])
    assert not valid[a:b].any()
    if condition!='full':assert valid.sum()==32
    return keep,torch.from_numpy(valid)[None]


def quality(h,t):
    hc=h-h.mean(0);tc=t-t.mean(0)
    return dict(nmse=float(np.sum((h-t)**2)/np.sum(t*t)),
        velocity=float(cosine(np.diff(h,axis=0),np.diff(t,axis=0),(0,1))),
        center_cosine=float(cosine(hc,tc,(0,1))),
        variance=float(np.sum(hc*hc)/np.sum(tc*tc)))


@torch.inference_mode()
def run(smoke=False):
    config=json.load(open('configs/tlp04.json'))
    assert sha(R/'manifest.csv')==config['manifest_sha256']
    torch.set_num_threads(2);torch.manual_seed(17);torch.use_deterministic_algorithms(True)
    start=time.perf_counter(); d=pd.read_csv(R/'manifest.csv')
    if smoke:d=d.iloc[:2]
    proc,net=build('jepa',True,components=True);teacher,w=extras(net);w=load_decoder(w)
    R.mkdir(exist_ok=True,parents=True);K.mkdir(exist_ok=True,parents=True)
    rows=[];checks=[]
    for row in d.itertuples():
        assert sha(row.audio_path)==row.sha256
        x,rate=sf.read(row.audio_path,dtype='float32');assert rate==16000
        n=(len(x)-400)//320+1
        assert n>=82
        full=torch.ones(1,n,dtype=torch.bool)
        clean_signal=proc(x,sampling_rate=16000,return_tensors='pt').input_values
        _,target=stack(teacher,features(net,clean_signal),full)
        # All-retained sham checks the processor/encoder route without deletion.
        sham=x.copy();sham[~np.ones(len(x),bool)]=0
        torch.testing.assert_close(proc(sham,sampling_rate=16000,return_tensors='pt').input_values,clean_signal,atol=0,rtol=0)
        for horizon in config['horizons']:
            a=(n-horizon)//2;b=a+horizon
            t=target[0,a:b].numpy().astype(float)
            for condition in config['conditions']:
                out=K/(row.sha256+f'-{horizon}-{condition}.npz')
                keep,valid=support(len(x),n,a,b,condition)
                def forward(values):
                    values=values.copy();values[~keep]=0
                    signal=proc(values,sampling_rate=16000,return_tensors='pt').input_values
                    z,proxy=stack(net.encoder,features(net,signal),valid)
                    return decode(z,~valid,w)[0,a:b],proxy[0]
                begin=time.perf_counter()
                if out.exists() and not smoke:
                    with np.load(out,allow_pickle=False) as z:
                        h=z['prediction']; p=z['proxy'];err=float(z['exclusion_error'])
                else:
                    h,p=forward(x)
                    changed=x.copy();changed[~keep]=np.random.default_rng(17).normal(size=(~keep).sum()).astype('float32')
                    check,proxycheck=forward(changed)
                    err=float((h-check).abs().max());torch.testing.assert_close(h,check,atol=0,rtol=0);torch.testing.assert_close(p,proxycheck,atol=0,rtol=0)
                    h=h.numpy().astype(float);p=p.numpy().astype(float)
                    np.savez_compressed(out,prediction=h,proxy=p,target=t,exclusion_error=err,valid=valid.numpy(),support_sha256=hashlib.sha256(keep.tobytes()).hexdigest())
                keys=np.flatnonzero(valid[0].numpy());left=keys[keys<a];right=keys[keys>=b]
                if len(left) and len(right):
                    u=left[-1];v=right[0];alpha=(np.arange(a,b)-u)/(v-u)
                    baseline=(1-alpha[:,None])*p[u]+alpha[:,None]*p[v]
                else:
                    nearest=left[-1] if len(left) else right[0]
                    baseline=np.broadcast_to(p[nearest],t.shape)
                for method,y in [('Released',h),('Boundary',baseline)]:
                    rows.append(dict(sha256=row.sha256,speaker=row.speaker,fold=row.fold,prompt=row.prompt,horizon=horizon,condition=condition,method=method,visible=int(valid.sum()),seconds=time.perf_counter()-begin,gap_rms=float(np.sqrt(np.mean(x[320*a:320*(b-1)+400]**2))),**quality(y,t)))
                checks.append(dict(sha256=row.sha256,horizon=horizon,condition=condition,exclusion_error=err,cache_sha256=sha(out)))
                pd.DataFrame(rows).to_csv(R/('smoke.csv' if smoke else 'individual.csv'),index=False)
                pd.DataFrame(checks).to_csv(R/('smoke_checks.csv' if smoke else 'checks.csv'),index=False)
                if time.perf_counter()-start>config['budget_s']:raise TimeoutError('Budget reached; partial tables and caches preserved')
        print(row.speaker,row.prompt,'completed',round(time.perf_counter()-start,2),flush=True)
    print('elapsed_s',time.perf_counter()-start)


if __name__=='__main__':
    prepare_data() if sys.argv[1]=='prepare' else run(sys.argv[1]=='smoke')
