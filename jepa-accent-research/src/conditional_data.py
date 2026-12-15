"""TLP-07 locked cohorts and strictly excluded, fingerprinted decoder caches."""
import hashlib,importlib.metadata,io,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch
from .datasets import SPEAKERS
from .corpus import CHECKS
from .context_intervention import support,sha
from .temporal import extras,load_decoder,features,stack,decode
from .real import build

R=Path('results/tlp07');K=Path('cache/tlp07')


def atomic_npz(path,**payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.part.npz');np.savez_compressed(temp,**payload);temp.replace(path)


def normalize(s):return ' '.join(''.join(c for c in str(s).upper() if c.isalnum() or c==' ').split())


def prepare():
    old=pd.read_csv('results/dataset_manifest.csv');oldtext=set(map(normalize,old.transcript));rows=[]
    mapping={s:(l,i) for l,ss in SPEAKERS.items() for i,s in enumerate(ss.split())}
    for part in ['train','validation','test']:
        path=Path('cache/raw')/(part+'.parquet');assert sha(path)==CHECKS[part]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
            for d in batch.to_pylist():
                speaker=d['speaker_id'];l1,fold=mapping[speaker];raw=d['audio']['bytes'];info=sf.info(io.BytesIO(raw))
                if info.samplerate!=16000 or info.channels!=1 or not 1.8<=info.duration<=8:continue
                rows.append(dict(speaker=speaker,l1=l1,fold=fold,utterance=d['utterance_id'],transcript=d['transcript'],duration=info.duration,sha256=hashlib.sha256(raw).hexdigest(),source_split=part,raw=raw))
    data=pd.DataFrame(rows);key=old[['speaker','utterance','prompt']];data=data.merge(key,on=['speaker','utterance'],how='left')
    manifests=[];used=set()
    for role,folds,start,count in [('fit',[2,3],16,12),('validation',[1],28,6),('test',[0],None,8)]:
        speakers=[s for s,(l,f) in mapping.items() if f in folds];pool=data[data.speaker.isin(speakers)]
        if role=='test':pool=pool[~pool.utterance.isin(old.utterance)&~pool.transcript.map(normalize).isin(oldtext)]
        else:pool=pool[(pool.prompt>=start)&~pool.utterance.isin(used)]
        common=set.intersection(*(set(pool[pool.speaker==s].utterance) for s in speakers))
        if role=='test':choices=sorted(common)[:count]
        else:choices=pool[pool.utterance.isin(common)].sort_values('prompt').utterance.drop_duplicates().tolist()[:count]
        assert len(choices)>=4,(role,len(choices));used.update(choices)
        sub=pool[pool.utterance.isin(choices)].copy().sort_values(['speaker','utterance']);assert len(sub)==len(choices)*len(speakers)
        sub['role']=role
        paths=[]
        for row in sub.itertuples():
            path=K/'audio'/(row.sha256+'.flac');path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists():assert sha(path)==row.sha256
            else:path.write_bytes(row.raw)
            paths.append(str(path))
        sub['audio_path']=paths;manifests.append(sub.drop(columns='raw'))
    manifest=pd.concat(manifests,ignore_index=True)
    assert manifest.sha256.nunique()==len(manifest)
    for a,b in [('fit','validation'),('fit','test'),('validation','test')]:
        x=manifest[manifest.role==a];y=manifest[manifest.role==b]
        assert set(x.speaker).isdisjoint(y.speaker) and set(x.utterance).isdisjoint(y.utterance)
        assert set(x.transcript.map(normalize)).isdisjoint(y.transcript.map(normalize))
    assert set(manifest.query("role=='test'").sha256).isdisjoint(old.sha256)
    R.mkdir(parents=True,exist_ok=True);manifest.to_csv(R/'manifest.csv',index=False)
    config=dict(dataset_revision='b7261545bc4e4a02910e9c85c659eb866e00db7a',manifest_sha256=sha(R/'manifest.csv'),horizons=[8,32],rank=8,width=768,seeds=[17,31,47],lr=1e-4,weight_decay=.001,query_penalty=.001,batch=12,proposed_epochs=200,fit_budget_s=3600,pilot_only_fit=True,bootstrap_seed=1707,bootstrap_draws=2000,preprocessing='raw exclusion before all normalization, RF400 stride320, overlap neighbor exclusion, full original indices, crop L+24',checkpoint=json.load(open('configs/models.json'))['jepa'],extras=json.load(open('configs/tlp01.json'))['extras'])
    Path('configs/tlp07.json').write_text(json.dumps(config,indent=2)+'\n')
    print(manifest.groupby('role').agg(recordings=('sha256','size'),speakers=('speaker','nunique'),prompts=('utterance','nunique')).to_string())


def cache_contract():
    c=json.load(open('configs/tlp07.json'));assert sha(R/'manifest.csv')==c['manifest_sha256']
    contract=dict(config_sha256=sha('configs/tlp07.json'),source_sha256=sha(__file__),model=c['checkpoint'],extras=c['extras'],upstream_modules=json.load(open('configs/tlp01.json'))['modules'],preprocessing=c['preprocessing'],packages={p:importlib.metadata.version(p) for p in ['torch','transformers','numpy']})
    return c,contract


def load_index(role):
    c,contract=cache_contract();index=pd.read_csv(R/('cache_'+role+'.csv'))
    expected=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()
    assert index.contract.eq(expected).all()
    return index


@torch.inference_mode()
def extract(role):
    c,contract=cache_contract();torch.set_num_threads(2);torch.manual_seed(17);torch.use_deterministic_algorithms(True)
    d=pd.read_csv(R/'manifest.csv');d=d[d.role=='fit'].groupby('speaker',sort=False).head(1).head(2) if role=='pilot' else d[d.role==role]
    assert role in ['pilot','fit','validation','test']
    if role=='test':assert json.load(open(R/'validation_gate.txt'))['passed']
    proc,net=build('jepa',True,components=True);teacher,w=extras(net);w=load_decoder(w);rows=[];start=time.perf_counter()
    fingerprint=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()
    for row in d.itertuples():
        assert sha(row.audio_path)==row.sha256;x,rate=sf.read(row.audio_path,dtype='float32');assert rate==16000
        n=(len(x)-400)//320+1;assert n>58
        clean=None
        for length in c['horizons']:
            item=dict(contract=fingerprint,audio_sha256=row.sha256,horizon=length)
            key=hashlib.sha256(json.dumps(item,sort_keys=True).encode()).hexdigest();path=K/'features'/(key+'.npz')
            if not path.exists():
                if clean is None:
                    signal=proc(x,sampling_rate=16000,return_tensors='pt').input_values
                    _,clean=stack(teacher,features(net,signal),torch.ones(1,n,dtype=torch.bool))
                a=(n-length)//2;b=a+length;keep,valid=support(len(x),n,a,b,'full')
                def context(v):
                    v=v.copy();v[~keep]=0
                    signal=proc(v,sampling_rate=16000,return_tensors='pt').input_values
                    return stack(net.encoder,features(net,signal),valid)
                z,proxy=context(x);changed=x.copy();changed[~keep]=.8;zz,pp=context(changed)
                torch.testing.assert_close(z,zz,atol=0,rtol=0);torch.testing.assert_close(proxy,pp,atol=0,rtol=0)
                mask=w[1];base=torch.where((~valid)[...,None],mask,z);full_prediction=w[0](base,torch.ones_like(valid))[0,a:b]
                crop=base[:,a-12:b+12].clone();cv=valid[:,a-12:b+12].clone()
                pred=w[0](crop,torch.ones_like(cv))[0,12:12+length]
                error=float((pred-full_prediction).abs().max());assert error<1e-4
                u=(torch.arange(length)+2)/(length+3)
                boundary=(1-u[:,None])*z[0,a-2]+u[:,None]*z[0,b+1]
                interp=(1-u[:,None])*proxy[0,a-2]+u[:,None]*proxy[0,b+1]
                atomic_npz(path,base=crop[0].numpy(),visible=cv[0].numpy(),B=boundary.numpy(),target=clean[0,a:b].numpy(),original=pred.numpy(),Boundary=interp.numpy(),crop_error=np.array(error),exclusion_error=np.array(0.),input_sha256=np.array(row.sha256),contract=np.array(fingerprint))
            with np.load(path) as f:
                assert str(f['input_sha256'])==row.sha256 and str(f['contract'])==fingerprint
                assert f['base'].shape==(length+24,768) and f['target'].shape==(length,768)
                assert float(f['crop_error'])<1e-4 and float(f['exclusion_error'])==0
            rows.append(dict(role=row.role,speaker=row.speaker,utterance=row.utterance,sha256=row.sha256,horizon=length,path=str(path),cache_sha256=sha(path),contract=fingerprint))
            pd.DataFrame(rows).to_csv(R/('cache_'+role+'.csv'),index=False)
        print(role,len(rows)//2,'/',len(d),round(time.perf_counter()-start,2),flush=True)
    print('elapsed_s',time.perf_counter()-start)


if __name__=='__main__':
    import sys
    prepare() if sys.argv[1]=='prepare' else extract(sys.argv[1])
