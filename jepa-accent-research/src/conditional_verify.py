"""Artifact and independent numerical checks for conditional prediction."""
import hashlib,json,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .conditional_data import R,K,load_index,normalize,sha
from .conditional_train import head_create,decoder_load,prediction,load_data,select,frozen_hash


def verify():
    checks=[];m=pd.read_csv(R/'manifest.csv');old=pd.read_csv('results/dataset_manifest.csv')
    original=subprocess.check_output(['git','show','bb3aba7:jepa-accent-research/research/TLP06_NEXT.md'])
    assert hashlib.sha256(original).hexdigest()==sha('research/TLP06_NEXT.md')
    for a,b in [('fit','validation'),('fit','test'),('validation','test')]:
        x=m[m.role==a];y=m[m.role==b]
        for field in ['speaker','utterance','sha256']:assert set(x[field]).isdisjoint(y[field])
        assert set(x.transcript.map(normalize)).isdisjoint(y.transcript.map(normalize))
    assert set(m[m.role=='test'].sha256).isdisjoint(old.sha256)
    checks.append(dict(check='Original protocol preserved; speaker/text/audio split disjointness',passed=True))
    decoder,mask=decoder_load();decoder.requires_grad_(False);dh=frozen_hash(decoder)
    lookup={};allfeatures=[]
    for role in ['fit','validation']+(['test'] if (R/'cache_test.csv').exists() else []):
        index=load_index(role);assert len(index)==int(m.role.eq(role).sum())*2
        for row in index.itertuples():
            assert sha(row.path)==row.cache_sha256
            with np.load(row.path) as z:
                length=row.horizon;assert z['base'].shape==(length+24,768);assert z['B'].shape==z['target'].shape==(length,768)
                assert z['visible'].sum()==22 and not z['visible'][11:length+13].any()
                np.testing.assert_array_equal(z['base'][~z['visible']],np.broadcast_to(mask.numpy().reshape(1,768),z['base'][~z['visible']].shape))
                assert float(z['exclusion_error'])==0 and float(z['crop_error'])<1e-4
                for field in ['base','B','target','original','Boundary']:assert np.isfinite(z[field]).all()
                lookup[(row.sha256,length)]={k:z[k].astype(float) for k in ['target','original','Boundary']}
                allfeatures.append(row.sha256)
        # Reload twice and invoke cached decoder for one example/horizon, no encoder rerun.
        for length,g in index.groupby('horizon'):
            p=g.iloc[0].path
            with np.load(p) as a,np.load(p) as b:
                for key in a.files:np.testing.assert_array_equal(a[key],b[key])
                with torch.no_grad():
                    base=torch.from_numpy(a['base'])[None];pred=decoder(base,torch.ones(base.shape[:2],dtype=torch.bool))[0,12:12+int(length)].numpy()
                np.testing.assert_allclose(pred,a['original'],atol=1e-5,rtol=0)
    for identifier in set(h for h,length in lookup if length==8):
        if (identifier,32) in lookup:np.testing.assert_array_equal(lookup[(identifier,8)]['target'],lookup[(identifier,32)]['target'][12:20])
    gate=json.load(open(R/'validation_gate.txt')) if (R/'validation_gate.txt').exists() else None
    if not gate or not gate['passed']:
        assert not (R/'cache_test.csv').exists() and not (R/'test_individual.csv.gz').exists()
        assert set(m[m.role=='test'].sha256).isdisjoint(allfeatures)
    checks.append(dict(check='Cache hashes, strict exclusion, mask geometry, deterministic reload and sealed test',passed=True))
    for role in ['fit','validation']:
        if (R/('shuffle_'+role+'.csv')).exists():
            s=pd.read_csv(R/('shuffle_'+role+'.csv'));assert (s.target_speaker!=s.conditioning_speaker).all();assert (s.target_utterance!=s.conditioning_utterance).all()
            assert not s.duplicated(['horizon','target_sha256']).any()
            for length,g in s.groupby('horizon'):assert set(g.target_sha256)==set(g.conditioning_sha256)
    checks.append(dict(check='Speaker-and-text changed under fixed nuisance-preserving permutations',passed=True))
    if (R/'fits.csv').exists():
        fits=pd.read_csv(R/'fits.csv');c=json.load(open('configs/tlp07_training.json'));assert len(fits)==12 and fits.complete.all()
        for row in fits.itertuples():
            path=K/'heads'/f'{row.method}-{row.seed}.pt';assert sha(path)==row.head_sha256
            record=torch.load(path,weights_only=True);assert record['epoch']==c['epochs'] and record['complete'];assert record['frozen_decoder_sha256']==dh
            head=head_create(row.method,row.seed);head.load_state_dict(record['head']);assert sum(p.numel() for p in head.parameters())==12288
            assert len(record['curves'])==c['epochs'] and record['config_sha256']==sha('configs/tlp07_training.json')
        checks.append(dict(check='12 complete atomic heads, exact parameter counts and unchanged frozen decoder fingerprint',passed=True))
    for role in ['validation','test']:
        path=R/(role+'_individual.csv.gz')
        if not path.exists():continue
        raw=pd.read_csv(path);assert np.isfinite(raw[['nmse','velocity','center_cosine','variance']]).all().all()
        expected_cases=int(m.role.eq(role).sum());assert len(raw)==expected_cases*5*6*3
        assert not raw.duplicated(['method','seed','horizon','region','sha256']).any()
        assert raw.groupby(['method','seed','horizon','region']).size().eq(expected_cases).all()
        predictions={}
        for p in (K/'predictions').glob(role+'-*.npz'):
            parts=p.stem.split('-');_,method,seed,length=parts;seed=int(seed);length=int(length)
            with np.load(p) as z:
                for identifier,pred in zip(z['sha256'],z['prediction']):predictions[(str(identifier),method,seed,length)]=pred.astype(float)
        for row in raw.itertuples():
            z=lookup[(row.sha256,row.horizon)];h=z['original'] if row.method=='Original' else z['Boundary'] if row.method=='Boundary' else predictions[(row.sha256,row.method,row.seed,row.horizon)]
            t=z['target'];keep=np.ones(row.horizon,bool)
            if row.region=='inner':keep[:]=False;keep[11:-11]=True
            if row.region=='boundary' and row.horizon>22:keep[11:-11]=False
            nmse=np.linalg.norm(h[keep]-t[keep])**2/np.linalg.norm(t[keep])**2
            adjacent=keep[1:]&keep[:-1];a=np.diff(h,axis=0)[adjacent].ravel();b=np.diff(t,axis=0)[adjacent].ravel();den=np.linalg.norm(a)*np.linalg.norm(b);velocity=np.dot(a,b)/den if den>1e-12 else 0.
            hc=h[keep]-h[keep].mean(0);tc=t[keep]-t[keep].mean(0)
            centered_den=np.linalg.norm(hc)*np.linalg.norm(tc)
            centered=float(np.vdot(hc,tc)/centered_den) if centered_den>1e-12 else 0.
            variance=np.linalg.norm(hc)**2/np.linalg.norm(tc)**2
            np.testing.assert_allclose([nmse,velocity,centered,variance],[row.nmse,row.velocity,row.center_cosine,row.variance],atol=1e-10,rtol=1e-10)
        effects=pd.read_csv(R/(role+'_effects.csv'))
        for row in effects.itertuples():
            q=raw[(raw.seed==row.seed)&(raw.horizon==row.horizon)&(raw.region==row.region)];a=q[q.method=='correct'].set_index(['speaker','sha256']);b=q[q.method==row.baseline].set_index(['speaker','sha256'])
            values=(a[row.metric]-b[row.metric]).groupby('speaker').mean().to_numpy();rng=np.random.default_rng(1707);boot=values[rng.integers(0,len(values),size=(2000,len(values)))].mean(1)
            lo,hi=np.quantile(boot,[.025,.975]);np.testing.assert_allclose([values.mean(),lo,hi],[row.mean,row.low,row.high],atol=1e-12)
        gatechecks=pd.read_csv(R/(role+'_gate_checks.csv'));info=json.load(open(R/(role+'_gate.txt')))
        for row in gatechecks.itertuples():
            criterion=row.criterion;q=effects[effects.seed==row.seed]
            if criterion.startswith('inner_nmse_vs_'):
                baseline=criterion[len('inner_nmse_vs_'):];v=q[(q.horizon==32)&(q.region=='inner')&(q.baseline==baseline)&(q.metric=='nmse')].iloc[0];expected=v['mean']<-.05 and v.high<0
            elif criterion=='inner_velocity_gain':
                v=q[(q.horizon==32)&(q.region=='inner')&(q.baseline=='Original')&(q.metric=='velocity')].iloc[0];expected=v['mean']>.05
            elif criterion.startswith('whole_long_guard_'):
                baseline=criterion[len('whole_long_guard_'):];v=q[(q.horizon==32)&(q.region=='whole')&(q.baseline==baseline)&(q.metric=='nmse')].iloc[0];expected=v['mean']<=.02
            elif criterion=='short_guard':
                v=q[(q.horizon==8)&(q.region=='whole')&(q.baseline=='Original')&(q.metric=='nmse')].iloc[0];expected=v['mean']<=.02 and v.high<=.02
            elif criterion=='decoder_retention_vs_direct':
                v=q[(q.horizon==32)&(q.region=='inner')&(q.baseline=='direct')&(q.metric=='nmse')].iloc[0];expected=v['mean']<-.02 and v.high<0
            else:raise AssertionError('Unknown gate criterion')
            assert bool(expected)==row.passed
            np.testing.assert_allclose([v['mean'],v.low,v.high],[row.mean,row.low,row.high],atol=1e-12)
        assert bool(gatechecks.passed.all())==info['passed']
        checks.append(dict(check=role+' raw tensor errors/velocity/centered-cosine/variance and all paired speaker-bootstrap effects recomputed independently',passed=True))
    pd.DataFrame(checks).to_csv(R/'verification.csv',index=False);print(pd.DataFrame(checks).to_string(index=False))


if __name__=='__main__':verify()
