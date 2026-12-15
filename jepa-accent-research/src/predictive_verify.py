"""Independent reductions from retained tensors and immutable raw tables."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .context_intervention import sha


def main():
    checks=[]
    raw=pd.read_csv('results/tlp03/individual.csv.gz')
    assert len(raw)==96*28*2
    for (source,family,strength),g in raw.groupby(['source','family','strength']):
        for metric in ['nmse','velocity','variance','center_cosine','gap_hit']:
            q=pd.read_csv('results/tlp03/summary.csv').query('source==@source and family==@family and strength==@strength and metric==@metric')
            value=g.groupby('speaker')[metric].mean().mean()
            np.testing.assert_allclose(value,q['mean'].iloc[0],atol=1e-12)
    checks.append(dict(check='TLP03 raw to speaker-balanced summary',passed=True))
    if Path('results/tlp04/individual.csv').exists():
        raw=pd.read_csv('results/tlp04/individual.csv');manifest=pd.read_csv('results/tlp04/manifest.csv')
        assert len(raw)==24*12*2 and raw.sha256.nunique()==24
        cachechecks=pd.read_csv('results/tlp04/checks.csv')
        assert len(cachechecks)==288 and cachechecks.exclusion_error.eq(0).all()
        targets={};parity=[]
        with np.load('cache/JEPA-f440cf3/exports/TLP01-gaps.npz') as z:old={str(h):(p,t) for h,p,t in zip(z['sha256'],z['predicted'],z['reference'])}
        for row in cachechecks.itertuples():
            p=Path('cache/tlp04')/(row.sha256+f'-{row.horizon}-{row.condition}.npz')
            assert sha(p)==row.cache_sha256
            with np.load(p) as z:
                h=z['prediction'];t=z['target'];mask=z['valid']
                err=np.linalg.norm(h-t)**2/np.linalg.norm(t)**2
                a=np.diff(h,axis=0).ravel();b=np.diff(t,axis=0).ravel()
                vel=np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))
                q=raw[(raw.sha256==row.sha256)&(raw.horizon==row.horizon)&(raw.condition==row.condition)&(raw.method=='Released')].iloc[0]
                np.testing.assert_allclose([err,vel],[q.nmse,q.velocity],atol=1e-10)
                if row.condition!='full':assert mask.sum()==32
                key=(row.sha256,row.horizon)
                if key in targets:np.testing.assert_array_equal(t,targets[key])
                targets[key]=t
                if row.condition=='full' and row.horizon==8:
                    ep=float(abs(h-old[row.sha256][0]).max());et=float(abs(t-old[row.sha256][1]).max())
                    assert ep<1e-4 and et<1e-4
                    parity.append(dict(sha256=row.sha256,prediction_max_error=ep,target_max_error=et,pass_tolerance=True))
        pd.DataFrame(parity).to_csv('results/tlp04/prior_parity.csv',index=False)
        checks.append(dict(check='TLP04 288 cache hashes, exclusion, fixed targets, independent errors and velocities, 24 original forwards',passed=True))
    if Path('results/tlp05/individual.csv.gz').exists():
        raw=pd.read_csv('results/tlp05/individual.csv.gz')
        assert len(raw)==256
        constant=raw.query("source=='predicted' and family=='constant'")
        assert constant.velocity.eq(0).all() and constant['variance'].eq(0).all()
        meta=pd.read_csv('results/tlp05/checks.csv');assert len(meta)==64 and meta.exclusion_error.eq(0).all()
        checks.append(dict(check='TLP05 64 exclusion checks and constant dynamics',passed=True))
    if Path('results/tlp06/individual.csv').exists():
        raw=pd.read_csv('results/tlp06/individual.csv')
        assert len(raw)==24*4*2
        meta=pd.read_csv('results/tlp06/checks.csv');assert len(meta)==24 and meta.exclusion_error.eq(0).all()
        for row in meta.itertuples():
            p=Path('cache/tlp06')/(row.sha256+'.npz');assert sha(p)==row.cache_sha256
            with np.load(p) as z:
                for method in ['Boundary','gamma0.0','gamma0.25','gamma1.0']:
                    for region,sl in [('whole',slice(None)),('inner',slice(11,21))]:
                        h=z[method][sl];t=z['reference'][sl]
                        err=np.linalg.norm(h-t)**2/np.linalg.norm(t)**2
                        q=raw[(raw.sha256==row.sha256)&(raw.method==method)&(raw.region==region)].iloc[0]
                        np.testing.assert_allclose(err,q.nmse,atol=1e-12)
                np.testing.assert_allclose(np.diff(z['gamma0.0'][11:21],axis=0),0,atol=0)
        checks.append(dict(check='TLP06 24 cache hashes and raw exclusion, independent errors, constant unseeded interior',passed=True))
    pd.DataFrame(checks).to_csv('results/predictive_verification.csv',index=False)
    print(pd.DataFrame(checks).to_string(index=False))


if __name__=='__main__':main()
