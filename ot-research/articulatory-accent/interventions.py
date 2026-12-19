"""Fixed-voice swaps and factor controls. Reconstruct all conditioning from the stored codes."""
from functools import lru_cache
from study import *
from gates import stage_a,stage_b

@lru_cache(None)
def code(s):
    return dict(np.load(P/'codes'/(s+'.npz')))

def warp(q,clock,origin):
    a,p=knots(clock)
    b,r=knots(origin)
    assert p==r and len(q)==b[-1]+.5
    x=np.arange(len(code(clock)['ema']))
    y=np.interp(x,a,b)
    assert np.all(np.diff(y)>0) and np.array_equal(y[a[1:-1].astype(int)],b[1:-1])
    return np.stack([np.interp(y,np.arange(len(q)),v) for v in q.T],axis=1).astype('float32')

def channels(s,t,mode):
    x=code(s)
    if mode=='identity': return x,s
    y=code(t)
    if mode=='swap': return {**y,'spk_emb':x['spk_emb']},t
    if mode=='timing':
        return {**x,**{k:warp(x[k],t,s) for k in ('ema','pitch','loudness')}},t
    if mode=='prosody':
        return {**x,**{k:warp(y[k],s,t) for k in ('pitch','loudness')}},s
    assert mode.startswith('mix')
    amount=int(mode[3:])/100
    assert amount in CFG['strengths']
    return {**x,'ema':(1-amount)*x['ema']+amount*warp(y['ema'],s,t)},s

def run(phase,save):
    assert phase in ('B','C') and stage_a()
    cases=pairs if phase=='B' else stage_b()
    assert cases
    modes=['swap'] if phase=='B' else ['mix'+str(round(100*a)) for a in CFG['strengths']]+['timing','prosody']
    done={r['id'] for r in read('audio')}
    for s,t in cases:
        for mode in modes:
            if f'{s}_{t}_{mode}' in done: continue
            data,clock=channels(s,t,mode)
            save(s,t,mode,data,phase,clock)

def audit():
    rows=[]
    for r in read('audio'):
        s,t,m=r['voice'],r['donor'],r['mode']
        x,clock=channels(s,t,m)
        assert r['clock']==clock and all(digest(arr)==r[k] for k,arr in x.items())
        assert np.array_equal(x['spk_emb'],code(s)['spk_emb'])
        assert sha(P/'audio'/(r['id']+'.wav'))==r['sha256']
        if not t: continue
        source=code(s)
        target=code(t)
        a=source['ema']
        b=target['ema']
        z=x['ema']
        original=a if clock==s else warp(a,t,s)
        opposing=b if clock==t else warp(b,s,t)
        observed=np.vstack([a,b])
        outside=((z<observed.min(0)-1e-6)|(z>observed.max(0)+1e-6)).mean()
        assert outside==0
        steps=lambda arr:np.linalg.norm(np.diff(arr,axis=0),axis=1)
        threshold=np.quantile(np.r_[steps(a),steps(b)],.99)
        rms=lambda arr:float(np.sqrt(np.mean(arr**2)))
        rows.append(dict(id=r['id'],speaker=s,donor=t,clock=clock,mode=m,
            ema_rmse_source=rms(z-original),ema_rmse_target=rms(z-opposing),
            pitch_rmse_source_hz=rms(x['pitch']-(source['pitch'] if s==clock else warp(source['pitch'],t,s))),
            loudness_rmse_source=rms(x['loudness']-(source['loudness'] if s==clock else warp(source['loudness'],t,s))),
            out_of_range=outside,natural_speed_p99=threshold,speed_exceedance=(steps(z)>threshold).mean()))
    if rows: write('trajectories',rows)
    print('All saved channel digests match, interventions',len(rows))
    if not rows: return
    slopes=[]
    for s,t in pairs:
        a,p=knots(s)
        b,q=knots(t)
        assert p==q
        ratio=np.diff(b)/np.diff(a)
        slopes.append(dict(voice=s,donor=t,phones=len(p),min_slope=ratio.min(),max_slope=ratio.max(),
                           extreme_intervals=int(((ratio>3)|(ratio<1/3)).sum())))
    write('warps',slopes)

if __name__=='__main__': audit()
