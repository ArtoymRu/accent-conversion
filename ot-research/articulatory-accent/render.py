"""CPU SPARC with assertions on actual generator inputs."""
import os, random, sys
from time import perf_counter
import torch, yaml, sparc
from study import *

DYN=('ema','pitch','loudness')
def load():
    root=Path(os.environ['SPARC_ASSETS'])
    config=yaml.safe_load((root/'sparc/model_english_1500k.yaml').read_text())
    config['speech_model']=str(root/'wavlm')
    model=sparc.load_model(config=config,ckpt=str(root/'sparc/model_english_1500k.ckpt'),device='cpu')
    print('CPU',torch.__version__,torch.get_num_threads(),'threads',model.output_sr,'Hz',model.ft_sr,'fps')
    return model

def decode(model,x):
    seen=[]
    def verify(mod,args):
        c,v=args
        expected=np.concatenate([x[k] for k in DYN],axis=1)
        assert np.array_equal(c.numpy(),expected.T[None]) and np.array_equal(v.numpy(),x['spk_emb'][None])
        seen.append(1)
    def pitch(mod,args):
        assert np.array_equal(args[0][0,12].numpy(),(x['pitch'][:,0]-50)*.01)
        seen.append(2)
    hooks=[model.generator.register_forward_pre_hook(verify),model.generator.input_conv.register_forward_pre_hook(pitch)]
    start=perf_counter()
    y=model.decode(**x)
    elapsed=perf_counter()-start
    for h in hooks: h.remove()
    assert seen==[1,2] and y.shape==(len(x['ema'])*320,) and np.isfinite(y).all()
    assert np.max(abs(y))<1 and .002<np.mean(y**2)**.5<.6 and (abs(y)>=.999).mean()<.001
    return y,elapsed

def save(model,s,t,mode,x,stage,clock):
    uid='_'.join(filter(None,[s,t,mode]))
    wave,elapsed=decode(model,x)
    file=P/'audio'/(uid+'.wav')
    sf.write(file,wave,16000,subtype='PCM_16')
    write('audio',[dict(id=uid,stage=stage,voice=s,donor=t,mode=mode,clock=clock,
        frames=len(x['ema']),decode_s=elapsed,peak=abs(wave).max(),rms=np.mean(wave**2)**.5,
        near_clip=(abs(wave)>=.999).mean(),sha256=sha(file),**{k:digest(v) for k,v in x.items()})],'a')
    print(uid,len(wave),round(elapsed,3),round(float(abs(wave).max()),4))
    return wave

def encode(model,s):
    seed=CFG['seed']+list(people).index(s)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    y=original(people[s])
    start=perf_counter()
    out=model.encode(y)
    elapsed=perf_counter()-start
    print(s,'encode',round(elapsed,2),{k:v.shape for k,v in out.items()})
    n=min(len(out[k]) for k in DYN)
    if s.islower(): assert n==knots(s)[0][-1]+.5
    x={k:out[k][:n].astype('float32') for k in DYN}
    x['spk_emb']=out['spk_emb'].astype('float32')
    assert x['spk_emb'].shape==(64,) and x['ema'].shape==(n,12)
    assert all(np.isfinite(v).all() for v in out.values())
    np.savez(P/'codes'/(s+'.npz'),**x)
    recon=save(model,s,'','identity',x,'A',s)
    write('encoding',[dict(speaker=s,seed=seed,pcm=digest(y),seconds=len(y)/16000,encode_s=elapsed,
        ft_len=out['ft_len'],**{k:len(out[k]) for k in (*DYN,'periodicity')},
        f0_weighted=out['pitch_stats'].flat[0],sd_weighted=out['pitch_stats'].flat[1])],'a')
    if s==next(iter(people)):
        changed={**x,'ema':x['ema'].copy()}
        i=n//2
        changed['ema'][i:i+10]=x['ema'][i-10:i]
        diff=decode(model,changed)[0]-recon
        rms=lambda z:float(np.mean(z**2)**.5)
        local=rms(diff[i*320:(i+10)*320])
        distant=rms(np.r_[diff[:(i-50)*320],diff[(i+60)*320:]])
        assert local>.001 and local>distant
        print('EMA-only probe',i,i+10,'RMS change local',local,'distant',distant)

if __name__=='__main__':
    phase=sys.argv[1]
    start=perf_counter()
    with torch.inference_mode():
        model=load()
        print('Loaded',perf_counter()-start)
        if phase in ('pilot','rest'):
            for s in (list(people)[:5] if phase=='pilot' else list(people)[5:]):
                encode(model,s)
        else:
            from interventions import run
            run(phase,lambda *args:save(model,*args))
    print('Total seconds',perf_counter()-start)
