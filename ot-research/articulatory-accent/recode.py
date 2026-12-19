"""Descriptive round-trip measurement. Shared encoder, so no independent perceptual evidence."""
import torch
from time import perf_counter
from render import load
from interventions import channels
from study import *

axes='TDX TDY TBX TBY TTX TTY LIX LIY ULX ULY LLX LLY'.split()

@torch.inference_mode()
def main():
    model=load()
    rows=[]
    start=perf_counter()
    for r in read('audio'):
        path=P/'audio'/(r['id']+'.wav')
        assert sha(path)==r['sha256']
        x,clock=channels(r['voice'],r['donor'],r['mode'])
        y=sf.read(path,dtype='float32')[0]
        before=perf_counter()
        b=model.inverter(y,outputs={})['ema'][0]
        elapsed=perf_counter()-before
        assert len(b)==len(x['ema'])-1
        a=x['ema'][:len(b)]
        corr=np.array([np.corrcoef(left,right)[0,1] for left,right in zip(a.T,b.T)])
        assert np.isfinite(corr).all()
        rows.append(dict(id=r['id'],speaker=r['voice'],clock=clock,mode=r['mode'],
            frames=len(a),inversion_s=elapsed,rmse=np.sqrt(np.mean((a-b)**2)),mean_r=corr.mean(),
            **dict(zip(axes,corr))))
        np.save(P/(r['id']+'.recode.npy'),b)
        print(r['id'],round(corr.mean(),3),round(elapsed,2))
    write('recode',rows)
    print('Total seconds',perf_counter()-start)

if __name__=='__main__': main()
