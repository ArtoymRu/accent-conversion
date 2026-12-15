"""Decoder dependency audit; synthetic latent inputs, no speech inference."""
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .temporal import load_decoder,decode,digest,C,ROOT


@torch.inference_mode()
def main():
    started=time.perf_counter();torch.set_num_threads(1)
    assert digest(ROOT/'extras')==C['extras']
    w=load_decoder(load_file(ROOT/'extras'));rows=[]
    for length in [4,8,16,24,32,48]:
        a=(128-length)//2;b=a+length;mask=torch.zeros(1,128,dtype=torch.bool);mask[:,a-1:b+1]=True
        outputs=[]
        for seed in [17,31]:
            torch.manual_seed(seed);z=torch.randn(1,128,768)
            outputs.append(decode(z,mask,w)[0,a:b])
        diff=(outputs[0]-outputs[1]).abs().numpy()
        for i in range(length):
            blind=i>=11 and i<=length-12
            change=float(diff[i].max())
            if blind:assert change==0
            rows.append(dict(horizon=length,offset=i,blind_by_support=blind,max_change=change,rms_change=float(np.sqrt((diff[i]**2).mean()))))
        assert diff.max()>1e-6
        assert sum(r['blind_by_support'] for r in rows if r['horizon']==length)==max(length-22,0)
    root=Path('results/tlp04_radius');root.mkdir(exist_ok=True)
    d=pd.DataFrame(rows);d.to_csv(root/'influence.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True)
    for length,g in d.groupby('horizon'):ax.plot(g.offset,g.rms_change,label=str(length)+' frames')
    ax.set(xlabel='offset inside predicted gap',ylabel='RMS change under different visible latents',title='Finite decoder context support (synthetic audit)');ax.legend()
    fig.savefig(root/'radius.png',dpi=180);fig.savefig(root/'radius.pdf');plt.close(fig)
    print(d.groupby('horizon').agg(blind_frames=('blind_by_support','sum'),max_change=('max_change','max')).to_string());print('elapsed_s',time.perf_counter()-started)


if __name__=='__main__':main()
