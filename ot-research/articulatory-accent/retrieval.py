"""Exploratory closed-set speaker check to interpret absolute cosine, never a replacement gate."""
import torch
from measure import Encoder,tensor,waveform
from study import *

@torch.inference_mode()
def main():
    verifier=Encoder('speaker')
    refs=np.load(P/'refs.npz')
    audio={r['id']:r for r in read('audio')}
    rows=[]
    for r in read('scores'):
        if r['domain']!='SAA' or r['mode'] not in ('real','identity'): continue
        s=r['speaker']
        wave=waveform(audio.get(r['id'],dict(voice=s,mode='real')))
        embedding=verifier(tensor(wave))
        cos={t:float(embedding@refs[t]) for t in people if t.islower()}
        assert abs(cos[s]-float(r['voice']))<1e-5
        other=max((t for t in cos if t!=s),key=cos.get)
        rank=1+sum(v>cos[s] for v in cos.values())
        rows.append(dict(id=r['id'],speaker=s,mode=r['mode'],rank=rank,closest_other=other,
                         advantage=cos[s]-cos[other],**cos))
    write('retrieval',rows)
    for m in ['real','identity']:
        print(m,'rank 1',sum(x['rank']==1 for x in rows if x['mode']==m),'of 10')
if __name__=='__main__': main()
