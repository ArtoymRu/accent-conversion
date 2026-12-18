"""Fixed-interval spectral evidence on saved audio. No labels inferred from edited sound."""
import sys
import numpy as np
import soundfile as sf
from panel import read, save, PHONES, P, sha
from transfer import panel,frames
from channel import audio
from summarize import groupby

# Twenty triangular bands at equal mel spacing, 100 to 7500 Hz.
freq=np.fft.rfftfreq(512,1/16000)
edges=np.geomspace(800,8200,22)-700
bank=np.array([np.maximum(0,np.minimum((freq-a)/(b-a),(c-freq)/(c-b)))
               for a,b,c in zip(edges,edges[1:],edges[2:])])


def envelope(y,n):
    sig=np.lib.stride_tricks.sliding_window_view(np.pad(y,(40,400)),400)[::320][:n]
    spectra=abs(np.fft.rfft(sig*np.hanning(400),512))**2
    db=10*np.log10(np.maximum(1e-9,spectra@bank.T))
    return db-db.mean(1,keepdims=True)


def rms(delta):
    return float(np.sqrt(np.mean(delta**2)))


def main(domain):
    subset={r['key']:r for r in panel(domain) if r['role']=='test'}
    files={r['id']:r for r in read(domain+'_audio')}
    labels={k:frames(r)[1] for k,r in subset.items()}
    means={}
    for k,r in subset.items():
        c=labels[k]
        v=envelope(audio(r),len(c))
        for idx in set(c)-{-1}:
            means.setdefault((r['group'],r['prompt'],idx),[]).append(v[c==idx].mean(0))
    weights={(r['source'],r['target'],int(r['idx'])):int(r['weight']) for r in read(domain+'_weights')}
    features={}
    for uid,r in files.items():
        f=P/'audio'/(uid+'.wav')
        assert sha(f)==r['sha256']
        features[uid]=envelope(sf.read(f)[0],len(labels[r['key']]))
    phones=[]
    for r in read(domain+'_grid'):
        k=r['key']
        c=labels[k]
        y=features[r['id']]
        ident=features[k+'_identity']
        for idx in sorted(set(c)-{-1}):
            selected=weights.get((r['source'],r['target'],idx),-1)
            target=means.get((r['target'],subset[k]['prompt'],idx))
            a,b=ident[c==idx],y[c==idx]
            gap=lambda x:rms(x.mean(0)-np.mean(target,0))
            phones.append(dict(**{key:r[key] for key in ['id','source','target','speaker','method','strength']},
                               phone=PHONES[idx],selected=selected,frames=len(a),
                               change_db=rms(a-b),closer_db=gap(a)-gap(b) if target else ''))
    save(domain+'_phones',phones)
    summary=[]
    for keys,rows in groupby(phones,'speaker','target','method','strength','selected').items():
        gaps=[x['closer_db'] for x in rows if x['closer_db']!='']
        summary.append(dict(zip(['speaker','target','method','strength','selected'],keys),
                       change_db=np.mean([r['change_db'] for r in rows]),closer_db=np.mean(gaps) if gaps else '',
                       observations=len(rows),paired=len(gaps)))
    save(domain+'_acoustics',summary)
    print(domain,len(phones),'phone-by-clip rows',len(summary),'speaker summaries')

if __name__=='__main__': main(sys.argv[1])
