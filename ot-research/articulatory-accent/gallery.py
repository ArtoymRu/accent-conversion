"""Self-contained FLAC gallery. Keep all data in the file and ratings on device."""
import base64
from io import BytesIO
import torch, torchaudio
from otaccent.corpus import PHONES
from interventions import code,channels
from study import *

def pack(y,r,clock):
    buf=BytesIO()
    sf.write(buf,y,16000,format='FLAC',subtype='PCM_16')
    assert np.array_equal(sf.read(BytesIO(buf.getvalue()),dtype='float32')[0],y)
    lufs=float(torchaudio.functional.loudness(torch.from_numpy(y)[None],16000))
    peaks=np.array([np.max(np.abs(z)) for z in np.array_split(y,180)])
    return dict(blob=base64.b64encode(buf.getvalue()).decode(),seconds=len(y)/16000,clock=clock,
                lufs=round(lufs,2),peaks=np.round(100*peaks/peaks.max()).astype(int).tolist(),metrics=r)

def context(s):
    n=len(code(s)['ema'])
    if s.islower():
        x,phones=knots(s)
        centers=x[1:-1]+.5
        edges=np.r_[max(0,centers[0]-4),(centers[1:]+centers[:-1])/2,min(n,centers[-1]+4)]
        return (x+.5).tolist(),[[p,float(edges[i]),float(edges[i+1])] for i,p in enumerate(phones)]
    seq=json.loads((OLD/'private/intervals.json').read_text())[people[s]['key']]
    return [0,n],[[PHONES[k],i*50,min(j*50,n)] for i,j,k in seq if k>=0 and i*50<n]

def collect():
    sounds,sets,traces={},{},{}
    audio={r['id']:r for r in read('audio')}
    for r in read('scores'):
        uid,s=r['id'],r['speaker']
        if r['mode']=='real':
            y=original(people[s])
            clock=s
        else:
            a=audio[uid]
            clock=a['clock']
            path=P/'audio'/(uid+'.wav')
            assert sha(path)==a['sha256']
            y=sf.read(path,dtype='float32')[0]
            x,_=channels(s,r['donor'],r['mode'])
            assert digest(x['ema'])==a['ema']
            if a['ema'] not in traces:
                traces[a['ema']]=np.round(1000*x['ema'].T).astype(int).tolist()
        sounds[uid]=pack(y,r,clock)
        if r['mode']!='real':
            recoded=np.load(P/(uid+'.recode.npy'))
            traces[uid]=np.round(1000*recoded.T).astype(int).tolist()
            sounds[uid]['output']=uid
    for uid,sound in sounds.items():
        sound['trace']=audio.get(uid,audio[sound['clock']+'_identity'])['ema']
    allpairs=pairs+[('SVBI','NJS'),('NJS','SVBI')]
    for s,t in allpairs:
        row=people[s]
        assert row['text']==people[t]['text']
        x,phones=context(s)
        y,_=context(t)
        tracks=dict(real=s+'_real',identity=s+'_identity')
        if s.islower():
            tracks.update(target=t+'_identity')
        for method in ['swap','mix25','mix50','mix75','mix100','timing','prosody','reverse']:
            key=f'{t}_{s}_swap' if method=='reverse' else f'{s}_{t}_{method}'
            if key in sounds: tracks[method]=key
        sets[s+'-'+t]=dict(domain='SAA' if s.islower() else 'L2',src=row['group'],tgt=people[t]['group'],
            text=row['text'],prompt=row['prompt'],sp=s,donor=t,source=tracks['real'],targets=[t+'_real'],
            phones=phones,tracks=tracks,axis={s:x,t:y})
    assert {k for item in sets.values() for k in item['tracks'].values()}==set(sounds)
    for s in people:
        enrol=next(r for r in saa+l2 if r['speaker']==s and r['role']=='enroll')
        sounds[s+'_enroll']=dict(**pack(original(enrol),None,s),text=enrol['text'],ref= enrol['key'])
    print('Contexts',len(sets),'lossless audio clips',len(sounds),'distinct EMA traces',len(traces))
    return dict(sets=list(sets.values()),sounds=sounds,traces=traces)

if __name__=='__main__':
    bundle=json.dumps(collect(),separators=(',',':'),allow_nan=False).replace('</','<\\/')
    template=Path('template.html').read_text()
    assert template.count('/*BUNDLE*/')==1
    out=Path('listening.html')
    out.write_text(template.replace('/*BUNDLE*/',bundle))
    print(out,out.stat().st_size,sha(out))
