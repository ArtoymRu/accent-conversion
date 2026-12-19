"""Offline integrity checks. Neither original input data nor models required."""
import base64
from io import BytesIO
from ledger import *

people={r['speaker']:r for r in read('panel')}

def verify():
    template=Path('template.html').read_text()
    start,end=template.split('/*BUNDLE*/')
    html=Path('listening.html').read_text()
    assert html.startswith(start) and html.endswith(end)
    bundle=json.loads(html[len(start):-len(end)])
    scores={r['id']:r for r in read('scores')}
    audio={r['id']:r for r in read('audio')}
    enc={r['speaker']:r for r in read('encoding')}
    refs={r['key']:r for r in read('references')}
    sounds=bundle['sounds']
    assert len(audio)==len(read('audio'))==len(read('recode'))
    assert len(sounds)==len(scores)+12==len(audio)+24
    assert len(scores)==len(read('scores')) and len(bundle['sets'])==20
    assert set(enc)==set(people)
    assert len({r['sha256'] for r in audio.values()})==len(audio)
    assert len({r['spk_emb'] for r in audio.values()})==12
    for uid,data in sounds.items():
        y,sr=sf.read(BytesIO(base64.b64decode(data['blob'],validate=True)),dtype='float32')
        assert sr==16000 and y.ndim==1 and np.isfinite(y).all()
        assert data['seconds']==len(y)/sr and np.isfinite(data['lufs'])
        if uid.endswith('_enroll'):
            assert refs[data['ref']]['role']=='enroll' and digest(y)==refs[data['ref']]['pcm']
            continue
        row=scores[uid]
        assert data['metrics']==row
        assert float(row['seconds'])==len(y)/sr
        assert abs(int(row['errors'])/int(row['words'])-float(row['wer']))<1e-9
        assert np.isfinite([float(row[k]) for k in ('wer','mos','f0','voice')]).all()
        s=row['speaker']
        trace=np.asarray(bundle['traces'][data['trace']])
        assert trace.shape[0]==12 and np.isfinite(trace).all()
        if uid.endswith('_real'):
            assert digest(y)==enc[s]['pcm']
            continue
        a=audio[uid]
        wav=BytesIO()
        sf.write(wav,y,16000,format='WAV',subtype='PCM_16')
        assert hashlib.sha256(wav.getvalue()).hexdigest()==a['sha256']
        assert a['spk_emb']==audio[s+'_identity']['spk_emb']
        assert a['ema']==data['trace'] and trace.shape[1]==int(a['frames'])==len(y)//320
        assert np.shape(bundle['traces'][data['output']])==(12,len(y)//320-1)
        assert (abs(y)>=.999).mean()<.001 and 0.002<np.mean(y**2)**.5<.6
    seen=set()
    for item in bundle['sets']:
        assert item['sp']!=item['donor']
        axes=list(item['axis'].values())
        assert len(axes[0])==len(axes[1]) and all(min(np.diff(z))>0 for z in axes)
        assert all(i<j for _,i,j in item['phones'])
        assert len(item['phones'])==(65 if item['domain']=='SAA' else 44)
        seen.update(item['tracks'].values())
    assert seen==set(scores)
    print('Verified',len(sounds),'embedded PCM signals including 12 enrollment excerpts')
    print('Verified',len(scores),'transcript and metric rows, timing axes and speaker digests')
    print('Synthesized clips',len(audio),'total seconds',round(sum(float(scores[k]['seconds']) for k in audio),3))
if __name__=='__main__': verify()
