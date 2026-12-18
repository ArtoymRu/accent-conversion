"""Read the packaged HTML without a server and compare decoded samples to public hashes."""
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
import soundfile as sf

from panel import read,C


def main():
    encoded=Path('listening.html').read_text().split('const {sets,sounds}=',1)[1].split(';\n',1)[0]
    pack=json.loads(encoded)
    clips=pack['sounds']
    refs=set()
    for item in pack['sets']:
        refs.update([item['source'],*item['targets'],*item['tracks'].values()])
    assert refs==set(clips)
    for d in C['directions']:
        files={r['id']:r for r in read(d+'_audio')}
        raw={r['key']+'_raw':r for r in read(d+'_inputs') if r['role']=='test'}
        for r in read(d+'_scores'):
            uid=r['id']
            assert r==clips[uid]['metrics']
            z,sr=sf.read(BytesIO(base64.b64decode(clips[uid]['blob'],validate=True)),dtype='float32')
            assert sr==16000 and z.ndim==1 and len(z)==round(clips[uid]['seconds']*sr)
            if uid in raw:
                assert hashlib.sha256(z.tobytes()).hexdigest()==raw[uid]['pcm_sha256']
            else:
                w=BytesIO()
                sf.write(w,z,16000,format='WAV',subtype='PCM_16')
                assert hashlib.sha256(w.getvalue()).hexdigest()==files[uid]['sha256']
        for r in read(d+'_grid'):
            item=next(it for it in pack['sets'] if it['key']==r['key'] and it['tgt']==r['target'])
            assert item['tracks'][r['method']+'_'+str(round(float(r['strength'])*100))]==r['id']
            assert item['chosen']==[w['phone'] for w in read(d+'_weights') if
                                    w['source']==r['source'] and w['target']==r['target'] and int(w['weight'])]
        print(d,len(files),'synthesized and',len(raw),'original files verified')
    print(len(clips),'unique clips, matching PCM, scores and condition labels')


if __name__=='__main__': main()
