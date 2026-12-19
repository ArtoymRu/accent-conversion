"""Independent CPU readouts, separate domains and disjoint reference audio."""
from time import perf_counter
import torch, onnxruntime as ort, parselmouth
from evaluators import Encoder, Recognizer, unit
from study import *

def tensor(y):
    return torch.from_numpy(y)[None]

def enroll(speaker,accent):
    refs={}
    manifest=[]
    for s,r in people.items():
        clips=[x for x in saa+l2 if x['speaker']==s and x['role']=='enroll']
        assert len(clips)==(1 if s.islower() else 5)
        assert all(x['prompt']!=r['prompt'] for x in clips)
        if s.islower(): assert float(clips[0]['end'])<=float(r['start'])
        refs[s]=unit(np.mean([speaker(tensor(original(x))) for x in clips],axis=0))
        manifest+=clips
    for g in GROUPS:
        clips=[r for r in saa if r['role']=='fit' and r['group']==g]
        assert len({x['speaker'] for x in clips})==len(clips)==4
        assert all(r['speaker'] not in people and r['prompt']=='passage1' for r in clips)
        refs[g]=unit(np.mean([accent(tensor(original(x))) for x in clips],axis=0))
        manifest+=clips
    write('references',[dict(key=r['key'],role=r['role'],group=r['group'],pcm=digest(original(r))) for r in manifest])
    np.savez(P/'refs.npz',**refs)
    print('Reference waveforms',len(manifest),list(refs))
    return refs

def waveform(row):
    if row['mode']=='real': return original(people[row['voice']])
    path=P/'audio'/(row['id']+'.wav')
    assert sha(path)==row['sha256']
    return sf.read(path,dtype='float32')[0]

@torch.inference_mode()
def main():
    start=perf_counter()
    options=ort.SessionOptions()
    options.intra_op_num_threads=1
    quality=ort.InferenceSession(str(P/'mos/utmos22_strong.onnx'),options,providers=['CPUExecutionProvider'])
    accent,speaker,asr=Encoder('accent'),Encoder('speaker'),Recognizer()
    refs=np.load(P/'refs.npz') if (P/'refs.npz').exists() else enroll(speaker,accent)
    done={r['id'] for r in read('scores')} if (T/'scores.csv').exists() else set()
    rows=[dict(id=s+'_real',voice=s,donor='',mode='real') for s in people]
    if (T/'audio.csv').exists(): rows+=read('audio')
    for r in rows:
        if r['id'] in done: continue
        s,t=r['voice'],r['donor']
        y=waveform(r)
        wave=tensor(y)
        code=speaker(wave)
        mos=float(quality.run(['mos'],{'wave':wave.numpy()})[0].item())
        result=asr(wave,people[s]['text'])
        pitch=parselmouth.Sound(y,16000).to_pitch(pitch_floor=65,pitch_ceiling=500).selected_array['frequency']
        f0=np.median(pitch[pitch>0])
        assert np.isfinite([mos,f0,*code]).all()
        if s.islower():
            vec=accent(wave)
            assert np.isfinite(vec).all()
            np.save(P/(r['id']+'.accent.npy'),vec)
        row=dict(id=r['id'],domain='SAA' if s.islower() else 'L2',speaker=s,group=people[s]['group'],
                 donor=t,mode=r['mode'],seconds=len(y)/16000,f0=f0,voiced=(pitch>0).mean(),
                 voice=code@refs[s],other_voice=code@refs[t] if t else '',mos=mos,**result)
        write('scores',[row],'a')
        print(row['id'],*(round(row[k],3) for k in ['wer','voice','mos']),round(perf_counter()-start,2))
    assert len(read('scores'))==len(rows)

if __name__=='__main__': main()
