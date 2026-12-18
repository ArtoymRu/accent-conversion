"""Reuse exact verified b926798 feature inputs. Encode missing items with the same frozen channel."""
import json
import sys
import numpy as np
from panel import P, T, read, save, sha, selected
from channel import audio
from otaccent.features import Encoder, frame_labels


def extract(domain):
    prior=T.parent/'../phoneme-ot'
    import csv
    def old(table):
        with (prior/'tables'/(table+'.csv')).open() as f:
            return {r['key']:r for r in csv.DictReader(f)}
    inputs,cache=old('alignment'),old('features')
    encoder=None
    folder=P/'frames'
    folder.mkdir(exist_ok=True)
    if domain=='L2':
        rows=selected('fit','calibrate','test','enroll')
        intervals=json.loads((P/'intervals.json').read_text())
    else:
        rows=read('passages')
    out=[]
    for i,r in enumerate(rows):
        k=r['key']
        path=folder/(k+'.npz')
        y=audio(r)
        n=1+(len(y)-400)//320
        c=frame_labels(intervals[k],n) if domain=='L2' else np.load(P/'labels'/(k+'.npy'))
        upstream=prior/path
        if k in cache and upstream.is_file():
            assert all(inputs[k][f]==r[f] for f in ['pcm_sha256','grid_sha256'])
            assert sha(upstream)==cache[k]['sha256']
            if not path.exists():
                path.symlink_to(upstream.resolve())
            with np.load(path) as arr:
                x=arr['x']
                assert sha(path)==cache[k]['sha256'] and np.array_equal(arr['c'],c)
        else:
            if encoder is None: encoder=Encoder('cpu')
            x=encoder(y)[6]
            np.savez(path,x=x,c=c)
        assert x.shape==(n,1024) and c.shape==(n,) and np.isfinite(x).all()
        out.append(dict(key=k,domain=domain,frames=n,sha256=sha(path)))
        if i%20==0: print(domain,i,k)
    save(domain+'_features',out)
    print(domain,len(out),'cached',sum((folder/(r['key']+'.npz')).is_symlink() for r in rows))

if __name__=='__main__': extract(sys.argv[1])
