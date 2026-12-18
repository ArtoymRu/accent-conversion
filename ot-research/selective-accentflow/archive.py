"""Fetch only relevant Parquet groups, join IDs to a separate SAA metadata snapshot."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from io import BytesIO
import hashlib
import re

import numpy as np
import pyarrow.parquet as pq
import requests
import soundfile as sf
from scipy.signal import resample_poly
from alignments import RemoteZip
from panel import P, save, sha

DATA='changelinglab/speechaccentarchive-pr'
REV='00a47d76d3a4f476cd6275fc10dc34f7ca635f6b'
META='HamdanXI/speech-accent-archive/resolve/fa4b0f790fc3c78768aa481d41b7d54e2889e985/data/train-00000-of-00001.parquet'
BASE='https://huggingface.co/datasets/'
LANGS=('english','spanish','french','russian')
DEST=P/'archive'

class Remote(RemoteZip):
    def readable(self): return True
    def seekable(self): return True
    def read(self,n=-1):
        if n>8*1024**2:
            return b''.join(super(Remote,self).read(min(8*1024**2,n-i)) for i in range(0,n,8*1024**2))
        return super().read(n)

def main():
    DEST.mkdir(exist_ok=True)
    meta=requests.get(BASE+META,timeout=45)
    meta.raise_for_status()
    print('Metadata',hashlib.sha256(meta.content).hexdigest())
    speakers={Path(x['filename']).stem:x for x in pq.read_table(BytesIO(meta.content)).to_pylist()
              if x['native_language'] in LANGS and not x['file_missing?']}
    info=requests.get(f'https://huggingface.co/api/datasets/{DATA}/revision/{REV}?blobs=true',timeout=45).json()
    assert info['sha']==REV
    def get(i):
        f=info['siblings'][2+i]
        obj=Remote('',f['size'])
        obj.url=BASE+DATA+'/resolve/'+REV+'/'+f['rfilename']
        pf=pq.ParquetFile(obj)
        groups=[]
        for j in range(pf.num_row_groups):
            keys=pf.read_row_group(j,columns=['id']).column(0).to_pylist()
            groups.append([s for s in keys if s in speakers and re.fullmatch(speakers[s]['native_language']+r'\d+',s)
                           and (not s.startswith('english') or speakers[s]['country']=='usa')])
        print(i,[(j,len(g),g[:2]) for j,g in enumerate(groups)])
        rows=[]
        for j,group in enumerate(groups):
            if not group: continue
            if any(not (DEST/(s+'.flac')).exists() for s in group):
                print('Reading',i,j,len(group))
                for r in pf.read_row_group(j).to_pylist():
                    s=r['id']
                    if s not in group: continue
                    x,sr=sf.read(BytesIO(r['audio']['bytes']),dtype='float32',always_2d=True)
                    assert sr>=8000 and np.isfinite(x).all()
                    if sr!=44100: print("Alternate native rate",s,sr)
                    y=resample_poly(x.mean(1),16000,sr)
                    sf.write(DEST/(s+'.flac'),y,16000,subtype='PCM_16')
            for s in group:
                m=speakers[s]
                path=DEST/(s+'.flac')
                x,sr=sf.read(path)
                rows.append(dict(speaker=s,group=m['native_language'].title(),sex=m['sex'][0].upper(),
                                 speakerid=m['speakerid'],shard=i,row_group=j,seconds=len(x)/sr,
                                 rms=np.sqrt(np.mean(x*x)),clip=np.mean(abs(x)>=.999),sha256=sha(path)))
        return rows
    # Lexicographic file ranges containing the four languages, checked against all seven shards.
    with ThreadPoolExecutor(3) as pool:
        rows=sum(pool.map(get,[1,2,5,6]),[])
    assert len({r['sha256'] for r in rows})==len({r['speakerid'] for r in rows})==len(rows)
    save('archive',rows)
    for g in LANGS:
        print(g,'metadata',sum(m['native_language']==g for m in speakers.values()),'matched',sum(r['group']==g.title() for r in rows))

if __name__=='__main__': main()
