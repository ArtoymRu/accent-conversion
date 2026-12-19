"""Check the reusable inputs against their existing manifests and record our exact panel."""
import hashlib
from study import *

for manifest in ['assets.sha256','phone.sha256']:
    for line in (OLD/'logs'/manifest).read_text().splitlines():
        expected,path=line.split()
        if path.startswith('private/data/'): continue
        with open(path,'rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==expected,path
    print('Verified',manifest,'excluding unused data shards')
assert Path('stella.txt').read_bytes()==(OLD/'stella.txt').read_bytes()
assert len({r['speakerid'] for r in saa})==30
assert len({r['sha256'] for r in saa})==60
from io import BytesIO
import pyarrow.parquet as pq
import requests
from archive import BASE,META
path=OLD/'private/meta.pq'
raw=path.read_bytes() if path.exists() else requests.get(BASE+META,timeout=45).content
assert hashlib.sha256(raw).hexdigest()=='979afd5a7b0b53fa5d8e8a9b8587a1fbc2de8567d4c6b6c7fbaead28d55cf33b'
info={Path(x['filename']).stem:x for x in pq.read_table(BytesIO(raw)).to_pylist()}
manifest=[]
for s,r in people.items():
    is_saa=s.islower()
    wav=original(r)
    anchors={}
    if is_saa:
        assert str(info[s]['speakerid'])==r['speakerid'] and info[s]['native_language'].title()==r['group']
        if r['group']=='English': assert info[s]['country']=='usa'
        if r['group']=='Hindi': assert info[s]['country']=='india'
        anchors,=[a for a in read('anchors',base(r).parent) if a['speaker']==s]
        assert anchors['keep']=='1' and float(anchors['greedy_error'])<=.55 and float(anchors['last'])>=.42
        k,phones=knots(s)
        assert len(phones)==65
    manifest.append(dict(speaker=s,key=r['key'],domain='SAA' if is_saa else 'L2',group=r['group'],
                         sex=r.get('sex','F'),country=info[s]['country'] if is_saa else '',speakerid=r.get('speakerid',s),start=r.get('start',0),
                         end=r.get('end',r['seconds']),pcm_sha256=digest(wav),
                         alignment_agreement=anchors.get('last') if is_saa else int(r['within_40ms'])/int(r['matches']),
                         greedy_phone_error=anchors.get('greedy_error',''),text=r['text']))
write('panel',manifest)
print('Verified canonical anchors and source audio',len(manifest))
