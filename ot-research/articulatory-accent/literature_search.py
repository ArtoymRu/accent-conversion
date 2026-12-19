"""Supplementary title screen. Only titles and matching IDs retained in the log."""
import concurrent.futures, re
from archive import Remote
import requests
import pyarrow.parquet as pq

repo='librarian-bots/arxiv-metadata-snapshot'
rev='c428226b689a0e17db2cd55265133b9eca15d97f'
release=requests.get(f'https://huggingface.co/api/datasets/{repo}/revision/{rev}?blobs=true',timeout=45).json()
pattern=re.compile(r'\baccent(?:s|ed)?\b.*?\b(?:conversion|transfer|control\w*|articulat\w*|modification|reduction|neutraliz\w*)\b|\b(?:convert\w*|transfer\w*|control\w*|articulat\w*|modif\w*|reduc\w*|neutraliz\w*)\b.*?\baccents?\b',re.I)
def screen(file):
    dest=file['rfilename']
    obj=Remote('',file['size'])
    obj.url=f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{dest}'
    pf=pq.ParquetFile(obj)
    matches=[]
    for i in range(pf.num_row_groups):
        titles=pf.read_row_group(i,columns=['title']).column(0).to_pylist()
        hits={j:' '.join(t.split()) for j,t in enumerate(titles) if t and pattern.search(' '.join(t.split()))}
        if hits:
            ids=pf.read_row_group(i,columns=['id']).column(0)
            matches.extend((ids[j].as_py(),title) for j,title in hits.items())
    return dest,pf.metadata.num_rows,matches

if __name__=='__main__':
    files=[f for f in release['siblings'] if f['rfilename'].endswith('.parquet')]
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for name,n,hits in pool.map(screen,files):
            print(name,n)
            for pid,title in hits: print(pid,title)
