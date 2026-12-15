"""Record publicly accessible bibliographic metadata; do not infer venues from dates."""
import datetime,json
from pathlib import Path
import httpx


def main():
    root=Path('results/literature');root.mkdir(exist_ok=True,parents=True)
    ids=['2212.07525','2204.09224','2306.15687','2106.07447','1904.03240','2110.13900','1807.03748','2006.11477','2202.03555']
    rows=[]
    with httpx.Client(follow_redirects=True,timeout=30) as c:
        for id in ids:
            r=c.get('https://huggingface.co/api/papers/'+id)
            row=dict(id=id,url=str(r.url),status=r.status_code,retrieved=datetime.datetime.now(datetime.timezone.utc).isoformat())
            if r.status_code==200:
                j=r.json();row.update({k:j.get(k) for k in ['title','authors','publishedAt','summary']})
            rows.append(row)
        for repo,rev in [('CSTR-Edinburgh/vctk','31539806e8a6ee3b0c0fef88659ed518542bc564'),('openslr/librispeech_asr','71cacbfb7e2354c4226d01e70d77d5fca3d04ba1')]:
            r=c.get('https://huggingface.co/api/datasets/'+repo+'/revision/'+rev)
            (root/(repo.split('/')[-1]+'-metadata.txt')).write_text(r.text)
        for repo,path in [('facebookresearch/data2vec','README.md'),('facebookresearch/fairseq','examples/contentvec/README.md'),('microsoft/unilm','wavlm/README.md')]:
            r=c.get('https://raw.githubusercontent.com/'+repo+'/main/'+path)
            name=repo.split('/')[-1]+'-'+path.replace('/','_')
            (root/(name+'.txt')).write_text('URL: '+str(r.url)+'\nHTTP: '+str(r.status_code)+'\n'+r.text)
    (root/'paper_metadata.txt').write_text(json.dumps(rows,indent=2)+'\n')
    for r in rows:print(r['id'],r['status'],r.get('title','UNAVAILABLE'))


if __name__=='__main__':main()
