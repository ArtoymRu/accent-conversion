"""Record publicly accessible bibliographic metadata; do not infer venues from dates."""
import datetime,json,re,subprocess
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
                j=r.json();row.update({k:j.get(k) for k in ['title','publishedAt','summary']});row['authors']=[a['name'] for a in j.get('authors',[])]
            rows.append(row)
        for repo,rev in [('CSTR-Edinburgh/vctk','31539806e8a6ee3b0c0fef88659ed518542bc564'),('openslr/librispeech_asr','71cacbfb7e2354c4226d01e70d77d5fca3d04ba1')]:
            r=c.get('https://huggingface.co/api/datasets/'+repo+'/revision/'+rev)
            (root/(repo.split('/')[-1]+'-metadata.txt')).write_text(r.text)
        for repo,branch,path in [('facebookresearch/fairseq','main','examples/data2vec/README.md'),('auspicious3000/contentvec','main','README.md'),('microsoft/unilm','master','wavlm/README.md')]:
            r=c.get('https://raw.githubusercontent.com/'+repo+'/'+branch+'/'+path)
            name=repo.split('/')[-1]+'-'+path.replace('/','_')
            (root/(name+'.txt')).write_text('URL: '+str(r.url)+'\nHTTP: '+str(r.status_code)+'\n'+re.sub(r'(https?://[^\s)<>?]+)\?[^\s)<>]+',r'\1',r.text))
    for volume in ['v162','v202']:
        repo=Path('/workspace/scratch/pmlr-'+volume)
        if not repo.exists():continue
        commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
        for p in (repo/'_posts').glob('*.md'):
            text=p.read_text()
            if any(title in text for title in ['ContentVec:', 'data2vec: A General Framework', 'Efficient Self-supervised Learning with Contextualized']):
                (root/('pmlr-'+volume+'-'+p.name+'.txt')).write_text('Repository: https://github.com/mlresearch/'+volume+'\nCommit: '+commit+'\nPath: _posts/'+p.name+'\n'+text)
    (root/'paper_metadata.txt').write_text(json.dumps(rows,indent=2)+'\n')
    for r in rows:print(r['id'],r['status'],r.get('title','UNAVAILABLE'))


if __name__=='__main__':main()
