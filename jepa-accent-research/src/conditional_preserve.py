"""Audit local evidence and stage/transfer immutable private snapshots safely."""
import argparse,datetime,hashlib,importlib.metadata,json,os,subprocess,tempfile,time,shutil
from pathlib import Path
import pandas as pd

BUCKET='ArtemRu/jepa-accent-artifacts'
R=Path('results/tlp07')


def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def atomic_text(path,text):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.part');temp.write_text(text);temp.replace(path)


def audit():
    R.mkdir(parents=True,exist_ok=True)
    expected=pd.read_csv('results/predictive_backup_files.csv');rows=[]
    for row in expected.itertuples():
        p=Path(row.path);assert p.is_file() and digest(p)==row.sha256
        rows.append(dict(path=str(p),bytes=p.stat().st_size,sha256=row.sha256,kind='prior staged artifact',verified=True))
    for p in [Path('cache/JEPA-f440cf3/SHA256SUMS'),Path('cache/jepa/extras'),Path('cache/jepa/train.json')]:
        rows.append(dict(path=str(p),bytes=p.stat().st_size,sha256=digest(p),kind='restored artifact',verified=True))
    c=json.load(open('configs/tlp01.json'));assert digest('cache/jepa/extras')==c['extras'];assert digest('cache/jepa/train.json')==c['training']
    oldpin='b7074b8f1b3659663ce2d87248fffc3469a2190b62ece8e86bf8d29bd4364dcb'
    assert digest('cache/JEPA-f440cf3/SHA256SUMS')==oldpin
    pd.DataFrame(rows).to_csv(R/'preservation_inventory.csv',index=False)
    for index in R.glob('cache_*.csv'):
        for row in pd.read_csv(index).itertuples():
            p=Path(row.path);assert digest(p)==row.cache_sha256
            rows.append(dict(path=str(p),bytes=p.stat().st_size,sha256=row.cache_sha256,kind='conditional cache index',verified=True))
    if (R/'fits.csv').exists():
        for row in pd.read_csv(R/'fits.csv').itertuples():
            p=Path('cache/tlp07/heads')/(row.method+'-'+str(row.seed)+'.pt');assert digest(p)==row.head_sha256
            rows.append(dict(path=str(p),bytes=p.stat().st_size,sha256=row.head_sha256,kind='completed lightweight head',verified=True))
    pd.DataFrame(rows).to_csv(R/'preservation_inventory.csv',index=False)
    env=dict(timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),packages={name:importlib.metadata.version(name) for name in ['torch','transformers','numpy','pandas','scipy','huggingface_hub','pyarrow']},hf_token_bound=bool(os.getenv('HF_TOKEN')),disk_free_bytes=__import__('shutil').disk_usage('.').free)
    atomic_text(R/'environment.txt',json.dumps(env,indent=2)+'\n')
    print('Verified prior staged files:',len(expected),'bytes:',expected.bytes.sum());print('Protected token bound:',env['hf_token_bound'])


def stage(label):
    source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    paths=set(Path(p) for p in pd.read_csv('results/predictive_backup_files.csv').path)
    for folder in ['src','configs','research']:
        paths.update(p for p in Path(folder).glob('*') if p.is_file() and p.suffix in ['.py','.json','.lock','.md'])
    for folder in ['cache/tlp07','results/tlp07']:
        paths.update(p for p in Path(folder).rglob('*') if p.is_file() and p.suffix in ['.npz','.pt','.csv','.txt','.json','.gz','.md','.png','.pdf'])
    for run in Path('results/logs/runs').glob('tlp07-*'):
        if (run/'run.json').exists() and json.load(open(run/'run.json')).get('exit_code') is None:continue
        paths.update(p for p in run.glob('*') if p.is_file() and p.suffix in ['.json','.txt'])
    paths.update(Path(p) for p in ['requirements.txt','speech.txt','research.txt','EXPERIMENT_REGISTRY.csv','REPRODUCE.md','RESUME.md','SOURCES.md'])
    paths.update(Path(p) for p in ['restore_jepa.py','restore_predictive.py','restore_conditional.py','README.md','WORKFLOW.md','DECISIONS.md','RESEARCH_ROADMAP.md','results/CONDITIONAL_PREDICTION_REPORT.md','results/PREDICTIVE_MECHANISM_REPORT.md','results/research_journal.md'] if Path(p).exists())
    paths=sorted(paths);rows=[]
    for p in paths:
        assert not p.is_symlink() and p.resolve().is_relative_to(Path('.').resolve())
        assert p.suffix not in ['.wav','.flac','.bin','.safetensors']
        rows.append(dict(path=str(p),bytes=p.stat().st_size,sha256=digest(p)))
    text=''.join(row['sha256']+'  '+row['path']+'\n' for row in rows)
    pin=hashlib.sha256(text.encode()).hexdigest();prefix='CONDITIONAL-'+label+'-'+source[:12]+'-'+pin[:10]+'/'
    directory=Path('cache/conditional-preservation')/prefix.rstrip('/');directory.mkdir(parents=True,exist_ok=True)
    for row in rows:
        dest=directory/'payload'/row['path'];dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():assert digest(dest)==row['sha256']
        else:
            temp=dest.with_name(dest.name+'.part');shutil.copyfile(row['path'],temp);assert digest(temp)==row['sha256'];temp.replace(dest)
    plan=dict(bucket=BUCKET,prefix=prefix,source_commit=source,manifest_sha256=pin,files=rows,stage_directory=str(directory))
    atomic_text(directory/'SHA256SUMS',text);atomic_text(directory/'plan.json',json.dumps(plan,indent=2)+'\n')
    pd.DataFrame(rows).to_csv(R/('snapshot_'+label+'_files.csv'),index=False)
    atomic_text(R/('snapshot_'+label+'.txt'),json.dumps({k:v for k,v in plan.items() if k!='files'},indent=2)+'\n')
    print('Staged',len(rows)+1,'files,',sum(r['bytes'] for r in rows),'bytes; plan:',directory/'plan.json')


def transfer(plan_path):
    from huggingface_hub import HfApi
    plan=json.loads(Path(plan_path).read_text());api=HfApi(token=os.environ['HF_TOKEN']);bucket=plan['bucket'];prefix=plan['prefix']
    assert api.bucket_info(bucket).private
    rows=plan['files']
    directory=Path(plan['stage_directory'])
    for row in rows:assert digest(directory/'payload'/row['path'])==row['sha256']
    manifest=directory/'SHA256SUMS';assert digest(manifest)==plan['manifest_sha256']
    rows=rows+[dict(path='SHA256SUMS',bytes=manifest.stat().st_size,sha256=digest(manifest))]
    remote={x.path:x for x in api.list_bucket_tree(bucket,prefix=prefix,recursive=True) if x.type=='file'}
    for start in range(0,len(rows),16):
        group=rows[start:start+16];missing=[]
        with tempfile.TemporaryDirectory(dir='/workspace/scratch') as tmp:
            for i,row in enumerate(group):
                name=prefix+row['path'];local=manifest if row['path']=='SHA256SUMS' else directory/'payload'/row['path']
                if name in remote:
                    assert remote[name].size==row['bytes']
                    dest=Path(tmp)/str(i);api.download_bucket_files(bucket,files=[(name,dest)],raise_on_missing_files=True);assert digest(dest)==row['sha256']
                else:missing.append((local,name))
            if missing:api.batch_bucket_files(bucket,add=missing)
        print('Upload inventory',min(start+16,len(rows)),'/',len(rows),flush=True)
    inventory={x.path:x for x in api.list_bucket_tree(bucket,prefix=prefix,recursive=True) if x.type=='file'}
    assert all(prefix+r['path'] in inventory and inventory[prefix+r['path']].size==r['bytes'] for r in rows)
    restore=directory/'restoration-test';restore.mkdir(exist_ok=True)
    for start in range(0,len(rows),16):
        group=rows[start:start+16];files=[]
        for row in group:
            p=restore/row['path'];p.parent.mkdir(parents=True,exist_ok=True);files.append((prefix+row['path'],p))
        api.download_bucket_files(bucket,files=files,raise_on_missing_files=True)
        for row in group:assert digest(restore/row['path'])==row['sha256']
        print('Restored SHA-verified',min(start+16,len(rows)),'/',len(rows),flush=True)
    complete=dict(bucket=bucket,prefix=prefix,stage_label=prefix.split('-')[1],manifest_sha256=plan['manifest_sha256'],files=len(rows),bytes=sum(r['bytes'] for r in rows),roundtrip_verified=True,restoration_test=str(restore),source_commit=plan['source_commit'])
    atomic_text(directory/'COMPLETE.txt',json.dumps(complete,indent=2)+'\n');api.batch_bucket_files(bucket,add=[(directory/'COMPLETE.txt',prefix+'COMPLETE.txt')])
    atomic_text(R/'snapshot_verified.txt',json.dumps(complete,indent=2)+'\n');print(json.dumps(complete))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['audit','stage','transfer']);p.add_argument('argument',nargs='?',default='phase0');a=p.parse_args()
    try:
        audit() if a.mode=='audit' else stage(a.argument) if a.mode=='stage' else transfer(a.argument)
    except Exception as e:
        status=getattr(getattr(e,'response',None),'status_code',None)
        raise RuntimeError(f'Preservation failed: {type(e).__name__}; HTTP status {status}. Details withheld to avoid signed URL exposure.') from None
