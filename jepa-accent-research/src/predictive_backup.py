"""Versioned private feature backup with complete download/hash verification."""
import hashlib,json,os,subprocess,sys,tempfile
from pathlib import Path
from huggingface_hub import HfApi
import pandas as pd

BUCKET='ArtemRu/jepa-accent-artifacts'


def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    api=HfApi(token=os.environ['HF_TOKEN'])
    assert api.bucket_info(BUCKET).private
    source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    prefix='PREDICTIVE-'+source[:12]+'/'
    assert not list(api.list_bucket_tree(BUCKET,prefix=prefix,recursive=True)), 'Use a fresh committed version; never overwrite'
    paths=sorted(Path('cache/tlp04').glob('*.npz'))+sorted(Path('cache/tlp05').glob('*.npz'))+sorted(Path('cache/tlp06').glob('*.npz'))
    assert len(paths)==376
    paths+= [Path(p) for p in ['configs/tlp04.json','configs/tlp05.lock','research/TLP03.md','research/TLP04.md','research/TLP05.md','research/TLP06.md','research/TLP04_RADIUS.md','results/tlp04/manifest.csv','results/tlp05/manifest.csv','SOURCES.md']]
    paths+=sorted(Path('src').glob('*intervention.py'))+[Path('src/external_validation.py'),Path('src/mask_seeding.py'),Path('src/decoder_radius.py')]
    root=Path('cache/predictive-backup');root.mkdir(exist_ok=True)
    rows=[dict(path=str(p),bytes=p.stat().st_size,sha256=digest(p)) for p in paths]
    manifest=root/'SHA256SUMS';manifest.write_text(''.join(r['sha256']+'  '+r['path']+'\n' for r in rows))
    for i in range(0,len(paths),32):
        api.batch_bucket_files(BUCKET,add=[(p,prefix+str(p)) for p in paths[i:i+32]])
    api.batch_bucket_files(BUCKET,add=[(manifest,prefix+'SHA256SUMS')])
    # Verify bytes after a separate download of every uploaded artifact.
    for i in range(0,len(paths),32):
        with tempfile.TemporaryDirectory(dir='/workspace/scratch') as temporary:
            group=paths[i:i+32]
            files=[(prefix+str(p),Path(temporary)/str(j)) for j,p in enumerate(group)]
            api.download_bucket_files(BUCKET,files=files,raise_on_missing_files=True)
            for (remote,local),p in zip(files,group):assert digest(local)==digest(p)
    with tempfile.TemporaryDirectory(dir='/workspace/scratch') as temporary:
        dest=Path(temporary)/'SHA256SUMS';api.download_bucket_files(BUCKET,files=[(prefix+'SHA256SUMS',dest)],raise_on_missing_files=True);assert digest(dest)==digest(manifest)
    pd.DataFrame(rows).to_csv('results/predictive_backup_files.csv',index=False)
    info=dict(bucket=BUCKET,prefix=prefix,manifest_sha256=digest(manifest),files=len(rows)+1,bytes=sum(r['bytes'] for r in rows)+manifest.stat().st_size,roundtrip_verified=True,source_commit=source)
    Path('results/predictive_backup.txt').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info))


if __name__=='__main__':
    try:main()
    except Exception as exc:
        status=getattr(getattr(exc,'response',None),'status_code',None)
        raise RuntimeError(f'Backup failed: {type(exc).__name__}; HTTP status={status}. No error URL or credential printed.') from None
