"""Restore the versioned predictive snapshot; verify pinned manifest and all bytes."""
import argparse,hashlib,json,os
from pathlib import Path
from huggingface_hub import HfApi


def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main(out):
    info=json.loads(Path('results/predictive_backup.txt').read_text())
    if not info.get('roundtrip_verified'):
        raise SystemExit('Predictive snapshot is incomplete; use preserved local cache until backup is authorized and verified.')
    api=HfApi(token=os.environ['HF_TOKEN']);bucket=info['bucket'];prefix=info['prefix']
    assert api.bucket_info(bucket).private
    root=out.resolve();root.mkdir(parents=True,exist_ok=True)
    manifest=root/'SHA256SUMS'
    if not manifest.exists():api.download_bucket_files(bucket,files=[(prefix+'SHA256SUMS',manifest)],raise_on_missing_files=True)
    assert digest(manifest)==info['manifest_sha256']
    index={name:sha for sha,name in (s.split('  ',1) for s in manifest.read_text().splitlines())}
    for name,sha in index.items():
        p=root/name;assert p.resolve().is_relative_to(root) and not p.is_symlink()
        p.parent.mkdir(parents=True,exist_ok=True)
        if p.exists():assert digest(p)==sha;continue
        temp=p.with_suffix(p.suffix+'.part');assert not temp.exists()
        api.download_bucket_files(bucket,files=[(prefix+name,temp)],raise_on_missing_files=True)
        assert digest(temp)==sha;temp.rename(p)
    print('SHA-256 verified',len(index)+1,'files at',root)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=Path('cache/recovered-predictive'));args=parser.parse_args();main(args.out)
