"""Restore only a completed, SHA-pinned conditional snapshot into a fresh directory."""
import argparse,hashlib,json,os,uuid
from pathlib import Path
from huggingface_hub import HfApi


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main(descriptor,output):
    if not descriptor.exists():raise SystemExit('No remotely verified conditional snapshot yet. Preserve the local cache/staged payload; transfer authorization is pending.')
    info=json.loads(descriptor.read_text());assert info['roundtrip_verified']
    api=HfApi(token=os.environ['HF_TOKEN']);bucket=info['bucket'];prefix=info['prefix'];assert api.bucket_info(bucket).private
    root=output.resolve();root.mkdir(parents=True,exist_ok=True)
    marker=root/'COMPLETE.txt'
    if not marker.exists():api.download_bucket_files(bucket,files=[(prefix+'COMPLETE.txt',marker)],raise_on_missing_files=True)
    complete=json.loads(marker.read_text());assert complete['manifest_sha256']==info['manifest_sha256'] and complete['roundtrip_verified']
    manifest=root/'SHA256SUMS'
    if not manifest.exists():api.download_bucket_files(bucket,files=[(prefix+'SHA256SUMS',manifest)],raise_on_missing_files=True)
    assert digest(manifest)==info['manifest_sha256']
    index={name:sha for sha,name in (line.split('  ',1) for line in manifest.read_text().splitlines())}
    assert len(index)+1==info['files']
    pending=[]
    for name,sha in index.items():
        path=root/name;assert path.resolve().is_relative_to(root) and not path.is_symlink()
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():assert digest(path)==sha;continue
        temp=path.with_name(path.name+'.part-'+uuid.uuid4().hex);pending.append((prefix+name,temp,path,sha))
    for i in range(0,len(pending),16):
        group=pending[i:i+16];api.download_bucket_files(bucket,files=[(remote,temp) for remote,temp,p,sha in group],raise_on_missing_files=True)
        for remote,temp,path,sha in group:assert digest(temp)==sha;temp.rename(path)
        print('SHA-verified restored files',min(i+16,len(pending)),'of',len(pending),flush=True)
    print('Complete restoration verified:',len(index)+1,'files at',root)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--snapshot',type=Path,default=Path('results/tlp07/snapshot_verified.txt'));parser.add_argument('--out',type=Path,default=Path('cache/restored-conditional'));args=parser.parse_args()
    try:main(args.snapshot,args.out)
    except Exception as e:raise RuntimeError('Conditional restore failed: '+type(e).__name__+'; signed URLs and credentials withheld') from None
