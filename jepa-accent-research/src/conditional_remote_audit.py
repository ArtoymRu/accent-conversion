"""Read-only inspection of prior HF snapshots; no writes or new destinations."""
import hashlib,json,os,tempfile
from pathlib import Path
import pandas as pd
from huggingface_hub import HfApi
from .conditional_data import R


def main():
    api=HfApi(token=os.environ['HF_TOKEN']);bucket='ArtemRu/jepa-accent-artifacts';assert api.bucket_info(bucket).private
    rows=[];counts={}
    for prefix in ['JEPA-f440cf3/','PREDICTIVE-01ba54851e83/']:
        items=[x for x in api.list_bucket_tree(bucket,prefix=prefix,recursive=True) if x.type=='file']
        counts[prefix]=len(items)
        rows.extend(dict(prefix=prefix,path=x.path,bytes=x.size) for x in items)
    with tempfile.TemporaryDirectory(dir='/workspace/scratch') as temporary:
        p=Path(temporary)/'SHA256SUMS';api.download_bucket_files(bucket,files=[('JEPA-f440cf3/SHA256SUMS',p)],raise_on_missing_files=True)
        digest=hashlib.sha256(p.read_bytes()).hexdigest();assert digest=='b7074b8f1b3659663ce2d87248fffc3469a2190b62ece8e86bf8d29bd4364dcb'
    pd.DataFrame(rows).to_csv(R/'remote_inventory.csv',index=False)
    info=dict(bucket_private=True,files_by_prefix=counts,older_manifest_sha256=digest,older_manifest_verified=True,writes_performed=False,new_destinations_requested=False)
    (R/'remote_audit.txt').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps(info))


if __name__=='__main__':
    try:main()
    except Exception as e:raise RuntimeError('Read-only snapshot audit failed: '+type(e).__name__+'; signed URLs withheld') from None
