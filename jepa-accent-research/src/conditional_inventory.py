"""Machine-readable dependencies and content hashes, without private tensors in Git."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .conditional_data import R,K,sha


def main():
    rows=[]
    for folder in ['cache/tlp04','cache/tlp05','cache/tlp06','cache/tlp07/features','cache/tlp07/heads','cache/tlp07/predictions']:
        for p in sorted(Path(folder).glob('*')):
            if p.suffix not in ['.npz','.pt']:continue
            info=dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size,private=True,experiment='TLP-07' if 'tlp07' in folder else Path(folder).name.upper().replace('TLP','TLP-'))
            dependency={}
            if p.suffix=='.pt':
                z=torch.load(p,weights_only=True);dependency={k:z[k] for k in ['method','seed','epoch','complete','config_sha256','fit_cache_index_sha256','frozen_decoder_sha256']}
            elif 'tlp07/features' in folder:
                with np.load(p) as z:dependency=dict(contract=str(z['contract']),audio_sha256=str(z['input_sha256']),horizon=int(len(z['target'])),dataset_revision='b7261545bc4e4a02910e9c85c659eb866e00db7a',checkpoint_revision='11d06c8e2193c390d4cbef888a56383c12796036')
            elif 'tlp07/predictions' in folder:
                with np.load(p) as z:dependency=dict(contract=str(z['contract']),examples=len(z['prediction']),head_reference=p.stem)
            else:dependency=dict(restore_reference='results/predictive_backup.txt',original_verified_snapshot='JEPA-f440cf3/')
            info['dependencies']=json.dumps(dependency,sort_keys=True);rows.append(info)
    for p in [Path('configs/tlp07.json'),Path('configs/tlp07_training.json'),R/'manifest.csv',R/'environment.txt',Path('research/TLP07_AMENDMENT.md')]:
        rows.append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size,private=False,experiment='TLP-07',dependencies='[]'))
    pd.DataFrame(rows).to_csv(R/'artifact_inventory.csv',index=False)
    print(pd.DataFrame(rows).groupby(['experiment','private']).agg(files=('path','size'),bytes=('bytes','sum')).to_string())


if __name__=='__main__':main()
