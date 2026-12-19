"""Fetch pinned models into a local cache. Reject truncated files before torch loads them."""
import os,hashlib,concurrent.futures
from pathlib import Path
import requests

ROOT=Path(os.environ.get('SPARC_ASSETS','private/weights'))
SOURCES=[
 ('sparc','cheoljun95/Speech-Articulatory-Coding','2e6a07d4b35022d4366a2896a6293fe16aaed78a',
  ['model_english_1500k.yaml','model_english_1500k.ckpt','README.md']),
 ('wavlm','microsoft/wavlm-large','c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c',
  ['config.json','pytorch_model.bin','README.md'])]
EXPECTED={'model_english_1500k.ckpt':'8ba0900d6acf9827da01cc702000880543d62563bf14fc20404e6a1292d726cf',
          'pytorch_model.bin':'fdee460e529396ddb2f8c8e8ce0ad74cfb747b726bc6f612e666c7c1e1963c9d'}

def fetch(folder,repo,rev,files):
    target=ROOT/folder
    target.mkdir(exist_ok=True,parents=True)
    for filename in files:
        path=target/filename
        if not path.exists():
            url=f'https://huggingface.co/{repo}/resolve/{rev}/{filename}'
            with requests.get(url,stream=True,timeout=120) as r:
                if r.status_code!=200: raise IOError(f'{filename} status {r.status_code}')
                with path.with_suffix('.partial').open('wb') as fp:
                    for block in r.iter_content(2**20):
                        fp.write(block)
            path.with_suffix('.partial').replace(path)
        with path.open('rb') as fp:
            digest=hashlib.file_digest(fp,'sha256').hexdigest()
        if filename in EXPECTED: assert digest==EXPECTED[filename]
        print(digest,folder+'/'+filename,flush=True)

if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda args:fetch(*args),SOURCES))
