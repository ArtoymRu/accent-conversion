import hashlib, os, time, datetime
from pathlib import Path
from huggingface_hub import HfApi

start = time.monotonic()
print(datetime.datetime.now(datetime.timezone.utc))
api = HfApi(token=os.environ["HF_TOKEN"])
bucket = "ArtemRu/jepa-accent-artifacts"
try:
    assert api.bucket_info(bucket).private
    print("Bucket private verified")
    files = [
        x for x in api.list_bucket_tree(bucket, recursive=True) if x.type == "file"
    ]
    from collections import Counter

    print(Counter(x.path.split("/")[0] for x in files))
    for x in files:
        if x.path.endswith(("/SHA256SUMS", "/COMPLETE")):
            print(x.path, x.size)
    p = Path("cache/invariance/JEPA-f440cf3/SHA256SUMS")
    p.parent.mkdir(parents=True, exist_ok=True)
    api.download_bucket_files(
        bucket, files=[("JEPA-f440cf3/SHA256SUMS", p)], raise_on_missing_files=True
    )
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest == "b7074b8f1b3659663ce2d87248fffc3469a2190b62ece8e86bf8d29bd4364dcb"
    print("Pinned JEPA manifest matched", digest)
except Exception as e:
    print(type(e).__name__, getattr(getattr(e, "response", None), "status_code", None))
    raise SystemExit(1) from None
finally:
    print("elapsed_s", time.monotonic() - start)
