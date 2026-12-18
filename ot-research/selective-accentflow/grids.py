"""Stage the original aligned tiers via the same pinned mirror as b926798."""
from pathlib import Path
import zipfile
import requests
from alignments import REV, REPO, RemoteZip
from panel import C, P

info=requests.get(f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}?blobs=true",timeout=60).json()
assert info["sha"]==REV
for speaker in sorted(sum(C["fit"].values(),[])+list(C["held"].values())):
    meta=next(m for m in info["siblings"] if m["rfilename"]==speaker+".zip")
    dest=P/"forced"/speaker
    cache=Path("../phoneme-ot")/dest
    if not dest.exists() and cache.is_dir():
        dest.symlink_to(cache.resolve(),target_is_directory=True)
    if not dest.is_symlink():
        dest.mkdir(exist_ok=True,parents=True)
        with zipfile.ZipFile(RemoteZip(speaker,meta["size"])) as z:
            for f in sorted(z.infolist(),key=lambda f:f.header_offset):
                path=Path(f.filename)
                if ("/textgrid/arctic_" in f.filename.lower() and path.suffix.lower()==".textgrid"
                        and path.stem<="arctic_a0150"):
                    (dest/path.name).write_bytes(z.read(f))
    print(speaker,meta["lfs"]["sha256"],len(list(dest.glob("*.TextGrid"))))
