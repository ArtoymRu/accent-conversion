"""Retrieve each speaker's original forced tier by range, checking ZIP member CRCs."""
from pathlib import Path
import io
import zipfile
import requests

REV = "cc02fd37197966e5de11ad737f7affd577c61992"
REPO = "chikingsley/l2-arctic-release-v5.0"


class RemoteZip(io.RawIOBase):
    def __init__(self, speaker, size):
        self.url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{speaker}.zip"
        self.size = size
        self.pos = 0
        self.start = -1
        self.block = b""

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = [0, self.pos, self.size][whence] + offset
        return self.pos

    def read(self, n=-1):
        end = self.size if n < 0 else min(self.pos+n, self.size)
        if not (self.start <= self.pos and end <= self.start + len(self.block)):
            begin = max(0, self.pos-1024*1024) if end == self.size else self.pos
            stop = min(self.size, max(end, begin+2**21))
            for attempt in range(3):
                try:
                    r = requests.get(self.url, headers={"Range": f"bytes={begin}-{stop-1}"}, timeout=60)
                    assert r.status_code == 206 and len(r.content) == stop-begin
                    self.start, self.block = begin, r.content
                    break
                except (AssertionError, requests.RequestException):
                    if attempt == 2:
                        raise OSError("archive range unavailable") from None
        piece = self.block[self.pos-self.start:end-self.start]
        self.pos = end
        return piece


if __name__ == "__main__":
    info = requests.get(f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}?blobs=true",timeout=60).json()
    assert info["sha"] == REV
    for s in "ASI RRBI TNI BWC LXC TXHC SVBI NCC".split():
        meta = next(m for m in info["siblings"] if m["rfilename"] == s+".zip")
        folder = Path("private/forced")/s
        folder.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(RemoteZip(s, meta["size"])) as z:
            files = sorted([f for f in z.infolist() if "/textgrid/arctic_" in f.filename.lower()
                            and f.filename.lower().endswith(".textgrid")], key=lambda f:f.header_offset)
            print(s, meta["lfs"]["sha256"], len(files), files[0].filename, flush=True)
            for f in files:
                if Path(f.filename).stem <= "arctic_a0150":
                    (folder/Path(f.filename).name).write_bytes(z.read(f))
