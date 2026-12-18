"""Validate decoded local artifacts against the published checksums and table keys."""
from base64 import b64decode
import hashlib
from html.parser import HTMLParser

import numpy as np
import soundfile as sf

from common import C, P, read
from fetch import digest


class Gallery(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hashes = []

    def handle_starttag(self, tag, attrs):
        if tag == "audio":
            source = dict(attrs)["src"]
            prefix, payload = source.split(",", 1)
            assert prefix == "data:audio/wav;base64"
            self.hashes.append(hashlib.sha256(b64decode(payload, validate=True)).hexdigest())


def main():
    rows = read("audio.csv")
    for r in rows:
        p = P / "audio" / (r["id"]+".wav")
        assert digest(p) == r["wav_sha256"]
        y, sr = sf.read(p)
        assert y.ndim == 1 and sr == C["sample_rate"]
        assert len(y) / sr == float(r["seconds"])
        assert abs(np.sqrt(np.mean(y**2)) - float(r["rms"])) < 1e-4
    gallery = Gallery()
    gallery.feed((P/"gallery.html").read_text())
    assert gallery.hashes == [r["wav_sha256"] for r in rows if r["text_id"] == "0"]
    print("Verified", len(rows), "PCM files and", len(gallery.hashes), "embedded examples")
    for k in ("seconds","rms","peak","clipped"):
        v = [float(r[k]) for r in rows]
        print(k, "range", min(v), max(v))
    print("Total seconds", sum(float(r["seconds"]) for r in rows))


if __name__ == "__main__":
    main()
