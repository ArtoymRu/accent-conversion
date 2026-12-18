"""Read verified cached public assets, downloading only missing inputs."""
import hashlib
import json
from pathlib import Path

import requests


def main():
    prior = Path("../xtts-validation")
    sources = json.loads((prior/"sources.json").read_text())
    pinned = {path: h for h,path in (line.split() for line in (prior/"inputs.sha256").read_text().splitlines())}
    for name in ("data","accent","speaker","mos","asr"):
        repo, rev, files = sources[name]
        dest = Path("private")/name
        cache = prior/dest
        if not dest.exists() and cache.is_dir() and all((cache/Path(f).name).is_file() for f in files):
            dest.symlink_to(Path("..")/cache, target_is_directory=True)
        dest.mkdir(parents=True,exist_ok=True)
        for file in files:
            path=dest/Path(file).name
            if not path.exists():
                if dest.is_symlink():
                    raise RuntimeError("Incomplete upstream cache")
                with requests.get(f"https://huggingface.co/{repo}/resolve/{rev}/{file}",stream=True,timeout=90) as res:
                    if not res.ok:
                        raise OSError(f"Missing {path}")
                    with path.open("wb") as out:
                        for block in res.iter_content(2**20):
                            out.write(block)
            with path.open("rb") as stream:
                value=hashlib.file_digest(stream,"sha256").hexdigest()
            if value!=pinned[str(path)]:
                raise ValueError(f"Wrong digest for {path}")
            print(value,path)


if __name__=="__main__":
    main()
