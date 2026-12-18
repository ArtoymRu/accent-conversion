"""Fetch only fixed public assets. Never log redirects or credentials."""
import hashlib
import json
from pathlib import Path
import time

import requests


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    lock = Path("inputs.sha256")
    pinned = dict(line.split()[::-1] for line in lock.read_text().splitlines()) if lock.exists() else {}
    rows = []
    for group, (repo, sha, files) in json.loads(Path("sources.json").read_text()).items():
        for name in files:
            dest = Path("private") / group / Path(name).name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                for attempt in range(3):
                    try:
                        with requests.get(f"https://huggingface.co/{repo}/resolve/{sha}/{name}",
                                          stream=True, timeout=90) as res:
                            res.raise_for_status()
                            temp = dest.with_suffix(".part")
                            with temp.open("wb") as out:
                                for block in res.iter_content(2**20):
                                    out.write(block)
                            if temp.stat().st_size != int(res.headers.get("content-length", temp.stat().st_size)):
                                raise OSError("short download")
                            temp.replace(dest)
                        break
                    except (requests.RequestException, OSError):
                        if attempt == 2:
                            raise RuntimeError(f"download failed for {dest}") from None
                        time.sleep(2)
            sha256 = digest(dest)
            if pinned and sha256 != pinned[str(dest)]:
                raise ValueError(f"bad digest for {dest}")
            rows.append(f"{sha256}  {dest}\n")
            print(dest, dest.stat().st_size, sha256, flush=True)
    if not lock.exists():
        lock.write_text("".join(rows))


if __name__ == "__main__":
    main()
