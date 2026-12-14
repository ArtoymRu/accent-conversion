"""Update one level-two journal section without dropping subsequent entries."""

from pathlib import Path
import re


def update(path: Path, entry: str):
    text = path.read_text()
    marker = entry.splitlines()[0]
    assert marker.startswith("## ")
    pattern = r"(?ms)^" + re.escape(marker) + r"\n.*?(?=^## |\Z)"
    new, count = re.subn(pattern, lambda _: entry.rstrip() + "\n\n", text)
    if count > 1:
        raise ValueError(marker)
    if not count:
        new = text.rstrip() + "\n\n" + entry
    temp = path.with_suffix(".tmp")
    temp.write_text(new.rstrip() + "\n")
    temp.replace(path)
