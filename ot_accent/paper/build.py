"""Fill the draft with the numbers and tables that the experiments produced.

    python paper/build.py            # writes paper/build/paper.md and lists what is still missing
    python paper/build.py --strict   # exits with an error if anything is missing

Placeholders in paper/paper.md:
    {{key}}            a number from paper/numbers.yaml, three significant figures
    {{key|.1f}}        the same with a Python format
    {{table:name}}     the file paper/tables/name.md
A placeholder whose value does not exist yet becomes  **[TBD: key]**  in the output.
Passages marked  **[TO WRITE ...]**  in the draft are counted as well.
The draft itself is never modified, and no number is ever typed into it by hand.
"""
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).parent


def fill(text, numbers, tables_dir):
    """Returns (filled text, sorted list of missing keys)."""
    missing = set()

    def sub(match):
        key, fmt = match.group(1).strip(), match.group(2)
        if key.startswith("table:"):
            path = tables_dir / f"{key[6:]}.md"
            if path.exists():
                return path.read_text().strip()
        elif numbers.get(key) is not None:
            value = numbers[key]
            return format(value, fmt) if fmt else (f"{value:.3g}" if isinstance(value, float) else str(value))
        missing.add(key)
        return f"**[TBD: {key}]**"

    return re.sub(r"\{\{([^}|]+)(?:\|([^}]+))?\}\}", sub, text), sorted(missing)


def main():
    numbers_file = HERE / "numbers.yaml"
    numbers = (yaml.safe_load(numbers_file.read_text()) or {}) if numbers_file.exists() else {}
    text, missing = fill((HERE / "paper.md").read_text(), numbers, HERE / "tables")
    (HERE / "build").mkdir(exist_ok=True)
    (HERE / "build" / "paper.md").write_text(text)
    to_write = text.count("**[TO WRITE")
    print(f"wrote {HERE / 'build' / 'paper.md'}: {len(missing)} numbers or tables missing, "
          f"{to_write} passages still to write")
    for key in missing:
        print("  ", key)
    if (missing or to_write) and "--strict" in sys.argv:
        sys.exit(1)


if __name__ == "__main__":
    main()
