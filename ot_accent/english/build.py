"""The exam texts as pages: every NN_name.md here becomes pdf/NN_name.pdf.

    python english/build.py            # PDF
    python english/build.py --docx     # also docx/NN_name.docx, for a teacher who comments in Word

Numbers follow the rule of the paper: a text never contains a typed result. It uses the
placeholders of paper/paper.md, filled here from paper/numbers.yaml; a value that does not
exist yet is printed as [TBD: key].
"""
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent / "paper"
PANDOC = ["pandoc", "--from", "markdown", "--pdf-engine", "xelatex", "-V", "fontsize=12pt",
          "-V", "geometry:margin=2.5cm", "-V", "linestretch=1.1", "-V", "colorlinks=true",
          "--resource-path", f"{HERE}:{PAPER}"]                     # default fonts: builds wherever TeX is installed


def main():
    spec = importlib.util.spec_from_file_location("paper_build", PAPER / "build.py")
    paper_build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(paper_build)
    numbers_file = PAPER / "numbers.yaml"
    numbers = (yaml.safe_load(numbers_file.read_text()) or {}) if numbers_file.exists() else {}
    for sub in ["pdf"] + (["docx"] if "--docx" in sys.argv else []):
        (HERE / sub).mkdir(exist_ok=True)
    for source in sorted(HERE.glob("[0-9][0-9]_*.md")):
        text, missing = paper_build.fill(source.read_text(), numbers, PAPER / "tables")
        with tempfile.NamedTemporaryFile("w", suffix=".md", dir=HERE, delete=True) as tmp:
            tmp.write(text)
            tmp.flush()
            subprocess.run(PANDOC + [tmp.name, "-o", str(HERE / "pdf" / f"{source.stem}.pdf")], check=True)
            if "--docx" in sys.argv:
                subprocess.run(["pandoc", tmp.name, "-o", str(HERE / "docx" / f"{source.stem}.docx"),
                                "--resource-path", f"{HERE}:{PAPER}"], check=True)
        print(f"{source.name} -> pdf/{source.stem}.pdf" + (f"   ({len(missing)} values not measured yet)" if missing else ""))


if __name__ == "__main__":
    main()
