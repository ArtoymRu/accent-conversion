"""The exam texts as pages: every NN_name.md here becomes tex/NN_name.tex and pdf/NN_name.pdf.

    python english/build.py            # LaTeX source and PDF
    python english/build.py --docx     # also docx/NN_name.docx, for a teacher who comments in Word

Format: the course's recommended one (format.yaml): Times 12, double spacing, indented
paragraphs, standard margins, numbered pages. A file can override it in its own front matter.

Numbers follow the rule of the paper: a text never contains a typed result. It uses the
placeholders of paper/paper.md, filled here from paper/numbers.yaml; a value that does not
exist yet is printed as [TBD: key].
"""
import importlib.util
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent / "paper"
TIMES = ["Times New Roman", "TeX Gyre Termes", "Liberation Serif"]      # the first one installed is used


def installed_font():
    listed = subprocess.run(["fc-list", ":", "family"], capture_output=True, text=True).stdout
    return next((f for f in TIMES if f in listed), None)


def main():
    spec = importlib.util.spec_from_file_location("paper_build", PAPER / "build.py")
    paper_build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(paper_build)
    numbers_file = PAPER / "numbers.yaml"
    numbers = (yaml.safe_load(numbers_file.read_text()) or {}) if numbers_file.exists() else {}
    docx = "--docx" in sys.argv
    for sub in ["tex", "pdf"] + (["docx"] if docx else []):
        (HERE / sub).mkdir(exist_ok=True)
    font = installed_font()
    pandoc = ["pandoc", "--from", "markdown", "--metadata-file", str(HERE / "format.yaml")]
    pandoc += ["-V", f"mainfont={font}"] if font else []
    if font != TIMES[0]:
        print(f"Times New Roman is not installed here; using {font or 'the default font'}")
    for source in sorted(HERE.glob("[0-9][0-9]_*.md")):
        text, missing = paper_build.fill(source.read_text(), numbers, PAPER / "tables")
        tex = HERE / "tex" / f"{source.stem}.tex"
        with tempfile.TemporaryDirectory() as tmp:
            filled = Path(tmp) / source.name
            filled.write_text(text)
            subprocess.run(pandoc + ["--standalone", "--to", "latex", str(filled), "-o", str(tex)], check=True)
            for _ in range(2):                                           # twice, for references
                subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={tmp}",
                                tex.name], cwd=tex.parent, check=True, capture_output=True)
            shutil.copy(Path(tmp) / f"{source.stem}.pdf", HERE / "pdf" / f"{source.stem}.pdf")
            if docx:
                subprocess.run(["pandoc", str(filled), "-o", str(HERE / "docx" / f"{source.stem}.docx"),
                                "--resource-path", f"{HERE}:{PAPER}"], check=True)
        print(f"{source.name} -> tex/{tex.name}, pdf/{source.stem}.pdf"
              + (f"   ({len(missing)} values not measured yet)" if missing else ""))


if __name__ == "__main__":
    main()
