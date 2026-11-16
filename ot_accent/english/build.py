"""The exam texts as pages: every NN_name.md here becomes tex/NN_name.tex and pdf/NN_name.pdf.

    python english/build.py            # LaTeX source and PDF
    python english/build.py --docx     # also docx/NN_name.docx, for a teacher who comments in Word

Format: the course's recommended one (format.yaml): Times 12, double spacing, indented
paragraphs, standard margins, numbered pages. A file can override it in its own front matter.

Numbers follow the rule of the paper: a text never contains a typed result. It uses the
placeholders of paper/paper.md, filled here from paper/numbers.yaml. Until a value exists:
    {{key}} or {{key|.2f}}       in running text      prints a blank  _____
    {{cell:key|.2f}}             in a table           leaves the cell empty
    {{cellci:key|+.3f}}          in a table           mean [low, high] of a bootstrap, or empty
    {{cellrange:key|.2f}}        in a table           "low to high" from key_lo/key_hi or key_min/key_max
    {{figure:name|what it shows}}                     the figure paper/figures/name.png, or a framed
                                                      box that says what the figure will show
    [a sentence]{.expected}      an expected result, not yet measured: coloured italics
"""
import importlib.util
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent / "paper"
TIMES = ["Times New Roman", "TeX Gyre Termes", "Liberation Serif"]      # the first one installed is used


BLANK = r"\_\_\_\_\_"


def prepare(text, numbers):
    """Figures and table cells: the real thing when it exists, an honest empty place when it does not."""
    def figure(m):
        name, note = m.group(1), (m.group(2) or "").strip()
        if (PAPER / "figures" / f"{name}.png").exists():
            return f"\\begin{{center}}\\includegraphics[width=\\linewidth]{{figures/{name}.png}}\\end{{center}}"
        return ("\\begin{center}\\fbox{\\parbox[c][4.2cm][c]{0.92\\linewidth}{\\centering\\singlespacing\\small "
                f"\\textsc{{placeholder for a figure}}\\\\[6pt] {note}}}}}\\end{{center}}")

    def cell(m):
        kind, key, fmt = m.group(1), m.group(2).strip(), m.group(3) or ".3g"
        value = numbers.get(key)
        if value is None:
            return ""
        if kind == "cellci" and numbers.get(key + ".lo") is not None:
            return f"{value:{fmt}} [{numbers[key + '.lo']:{fmt}}, {numbers[key + '.hi']:{fmt}}]"
        return format(value, fmt)

    def cell_range(m):                                  # key_lo, key_hi  or  key_min, key_max
        key, fmt = m.group(1).strip(), m.group(2) or ".3g"
        for a, b in (("_lo", "_hi"), ("_min", "_max")):
            if numbers.get(key + a) is not None and numbers.get(key + b) is not None:
                return f"{numbers[key + a]:{fmt}} to {numbers[key + b]:{fmt}}"
        return ""

    text = re.sub(r"\{\{figure:([\w-]+)(?:\|([^}]*))?\}\}", figure, text)
    text = re.sub(r"\{\{cellrange:([^}|]+)(?:\|([^}]+))?\}\}", cell_range, text)
    return re.sub(r"\{\{(cell|cellci):([^}|]+)(?:\|([^}]+))?\}\}", cell, text)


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
    pandoc = ["pandoc", "--from", "markdown", "--metadata-file", str(HERE / "format.yaml"),
              "--lua-filter", str(HERE / "expected.lua")]
    pandoc += ["-V", f"mainfont={font}"] if font else []
    if font != TIMES[0]:
        print(f"Times New Roman is not installed here; using {font or 'the default font'}")
    for source in sorted(HERE.glob("[0-9][0-9]_*.md")):
        text, missing = paper_build.fill(prepare(source.read_text(), numbers), numbers, PAPER / "tables")
        text = re.sub(r"\*\*\[TBD: [^\]]+\]\*\*", lambda m: BLANK, text)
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
                                "--lua-filter", str(HERE / "expected.lua"), "--resource-path", f"{HERE}:{PAPER}"],
                               check=True)
        print(f"{source.name} -> tex/{tex.name}, pdf/{source.stem}.pdf"
              + (f"   ({len(missing)} values not measured yet)" if missing else ""))


if __name__ == "__main__":
    main()
