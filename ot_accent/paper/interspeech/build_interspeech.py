"""Typeset paper/paper.md in the official Interspeech 2027 template.

    python paper/interspeech/build_interspeech.py            # both versions
    python paper/interspeech/build_interspeech.py --review   # anonymous version only

Writes paper/interspeech/build/{review,named}/paper.tex and copies the PDFs to
paper/interspeech/paper_review.pdf (anonymous, for submission) and
paper/interspeech/paper_named.pdf (authors and affiliations shown, the
template's camera-ready mode).

Numbers come from paper/numbers.yaml through paper/build.py, as for the
markdown draft: nothing is typed here. A value that does not exist yet prints
as a small box "TBD"; a missing figure or table prints as a framed box with
its description; [TO WRITE ...] passages print in brackets. Do not submit a
PDF that still contains any of these.

Interspeech27.cls and IEEEtran.bst are the official 2027 kit (class dated
2026/08/30), taken from public copies on GitHub because the conference site
and Overleaf were not reachable from the build machine; two independent copies
were byte-identical (md5 of the class 64df7ff01aac659277cd83662cfa1925).
Before submitting, replace them with a fresh download from the Overleaf
template gallery and rebuild.
"""
import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).parent
PAPER = HERE.parent

AUTHORS = r"""
\author[affiliation={1,2}, correspondingauthor]{Artem}{Ostrovskii}
\author[affiliation={2}]{Arseniy}{Sheremet}
\author[affiliation={1}]{Alexey}{Karpov}
\address{
    $^1$ St. Petersburg Federal Research Center of the Russian Academy of Sciences (SPC RAS), St. Petersburg, Russia \\
    $^2$ ITMO University, St. Petersburg, Russia
}
\email{ostrovskii.a@iias.spb.su, karpov@iias.spb.su}
"""

PREAMBLE_EXTRA = r"""
\usepackage{booktabs}
\DeclareUnicodeCharacter{0394}{\ensuremath{\Delta}}
\DeclareUnicodeCharacter{03BB}{\ensuremath{\lambda}}
\DeclareUnicodeCharacter{03BA}{\ensuremath{\kappa}}
\DeclareUnicodeCharacter{2212}{\ensuremath{-}}
\DeclareUnicodeCharacter{00D7}{\ensuremath{\times}}
\DeclareUnicodeCharacter{2248}{\ensuremath{\approx}}
% \bstctlcite as defined in IEEEtran.cls (the IEEEtran.bst control entry in refs.bib prints repeated author lists)
\makeatletter
\def\bstctlcite{\@ifnextchar[{\@bstctlcite}{\@bstctlcite[@auxout]}}
\def\@bstctlcite[#1]#2{\@bsphack\@for\@citeb:=#2\do{\edef\@citeb{\expandafter\@iden\@citeb}%
  \if@filesw\immediate\write\csname #1\endcsname{\string\citation{\@citeb}}\fi}\@esphack}
\makeatother
\newcommand{\tbd}{\fbox{\scriptsize TBD}}
\newcommand{\towrite}[1]{\textbf{[#1]}}
\newcommand{\placeholderbox}[2]{\fbox{\parbox{\dimexpr#1-2\fboxsep-2\fboxrule}{\centering\footnotesize\itshape #2}}}
"""


def load_fill():
    spec = importlib.util.spec_from_file_location("paper_build", PAPER / "build.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.fill


def latex_escape(s):
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}")]:
        s = s.replace(a, b)
    return s


def md_inline_to_latex(s):
    out = subprocess.run(["pandoc", "--from", "markdown", "--to", "latex", "--wrap=none"],
                         input=s, capture_output=True, text=True, check=True).stdout.strip()
    return out


def cite(match):
    nums = []
    for part in match.group(1).split(","):
        part = part.strip()
        m = re.fullmatch(r"(\d+)\s*[–-]\s*(\d+)", part)
        nums += [str(n) for n in range(int(m.group(1)), int(m.group(2)) + 1)] if m else [part]
    return "\\cite{" + ",".join("r" + n for n in nums) + "}"


def float_block(kind, body, caption, wide=False):
    env = kind + ("*" if wide else "")
    cap = "\\caption{" + md_inline_to_latex(caption) + "}"
    parts = ["\\begin{" + env + "}[t]", "\\centering"]
    parts += [cap, body] if kind == "table" else [body, cap]
    parts.append("\\end{" + env + "}")
    return "\n```{=latex}\n" + "\n".join(parts) + "\n```\n"


def convert(text, review):
    # drop comments, title, author line and the reference list (the .bib replaces it)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    title = re.search(r"^# (.+)$", text, flags=re.M).group(1).strip()
    text = re.sub(r"^# .+$", "", text, count=1, flags=re.M)
    text = re.sub(r"^\*\*Authors\.\*\*.*$", "", text, flags=re.M)
    text = re.split(r"^## References\s*$", text, flags=re.M)[0]

    abstract = re.search(r"^## Abstract\s*$(.*?)^\*\*Index Terms:\*\*(.*?)$", text, flags=re.M | re.S)
    abstract_md, keywords = abstract.group(1).strip(), abstract.group(2).strip()
    text = text[:abstract.start()] + text[abstract.end():]

    ack = re.search(r"^## Acknowledgements\s*$(.*?)(?=^## )", text, flags=re.M | re.S)
    if ack and (review or not ack.group(1).strip()):
        text = text[:ack.start()] + text[ack.end():]

    # figures: image line followed by an italic caption paragraph
    def figure(m):
        path, wide, caption = m.group(1), bool(m.group(2)), m.group(3)
        pdf = (PAPER / path).with_suffix(".pdf")
        png = PAPER / path
        if pdf.exists() or png.exists():
            body = "\\includegraphics[width=\\linewidth]{" + str(pdf if pdf.exists() else png) + "}"
        else:
            body = "\\placeholderbox{\\linewidth}{Figure to come (" + latex_escape(png.name) + ")}"
        if wide:
            body = body.replace("\\linewidth", "\\textwidth")
        return float_block("figure", body, re.sub(r"^Figure \d+:\s*", "", caption), wide=wide)
    text = re.sub(r"^!\[[^\]]*\]\(([^)]+)\)(\{\.wide\})?\s*\n\s*\n\*(Figure \d+:.*?)\*\s*$", figure, text,
                  flags=re.M | re.S)

    # tables: placeholder or table, followed by an italic caption paragraph
    def table(m):
        name, caption = m.group(1), m.group(2)
        body = "\\placeholderbox{\\linewidth}{Table to come (" + latex_escape(name) + ")}"
        return float_block("table", body, re.sub(r"^Table \d+:\s*", "", caption))
    text = re.sub(r"^\*\*\[TBD: table:([^\]]+)\]\*\*\s*\n\s*\n\*(Table \d+:.*?)\*\s*$", table, text, flags=re.M | re.S)

    # markers
    text = re.sub(r"\*\*\[TBD: .+?\]\*\*", "`\\\\tbd{}`{=latex}", text)
    text = re.sub(r"\*\*\[(TO (?:WRITE|CONFIRM)[^\]]*)\]\*\*",
                  lambda m: "`\\towrite{" + latex_escape(m.group(1)) + "}`{=latex}", text)
    # numbered headings -> automatic numbering
    text = re.sub(r"^(#{2,4}) \d+(?:\.\d+)*\.? ", r"\1 ", text, flags=re.M)
    # citations [1], [6, 7], [8-10]
    cite_re = r"\[(\d+(?:\s*[–-]\s*\d+)?(?:\s*,\s*\d+(?:\s*[–-]\s*\d+)?)*)\](?!\()"
    text = re.sub(cite_re, lambda m: "`" + cite(m) + "`{=latex}", text)
    abstract_md = re.sub(cite_re, "", abstract_md)
    abstract_md = re.sub(r"\*\*\[TBD: .+?\]\*\*", "`\\\\tbd{}`{=latex}", abstract_md)
    abstract_md = re.sub(r"\*\*\[(TO (?:WRITE|CONFIRM)[^\]]*)\]\*\*",
                         lambda m: "`\\towrite{" + latex_escape(m.group(1)) + "}`{=latex}", abstract_md)

    body = subprocess.run(["pandoc", "--from", "markdown", "--to", "latex", "--shift-heading-level-by=-1",
                           "--wrap=preserve"], input=text, capture_output=True, text=True, check=True).stdout
    abstract_tex = md_inline_to_latex(abstract_md)
    return title, abstract_tex, abstract_md, keywords.rstrip("."), body


def document(title, abstract_tex, keywords, body, review):
    head = "\\documentclass{Interspeech27}" if review else "\\documentclass[cameraready]{Interspeech27}"
    return "\n".join([
        "% Generated by paper/interspeech/build_interspeech.py from paper/paper.md. Do not edit.",
        head, PREAMBLE_EXTRA,
        "\\title{" + title + "}",
        AUTHORS,
        "\\keywords{" + keywords + "}",
        "\\begin{document}", "\\bstctlcite{IEEEexample:BSTcontrol}", "\\maketitle",
        "\\begin{abstract}", abstract_tex, "\\end{abstract}",
        body,
        "\\bibliographystyle{IEEEtran}", "\\bibliography{refs}",
        "\\end{document}", ""])


def compile_pdf(tex, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in ("Interspeech27.cls", "IEEEtran.bst", "refs.bib"):
        shutil.copy(HERE / f, out_dir / f)
    (out_dir / "paper.tex").write_text(tex)
    run = lambda *cmd: subprocess.run(cmd, cwd=out_dir, capture_output=True, text=True)
    run("pdflatex", "-interaction=nonstopmode", "paper.tex")
    run("bibtex", "paper")
    run("pdflatex", "-interaction=nonstopmode", "paper.tex")
    r = run("pdflatex", "-interaction=nonstopmode", "paper.tex")
    errors = [l for l in (out_dir / "paper.log").read_text(errors="replace").splitlines() if l.startswith("!")]
    if errors or not (out_dir / "paper.pdf").exists():
        print("\n".join(errors[:20]) or r.stdout[-2000:])
        sys.exit(1)
    return out_dir / "paper.pdf"


def main():
    fill = load_fill()
    numbers = yaml.safe_load((PAPER / "numbers.yaml").read_text()) or {}
    filled, missing = fill((PAPER / "paper.md").read_text(), numbers, PAPER / "tables")
    versions = [("review", True)] + ([] if "--review" in sys.argv else [("named", False)])
    for name, review in versions:
        title, abstract_tex, abstract_md, keywords, body = convert(filled, review)
        pdf = compile_pdf(document(title, abstract_tex, keywords, body, review), HERE / "build" / name)
        shutil.copy(pdf, HERE / f"paper_{name}.pdf")
        pages = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
        pages = re.search(r"Pages:\s+(\d+)", pages).group(1)
        print(f"paper_{name}.pdf: {pages} pages")
    plain = re.sub(r"`[^`]*`\{=latex\}", "[TBD]", abstract_md)
    plain = re.sub(r"[*_]", "", plain)
    print(f"abstract: {len(plain)} characters before the numbers are filled (limit 1000); "
          f"non-ASCII: {sorted(set(c for c in plain if ord(c) > 127)) or 'none'}")
    print(f"{len(missing)} numbers or tables missing; {filled.count('[TO WRITE')} passages to write")


if __name__ == "__main__":
    main()
