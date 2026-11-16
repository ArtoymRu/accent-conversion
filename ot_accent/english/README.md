# english

Texts for the English candidate exam, written on the paper of this folder
([../paper/paper.md](../paper/paper.md)). The exam takes the article part by
part; each part is one markdown file here, with its LaTeX source in `tex/`
and its PDF in `pdf/`, both committed.

| # | Part | Plan | Text | Status |
|---|---|---|---|---|
| 1 | Outline | — | [01_outline.md](01_outline.md) · [tex](tex/01_outline.tex) · [PDF](pdf/01_outline.pdf) | drafted 16 Nov 2026 |
| 2 | Introduction | [plans/02_introduction.md](plans/02_introduction.md) | [02_introduction.md](02_introduction.md) · [tex](tex/02_introduction.tex) · [PDF](pdf/02_introduction.pdf) | drafted 16 Nov 2026; sources to check, result sentence missing |
| 3 | Literature review | [guides/literature_review.md](guides/literature_review.md) | matrix: [03_literature_matrix.md](03_literature_matrix.md) · [tex](tex/03_literature_matrix.tex) · [PDF](pdf/03_literature_matrix.pdf); text: [03_literature_review.md](03_literature_review.md) · [tex](tex/03_literature_review.tex) · [PDF](pdf/03_literature_review.pdf) | drafted 16 Nov 2026; quoted figures to confirm against the PDFs |
| 4 | Methods | [guides/methods.md](guides/methods.md) | [04_methods.md](04_methods.md) · [tex](tex/04_methods.tex) · [PDF](pdf/04_methods.pdf) | drafted 16 Nov 2026 **before any experiment**: describes the fixed protocol; outcome-dependent items are marked; must be checked against the journal's logs after the runs |
| 5 | Results | — | `05_results.md` | cannot be written: no experiment has been run. The paper's Section 5 in `../paper/paper.md` holds the text with placeholders that fill from result files |
| 6 | Discussion | — | `06_discussion.md` | waiting for the course guide |
| 7 | Title and abstract (about 250 words) | — | `07_abstract.md` | waiting for the course guide |

The course's requirements and what it teaches about each part are
summarised in [guides/](guides/).

## Who writes

The exam marks the candidate's English, and its requirements say that
plagiarism and AI detectors are used. What is handed in, and in what form,
is Artem's decision and responsibility.

- **Plans** (`plans/`): what a part must say, in which order, on what
  evidence. Notes, not prose.
- **Texts** (`NN_name.md`): the comment at the top of each file records who
  drafted it and what still has to be checked. The introduction, the
  literature matrix, the literature review and the methods were drafted by
  Claude at Artem's request.
- **Review**: comments on a text against the five marking criteria.

## Rules

- These texts are the paper's sections at page length. A claim is changed in
  `paper/paper.md` and the journal first, then here; the two must not
  disagree.
- No result is typed in. A text that reports a number uses the paper's
  placeholders, and `build.py` fills them from `paper/numbers.yaml`. A value
  that has not been measured prints as `[TBD: key]`.

## Build

```bash
python english/build.py           # every NN_name.md -> tex/NN_name.tex and pdf/NN_name.pdf   (needs pandoc and xelatex)
python english/build.py --docx    # also Word files in docx/, not committed
```
