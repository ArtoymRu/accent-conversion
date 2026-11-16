# english

Texts for the English candidate exam, written on the paper of this folder
([../paper/paper.md](../paper/paper.md)). The exam takes the article part by
part; each part is one markdown file here, with its LaTeX source in `tex/`
and its PDF in `pdf/`, both committed.

| # | Part | Plan | Text | Status |
|---|---|---|---|---|
| 1 | Outline | — | [01_outline.md](01_outline.md) · [tex](tex/01_outline.tex) · [PDF](pdf/01_outline.pdf) | drafted 16 Nov 2026 |
| 2 | Introduction | [plans/02_introduction.md](plans/02_introduction.md) | [02_introduction.md](02_introduction.md) · [tex](tex/02_introduction.tex) · [PDF](pdf/02_introduction.pdf) | drafted 16 Nov 2026; sources to check, result sentence missing |
| 3 | Methods | — | `03_methods.md` | waiting for the course guide |
| 4 | Results | — | `04_results.md` | waiting for the course guide, and for results |
| 5 | Discussion | — | `05_discussion.md` | waiting for the course guide |
| 6 | Title and abstract (about 250 words) | — | `06_abstract.md` | waiting for the course guide |

The course's requirements and what it teaches about each part are
summarised in [guides/](guides/).

## Who writes

The exam marks the candidate's English, and its requirements say that
plagiarism and AI detectors are used. What is handed in, and in what form,
is Artem's decision and responsibility.

- **Plans** (`plans/`): what a part must say, in which order, on what
  evidence. Notes, not prose.
- **Texts** (`NN_name.md`): the comment at the top of each file records who
  drafted it and what still has to be checked. `02_introduction.md` was
  drafted by Claude at Artem's request.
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
