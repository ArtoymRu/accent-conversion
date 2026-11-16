# english

Texts for the English candidate exam, written on the paper of this folder
([../paper/paper.md](../paper/paper.md)). The exam takes the article part by
part; each part is one file here and one PDF in `pdf/`.

| # | Part | File | Status |
|---|---|---|---|
| 1 | Outline | [01_outline.md](01_outline.md) · [PDF](pdf/01_outline.pdf) | drafted 16 Nov 2026, not yet submitted |
| 2 | Introduction | `02_introduction.md` | waiting for the course guide |
| 3 | Materials and Methods | `03_methods.md` | waiting for the course guide |
| 4 | Results | `04_results.md` | waiting for the course guide, and for results |
| 5 | Discussion and Conclusion | `05_discussion.md` | waiting for the course guide |
| 6 | Title, abstract, references | `06_abstract.md` | waiting for the course guide |

The list of parts after the outline is a guess from the course's outline
template; correct it when the guides arrive. Put each guide, or notes on it,
in `guides/`.

## What the course asks, as far as we have seen

- Article type: original research, in the IMRaD structure.
- Outline: research title; abstract (may be omitted at this stage);
  introduction as a list of questions and statements ending in the problem
  statement and the objectives; body with materials and methods, results,
  discussion, conclusion, acknowledgements, declaration of competing
  interests; references.

## Rules

- These texts are the paper's sections at page length. A claim is changed in
  `paper/paper.md` and the journal first, then here; the two must not
  disagree.
- No result is typed in. A text that reports a number uses the paper's
  placeholders, and `build.py` fills them from `paper/numbers.yaml`. A value
  that has not been measured prints as `[TBD: key]`.
- Before submitting a part, check the course's rule on writing assisted by AI
  tools and follow it.

## Build

```bash
python english/build.py           # every NN_name.md -> pdf/NN_name.pdf   (needs pandoc and xelatex)
python english/build.py --docx    # also Word files in docx/, not committed
```
