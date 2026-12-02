# english

**Google Docs for the teacher** (copies of 18 Nov; the markdown files are the source):

- Outline: https://docs.google.com/document/d/1rPAFSVf2A9UqOv70d3Zx8q06zSIwhI42G9MwarGQBrI/edit
- Introduction: https://docs.google.com/document/d/11qrdruxBfSKxkNtIpLaov_nNErLMy-RSuklE8iSwDdw/edit
- Literature review (Section 2): https://docs.google.com/document/d/1vmZofJ3Ljv44BQJP5RfkEApOOa3oey8L4xNBU7O_FVU/edit
- Literature review matrix: https://docs.google.com/document/d/12RFq2rn4J3Nvi1rhaQ9l8J1m61HSnNbYJ-q-byc70TA/edit
- Results (Section 5): https://docs.google.com/document/d/1oipu-kiqhgX08AIZSOHQKssjC2sPpqooHtGfJmSTdkg/edit
- Discussion (Section 6): https://docs.google.com/document/d/1Exsbp7w9vHXL8or-AprhcUKPkpHQsz545Czv3Y6on74/edit (copy of 2 Dec)

Texts for the English candidate exam, written on the paper of this folder
([../paper/paper.md](../paper/paper.md)). The exam takes the article part by
part; each part is one markdown file here, with its LaTeX source in `tex/`
and its PDF in `pdf/`, both committed.

| # | Part | Plan | Text | Status |
|---|---|---|---|---|
| 1 | Outline | — | [01_outline.md](01_outline.md) · [tex](tex/01_outline.tex) · [PDF](pdf/01_outline.pdf) | drafted 16 Nov 2026; 18 Nov: one part per section (III–VII = files 02–06), no formula, amendments A1–A8 included |
| 2 | Introduction | [plans/02_introduction.md](plans/02_introduction.md) | [02_introduction.md](02_introduction.md) · [tex](tex/02_introduction.tex) · [PDF](pdf/02_introduction.pdf) | drafted 16 Nov 2026; rewritten 18 Nov for amendments A1–A8 and shortened to about 860 words; sources to check, result sentence missing; CMU ARCTIC reference to add with Methods |
| 3 | Literature review | [guides/literature_review.md](guides/literature_review.md) | matrix: [03_literature_matrix.md](03_literature_matrix.md) · [tex](tex/03_literature_matrix.tex) · [PDF](pdf/03_literature_matrix.pdf); text: [03_literature_review.md](03_literature_review.md) · [tex](tex/03_literature_review.tex) · [PDF](pdf/03_literature_review.pdf) | drafted 16 Nov 2026; 18 Nov: wording, amendments A1–A8 in 2.5 and Table 1, matrix rows [6] and [10] filled; quoted figures to confirm against the PDFs |
| 4 | Methods | [guides/methods.md](guides/methods.md) | [04_methods.md](04_methods.md) · [tex](tex/04_methods.tex) · [PDF](pdf/04_methods.pdf) | drafted 16 Nov 2026 **before any experiment**: describes the fixed protocol; outcome-dependent items are marked; must be checked against the journal's logs after the runs |
| 5 | Results | [guides/results.md](guides/results.md) | [05_results.md](05_results.md) · [tex](tex/05_results.tex) · [PDF](pdf/05_results.pdf) · [Google Doc](https://docs.google.com/document/d/1oipu-kiqhgX08AIZSOHQKssjC2sPpqooHtGfJmSTdkg/edit) (copy of 18 Nov; the markdown file is the source) | template drafted 16 Nov 2026 **before any experiment**, wording smoothed 18 Nov: blanks, empty tables, figure boxes, and expected results marked as such; fills from result files. Matched placebo (A3) and accent retention (A2) added; native group, pair families, strength dial, phone-recogniser metric and M2 (A1, A5, A6, A8) not yet covered |
| 6 | Discussion | [guides/discussion.md](guides/discussion.md) | [06_discussion.md](06_discussion.md) · [tex](tex/06_discussion.tex) · [PDF](pdf/06_discussion.pdf) · [Google Doc](https://docs.google.com/document/d/1Exsbp7w9vHXL8or-AprhcUKPkpHQsz545Czv3Y6on74/edit) (copy of 2 Dec; the markdown file is the source) | drafted 2 Dec 2026 **before any experiment**, on the course's generic Discussion model: blanks and interpretations marked as expected; AccentFlow [10] used in words only (abstract and t-SNE figure); strength dial (A5) and studio check (A8) referred to without section numbers until Results covers them; Conclusion not written |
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
  literature matrix, the literature review, the methods, the results
  template and the discussion were drafted by Claude at Artem's request.
- **Review** (`reviews/`): comments on a text against the five marking criteria.
  Latest: [Literature review and Methods, 2 Dec 2026](reviews/2026-12-02_literature_review_and_methods.md).

## Conventions for results that do not exist yet

No number, table value or plot is invented. Until an experiment has run:

| In the text | In the PDF | Becomes |
|---|---|---|
| `{{key}}` in a sentence | a blank, `_____` | the value from `paper/numbers.yaml` |
| `{{cell:key}}`, `{{cellci:key}}`, `{{cellrange:key}}` in a table | an empty cell | the value, the mean with its interval, or a range |
| `{{figure:name|what it shows}}` | a framed box with the description | the figure `paper/figures/name.png` |
| `[sentence]{.expected}` | coloured italics | stays until someone edits it |

An expected result is a prediction recorded in the journal before the
experiments. When the result is in, each marked sentence is confirmed,
rewritten to say what was found, or deleted, and the mark is removed. This is
done by hand: an expectation that the data refute is reported as refuted.
The same conventions will serve the discussion, the conclusion and the
abstract.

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
