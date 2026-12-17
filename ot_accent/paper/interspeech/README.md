# Interspeech 2027 version of the paper

`paper/paper.md` typeset in the official Interspeech 2027 template.

```bash
python paper/interspeech/build_interspeech.py     # needs pandoc, pdflatex, bibtex
```

| File | What |
|---|---|
| [paper_review.pdf](paper_review.pdf) | anonymous version, the one to submit for review |
| [paper_named.pdf](paper_named.pdf) | the template's camera-ready mode: authors and affiliations shown |
| `refs.bib` | the bibliography (the 2027 rules require a `.bib`, uploaded with the paper) |
| `Interspeech27.cls`, `IEEEtran.bst` | the 2027 kit (class dated 2026/08/30) |
| `build/` | generated LaTeX, not committed |

Authors, as in AccentFlow: Artem Ostrovskii (SPC RAS and ITMO University),
Arseniy Sheremet (ITMO University), Alexey Karpov (SPC RAS).

**Not ready to submit.** No experiment has run, so every number prints as a
`TBD` box, figures 2–3 and tables 1–3 are framed boxes, and passages marked
`[TO WRITE ...]` or `[TO CONFIRM ...]` are open. Before submission:

- run the experiments, `experiments.paper_assets`, then this script, until it
  reports nothing missing;
- the abstract must stay at or under 1,000 characters once the numbers are
  in (the script prints its length) and be pasted identically into the form;
- the *Generative AI Use Disclosure* section is a draft: the authors must
  state their actual use;
- the class and `.bst` came from public GitHub copies because the conference
  site and Overleaf were not reachable from the build machine (two
  independent copies were byte-identical). Replace them with a fresh
  download from the Overleaf template gallery and rebuild;
- bibliography entries marked `memory` in `refs.bib` must be checked; the
  2027 rules prefer peer-reviewed sources over arXiv where both exist;
- the four pages of content now end on page 4 with the placeholders; real
  tables and figures will take more room.
