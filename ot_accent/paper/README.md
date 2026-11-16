# paper

| File | What it is | Who writes it |
|---|---|---|
| `paper.md` | the draft: all sections and text, with `{{key}}` placeholders for every number and `{{table:name}}` for every table | humans and the agent, text only |
| `numbers.yaml` | every number the draft cites | `python -m experiments.paper_assets`, from `results/` |
| `tables/`, `figures/` | the tables and figures | the same script |
| `build.py` | fills the draft and lists what is missing | — |
| `build/paper.md` | the filled draft (not in git) | `python paper/build.py` |

```bash
python -m experiments.paper_assets     # results/  ->  numbers, tables, figures
python paper/build.py                  # paper.md  ->  build/paper.md, and a list of what is still missing
python paper/build.py --strict         # fails while anything is missing: run before converting to LaTeX
```

No number is typed into `paper.md`. A sentence about a result stays only if
its claim is marked supported in the claims ledger of `../JOURNAL.md`; the
comment above the sentence gives the text to use otherwise.
