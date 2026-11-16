# Instructions for whoever runs the experiments

You are carrying out the experiments of a research paper. The plan is in
[JOURNAL.md](JOURNAL.md), the background in [README.md](README.md), the paper
in [paper/paper.md](paper/paper.md). Follow the journal in order.

## What you must never do

1. **Never write a number that an experiment did not produce.** Not in the
   journal, not in the paper, not in a commit message, not as an example.
   If a value is missing, it stays missing.
2. **Never type a result into `paper/paper.md`.** Numbers enter the paper
   only as `{{key}}` placeholders filled by `paper/build.py` from
   `paper/numbers.yaml`, which only `experiments/paper_assets.py` writes.
3. **Never use `--synthetic` output as a result.** It exists to test code.
4. **Never edit a file in `results/` by hand,** and never delete rows from one.
5. **Never change a hypothesis, a decision rule, a metric definition or the
   test folds after seeing results.** If the plan must change, write an entry
   in the journal's deviations log first, with the reason, and leave the
   original text in place.
6. **Never tune on the test folds.** Anything adjustable is chosen on fold 0
   and written into the decisions log before `--folds test` is run. The test
   folds are run once. If a rerun is unavoidable (a crash, a bug), log why,
   and say what the first run showed.
7. **Never pass a gate on your own judgement where the journal says HUMAN.**
   You cannot listen. Prepare the files, report what you measured, and stop.
8. **Never drop or soften a negative result.** If an experiment refutes a
   claim, record it as `done: refutes` and stop for a human decision; the
   journal says which paper each outcome leads to.

## How to run one experiment

1. Read its entry in the journal: objective, method, decision rule.
2. Make sure the tests pass: `python -m pytest -q`.
3. Commit any code change **before** running, so the run's `*.meta.json`
   records a clean commit (`uncommitted_code: false`).
4. Run the commands exactly as written in the entry. If you need a different
   setting, that is a deviation: log it.
5. Fill the entry's log table with the values from the result files. Copy,
   do not round by eye; give the file each value came from if it is not
   obvious.
6. Apply the decision rule as written and set the status. If the result is
   between the cases the rule describes, the status is `done: inconclusive`
   and you say why.
7. Run `python -m experiments.paper_assets` and `python paper/build.py`.
8. Commit results, journal and paper assets together, with a message that
   names the experiment and its status.
9. If the entry or a gate asks for a human, stop and report: what ran, the
   key numbers, where the audio is, and the decision that is needed.

## When something goes wrong

- **A loader finds no data or a tier name is different:** fix
  `otaccent/corpus.py`, add a test that would have caught it, log the fix in
  the journal entry S0.
- **A model will not download or a wrapper fails:**
  `accent_l2/src/resynth/audio_metrics.py` has tested Whisper and ECAPA
  wrappers. Changing which model computes a metric is a deviation: log it.
- **A number looks too good:** suspect leakage first. Check that the held-out
  speaker is absent from every statistic, pool and subspace, and that the
  accent score uses the held-out references. Report what you checked.
- **A number looks wrong but the code is right:** report it as it is.

## Changing code

- The library (`otaccent/`) stays small and readable; experiments are thin
  scripts. Docstrings say what a function computes and why, with reference
  to the paper's equations.
- Every new function used by an experiment gets a test on the synthetic
  world (`otaccent/synthetic.py`), where the truth is known.
- The implementation tasks T1–T5 in the journal say what is missing and when
  each is done.
- Keep `config.yaml` complete: every script reads every key.

## Where things go

| What | Where | Written by |
|---|---|---|
| Frames and statistics | `cache/` (not in git) | `experiments/extract.py` |
| Result tables, figures, run metadata | `results/` (in git) | each experiment |
| Audio | `results/*_audio/` (not in git) | E0, E2 |
| Numbers cited by the paper | `paper/numbers.yaml` | `experiments/paper_assets.py` |
| Tables and figures of the paper | `paper/tables/`, `paper/figures/` | `experiments/paper_assets.py` |
| The draft | `paper/paper.md` | humans and you, text only |
| The filled draft | `paper/build/paper.md` (not in git) | `paper/build.py` |
| Texts for the English exam, one file per part | `english/`, with `english/tex/` and `english/pdf/` | Artem decides who writes each text. Prepare plans in `english/plans/`, run `english/build.py`, comment on a text; write or rewrite one only when he asks, and record in the comment at its top who drafted it and what is unchecked (see `english/README.md`) |
| Plan and record | `JOURNAL.md` | you fill the logs |
| References and what we have read | `REFERENCES.md` | whoever reads |

## Editing the paper

- You may improve wording, fix placeholders, and add the paragraph a result
  calls for.
- A sentence that states a result must contain a placeholder for that result,
  and must match the status of its claim in the journal's claims ledger. If a
  claim is not supported, remove the sentence or replace it with the
  alternative given in the draft's comments.
- Keep the draft within the length of an Interspeech paper: four pages of
  content, about 3,000 words with two or three figures and two tables.

## Exam texts that wait for results

`english/05_results.md` and later parts are written before the experiments.
They contain blanks, empty table cells and figure boxes that fill from
`paper/numbers.yaml` and `paper/figures/` when `english/build.py` runs, and
sentences marked `{.expected}`. After an experiment:

- never type a number into these files; run `experiments.paper_assets`, then
  `english/build.py`;
- for every `{.expected}` sentence that the new result bears on, compare it
  with the journal's decision for that claim; confirm it, rewrite it to say
  what was found, or delete it, and remove the mark. Do not leave a refuted
  expectation in place, and do not soften it;
- correct `english/04_methods.md` where the run differed from the plan.

## Honesty about your own work

When you report back, say what you ran, what you did not run, and what you
could not verify. "Tests pass" is not "the experiment worked".
