# Experiment journal

The plan and the record of every experiment behind the paper. One entry per
experiment. The plan part of an entry is written before the experiment and is
not edited afterwards; the log part is filled when it has run.

Symbols, the model and the metrics are defined in [README.md](README.md).
Rules for whoever runs this, human or agent, are in [AGENTS.md](AGENTS.md).
The paper draft that these experiments feed is [paper/paper.md](paper/paper.md).

**Contents:** [Rules](#rules) · [Fixed protocol](#fixed-protocol) ·
[Claims](#claims-ledger) · [Order and gates](#order-and-gates) ·
[S0](#s0-data-audit) · [E0](#e0-channel-gate) · [E1](#e1-where-accent-lives) ·
[E4](#e4-how-many-speakers-a-direction-needs) · [M1](#m1-are-the-accent-metrics-valid) ·
[R1](#r1-reproduce-the-baseline) · [E2-dev](#e2-dev-tuning-on-the-development-fold) ·
[E2-test](#e2-test-the-main-comparison) · [E5](#e5-ablations) ·
[E8](#e8-listening-test) · [Optional](#optional-experiments) ·
[Amendments](#amendments-of-17-nov-2026-before-any-run) · [Outcomes](#what-paper-each-outcome-gives) · [Tasks](#implementation-tasks) · [Reading notes](#reading-notes) ·
[Deviations](#deviations-log) · [Decisions](#decisions-log)

---

## Rules

1. **Status of every entry** is one of `planned`, `running`, `done: supports`,
   `done: refutes`, `done: inconclusive`, `blocked`. Nothing is `done` without a
   filled log.
2. **Predictions and decision rules are fixed before the run.** If one must
   change, the change goes into the [deviations log](#deviations-log) with a
   date and a reason, and the original text stays.
3. **A negative result is a result.** It is logged and it goes into the paper.
4. **The development fold is for tuning, the test folds are for reporting.**
   Test folds are run once, with settings written into the
   [decisions log](#decisions-log) beforehand.
5. **Numbers reach the paper only through files:** an experiment writes
   `results/*.csv`, `experiments/paper_assets.py` turns them into
   `paper/numbers.yaml`, `paper/build.py` fills the draft.
6. **`--synthetic` is a code check.** Its output is never a result.
7. **Steps marked HUMAN cannot be done by an agent:** obtaining the corpus,
   listening, deciding at a gate, recruiting listeners.

---

## Fixed protocol

Frozen on 16 Nov 2026. Everything below is the same for all experiments.

### Data

L2-ARCTIC, release with `textgrid/` forced alignments. 24 speakers, six first
languages, four speakers each, the same prompts for all. No second corpus in
the main experiments.

| Accent | Speakers, in fold order |
|---|---|
| arabic | ABA, SKA, YBAA, ZHAA |
| hindi | ASI, RRBI, SVBI, TNI |
| korean | HJK, HKK, YDCK, YKWK |
| mandarin | BWC, LXC, NCC, TXHC |
| spanish | EBVS, ERMS, MBMPS, NJS |
| vietnamese | HQTV, PNV, THV, TLV |

- **Folds.** Fold *f* holds out the *f*-th speaker of each row. A held-out
  speaker enters no statistic, no map, no retrieval pool, no subspace.
- **Development fold: 0** (ABA, ASI, HJK, BWC, EBVS, HQTV).
  **Test folds: 1, 2, 3** (18 source speakers).
- **Test utterances.** The last `test_utts` (10) sentence ids shared by all
  speakers. They enter no statistic. The 100 shared ids before them are the
  pool for retrieval maps.
- **Pairs.** Accent → accent, all 30 ordered pairs.

### Models, all frozen

| Role | Model | Source |
|---|---|---|
| Encoder | WavLM-Large, layer 6, 1024-d, 50 frames/s | kNN-VC release |
| Vocoder | HiFi-GAN on WavLM layer 6; prematched variant unless E0 or E2-dev decides otherwise | kNN-VC release |
| ASR for WER, CER | Whisper `base` | openai-whisper |
| Speaker similarity | Resemblyzer (primary, comparable to PACE's SECS); ECAPA-TDNN (secondary) | pip packages |

### Endpoints

All differences are to **identity resynthesis** of the same utterances through
the same channel.

| Endpoint | Definition | Role |
|---|---|---|
| Δ `accent` | change in cosine between the edited speaker's phone profile and the profile of the **held-out speaker of the target accent** (never used to fit any map) | primary accent endpoint |
| `accent_hit` | the target is the nearest of the five other accents | secondary |
| Δ `secs` | change in Resemblyzer cosine to the original recording | primary identity endpoint |
| Δ `ecapa`, `centre_shift`, `profile_kept` | other views of identity | secondary |
| Δ `wer`, Δ `cer`, `stoi` | intelligibility | secondary |
| Δ `accent_fit` | as Δ `accent`, against the speakers the map was fitted on | diagnostic only: circular for those maps |
| listener ratings | E8 | the only evidence for perceived accent |

### Statistics

- The unit of replication is the **source speaker** (18 in the test folds),
  not the utterance and not the pair. Intervals are 95% percentile intervals
  from a bootstrap that resamples source speakers
  (`paper_assets.bootstrap`).
- Comparisons between two systems are **paired** on items (fold, source,
  target).
- Eighteen speakers give wide intervals. We report them as they are and do not
  search for a test that makes them narrower.
- E1 has no interval that deserves the name with four speakers per accent. It
  reports the placebo band and the leave-one-speaker-out range instead.

### What may be tuned, and where

Only on fold 0: the strength of each map, the vocoder variant, the PACE-like
subspace dimension, the number of neighbours. Nothing else is tuned.

---

## Amendments of 17 Nov 2026, before any run

Agreed by Artem on 17 Nov 2026, the day after the protocol was frozen and
before any experiment had run (`results/` held no file). They change the
protocol; the original text above and in the entries stays, and each
amendment is listed in the [deviations log](#deviations-log). Where an entry
and an amendment disagree, the amendment wins.

**A1. What the paper is about: keep, add, remove or scale an accent in
English speech.** The application is English output in which the speaker's
own accent is heard as in the original, and can be added, removed or made
stronger or weaker. That needs native speakers.
- *Native group.* CMU ARCTIC `bdl, slt, clb, rms` enter as the accent
  `native`, folds in this order (development speaker: `bdl`). Seven groups of
  four, 28 speakers; the 18 test-fold source speakers become 21.
- *One alignment.* All 28 speakers are re-aligned with one Montreal Forced
  Aligner run (`english_us_arpa` model and dictionary), task T6, and read
  through `alignments:` in `config.yaml`. The shipped alignments come from two
  aligners; a difference in boundaries would look like accent × phone.
- *Pair families.* **change** L2 → L2 (30 pairs), **add** native → L2 (6),
  **remove** L2 → native (6): 42 pairs. Each family is summarised separately.
- *Strength.* On the remove family the editor $`x + \lambda\Delta_c`$ is a
  single dial for the speaker's own accent: λ = 1 removes it, 0 < λ < 1
  weakens it, λ < 0 exaggerates it. Grid: λ ∈ {−1, −0.5, 0, 0.5, 1, 1.5}.
  PACE-like systems are run at λ ≥ 0 only.
- *C1 is decided on the six L2 accents only* (`--set 'accents=[...six...]'`),
  exactly as written in E1: between native and L2 speakers accent is
  confounded with studio. E1 on seven groups is reported as description.
- *Studio check* before any claim on the add and remove families: M2 (A8).

**A2. E0 also checks that the channel keeps accent.** The vocoder was trained
on native read speech and may pull frames towards it. `e0_channel.py` now
scores, for the fold-0 speaker of each group, the phone profile of the test
utterances against the training profiles of the other speakers of every
group, on original and on resynthesised frames (`results/e0_accent.csv`).
*Added to the E0 decision rule:* the vocoder carried forward has
`accent_retention` (mean margin after resynthesis ÷ mean margin of the
original) of at least **0.5**. The threshold is a judgement made in advance.
If the original margin is not above zero, ten test sentences cannot carry the
profile; the accent part of E0 is then `inconclusive` and E1 decides alone.

**A3. The placebo is matched in effort.** The placebo delta is estimated from
two against one fitting speakers, the shift from three against three; by
Proposition 1 its noise is about (1/2 + 1) ÷ (1/3 + 1/3) ≈ 2.25 times larger
in squared norm, so it leaks more voice than the shift it controls for.
`placebo, matched` rescales it per item to the transport effort
$`\sum_c p_c\lVert\hat\Delta_c\rVert^2`$ of the shift. **Every decision rule
that names `placebo` now uses `placebo, matched`**; the raw placebo is
reported beside it.

**A4. Intervals resample speakers twice.** Every E2 item has two random
speakers, the source and the held-out reference of the target accent, and one
person is a source in some items and a reference in others. The bootstrap
resamples speakers once and weights each item by the product of the counts of
its two speakers (`paper_assets.bootstrap(values, sources, refs)`). This
widens the intervals; it is the honest width.

**A5. Accent strength has a read-out, and a claim (C7).** New column
`position`: the coordinate of the edited profile on the line from the source
speaker's own profile to the held-out target speaker's profile (0 = as
before, 1 = the target speaker, < 0 = away from the target). The line joins
two people, so accent alone does not reach 1; only changes are read.
*C7:* on the remove family, the per-source-speaker least-squares slope of
Δ `position` on λ for `conditional shift` has its interval above zero,
separately on λ ∈ [0, 1.5] and on λ ∈ [−1, 0]. Δ `secs` and Δ `wer` are
reported for every λ against `placebo, matched` at the same λ.

**A6. Task T2 is re-specified: an accent metric that is not WavLM.** HuBERT
shares the family and the pre-training data of WavLM; agreement between the
two is weak evidence. Primary: a phone recogniser trained for phone
recognition, not one of the SSL models we edit in (for example a wav2vec 2.0
espeak phone CTC model; which one is fixed in the decisions log before use),
run on the audio. Its substitutions against the canonical phones give a
confusion profile per utterance set; the score is the similarity of that
profile to the confusion profile of the target L1 in L2-ARCTIC's manual
annotation, from fitting speakers only. HuBERT stays as a secondary column.
The phoneme-aware classifier of the reading notes, trained per fold, is the
alternative for T1.

**A7. Power is estimated before the test folds are spent.** The last step of
E2-dev is `python -m experiments.e2_dev_power`: the contrast
`conditional shift` − `placebo, matched` per development speaker and the
half-width it predicts for the test folds. It is a planning number for the
decisions log, never cited. If the predicted half-width of Δ `accent` is
larger than the development contrast itself, say so in the decisions log
before E2-test; the test folds are run anyway, once.

**A8. M2: is native versus L2 accent or studio?** CMU ARCTIC also has `ksp`,
an Indian English speaker recorded with the native speakers. From the CMU
side alone, $`\hat\Delta_c`$(native → ksp) is free of the studio difference.
*Prediction:* among the six cross-corpus deltas native → L2, its cosine is
largest with native → hindi. *Supports C8* if hindi ranks first; *refutes* if
hindi ranks fourth or lower; otherwise inconclusive. One speaker on the CMU
side: a weak check, reported as one. If refuted, the add and remove families
are reported as confounded with studio and C7 rests on the change family
(λ on L2 → L2 pairs). Task T7.

**Order with the amendments:** T6 (alignment) → S0 → extraction (now 28
speakers, plus `ksp` for M2) → E0 with A2 → E1 → E4 → M1 → M2 → R1 → E2-dev
with A7 → E2-test.

---

## Claims ledger

What the paper may say, and what has to be true first. Update `Status` only
from a filled log.

| # | Claim | Evidence required | Status |
|---|---|---|---|
| C1 | In frozen WavLM frames there is an accent × phone component above its placebo level | E1 at layer 6, robust to leaving out any speaker | not tested |
| C2 | A per-phone direction is estimable from the available speakers; a global accent direction is not | E4: conditional error below signal, global error above | not tested |
| C3 | A per-phone, speaker-centred translation moves accent evidence on unseen speakers, measured against unseen target speakers, after the vocoder | E2-test: shift − placebo on Δ `accent`, interval above 0 | not tested |
| C4 | Retrieval-based maps gain "accent evidence" against their own reference speakers even when the accent does not change | M1: same-accent control, Δ `accent_fit` above 0 | not tested |
| C5 | At comparable accent evidence the translation keeps more of the speaker than retrieval-based editing | E2-test: frontier and paired contrasts on Δ `secs` | not tested |
| C6 | Listeners hear the target accent and the same voice | E8 | not tested |
| C7 | One dial sets the strength of a speaker's own accent, both ways, with the voice kept (A5) | E2-test, remove family, λ grid: slope of Δ `position` above 0 on both halves | not tested |
| C8 | The native → L2 deltas carry accent, not only studio (A8) | M2 | not tested |

A claim with no evidence is removed from the paper, not softened.

---

## Order and gates

```mermaid
flowchart TD
    S0["S0 data audit"] --> E0["E0 channel gate"]
    E0 -->|pass| E1["E1 where accent lives"]
    E0 -->|fail| STOP0["stop: no audio claims"]
    E1 -->|above placebo| E4["E4 speaker count"]
    E1 -->|inside placebo| NEG["negative result: see outcomes"]
    E4 --> M1["M1 metric validity"]
    M1 --> R1["R1 baseline reproduction"]
    R1 --> DEV["E2-dev tuning, fold 0"]
    DEV --> TEST["E2-test, folds 1-3, once"]
    TEST --> E5["E5 ablations"]
    TEST -->|shift beats placebo| E8["E8 listening test"]
    TEST -->|it does not| ALT["richer map or analysis paper: see outcomes"]
```

E1 and E4 need only the cache and run in minutes. Do them before any audio
experiment after E0.

Estimated compute on one T4 (estimates, not measurements): extraction 30–60
min; E0 10 min; E1 and E4 minutes on CPU; E2-dev about 1 h; E2-test 3–6 h,
most of it the PACE-like transport and Whisper.

---

## S0. Data audit

**Status:** planned

**Objective.** Know exactly what data we have before computing anything.

**Data.** The L2-ARCTIC folder named in `config.yaml`.

**Method.** Read every alignment, no audio. Count utterances, speech time and
frames per phone for each speaker; list the sentences shared by all speakers.

```bash
python -m experiments.s0_data
```

**Outputs.** `results/s0_speakers.csv`, `results/s0_phones.csv`,
`results/s0_data.meta.json`.

**Expected.** 24 of 24 speakers, on the order of 1,000 utterances each, most
sentences shared, at most a couple of rare phones (ZH is the usual one) with
fewer than 50 frames for some speaker. These figures are from memory of the
corpus description, which is why the audit exists.

**Decision rule.** Pass if all 24 speakers are found with alignments and at
least 500 sentences are shared. Otherwise fix `otaccent/corpus.py` or the data
folder first.

**If it fails.** The loader was written without access to the corpus. Compare
the real folder layout and TextGrid tier names with `corpus.py`, fix, add a
test.

**Paper.** Section 4.1 (corpus description): the counts.

**Log**

| Field | Value |
|---|---|
| Date, who | |
| Commit | |
| Speakers found | |
| Shared sentences; test sentence ids | |
| Phones dropped (fewer than 5 frames in some cell) | |
| Notes | |

---

## E0. Channel gate

**Status:** planned

**Objective.** Check that encoding and vocoding, with nothing edited, keeps
the words and the voice. Everything later is measured relative to this.

**Depends on.** S0.

**Data.** Test utterances of the first speaker of each accent (fold 0, so the
test folds stay untouched).

**Models.** Encoder, both vocoders, Whisper, Resemblyzer, ECAPA.

**Method.**

```bash
python -m experiments.extract        # once; GPU; resumable; fills cache/
python -m experiments.e0_channel
```

Systems: original, resynthesis with the prematched vocoder, resynthesis with
the plain vocoder.

**Outputs.** `results/e0_channel.csv`, `results/e0_audio/*.wav`.

**Expected, and why.** Resynthesis WER a few points above the original;
Resemblyzer cosine to the original between 0.85 and 0.95; the plain vocoder a
little better than the prematched one, because the prematched one was trained
on neighbour-averaged frames. Basis: one clip of non-accented speech gave 0.96
(plain) and 0.91 (prematched); PACE reports 0.83 for a nearly unedited
operating point on this corpus. Accented speech may be worse than either.

**Decision rule.** Pass if, for at least one vocoder, WER rises by no more
than 5 points absolute, mean Resemblyzer cosine is at least 0.80, and two
listeners agree the audio is not robotic. The thresholds are judgement calls
made in advance, not derived.

**Amended (A2):** the rule also requires `accent_retention` ≥ 0.5 for the
vocoder carried forward; the log gets a line for it.

**If it fails.** Check resampling to 16 kHz and the frame hop; try the other
vocoder. If it still fails, no audio claim can be made: the paper is E1 and E4
only (see [outcomes](#what-paper-each-outcome-gives)).

**HUMAN.** Listen to every file in `results/e0_audio/`.

**Paper.** Section 4.2: `e0.*` numbers.

**Log**

| Field | Value |
|---|---|
| Date, who | |
| Commit | |
| WER: original / prematched / plain | |
| Resemblyzer: prematched / plain | |
| ECAPA: prematched / plain | |
| Listening notes (who, what was heard) | |
| Accent: hit / margin / retention, original and each vocoder (`e0_accent.csv`) | |
| Decision: pass or fail; vocoder carried forward | |

---

## E1. Where accent lives

**Status:** planned

**Objective.** Measure how much of the variance of frames belongs to each term
of the model, and whether the accent × phone term exists at all. Tests C1.

**Depends on.** The cache.

**Data.** Training utterances of all 24 speakers (test utterances excluded).
This is a description of the corpus, not a tuned quantity.

**Models.** Encoder only; layers 3, 6, 9, 12, 18, 24.

**Method.** README 4.1 and 4.2. For each layer: the six components; the same
components with accent labels shuffled across speakers 200 times (placebo);
the range of each component when each speaker is left out; accent of a
left-out speaker identified from the phone profile and from the speaker
centre.

```bash
python -m experiments.e1_variance
```

**Outputs.** `results/e1_variance.csv`, `results/e1_accent_id.csv`,
`results/e1_variance.pdf`.

**Expected, and why.** Content and residual are the largest shares, speaker
next. Accent × phone is small, perhaps between a fraction of a percent and a
few percent of the total, and above its placebo band; it is largest in the
middle layers. The global accent term is not distinguishable from its placebo,
because with four speakers per accent a difference between group means is
mostly a difference between people. The profile identifies accent better than
the centre. Basis: phoneme-aware accent identification works speaker-disjoint
on this corpus (Qu et al.), and accent-specific phoneme structure has been
reported in middle layers of a related model (Yang et al.). The size of the
share is a guess; nobody has reported it.

**Decision rule.** The pre-specified layer is 6, the layer we edit.
- *Supports C1:* at layer 6 the accent × phone share is above the upper
  placebo bound **and** its leave-one-speaker-out minimum is also above it.
- *Refutes C1:* inside the placebo band at layer 6.
- *Inconclusive:* above the band, but the leave-one-out minimum is not.
Other layers are reported and not used for the decision.

**If it refutes.** Accent may live in transitions, timing or prosody, not in
phone means, or the alignments are too noisy. Do not proceed to E2 as planned;
see [outcomes](#what-paper-each-outcome-gives).

**Paper.** Section 5.1, Figure 2, Table 2: `e1.*`.

**Log**

| Field | Value |
|---|---|
| Date, who | |
| Commit | |
| Layer 6: accent × phone share; placebo band; leave-one-out range | |
| Layer 6: speaker × phone share; speaker share | |
| Layer 6: global accent share; placebo band | |
| Accent identification at layer 6: profile / centre (chance 0.167) | |
| Layer with the largest accent × phone share | |
| Decision | |

---

## E4. How many speakers a direction needs

**Status:** planned

**Objective.** Measure the error of the global and the per-phone direction
when estimated from *S* speakers, and compare with the prediction of
Proposition 1. Tests C2.

**Depends on.** E1 (its components are the prediction).

**Data.** As E1, layer 6, all 30 pairs.

**Method.** README 4.3. For *S* = 1 and 2: estimate each delta twice from
disjoint speaker sets; half the squared distance is the error, the inner
product is the squared size of the true delta. Prediction: 2/*S* times the
speaker variance (global) or the speaker × phone variance (conditional), plus
the measured sampling noise.

```bash
python -m experiments.e4_speaker_count
```

**Outputs.** `results/e4_speaker_count.csv`, `results/e4_speaker_count.pdf`.

**Expected, and why.** Measured errors within about 20% of the predictions,
since the prediction is an identity under independent speakers. The global
error is larger than its signal at *S* = 2. The conditional error may or may
not be below its signal: that depends on how large the personal term is, and
it is the number that decides how well E2 can work. The maps of E2 use *S* = 3,
for which the error is predicted as two thirds of the *S* = 2 value.

**Decision rule.** With ρ = error ÷ signal, extrapolated to *S* = 3:
- *Supports C2:* ρ(conditional) < 1 and ρ(global) > 1.
- *Refutes C2:* ρ(conditional) ≥ 1. The per-phone direction is then mostly
  the reference speakers' personal habits.
- If measured and predicted errors disagree by more than 50%, the
  independence assumption is wrong; log it and treat the prediction as
  unreliable.

**If it refutes.** The conditional delta needs regularising before E2: shrink
it towards zero or keep its leading directions across phones (task T4). Log
the decision; run E2-dev with and without.

**Paper.** Section 5.2: `e4.*`.

**Log**

| Field | Value |
|---|---|
| Date, who | |
| Commit | |
| *S* = 1: error / predicted / signal, global | |
| *S* = 1: error / predicted / signal, conditional | |
| *S* = 2: the same two lines | |
| ρ at *S* = 3 (extrapolated): global / conditional | |
| Decision | |

---

## M1. Are the accent metrics valid?

**Status:** planned

**Objective.** Before trusting any accent number, check what each metric
responds to. Tests C4.

**Depends on.** E0, E1.

**Parts.**

**(a) Natural speech.** A metric that cannot name the accent of an unedited,
unseen speaker cannot score an edit. From E1: leave-one-speaker-out
identification from the profile at layer 6. Requirement: clearly above chance
(0.167).

**(b) Same-accent control.** Convert each speaker towards *other speakers of
their own accent*. The accent does not change; only the voice can. Nothing is
tuned or selected here and no cross-accent test item is touched, so it runs on
all folds; the paper reports the test folds.

```bash
python -m experiments.e2_maps --set pairs=same --set tag=same \
  --set 'systems=["placebo", "global barycentre", "conditional barycentre", "PACE-like"]'
python -m experiments.paper_assets
```

Read Δ `accent_fit` (evidence against the speakers the map retrieved from),
Δ `secs`, and, once task T1 is done, the external classifier. In this control
the held-out speaker of the target accent is the source speaker, so the
`accent` column is the similarity to the speaker's own natural profile, not an
accent score.

**(c) External classifier.** After task T1: its accuracy on natural test
utterances of all 24 speakers, and whether its training split included them.

**Outputs.** `results/e2_maps_same.csv` and its summary;
`paper/tables/tab3_same_accent.md`.

**Expected, and why.** In (b), retrieval maps lower `secs` strongly and raise
Δ `accent_fit` above zero although the accent is unchanged, because the frames
now come from the reference speakers and resemble their profiles
(Proposition 3). The placebo translation does the same to a much smaller
degree. If a classifier trained on these speakers behaves likewise, published
accent accuracies for retrieval-based editing are partly voice evidence.

How sure: the argument is direct for pure retrieval (`global barycentre`).
For `PACE-like`, which retrieves inside a projected space and mixes, I do not
know; a run of the code on a synthetic world showed no gain for it, which
proves nothing about speech but is why the rule below is tied to pure
retrieval.

**Decision rule.**
- *Supports C4:* Δ `accent_fit` of `global barycentre` is above zero with its
  interval excluding zero in the same-accent control. `PACE-like` is reported
  beside it whatever it shows.
- *Refutes C4:* it is at zero. Then the reference-speaker circularity is not
  a practical problem, and the paper says so.
The decision uses the 18 speakers of the test folds.

**Consequence for everything else.** Only Δ `accent` (held-out references) is
used for claims. Δ `accent_fit` is never used to compare a retrieval map with
a translation.

**Paper.** Section 5.4, Table 3: `e2same.*`.

**Log**

| Field | Value |
|---|---|
| Date, who | |
| Commit | |
| (a) identification from profile, layer 6 | |
| (b) Δ `accent_fit` and Δ `secs`: global barycentre / PACE-like / placebo | |
| (c) external classifier: accuracy on natural speech; training split known? | |
| Decision | |

---

## R1. Reproduce the baseline

**Status:** planned

**Objective.** Show that our channel, our metrics and our reimplementation of
PACE give numbers close to the published ones. Without this the comparison in
E2 has no anchor.

**Depends on.** E0.

**Background.** PACE's code is not public. `otaccent/pace.py` follows the
paper's description; four choices the paper does not fix are listed at the top
of that file. Its retrieval stage with no first stage is our
`global barycentre`.

**Published values to compare with** (absolute, on converted audio; read
through an automatic summary of the paper, so **check them against the PDF
before use**):

| PACE operating point | Our system and strength | WER % | SECS | Accent acc. % |
|---|---|---|---|---|
| stage 1 only | `PACE-like, stage 1`, 1.0 | 14.2 | 0.833 | 4.4 |
| default (α = 1, γ = 0.7) | `PACE-like`, 1.0 | 16.0 | 0.583 | 39.0 |
| γ = 0.3 | `PACE-like`, 0.43 | 12.9 | 0.770 | 10.6 |
| original-space retrieval, γ = 0.7 | `global barycentre`, 0.7 | — | 0.470 | 52.7 |
| reference replacement | `global barycentre`, 1.0 | 20.1 | 0.413 | 66.5 |

**Method.** Development fold only.

```bash
python -m experiments.e2_maps --folds dev --set tag=r1 \
  --set 'systems=["global barycentre", "PACE-like, stage 1", "PACE-like"]' \
  --set 'strengths=[0.43, 0.7, 1.0]'
# subspace dimension is not given in the paper: repeat with
#   --set pace_dim=4 --set tag=r1_d4      (and 8, 32, 64)
```

Compare the absolute `secs` and `wer` columns of `results/e2_maps_r1.csv`
with the table. Accent accuracy needs task T1.

Watch the log for the transport solver's "did not converge" warning. It
appeared on synthetic data. If it appears on real frames, raise the iteration
limit in `pace.stage1_shift` until it does not, and log the change: an
unconverged plan is not the published method.

**Expected, and why.** The two retrieval rows should come close, because they
have no hidden parameter except the bank. The two PACE rows may differ more:
the subspace dimension, the cost scaling and their data split are unknown.
Our protocol also differs (held-out speakers, three reference speakers per
accent, ten sentences), so exact agreement is not expected.

**Decision rule.**
- *Reproduced:* SECS within 0.05 and WER within 3 points for the retrieval
  rows, and for the PACE rows at the best `pace_dim`.
- *Partly:* retrieval rows match, PACE rows do not. Report the system as
  "our reimplementation" with the gap stated, and write to the authors.
- *Not reproduced:* retrieval rows do not match. Then the difference is in
  the channel or the metrics; find it before any comparison.

**Paper.** Section 4.3 and a footnote: the gap, plainly.

**Log**

| Field | Value |
|---|---|
| Date, who | |
| Commit | |
| Published values checked against the PDF (yes/no, corrections) | |
| `global barycentre` 0.7 and 1.0: SECS, WER | |
| `PACE-like` stage 1 / default / 0.43: SECS, WER, by `pace_dim` | |
| Chosen `pace_dim` | |
| Decision | |

---

## E2-dev. Tuning on the development fold

**Status:** planned

**Objective.** Fix every free setting using fold 0, so that the test folds are
run once.

**Depends on.** E0, E4, R1.

**Method.**

```bash
python -m experiments.e2_maps --folds dev --set 'strengths=[0.5, 1.0, 1.5, 2.0, 3.0]'
```

Choose and write into the [decisions log](#decisions-log):

1. **Vocoder:** prematched or plain, by `secs` and by ear on edited audio.
2. **Strength of `conditional shift`:** the largest strength whose Δ WER is
   at most 2 points absolute and which two listeners accept as free of
   artefacts.
3. **Strengths for the frontier:** a grid that covers the range where the
   shift and the baseline overlap in Δ `accent`.
4. **Regularisation of the delta,** only if E4 asked for it.

**Outputs.** Rows with `fold = 0` in `results/e2_maps.csv`;
`results/e2_maps_audio/`.

**Expected, and why.** Accent evidence of the shift grows with strength and
then saturates or falls as frames leave the region the vocoder was trained on;
WER grows with strength. Honest uncertainty: the edit may be too small to
register at strength 1. PACE's own first-stage shift barely registers on its
classifier, which is a warning, though that shift is confined to a global
subspace and ours is not.

**Amended (A7):** after the choices, run `python -m experiments.e2_dev_power`
and copy its predicted half-widths into the decisions log.

**Decision rule.** Not a test of a claim. It ends when the four choices are
logged. If no strength up to 3 moves Δ `accent` above the placebo on the
development fold, stop and go to [outcomes](#what-paper-each-outcome-gives),
scenario C, before spending the test folds.

**HUMAN.** Listen to `results/e2_maps_audio/` at each strength.

**Log**

| Field | Value |
|---|---|
| Date, who | |
| Commit | |
| Δ `accent`, Δ `secs`, Δ `wer` of `conditional shift` by strength | |
| The same for `placebo` and `PACE-like` | |
| Listening notes by strength | |
| Choices 1–4 (also in the decisions log) | |

---

## E2-test. The main comparison

**Status:** planned

**Objective.** Compare every map on unseen speakers. Tests C3 and C5; contains
the placebo (E3) and the strength sweep (E6).

**Depends on.** E2-dev, with its choices logged.

**Data.** Folds 1–3: 18 source speakers × 5 targets = 90 items, ten sentences
each.

**Models.** All of the fixed protocol.

**Systems.** `identity`; `placebo`; `global shift`; `conditional shift`;
`conditional + global shift` (the uncentred per-phone shift); `global affine`;
`conditional affine`; `global barycentre`; `conditional barycentre`;
`conditional barycentre, centred`; `PACE-like, stage 1`; `PACE-like`.

**Method.** Run once.

```bash
# all systems at strength 1
python -m experiments.e2_maps --folds test
# the frontier: the strengths chosen in E2-dev, for the systems that matter
python -m experiments.e2_maps --folds test --set 'strengths=[...from the decisions log...]' \
  --set 'systems=["placebo", "global shift", "conditional shift", "global barycentre", "PACE-like"]'
python -m experiments.paper_assets
```

The second command appends to the same file; finished rows are skipped.

**Outputs.** `results/e2_maps.csv`, `results/e2_maps_summary.csv`,
`results/e2_maps_audio/`, then `paper/numbers.yaml`, `paper/tables/tab1_main.md`,
`paper/figures/fig3_frontier.*`.

**Expected, and why.**

| Quantity | Expectation | Reason |
|---|---|---|
| Δ `accent`, `conditional shift` vs `placebo` | shift higher | the placebo has the same form and the same noise but no accent difference to carry |
| Δ `accent`, `global shift` | near zero | a global shift cannot change a speaker-centred profile |
| Δ `accent`, retrieval maps | positive, possibly larger than the shift | their frames are real target-accent frames |
| Δ `secs`, retrieval maps | strongly negative | Proposition 3: the voice terms are replaced |
| Δ `secs`, `conditional shift` | small, comparable to `placebo` | Proposition 3: voice terms are kept; the rest is leak |
| Δ `secs`, `global shift` | negative | it moves the speaker centre |
| `conditional + global shift` vs `conditional shift` | same Δ `accent`, lower `secs` | it adds only the global part |
| Δ `wer` | shift < retrieval | smaller displacement |

How sure: the identity ordering follows from the algebra and I would be
surprised to see it fail. Whether the shift's accent gain is large enough to
separate from the placebo with 18 speakers is the open question of the paper;
I put it near even odds.

**Decision rule.**
- *Supports C3:* the paired contrast `conditional shift` − `placebo` on
  Δ `accent` has its 95% interval above zero.
- *Refutes C3:* the interval includes zero and its upper end is small
  relative to the retrieval maps' gain. Then the shift does not carry accent
  through the vocoder at this sample size.
- *Supports C5:* on the frontier figure the shift's curve lies above the
  PACE-like curve over the range of Δ `accent` both reach, **and** the paired
  contrast on Δ `secs` at the logged operating points favours the shift with
  its interval excluding zero. If the shift never reaches the baseline's
  accent level, C5 is stated only for the range it does reach, and that
  limit is reported.
- *Refutes C5:* the curves cross or coincide.

**If it refutes C3.** Do not rerun with other settings on the test folds.
Go to [outcomes](#what-paper-each-outcome-gives).

**Amended (A1, A3, A4, A5):** 42 pairs in three families, summarised
separately; `placebo` in the rules above means `placebo, matched`; intervals
from the two-way bootstrap; the remove family also runs the λ grid of A1 for
`conditional shift` and `placebo, matched`, which decides C7.

**HUMAN.** Listen to `results/e2_maps_audio/` for at least three pairs.

**Paper.** Section 5.3, Table 1, Figure 3: `e2.*`, `e2.contrast.*`, `e2.iso.*`.

**Log**

| Field | Value |
|---|---|
| Date, who | |
| Commit; config as in the decisions log (yes/no) | |
| Items and source speakers scored | |
| `conditional shift` − `placebo`, Δ `accent`: mean [interval] | |
| `conditional shift` − `PACE-like`, Δ `secs` and Δ `accent`: mean [interval] | |
| Does the shift reach the baseline's accent level? Common range | |
| Listening notes | |
| Decision for C3; decision for C5 | |

---

## E5. Ablations

**Status:** planned

**Objective.** Show which parts of the method matter. Secondary: none of
these can rescue a refuted claim.

**Depends on.** E2-test.

| Ablation | Command change | Prediction |
|---|---|---|
| Reference speakers per accent, 1 and 2 instead of 3 | `--set ref_speakers=1 --set tag=S1` (and 2) | Δ `accent` falls and the identity cost of the shift rises as speakers are removed, as 1/*S* predicts (the placebo needs two speakers and is absent at 1) |
| Speaker centring | compare `conditional + global shift` with `conditional shift` in the main file | same accent, worse identity without centring |
| Vocoder variant | `--set prematched_vocoder=false --set tag=plain` | whichever E2-dev did not choose is worse on edited audio |
| Content labels: k-means units instead of phones | task T3 | phones at least as good; if units are as good, say so, since units need no transcript |

Run each on the test folds, for `identity`, `placebo`, `conditional shift`,
`PACE-like` only:

```bash
python -m experiments.e2_maps --folds test --set ref_speakers=1 --set tag=S1 \
  --set 'systems=["conditional shift", "PACE-like"]'
python -m experiments.paper_assets
```

**Outputs.** `results/e2_maps_<tag>.csv`, `paper/tables/tab_e2_<tag>.md`.

**Paper.** Section 5.4, one short table or two sentences.

**Log**

| Ablation | Date, commit | Δ `accent`, Δ `secs` of `conditional shift` | As predicted? |
|---|---|---|---|
| *S* = 1 | | | |
| *S* = 2 | | | |
| no centring | | | |
| other vocoder | | | |
| k-means units | | | |

---

## E8. Listening test

**Status:** planned. HUMAN for everything except stimulus preparation and
analysis.

**Objective.** The only test of whether an accent is *heard*. Tests C6 and
gives human evidence for C5.

**Depends on.** E2-test supporting C3. If C3 is refuted this test is not run
as designed.

**Design.** Reuse `accent_l2/docs/HUMAN_EVAL_PROTOCOL.md` and its web form.

- **Systems (5):** original; identity; `conditional shift` at the logged
  strength; `PACE-like` default; `global barycentre` at strength 1.
- **Items (18):** for each test fold, six pairs in a fixed cycle (arabic →
  hindi → korean → mandarin → spanish → vietnamese → arabic), the first test
  sentence, no selection by ear.
- **Assignment:** Latin square over systems, each listener hears each item
  once.
- **Scales:** similarity to the target accent, 1–7, after three anchor clips
  of that accent from speakers not in the test; same speaker as the
  reference clip, 1–5; overall quality, 1–5.
- **Controls:** degraded clips and repeated clips; exclusion rules fixed
  before collection.
- **Listeners:** a pilot of 5–10, then at least 30. The number is a judgement
  about a medium-sized effect, not a power calculation.

**Primary contrasts, fixed now.**
1. `conditional shift` > identity on accent similarity.
2. `conditional shift` > `PACE-like` on speaker similarity.
3. `conditional shift` vs `PACE-like` on accent similarity (reported either
   way).

**Amended (A5):** a fourth, secondary contrast, reported and not in the Holm
family: accentedness (1–9) of one remove-family item set at λ ∈ {−1, 0, 0.5, 1},
rank correlation with λ per listener.

Holm correction over the three. Analysis by a mixed model with listener and
item as random effects, or, if that is not available, a Wilcoxon signed-rank
test on per-listener means.

**Expected, and why.** Identity and voice similarity: the shift above
PACE-like, for the reasons of E2. Accent: uncertain. A shift of phone means
may be audible only at strengths above 1, and listeners may hear artefacts as
"foreignness". I would not be surprised by a null on contrast 1.

**Decision rule.** C6 is supported only if contrasts 1 and 2 both hold after
correction.

**HUMAN.** Ethics requirements of the institution; platform and payment;
licence check for playing L2-ARCTIC audio to listeners; recruiting.

**Paper.** Section 5.5, Table 4: `e8.*` (task T5 produces these keys).

**Log**

| Field | Value |
|---|---|
| Pilot: date, listeners, problems found | |
| Main: date, listeners recruited / kept after exclusions | |
| Contrast 1, 2, 3: estimate, interval, corrected p | |
| Decision for C6 | |

---

## Optional experiments

Not needed for the paper. Start only when E2-test is logged.

- **O1. Durations.** Phone durations by one-dimensional transport.
  Specification in [docs/E7_durations.md](docs/E7_durations.md).
- **O2. Native → accented.** Add CMU ARCTIC as `native`
  (`--set cmu_arctic=...`). The two corpora differ in studio and aligner, so
  an accent × phone difference between them is confounded; re-align both with
  one aligner first.
- **O3. More speakers.** Repeat E4 on a corpus with more speakers per accent
  to see the 1/*S* curve beyond *S* = 2.

---

## What paper each outcome gives

Decided now, so that the result does not choose the story.

| Scenario | What happened | Paper |
|---|---|---|
| **A** | C1, C2, C3, C5 supported, C6 supported | The full paper as drafted. |
| **B** | C1–C5 supported, C6 not (listeners do not hear the accent, or no time) | The same paper with the listening result reported as it is; the title and abstract say "accent evidence", not "accent transfer". |
| **C** | C1, C2 supported; C3 refuted (the shift does not survive the vocoder) | An analysis paper: where accent lives, the 1/*S* law, the circularity of reference-speaker evidence (C4), and the negative result for mean shifts. One further map may be tried on the development fold first: retrieval for the accent part with the source speaker's own residual added back. |
| **D** | C1 refuted | Short negative paper or a thesis chapter: accent is not in phone means of this representation; where else it might be. |
| **E** | E0 fails | E1 and E4 only, representation analysis, no audio. |
| **F** | M2 refutes C8 (amendment A8) | Whichever of A–C holds, on the change family; add and remove reported as confounded with studio; the strength dial shown on L2 → L2. |

My estimate of scenario A, before any data: somewhat under one in two.

---

## Implementation tasks

Code that the experiments above need and that does not exist yet. Each ends
with a test in `tests/`.

| # | Task | Needed for | Done when |
|---|---|---|---|
| T1 | Locate the accent classifier named in PACE's footnote. Add `metrics.AccentClassifier` (wav → probabilities over the six accents) and columns `clf_target`, `clf_hit` in `e2_maps.py`. Record how it was trained and on which speakers. | M1(c), R1, a column of Table 1 | it runs on natural test utterances and its accuracy is logged in M1 |
| T2 | A second, independent encoder for the profile score: HuBERT-Large via torchaudio, statistics extracted to `cache_hubert/`, column `accent_indep` in `e2_maps.py`. | robustness of C3 | Δ `accent_indep` is in `e2_maps.csv` for the test folds |
| T3 | k-means units as content labels: fit on fitting speakers only, per fold; a config entry `labels: phones` or `units`. | E5 | E5 row filled |
| T4 | Shrinkage of the conditional delta (low rank across phones or James–Stein), with a config entry. Only if E4 asks for it. | E2-dev | tested on the synthetic world: lower error at small *S* |
| T5 | Listening test: adapt `accent_l2/src/humaneval/build_stimuli.py` to the five systems; an analysis script that writes `results/e8_listening.csv`; `e8.*` keys in `paper_assets.py`. | E8 | pilot data analysed end to end |
| T2′ | Re-specified by A6: phone-recogniser confusion profiles against L2-ARCTIC's annotated substitutions; `corpus.annotated_phones` reads the annotation (format checked by S0) | robustness of C3 | column `accent_phones` in `e2_maps.csv` for the test folds |
| T6 | One Montreal Forced Aligner run (`english_us_arpa`) over all 28 speakers and `ksp`, output `<dir>/<SPEAKER>/<utt>.TextGrid`, set `alignments:`; S0 on the result | A1, everything | S0 passes on the new alignments |
| T7 | M2: `ksp` cached as its own group, excluded from the main experiments; a script for the cosine ranking of A8 | M2 | M2 logged |

---

## Reading notes

Facts from the literature that bear on the plan. Read on 16 Nov 2026 through
an automatic reader of the papers' full text; a person should confirm each
figure against the PDF before it is used in the paper.

- **PACE, Table I** (WER % / CER % / STOI / SECS / accent accuracy %).
  Stage 1 only: 14.2 / 7.4 / 0.884 / 0.833 / 4.4. Default: 16.0 / 8.3 /
  0.802 / 0.583 / 39.0. Stage 2 only: 16.2 / 8.5 / 0.799 / 0.584 / 38.7.
  Original-space retrieval: 18.2 / 9.5 / 0.772 / 0.470 / 52.7. Reference
  replacement: 20.1 / 10.4 / 0.750 / 0.413 / 66.5. These agree with the
  table in R1 where they overlap. The row "γ = 0.3" of R1 was not found in
  this reading: confirm it or drop it.
- **PACE, protocol.** 1,000 source utterances, each to five accents; bank of
  50,000 frames per accent; λ = 0.1, ε = 0.01, k = 4, γ = 0.7; subspace
  dimension not stated. The paper does not say whether source speakers were
  excluded from fitting the subspace, and does not describe how its accent
  classifier was trained. Stage 2 alone reproduces the default almost
  exactly, so PACE's first stage adds little on its own measure.
- **A speaker-disjoint accent classifier exists in the literature** (Qu,
  Todisco, Evans, arXiv:2609.10466): frozen encoder, frames pooled within
  aligned phonemes, linear classifier, four folds with one speaker per first
  language held out, which is our fold protocol. It is a design for task T1
  or T2 that we can train ourselves on the fitting speakers of each fold,
  if PACE's classifier cannot be located or was trained on our test
  speakers. Their ablation with WavLM features (utterance pooling about 41%
  macro-F1, phoneme units about 72%) is prior evidence for C1.
- **Speaker cosine reacts to accent** (Yang and Hansen, arXiv:2603.05977):
  about a quarter of their fall in speaker similarity disappeared in a
  subspace orthogonal to accent. Our Δ `secs` therefore overstates the change
  of voice for every system that changes accent. The contrast with the
  placebo and the listening test are the remedies; say so in the paper.
- **Accent classifiers learn speakers** (Yang et al., arXiv:2306.06524): with
  four speakers per accent their identifier relied on speaker identity until
  formants and pitch were perturbed. Supports the design of M1.
- **Retrieval carries pronunciation** (Lobashev et al., arXiv:2506.09709):
  kNN-VC is reported to bring the reference language's pronunciation into
  cross-lingual output. This is the mechanism PACE's second stage relies on.

## Deviations log

Any departure from the plan above: what, why, when, and which entries it
affects. The original text of the entry stays.

| Date | Entry | What changed | Why | Who |
|---|---|---|---|---|
| 17 Nov 2026 | protocol, E1, E2, M2 | A1: native group, one MFA alignment, three pair families, strength dial | the paper's use case is keeping, adding, removing and scaling the speaker's own accent in English | Artem; written by Claude |
| 17 Nov 2026 | E0 | A2: accent retention through the channel, threshold 0.5 | a vocoder trained on native speech may erase accent before any edit | Artem; written by Claude |
| 17 Nov 2026 | E2, M1 | A3: placebo matched in transport effort | the raw placebo is estimated from fewer speakers and leaks more voice | Artem; written by Claude |
| 17 Nov 2026 | statistics | A4: two-way speaker bootstrap | the target reference speaker is a second random factor | Artem; written by Claude |
| 17 Nov 2026 | E2, E8, claims | A5: `position` endpoint, claim C7 | strength control needs a read-out and a pre-stated test | Artem; written by Claude |
| 17 Nov 2026 | T2 | A6: phone-recogniser metric instead of HuBERT as primary | HuBERT is not independent of WavLM | Artem; written by Claude |
| 17 Nov 2026 | E2-dev | A7: power estimate before E2-test | learn the likely interval width before spending the test folds | Artem; written by Claude |
| 17 Nov 2026 | new M2 | A8: studio check with `ksp`, claim C8 | native and L2 speakers were recorded in different studios | Artem; written by Claude |
| 16 Dec 2026 | extract, E2-dev, E2-test, E8 | Every scored E2 clip is saved as FLAC with a manifest (`save_audio`, `e2_maps.AudioStore`), and the cache stores corpus utterance ids. Code only: no system, metric, fold or decision rule changes | the code kept only the first fold-0 utterance at strengths 0 and 1, so the test folds would have left no audio for E8 and none for metrics fixed after the run (T1, T2′) | Artem (agreed in chat); written by Claude |

## Decisions log

Choices made at gates and in E2-dev. E2-test may not start until its settings
are here.

| Date | Decision | Basis (entry, numbers) | Who |
|---|---|---|---|
| | | | |
