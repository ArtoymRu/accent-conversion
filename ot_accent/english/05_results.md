---
title: "Accent Is a Conditional: Speaker-Preserving Accent Editing in Frozen Speech Representations"
author: "Artem Ostrovskii, ITMO University"
date: "Draft of the Results (Section 5), written before the experiments"
---

<!--
Drafted by Claude on 16 Nov 2026 at Artem's request. NO EXPERIMENT HAS BEEN RUN.
How this file works:
- Every number is a placeholder that english/build.py fills from paper/numbers.yaml:
  {{key}} in text (a blank until the value exists), {{cell:key}} and {{cellci:key}} in
  tables (an empty cell until then), {{figure:name|note}} (a framed box until the figure
  file exists). No number may be typed in by hand.
- [ ... ]{.expected} marks an expected result: a prediction recorded in JOURNAL.md before
  the experiments. When the result exists, each such sentence must be confirmed, rewritten
  to say what was found, or deleted, and the mark removed. A refuted expectation is reported
  as refuted.
- Keys with the prefix e8 (listening test) are not produced by any script yet (journal
  task T5).
- When all placeholders are filled, delete the status note below the heading.
-->

# 5. Results

> **Status of this draft.** No experiment has been run yet. Three
> conventions are used. A blank ( \_\_\_\_\_ ) or an empty table cell stands
> for a value that will be taken from the result files. A framed box marks
> the place of a figure. [Text in coloured italics states an expected
> result: a prediction recorded before the experiments, which the data may
> confirm or refute.]{.expected} All other statements describe what was
> measured and how, and do not depend on the outcome.

This section reports the results in the order of the three research
questions. The study tested the hypothesis that accent is an accent-by-phone
interaction in frozen speech representations, and that a per-phone
translation of speaker-centred frames therefore changes the accent while
preserving the speaker. All measurements were made on L2-ARCTIC [13] with
frames from layer 6 of WavLM-Large [3]. Speakers used for testing were
excluded from every estimate, and all measures on edited speech are given as
differences from resynthesis without editing.

## 5.1 Resynthesis without editing

Before any edit was applied, the channel formed by the encoder and the
vocoder was examined. Resynthesis changed the word error rate from
{{e0.original.wer|.3f}} for the original recordings to
{{e0.resynthesis_prematched_vocoder.wer|.3f}}, and the speaker cosine
between a resynthesised utterance and its original was
{{e0.resynthesis_prematched_vocoder.secs|.2f}}. [These values are expected
to show that the channel preserves both the words and the voice well enough
for edits to be compared.]{.expected}

## 5.2 Where accent is located

The first research question concerned the share of each term of the model in
the variance of frames. Table 2 presents these shares for layer 6, together
with the range obtained when accent labels were shuffled across speakers and
the range obtained when each speaker was removed in turn. Figure 2
illustrates the two accent terms across layers.

\setcounter{table}{1}
\begingroup\small\singlespacing

Table: Share of each term of model (1) in the variance of frames at layer 6,
in percent. The placebo range is given for the two accent terms only.

| Term | Share, % | Placebo range, % | Range with one speaker removed, % |
|------------|-----|------|-------|
| Phone | {{cell:e1.L6.content.share|.2f}} | | {{cellrange:e1.L6.content.loo|.2f}} |
| Speaker | {{cell:e1.L6.speaker.share|.2f}} | | {{cellrange:e1.L6.speaker.loo|.2f}} |
| Accent, global | {{cell:e1.L6.accent_global.share|.2f}} | {{cellrange:e1.L6.accent_global.placebo|.2f}} | {{cellrange:e1.L6.accent_global.loo|.2f}} |
| Accent by phone | {{cell:e1.L6.accent_x_content.share|.2f}} | {{cellrange:e1.L6.accent_x_content.placebo|.2f}} | {{cellrange:e1.L6.accent_x_content.loo|.2f}} |
| Speaker by phone | {{cell:e1.L6.speaker_x_content.share|.2f}} | | {{cellrange:e1.L6.speaker_x_content.loo|.2f}} |
| Residual | {{cell:e1.L6.residual.share|.2f}} | | {{cellrange:e1.L6.residual.loo|.2f}} |

\endgroup

{{figure:fig2_variance|Left panel: share of the accent-by-phone term and of the global accent term in the variance of frames, for layers 3, 6, 9, 12, 18 and 24, each with its placebo band and its range when one speaker is removed. Right panel: proportion of unseen speakers whose accent is identified from the phone profile and from the speaker centre, by layer.}}

*Figure 2: The two accent terms by layer (left) and identification of the
accent of an unseen speaker (right).*

At layer 6, the accent-by-phone term accounted for
{{e1.L6.accent_x_content.share|.2f}}% of the variance, whereas shuffled
labels produced at most {{e1.L6.accent_x_content.placebo_hi|.2f}}%. When any
single speaker was removed, the share did not fall below
{{e1.L6.accent_x_content.loo_min|.2f}}%. [The accent-by-phone term is
expected to lie above its placebo range and to remain above it when any
speaker is removed, which would indicate a component that belongs to the
accents and not to particular speakers.]{.expected} The global accent term
accounted for {{e1.L6.accent_global.share|.2f}}%, against a placebo range
of up to {{e1.L6.accent_global.placebo_hi|.2f}}%. [This term is expected to
be indistinguishable from its placebo: with four speakers per accent, a
difference between group averages is largely a difference between
individuals.]{.expected} The speaker term and the speaker-by-phone term
accounted for {{e1.L6.speaker.share|.2f}}% and
{{e1.L6.speaker_x_content.share|.2f}}%, respectively.

The accent of a speaker excluded from the estimates was identified from the
phone profile in {{e1.L6.id_conditional|.2f}} of cases and from the speaker
centre in {{e1.L6.id_global|.2f}} of cases; chance level is 0.17. [The
profile is expected to identify the accent considerably better than the
centre, in line with the finding of [12] that phoneme-level units are
necessary for accent identification with unseen speakers.]{.expected}
Across layers, the accent-by-phone share was largest at layer
{{e1.best_layer}}. [The largest share is expected in the early-middle
layers, which would be consistent with the observations of [11] and [14].]{.expected}

## 5.3 Number of speakers required by a direction

The second research question concerned the error of an accent direction
estimated from $S$ speakers. Table 3 compares the measured error of the
global and of the per-phone direction with the value predicted by
Proposition 1, and relates both to the squared norm of the direction
itself.

\begingroup\small\singlespacing

Table: Error of the two accent directions estimated from $S$ speakers per
accent: measured, predicted by Proposition 1, and relative to the squared
norm of the direction (signal).

| Direction | $S$ | Measured error | Predicted error | Signal | Error / signal |
|-------|--|-----|-----|-----|-----|
| Global | 1 | {{cell:e4.S1.global.error|.3g}} | {{cell:e4.S1.global.predicted|.3g}} | {{cell:e4.S1.global.signal|.3g}} | {{cell:e4.S1.global.error_over_signal|.2f}} |
| Global | 2 | {{cell:e4.S2.global.error|.3g}} | {{cell:e4.S2.global.predicted|.3g}} | {{cell:e4.S2.global.signal|.3g}} | {{cell:e4.S2.global.error_over_signal|.2f}} |
| Per phone | 1 | {{cell:e4.S1.conditional.error|.3g}} | {{cell:e4.S1.conditional.predicted|.3g}} | {{cell:e4.S1.conditional.signal|.3g}} | {{cell:e4.S1.conditional.error_over_signal|.2f}} |
| Per phone | 2 | {{cell:e4.S2.conditional.error|.3g}} | {{cell:e4.S2.conditional.predicted|.3g}} | {{cell:e4.S2.conditional.signal|.3g}} | {{cell:e4.S2.conditional.error_over_signal|.2f}} |

\endgroup

[The measured errors are expected to agree with the predictions to within
about 20%, since the prediction is an identity when speakers are
independent.]{.expected} For two speakers per accent, the error of the
global direction amounted to {{e4.S2.global.error_over_signal|.2f}} times
its signal, and that of the per-phone direction to
{{e4.S2.conditional.error_over_signal|.2f}} times its signal. [The error of
the global direction is expected to exceed its signal, which would mean that
a global accent direction estimated from this corpus mostly reflects the
reference speakers. Whether the error of the per-phone direction falls below
its signal is the open point of this experiment: it depends on the size of
the speaker-by-phone term.]{.expected} For the three reference speakers
used in Section 5.4, Proposition 1 gives ratios of
{{e4.S3.global.rho_predicted|.2f}} and
{{e4.S3.conditional.rho_predicted|.2f}}.

## 5.4 Editing of held-out speakers

The third research question concerned the effect of each editing map on
speakers excluded from all estimates. In total, {{e2.items}} items from
{{e2.source_speakers}} source speakers were edited. Table 4 summarises the
change in accent evidence, speaker similarity and word error rate at
strength 1, and Figure 3 shows accent evidence against speaker similarity as
the strength of each map was varied.

\begingroup\small\singlespacing

Table: Editing of held-out speakers at strength 1: differences from
resynthesis without editing, with 95% intervals over source speakers in
brackets. Accent evidence is measured against unseen speakers of the target
accent.

| System | Change in accent evidence | Change in speaker cosine | Change in word error rate |
|---------|--------|--------|--------|
| Placebo | {{cellci:e2.placebo.d_accent|+.3f}} | {{cellci:e2.placebo.d_secs|+.3f}} | {{cellci:e2.placebo.d_wer|+.3f}} |
| Global shift | {{cellci:e2.global_shift.d_accent|+.3f}} | {{cellci:e2.global_shift.d_secs|+.3f}} | {{cellci:e2.global_shift.d_wer|+.3f}} |
| Conditional shift | {{cellci:e2.conditional_shift.d_accent|+.3f}} | {{cellci:e2.conditional_shift.d_secs|+.3f}} | {{cellci:e2.conditional_shift.d_wer|+.3f}} |
| Conditional and global shift | {{cellci:e2.conditional_global_shift.d_accent|+.3f}} | {{cellci:e2.conditional_global_shift.d_secs|+.3f}} | {{cellci:e2.conditional_global_shift.d_wer|+.3f}} |
| Retrieval | {{cellci:e2.global_barycentre.d_accent|+.3f}} | {{cellci:e2.global_barycentre.d_secs|+.3f}} | {{cellci:e2.global_barycentre.d_wer|+.3f}} |
| PACE-like, transport stage only | {{cellci:e2.pace_like_stage_1.d_accent|+.3f}} | {{cellci:e2.pace_like_stage_1.d_secs|+.3f}} | {{cellci:e2.pace_like_stage_1.d_wer|+.3f}} |
| PACE-like | {{cellci:e2.pace_like.d_accent|+.3f}} | {{cellci:e2.pace_like.d_secs|+.3f}} | {{cellci:e2.pace_like.d_wer|+.3f}} |

\endgroup

{{figure:fig3_frontier|Change in accent evidence (horizontal axis) against change in speaker cosine (vertical axis) for each editing map; one line per map, with strength increasing along the line. Test folds only.}}

*Figure 3: Accent evidence against speaker similarity as the strength of
each map increases.*

The conditional shift changed accent evidence by
{{e2.conditional_shift.d_accent|+.3f}}, and the placebo by
{{e2.placebo.d_accent|+.3f}}; the paired difference between the two was
{{e2.contrast.conditional_shift__placebo.d_accent|+.3f}}, with a 95%
interval from {{e2.contrast.conditional_shift__placebo.d_accent.lo|+.3f}} to
{{e2.contrast.conditional_shift__placebo.d_accent.hi|+.3f}}. [The
conditional shift is expected to raise accent evidence above the placebo,
with an interval that excludes zero. This is the central prediction of the
study and also its least certain one: a shift of phone means may be too
small to survive synthesis.]{.expected} The global shift changed accent
evidence by {{e2.global_shift.d_accent|+.3f}}. [A value close to zero is
expected, because a global shift cannot alter a speaker-centred
profile.]{.expected}

Retrieval changed accent evidence by
{{e2.global_barycentre.d_accent|+.3f}} and the speaker cosine by
{{e2.global_barycentre.d_secs|+.3f}}; for the PACE-like system the
corresponding values were {{e2.pace_like.d_accent|+.3f}} and
{{e2.pace_like.d_secs|+.3f}}. The conditional shift changed the speaker
cosine by {{e2.conditional_shift.d_secs|+.3f}}, and the placebo by
{{e2.placebo.d_secs|+.3f}}. On paired items, the difference in speaker
cosine between the conditional shift and the PACE-like system was
{{e2.contrast.conditional_shift__pace_like.d_secs|+.3f}}, with an interval
from {{e2.contrast.conditional_shift__pace_like.d_secs.lo|+.3f}} to
{{e2.contrast.conditional_shift__pace_like.d_secs.hi|+.3f}}. [Retrieval is
expected to yield the strongest accent evidence together with a marked loss
of speaker similarity, in line with the operating points reported in [7],
whereas the conditional shift is expected to cost little more similarity
than the placebo. If the two curves of Figure 3 overlap in accent evidence,
the conditional shift is expected to retain more speaker similarity at the
same level of accent evidence.]{.expected} The conditional shift changed
the word error rate by {{e2.conditional_shift.d_wer|+.3f}}, and the
PACE-like system by {{e2.pace_like.d_wer|+.3f}}. [A smaller increase is
expected for the shift, since it displaces frames less.]{.expected}

## 5.5 Control experiments

Two controls were examined. In the first, each speaker was converted towards
other speakers of the same accent, so that the accent could not change.
Table 5 reports, for this case, the change in accent evidence measured
against the reference speakers themselves and the change in speaker cosine.

\begingroup\small\singlespacing

Table: Same-accent control: source and target accent coincide. Accent
evidence is measured here against the speakers from whom the map was
estimated.

| System | Change in accent evidence (reference speakers) | Change in speaker cosine |
|---------|--------|--------|
| Placebo | {{cellci:e2same.placebo.d_accent_fit|+.3f}} | {{cellci:e2same.placebo.d_secs|+.3f}} |
| Retrieval | {{cellci:e2same.global_barycentre.d_accent_fit|+.3f}} | {{cellci:e2same.global_barycentre.d_secs|+.3f}} |
| PACE-like | {{cellci:e2same.pace_like.d_accent_fit|+.3f}} | {{cellci:e2same.pace_like.d_secs|+.3f}} |

\endgroup

[Retrieval is expected to gain accent evidence against its reference
speakers even though the accent is unchanged, which would show that evidence
measured against the speakers a map draws from is partly evidence of their
voices. No expectation is stated for the PACE-like system, in which
retrieval takes place inside a projected space.]{.expected}

In the second control, the number of reference speakers per accent was
reduced from three to two and to one, which changed the accent evidence of
the conditional shift to {{e2[S2].conditional_shift.d_accent|+.3f}} and
{{e2[S1].conditional_shift.d_accent|+.3f}}, respectively. Without removal of
the speaker centre (conditional and global shift, Table 4), accent evidence
changed by {{e2.conditional_global_shift.d_accent|+.3f}} and the speaker
cosine by {{e2.conditional_global_shift.d_secs|+.3f}}. [Accent evidence is
expected to decrease as reference speakers are removed, as Proposition 1
predicts, and the uncentred shift is expected to give similar accent
evidence at a lower speaker similarity.]{.expected}

## 5.6 Listening test

Listeners rated a fixed subset of the test items for similarity to the
target accent, similarity to the source speaker and overall quality.
Table 6 gives the mean ratings.

\begingroup\small\singlespacing

Table: Mean ratings of the listening test, with 95% intervals.

| System | Accent similarity (1–7) | Speaker similarity (1–5) | Quality (1–5) |
|---------|------|------|------|
| Original recording | | | |
| Resynthesis without editing | | | |
| Conditional shift | | | |
| PACE-like | | | |
| Retrieval | | | |

\endgroup

[The conditional shift is expected to be rated closer to the target accent
than resynthesis without editing, and closer to the source speaker than the
PACE-like system.]{.expected} No expectation is stated for the comparison of
perceived accent between the conditional shift and the PACE-like system; the
result will be reported whatever its direction.

## 5.7 Issues affecting the results

Three issues should be borne in mind when the results are read. First, the
test folds contain 18 source speakers, so that the intervals are inevitably
wide, and four speakers per accent limit what can be concluded about an
accent as such. Second, the baseline is a reimplementation: the code of [7]
is not available, and the dimension of its subspace is not stated. Third,
speaker-verification embeddings respond to accent itself [9]; a fall in
speaker cosine therefore overstates the change of voice for every system
that changes the accent, although comparisons with the placebo are not
affected.

# References

Numbers are those of the preceding sections.

| [3] S. Chen et al., "WavLM: Large-scale self-supervised pre-training for full stack speech processing," *IEEE Journal of Selected Topics in Signal Processing*, 2022.
| [7] Y. Qu, M. Panariello, M. Todisco, and N. Evans, "Partial accent-control editing in frozen speech representations for accent conversion," arXiv:2609.22031, 2026.
| [9] M. Yang and J. H. L. Hansen, "Activation steering for accent-neutralized zero-shot text-to-speech," arXiv:2603.05977, 2026.
| [11] M. Yang, R. C. M. C. Shekar, O. Kang, and J. H. L. Hansen, "What can an accent identifier learn? Probing phonetic and prosodic information in a wav2vec2-based accent identification model," in *Proc. Interspeech*, 2023.
| [12] Y. Qu, M. Todisco, and N. Evans, "Phoneme-aware pronunciation representations for L2-English L1-background accent identification," arXiv:2609.10466, 2026.
| [13] G. Zhao et al., "L2-ARCTIC: A non-native English speech corpus," in *Proc. Interspeech*, 2018.
| [14] J. Zhong, Y. Wang, K. Richmond, and P. Bell, "Rethinking discrete speech representation tokens for accent generation," arXiv:2601.19786, 2026.
