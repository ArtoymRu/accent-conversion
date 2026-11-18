---
title: "Accent Is a Conditional: Speaker-Preserving Accent Editing in Frozen Speech Representations"
author: "Artem Ostrovskii, ITMO University"
date: "Draft of the Results (Section 5)"
---

<!--
Drafted by Claude on 16 Nov 2026 at Artem's request; wording smoothed by Claude on
18 Nov 2026 at his request (simple style kept). NO EXPERIMENT HAD BEEN RUN on 18 Nov:
results/ was empty and paper/numbers.yaml was {}.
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
- Not yet covered (amendments A1, A5, A6, A8 of 17 Nov): the native group from CMU ARCTIC,
  the three pair families, the strength dial and `position`, the phone-recogniser metric
  and the studio check M2. paper_assets.py does not yet write keys for them; add the
  subsections when it does.
- When all placeholders are filled, delete the status note below the heading.
-->

# 5. Results

> **Status of this draft.** The experiments are in progress, and their
> values will be inserted as the runs are completed. Three conventions are
> used. A blank ( \_\_\_\_\_ ) or an empty table cell stands for a value that
> will come from the result files. A framed box marks the place of a figure.
> [Text in coloured italics states an expected result: a prediction made
> before the experiments, which the data may confirm or refute.]{.expected}
> All other statements describe what is measured and how, and do not depend
> on the outcome.

This section follows the three research questions in order. The hypothesis
under test is that accent appears in frozen speech representations as an
accent-by-phone interaction, so that a per-phone translation of
speaker-centred frames should change the accent and keep the speaker. All
measurements use frames from layer 6 of WavLM-Large [3] on L2-ARCTIC [13].
Test speakers were excluded from every estimate, and every measure on edited
speech is reported as a difference from resynthesis without editing.

## 5.1 Resynthesis without editing

Before any edit, we checked what the channel itself does: the encoder
followed by the vocoder. Resynthesis changed the word error rate from
{{e0.original.wer|.3f}} for the original recordings to
{{e0.resynthesis_prematched_vocoder.wer|.3f}}. The speaker cosine between a
resynthesised utterance and its original was
{{e0.resynthesis_prematched_vocoder.secs|.2f}}, and the channel kept a
fraction of {{e0.resynthesis_prematched_vocoder.accent_retention|.2f}} of the
accent margin of the original recordings. [We expect the channel to keep the
words and the voice well enough for edits to be compared, and to keep at
least half of the accent margin.]{.expected}

## 5.2 Where accent is located

The first research question asks how the variance of frames divides among
the terms of the model. Table 2 gives the share of each term at layer 6,
with two reference ranges: one from accent labels shuffled across speakers
(placebo), and one from removing each speaker in turn. Figure 2 shows the
two accent terms across layers.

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
{{e1.L6.accent_x_content.share|.2f}}% of the variance; shuffled labels gave
at most {{e1.L6.accent_x_content.placebo_hi|.2f}}%, and removing any single
speaker left at least {{e1.L6.accent_x_content.loo_min|.2f}}%. [If the
hypothesis holds, this term lies above its placebo range and stays there
when any speaker is removed. That would mark a component that belongs to the
accents rather than to particular speakers.]{.expected} The global accent
term accounted for {{e1.L6.accent_global.share|.2f}}% (placebo up to
{{e1.L6.accent_global.placebo_hi|.2f}}%). [We expect it to be
indistinguishable from its placebo: with four speakers per accent, a
difference between group averages is mostly a difference between
individuals.]{.expected}

The accent of a speaker excluded from the estimates was identified from the
phone profile in {{e1.L6.id_conditional|.2f}} of cases and from the speaker
centre in {{e1.L6.id_global|.2f}}; chance is 0.17. [The profile should do
clearly better than the centre, in line with the finding of [12] that
phoneme-level units are needed to identify the accent of unseen
speakers.]{.expected} Across layers, the accent-by-phone share peaked at
layer {{e1.best_layer}}. [The observations of [11] and [14] suggest a peak in
the early-middle layers.]{.expected}

## 5.3 How many speakers a direction needs

The second research question concerns the error of an accent direction
estimated from $S$ speakers. Table 3 compares the measured error of the
global and the per-phone direction with the error predicted by
Proposition 1, and relates both to the squared norm of the direction
itself (the signal).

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

[Since the prediction is exact in expectation when speakers are
independent, the measured errors should agree with it to within about
20%.]{.expected} With two speakers per accent, the error of the global
direction was {{e4.S2.global.error_over_signal|.2f}} times its signal, and
that of the per-phone direction {{e4.S2.conditional.error_over_signal|.2f}}
times. [We expect the global error to exceed the signal, which would mean
that a global direction estimated from this corpus mostly reflects the
reference speakers. Whether the per-phone error falls below its signal is
the open question of this experiment: it depends on the size of the
speaker-by-phone term.]{.expected} For the three reference speakers used in
Section 5.4, Proposition 1 gives ratios of
{{e4.S3.global.rho_predicted|.2f}} and {{e4.S3.conditional.rho_predicted|.2f}}.

## 5.4 Editing speech of held-out speakers

The third research question concerns the effect of each editing map on
speakers excluded from all estimates. In total, {{e2.items}} items from
{{e2.source_speakers}} source speakers were edited. Table 4 summarises the
changes in accent score, speaker similarity and word error rate at strength
1, and Figure 3 plots accent score against speaker similarity as the
strength of each map varies.

\begingroup\small\singlespacing

Table: Editing speech of held-out speakers at strength 1: differences from
resynthesis without editing, with 95% intervals from a bootstrap over
speakers in brackets. The accent score is measured against unseen speakers
of the target accent. The matched placebo is scaled to the same size of
edit as the conditional shift.

| System | Change in accent score | Change in speaker cosine | Change in word error rate |
|---------|--------|--------|--------|
| Placebo | {{cellci:e2.placebo.d_accent|+.3f}} | {{cellci:e2.placebo.d_secs|+.3f}} | {{cellci:e2.placebo.d_wer|+.3f}} |
| Placebo, matched | {{cellci:e2.placebo_matched.d_accent|+.3f}} | {{cellci:e2.placebo_matched.d_secs|+.3f}} | {{cellci:e2.placebo_matched.d_wer|+.3f}} |
| Global shift | {{cellci:e2.global_shift.d_accent|+.3f}} | {{cellci:e2.global_shift.d_secs|+.3f}} | {{cellci:e2.global_shift.d_wer|+.3f}} |
| Conditional shift | {{cellci:e2.conditional_shift.d_accent|+.3f}} | {{cellci:e2.conditional_shift.d_secs|+.3f}} | {{cellci:e2.conditional_shift.d_wer|+.3f}} |
| Conditional and global shift | {{cellci:e2.conditional_global_shift.d_accent|+.3f}} | {{cellci:e2.conditional_global_shift.d_secs|+.3f}} | {{cellci:e2.conditional_global_shift.d_wer|+.3f}} |
| Retrieval | {{cellci:e2.global_barycentre.d_accent|+.3f}} | {{cellci:e2.global_barycentre.d_secs|+.3f}} | {{cellci:e2.global_barycentre.d_wer|+.3f}} |
| PACE-like, transport stage only | {{cellci:e2.pace_like_stage_1.d_accent|+.3f}} | {{cellci:e2.pace_like_stage_1.d_secs|+.3f}} | {{cellci:e2.pace_like_stage_1.d_wer|+.3f}} |
| PACE-like | {{cellci:e2.pace_like.d_accent|+.3f}} | {{cellci:e2.pace_like.d_secs|+.3f}} | {{cellci:e2.pace_like.d_wer|+.3f}} |

\endgroup

{{figure:fig3_frontier|Change in accent score (horizontal axis) against change in speaker cosine (vertical axis) for each editing map; one line per map, with strength increasing along the line. Test folds only.}}

*Figure 3: Accent score against speaker similarity as the strength of each
map increases.*

On the same items, the accent score of the conditional shift differed from
that of the matched placebo by
{{e2.contrast.conditional_shift__placebo_matched.d_accent|+.3f}} (95% interval
{{e2.contrast.conditional_shift__placebo_matched.d_accent.lo|+.3f}} to
{{e2.contrast.conditional_shift__placebo_matched.d_accent.hi|+.3f}}).
[This is the central prediction of the study: the difference should be
positive, with an interval that excludes zero. It is also the least certain one, because a shift of phone means may
be too small to survive synthesis.]{.expected} The global shift changed the
accent score by {{e2.global_shift.d_accent|+.3f}}. [A value near zero is
expected, since a global shift cannot alter a speaker-centred
profile.]{.expected}

Retrieval and the PACE-like system changed the accent score by
{{e2.global_barycentre.d_accent|+.3f}} and {{e2.pace_like.d_accent|+.3f}},
and the speaker cosine by {{e2.global_barycentre.d_secs|+.3f}} and
{{e2.pace_like.d_secs|+.3f}}. The conditional shift changed the speaker
cosine by {{e2.conditional_shift.d_secs|+.3f}}, against
{{e2.placebo_matched.d_secs|+.3f}} for the matched placebo. On the same
items, its speaker cosine differed from that of the PACE-like system by
{{e2.contrast.conditional_shift__pace_like.d_secs|+.3f}} (95% interval
{{e2.contrast.conditional_shift__pace_like.d_secs.lo|+.3f}} to
{{e2.contrast.conditional_shift__pace_like.d_secs.hi|+.3f}}). [We expect
retrieval to give the highest accent score with a marked loss of speaker
similarity, as in the operating points reported in [7], and the conditional
shift to lose little more similarity than the placebo. Where the curves of
Figure 3 overlap in accent score, the conditional shift should keep more
speaker similarity at the same score.]{.expected} The word error rate changed
by {{e2.conditional_shift.d_wer|+.3f}} for the conditional shift and by
{{e2.pace_like.d_wer|+.3f}} for the PACE-like system. [The shift moves frames
less, so its increase should be smaller.]{.expected}

## 5.5 Control experiments

Two controls were run. In the first, each speaker was converted towards
other speakers of the same accent, so that the accent could not change.
Table 5 gives, for this case, the change in accent score measured against
the reference speakers themselves, and the change in speaker cosine.

\begingroup\small\singlespacing

Table: Same-accent control: source and target accent coincide. The accent
score is measured here against the speakers from whom the map was
estimated.

| System | Change in accent score (reference speakers) | Change in speaker cosine |
|---------|--------|--------|
| Placebo | {{cellci:e2same.placebo.d_accent_fit|+.3f}} | {{cellci:e2same.placebo.d_secs|+.3f}} |
| Retrieval | {{cellci:e2same.global_barycentre.d_accent_fit|+.3f}} | {{cellci:e2same.global_barycentre.d_secs|+.3f}} |
| PACE-like | {{cellci:e2same.pace_like.d_accent_fit|+.3f}} | {{cellci:e2same.pace_like.d_secs|+.3f}} |

\endgroup

[Retrieval should gain accent score against its reference speakers even
though the accent is unchanged. That would show that a score measured
against the speakers a map draws from partly measures their voices. No
expectation is stated for the PACE-like system, in which retrieval takes
place inside a projected space.]{.expected}

In the second control, the number of reference speakers per accent was
reduced from three to two and to one. The accent score of the conditional
shift then changed by {{e2[S2].conditional_shift.d_accent|+.3f}} and
{{e2[S1].conditional_shift.d_accent|+.3f}}, respectively. Without removing
the speaker centre (conditional and global shift, Table 4), the accent score
changed by {{e2.conditional_global_shift.d_accent|+.3f}} and the speaker
cosine by {{e2.conditional_global_shift.d_secs|+.3f}}. [As Proposition 1
predicts, the accent score should fall as reference speakers are removed;
the uncentred shift should give a similar accent score at a lower speaker
similarity.]{.expected}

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

[Listeners should rate the conditional shift closer to the target accent
than resynthesis without editing, and closer to the source speaker than the
PACE-like system.]{.expected} No expectation is stated for perceived accent
between the conditional shift and the PACE-like system; the result will be
reported whatever its direction.

## 5.7 Limitations

Three limitations affect these results. First, the test folds contain
{{e2.source_speakers}} source speakers, so the intervals are wide, and four
speakers per accent limit what can be said about an accent as such. Second,
the baseline is a reimplementation: the code of [7] is not available, and
the dimension of its subspace is not stated. Third, speaker-verification
embeddings respond to accent itself [9]. A fall in speaker cosine therefore
overstates the change of voice for every system that changes the accent;
comparisons with the placebo are not affected.

# References

Numbers are those of the preceding sections.

| [3] S. Chen et al., "WavLM: Large-scale self-supervised pre-training for full stack speech processing," *IEEE Journal of Selected Topics in Signal Processing*, 2022.
| [7] Y. Qu, M. Panariello, M. Todisco, and N. Evans, "Partial accent-control editing in frozen speech representations for accent conversion," arXiv:2609.22031, 2026.
| [9] M. Yang and J. H. L. Hansen, "Activation steering for accent-neutralized zero-shot text-to-speech," arXiv:2603.05977, 2026.
| [11] M. Yang, R. C. M. C. Shekar, O. Kang, and J. H. L. Hansen, "What can an accent identifier learn? Probing phonetic and prosodic information in a wav2vec2-based accent identification model," in *Proc. Interspeech*, 2023.
| [12] Y. Qu, M. Todisco, and N. Evans, "Phoneme-aware pronunciation representations for L2-English L1-background accent identification," arXiv:2609.10466, 2026.
| [13] G. Zhao et al., "L2-ARCTIC: A non-native English speech corpus," in *Proc. Interspeech*, 2018.
| [14] J. Zhong, Y. Wang, K. Richmond, and P. Bell, "Rethinking discrete speech representation tokens for accent generation," arXiv:2601.19786, 2026.
