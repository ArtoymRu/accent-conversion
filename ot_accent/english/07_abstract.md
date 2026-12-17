---
title: "Accent Is a Conditional: Speaker-Preserving Accent Editing in Frozen Speech Representations"
author: "Artem Ostrovskii, ITMO University"
date: "Draft of the Title and Abstract"
---

<!--
Drafted by Claude on 17 Dec 2026 at Artem's request, from the Introduction, the Methods
(as amended by A1-A12) and the Discussion. No course guide on the abstract was available;
the abstract follows the course requirement (an overview of the study, about 250 words)
and the usual order: context, problem, aim, method, results, conclusion.
NO EXPERIMENT HAD BEEN RUN. Blanks fill from paper/numbers.yaml; the three result
sentences are marked as expected and must be confirmed, rewritten or deleted against the
journal's decisions for C1, C3 (C3a and C3b, by A10) and C5. If C3b is not supported,
"changed the accent" becomes "changed the accent evidence in the representation".
The abstract of the Interspeech paper (paper/paper.md) is a different, shorter text:
at most 1,000 characters.
-->

# Abstract

Editing frozen self-supervised speech representations makes training-free
accent conversion possible, but published systems that change the accent
also lose similarity to the original speaker. This study asks whether the
trade-off belongs to the representation or to the editing method, and tests
the hypothesis that accent is an accent-by-phone interaction: a change in
how each phone is realised relative to the speaker's own average. Frames of
a frozen WavLM encoder from 24 non-native speakers of L2-ARCTIC and four
native speakers of CMU ARCTIC were decomposed into phone, speaker,
accent-by-phone and speaker-by-phone terms. Two propositions follow from
this decomposition. A global accent direction inherits the full variance
between speakers, whereas a per-phone direction inherits only the variance
of personal realisations; moreover, retrieval replaces the speaker terms of
a frame, whereas a translation keeps them. On this basis, a training-free
editor was derived that translates speaker-centred frames phone by phone,
with one parameter that keeps, weakens, removes or exaggerates an accent.
The editor was compared on held-out speakers with retrieval, with a
reimplementation of the closest previous method and with a placebo of
matched size, and accent was scored against unseen speakers of the target
accent. [The accent-by-phone term accounted for
{{e1.L6.accent_x_content.share|.2f}}% of the variance of frames, above its
placebo range.]{.expected} [Relative to the placebo, the per-phone
translation changed the accent score by
{{e2.contrast.conditional_shift__placebo_matched.d_accent|+.3f}}, and its
speaker similarity differed from that of the baseline by
{{e2.contrast.conditional_shift__pace_like.d_secs|+.3f}}.]{.expected}
[These results indicate that much of the trade-off is caused by retrieval,
which brings the voices of the reference speakers together with their
accent.]{.expected}

**Keywords:** accent conversion; self-supervised speech representations;
speaker identity; training-free editing
