---
title: "Accent Is a Conditional: Speaker-Preserving Accent Editing in Frozen Speech Representations"
author: "Artem Ostrovskii, ITMO University"
date: "Draft of the Discussion (Section 6)"
---

<!--
Drafted by Claude on 2 Dec 2026 at Artem's request, from the outline (part VII), the
Results template (05_results.md), JOURNAL.md (claims C1-C8, amendments A1-A8, outcomes
A-F) and the class on the Discussion (guides/discussion.md). NO EXPERIMENT HAD BEEN RUN:
results/ was empty and paper/numbers.yaml was {}.
How this file works: as in 05_results.md. Blanks and [ ... ]{.expected} sentences fill or
change when the results exist. Every outcome-dependent sentence is marked; each must be
confirmed, rewritten to say what was found, or deleted, against the journal's decision
for its claim. A refuted expectation is reported as refuted, not softened.
Steps of the course's generic model, paragraph by paragraph:
  opening: 1 announce, 4 gap/aim/method, 2 achievement
  6.1: 5 results and implications (C1, C2), 6 literature [11], [12], [10], [8], [9]
  6.2: 3 background, 5 results (C3, C4, C5), 6 literature [7], [9], [2], [10]; strength (C7)
  6.3: 5 implications that do not depend on the outcome; hedged explanation (C6)
  6.4: 7 limitations and future work (C8)
  6.5: 8 restated contribution, 9 applications
If the outcome is not scenario A (journal, "What paper each outcome gives"):
- C3 refuted (scenario C): 6.2 must say that the shift did not survive synthesis and the
  closing claim of the opening paragraph and of 6.5 goes; 6.1 and the C4 point stay.
- C6 not supported (scenario B): "accent" becomes "accent evidence" in the claims of 6.2
  and 6.5; the explanation in 6.3 stays as a hypothesis.
- C8 refuted (scenario F): the strength paragraph of 6.2 rests on L2 -> L2 pairs only, and
  6.4 says that native/non-native differences are confounded with studio.
To check before use:
- [10] (AccentFlow, own work): only its abstract and its t-SNE figure (HuBERT layer 9,
  coloured by accent and by speaker) were used, in words; no number is taken from it, as
  REFERENCES.md requires. Artem to confirm the description.
- The strength dial (A5, C7) and the studio check (A8, C8) have no subsection in
  05_results.md yet; 6.2 and 6.4 refer to them without section numbers. Add the numbers
  when Results covers them.
- 5.7 (Limitations in Results) overlaps with 6.4. In the final paper keep measurement
  problems in 5.7 and design limitations here, or merge them into 6.4.
- The Conclusion (outline, part VIII) is not written; 6.5 can serve as its basis.
- 17 Dec 2026 (Claude): aligned with amendments A9-A12. By A10 the text may say that the
  edit changes the accent only if C3a (in-space score) and C3b (phone recogniser) are both
  supported; with C3a alone, the opening paragraph, 6.2 and 6.5 say 'accent evidence in
  the representation' instead, and the sentence on the phone recogniser in 6.2 goes.
  Section 5.6 of Results still describes the listening test before A11 (accent similarity
  1-7, retrieval as a system); 6.3 refers to it only in general terms.
-->

# 6. Discussion

> **Status of this draft.** As in Section 5, the experiments are in
> progress. A blank ( \_\_\_\_\_ ) stands for a value from the result files,
> and [text in coloured italics is an interpretation that depends on results
> not yet obtained; it will be confirmed, rewritten or removed]{.expected}.
> All other statements follow from the design of the study or from the
> literature.

This section interprets the results in the light of the research questions,
compares them with earlier work, and states the limitations and possible
uses of the study. The starting point was a trade-off reported for
training-free accent editing: the higher the accent score, the lower the
similarity to the original speaker [7]. The study asked whether this
trade-off belongs to the representation or to the editing method. It tested
the hypothesis that accent is an accent-by-phone interaction, that is, a
change in how each phone is realised relative to the speaker's own average.
To this end, frames of a frozen encoder were decomposed into phone, speaker,
accent-by-phone and speaker-by-phone terms, and a per-phone translation of
speaker-centred frames was compared with retrieval and with a matched
placebo on held-out speakers. [The results support the hypothesis on all
three research questions: accent occupies a measurable per-phone component,
this component can be estimated from a few speakers, and a translation along
it changes the accent of held-out speakers at a smaller cost in speaker
similarity than retrieval.]{.expected}

## 6.1 Accent in a frozen representation

The first two research questions concerned the representation itself. At
layer 6, the accent-by-phone term accounted for
{{e1.L6.accent_x_content.share|.2f}}% of the variance of frames, against at
most {{e1.L6.accent_x_content.placebo_hi|.2f}}% with shuffled accent labels
(Section 5.2). [The component thus exceeds its placebo range and survives the
removal of any single speaker: it belongs to the accents rather than to
particular speakers.]{.expected} This
picture agrees with studies of accent identification. Yang et al. [11]
observed that individual phonemes cluster by accent in an intermediate
layer, and Qu et al. [12] identified the accent of unseen speakers from
phoneme-level units far better than from whole utterances. Both studies read
accent from phone-level structure; the present analysis adds an estimate of
how large that structure is relative to the variation between speakers.

The global accent direction behaves differently. A difference of speaker
centres inherits the full variance between speakers (Proposition 1), and
with two speakers per accent its error was
{{e4.S2.global.error_over_signal|.2f}} times its signal, against
{{e4.S2.conditional.error_over_signal|.2f}} for the per-phone direction
(Section 5.3). [A global direction estimated from a corpus of this size
thus describes the reference speakers rather than their accent.]{.expected}
Our earlier study [10] pointed in the same direction: in a two-dimensional
projection of frames of a related self-supervised model on L2-ARCTIC [13],
frames grouped by speaker, and each accent appeared only as the union of its
speakers' clusters. That study, like the steering methods of [8] and [9],
nevertheless moved accent along a single vector. [The present results
suggest that such vectors, when estimated from few speakers, partly carry
the voices of those speakers, and that conditioning on the phone removes
much of this error.]{.expected}

## 6.2 Why retrieval pays for accent with speaker identity

The third research question compared editing maps on held-out speakers. The
authors of PACE [7] attribute its loss of speaker similarity to the
entanglement of accent and identity. Proposition 2 offers a simpler
account. Retrieval, like any barycentric map, replaces the speaker terms of
a frame with those of the reference speakers, so that their voices enter the
output together with their accent. A translation leaves the speaker terms in
place and alters them only through its estimation error.

On the same items, the accent score of the conditional shift differed from
that of the matched placebo by
{{e2.contrast.conditional_shift__placebo_matched.d_accent|+.3f}}, and its
speaker cosine differed from that of the PACE-like system by
{{e2.contrast.conditional_shift__pace_like.d_secs|+.3f}} (Section 5.4).
[Together with the same-accent control, in which retrieval gained accent
score against its own reference speakers although the accent could not
change (Section 5.5), these results indicate that a substantial part of the
trade-off is caused by the editing method. The phone recogniser, which
works outside the edited representation, registered a change in the same
direction, so the gain is not confined to the quantity that the shift moves
by construction. Rather than an intrinsic
entanglement of accent and identity, as suggested in [7], the loss of
speaker similarity reflects, at least in part, the import of reference
voices.]{.expected} Two further factors are likely to contribute. Speaker
embeddings respond to accent itself [9], and the vocoder, trained on native
read speech, may pull edited frames towards it. Both factors can only lower
the measured similarity of a map that changes the accent. They therefore
work against the conditional shift in its comparison with the placebo, and
the listening test (Section 5.6) remains the direct measure of the voice.

The same account bears on the strength of an accent. Because the edit is a
translation, multiplying it by one parameter weakens, removes or exaggerates
the speaker's own accent. [When non-native speech was edited towards native
speech, the position of the edited profile moved steadily with this
parameter in both directions, while the voice was kept.]{.expected} DLM-AN
[2] also controls accent strength, but through the number of source tokens
that a trained model reuses, and our earlier study [10] scaled one global
vector between zero and one. Unlike both, the present dial needs no training
and extends to negative values, which exaggerate an accent instead of
removing it.

## 6.3 What a shift of phone means cannot change

The editor alters the mean of each phone and leaves the rest of the signal
unchanged. Several properties of an accent are therefore outside its reach.
A frame-wise map cannot change durations, so the timing of the speaker,
including vowel length and the rhythm of syllables, is kept. Transitions
between phones are averaged into the phones on either side, and intonation,
which spans many phones, is not modelled at all. The model further assumes
that an accent moves the mean of a phone rather than changing the shape of
its distribution: a phone that one group realises in two distinct ways is
reduced to a single average. [A tentative explanation for the gap between
the accent score and the accent that listeners perceive (Section 5.6) is
that listeners also weigh timing and intonation, which a score built from
phone means does not register.]{.expected} It is conceivable that the
per-phone translation could be combined with a model of durations or with
the prosody control of a trained system; the present study does not test
this possibility.

## 6.4 Limitations and future work

Beyond the problems of measurement noted in Section 5.7, the design of the
study imposes four limitations. First, four speakers per accent bound every
estimate. Proposition 1 predicts that the error of both directions falls in
inverse proportion to the number of speakers, but the corpus allows this to be
observed only up to two speakers on each side. Second, all speech is read,
and every speaker read the same prompts, so the results may not transfer to
spontaneous speech. Third, the native and the non-native speakers come from
two corpora recorded in different studios, and a difference between the two
groups may partly be a difference of recording conditions. The check with an
Indian English speaker recorded together with the native speakers addresses
this confound, but it rests on a single speaker. Fourth, the baseline is a
reimplementation of PACE [7], whose code is not available.

These limitations suggest three directions for further work. It would be of
interest to repeat the analysis on a corpus with more speakers per accent,
both to test the predicted fall of the error and to allow conclusions about
accents rather than about the speakers who represent them. Recordings of
native and non-native speakers made under the same conditions would remove
the studio confound. Finally, an extension of the editor to timing and
intonation would address the properties of accent that Section 6.3 places
outside its reach.

## 6.5 Implications and applications

[This study shows that accent in a frozen speech representation can be
treated as a property of how each phone is realised, and that this view
explains much of the trade-off between accent and speaker identity in
training-free editing.]{.expected} Because the editor consists of
differences of means, it requires no training, only transcribed speech from
a few speakers of each accent, and one parameter to set the strength of the
accent. These properties make it a candidate for a staged speech-to-speech
translation pipeline, in which the translated text is synthesised in the
speaker's voice and the editor then keeps, removes or adds an accent; the
transcript that the editor requires is produced by the pipeline itself. The
same parameter could be used in dubbing, where an accent is part of a
character, and in language learning, where learners could hear their own
voice with a weaker or a stronger accent. [More generally, the results
indicate that accent editing should be evaluated against speakers that the
editor has not seen, since a score measured against its reference speakers
partly measures their voices.]{.expected}

# References

Numbers are those of the preceding sections.

| [2] Q. Bai, Y. Du, T. Ko, S. Wang, Y. Wang, and H. Li, "Controllable accent normalization via discrete diffusion," arXiv:2603.14275, 2026.
| [7] Y. Qu, M. Panariello, M. Todisco, and N. Evans, "Partial accent-control editing in frozen speech representations for accent conversion," arXiv:2609.22031, 2026.
| [8] J. Sun, Y. Xiao, S. K. Chung, Q. Hu, G. Huang, E.-J. Holden, and T. Dang, "Activation steering for accent adaptation in speech foundation models," arXiv:2603.05813, 2026.
| [9] M. Yang and J. H. L. Hansen, "Activation steering for accent-neutralized zero-shot text-to-speech," arXiv:2603.05977, 2026.
| [10] A. Ostrovskii, A. Sheremet, and A. Karpov, "AccentFlow: Continuous accent transfer via accent delta vectors in speaker embedding space," in *Proc. SPECOM*, 2026.
| [11] M. Yang, R. C. M. C. Shekar, O. Kang, and J. H. L. Hansen, "What can an accent identifier learn? Probing phonetic and prosodic information in a wav2vec2-based accent identification model," in *Proc. Interspeech*, 2023.
| [12] Y. Qu, M. Todisco, and N. Evans, "Phoneme-aware pronunciation representations for L2-English L1-background accent identification," arXiv:2609.10466, 2026.
| [13] G. Zhao et al., "L2-ARCTIC: A non-native English speech corpus," in *Proc. Interspeech*, 2018.
