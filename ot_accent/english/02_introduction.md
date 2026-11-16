---
title: "Accent Is a Conditional: Speaker-Preserving Accent Editing in Frozen Speech Representations"
author: "Artem Ostrovskii, ITMO University"
date: "Draft of the Introduction"
---

<!--
Drafted by Claude on 16 Nov 2026 at Artem's request, from plans/02_introduction.md.
To check before use:
- On 16 Nov the sources [2], [4], [5], [7], [8], [9], [11], [12] were read in full through an
  automatic reader, and the text was corrected against them. [1] and [3] rest on abstracts,
  [6] on the documentation of its code.
- No result is stated: nothing has been measured. The sentence announcing the main result
  is present as an expectation, marked {.expected} (coloured italics in the PDF). After the
  test run, replace it by what was found and remove the mark.
- Section numbers in the last paragraph must match the final paper.
-->

# 1. Introduction

A voice identifies its speaker, and accent is part of that voice. Systems
that render a person's speech in another language, such as speech-to-speech
translation and automatic dubbing, are therefore expected to preserve the
identity of the speaker as well as the words. Accent conversion addresses
one part of this task: it changes the accent of an utterance while keeping
its linguistic content and its speaker. A foreign accent is understood here
as the trace that a first language leaves in speech produced in a second
one. The ability to control it, and not merely to remove it, is of practical
value in translation, in dubbing, and in pronunciation teaching.

Most accent conversion systems are trained for the purpose. Recent examples
normalise accent with discrete speech tokens and generative decoders [1, 2];
such systems require training data and a trained model for the accents they
cover. An alternative has emerged from voice conversion. Self-supervised
speech encoders such as WavLM [3] are trained on unlabelled speech and map a
waveform to a sequence of vectors, called frames, one for every 20 ms of
signal. Baas et al. [4] showed that these frames can be edited without any
training: each frame of a source utterance is replaced by the average of its
nearest neighbours among the frames of a reference speaker, and a vocoder, a
network that converts frames back into a waveform, renders the result in the
reference voice. Because the encoder and the vocoder remain frozen, the same
pair of models serves any target for which reference speech is available.

Several ways of editing frozen frames have since been proposed. Retrieval,
as in [4], substitutes reference frames for source frames. Transport maps
move the distribution of source frames onto that of the reference; Lobashev
et al. [5] used a Gaussian map of this kind for voice conversion. Local
translations shift frames by differences of means estimated within the
states of a mixture model [6]. For accent, the study closest to the present
one is PACE [7], in which frames are moved inside a subspace that predicts
accent and are then fused with retrieved frames of the target accent; it
relies on the same encoder, vocoder and corpus as this work. A separate line
of research steers accent along directions in the activation space of an
audio language model used for recognition [8] or of a speech synthesiser
[9], or adds a single direction to a speaker embedding [10]. Finally, analyses of where accent is encoded indicate that
it is tied to phonetic content: an accent identifier develops
accent-specific phoneme representations in an intermediate layer [11], and
phoneme-aligned evidence improves accent identification for unseen
speakers [12].

Three issues remain open. The first concerns a pattern in the results
reported for PACE. Two quantities are involved: accent evidence, the degree
to which an automatic measure indicates the target accent, and speaker
similarity, the closeness of the converted voice to the original as scored
by a speaker-verification model. The authors of [7] report a consistent
trade-off between the two and suggest that, since the identity of a speaker
is entangled with their accent, it may simply reflect stronger accent
conversion; whether the editing method also contributes remains unclear. The second issue
is one of measurement. Although accent appears to be organised by phone
[11, 12], the editing methods described above either treat it as one global
direction or retrieve whole frames. To our knowledge, the share of a frozen
representation that accent occupies, phone by phone, has not been
quantified, nor has the number of speakers needed to estimate it. The third
issue is one of evaluation. In [7], accent is scored by a pretrained classifier whose training data
are not described, and accent classifiers trained on few speakers have been
observed to rely on speaker identity [11]. Since retrieved frames come from
the reference speakers, such a score may respond to their voices as well as
to their accent.

This study starts from the hypothesis that accent is conditional on the
phone. An accent does not displace all frames uniformly; it alters the
realisation of particular sounds. In a representation, this corresponds to
an accent-by-phone interaction, that is, a change in the mean of each phone
relative to the speaker's own average. If the hypothesis holds, a
translation of speaker-centred frames along this component, phone by phone,
should change the accent and leave the speaker-specific part of each frame
unchanged, whereas retrieval replaces that part with the corresponding part
of the reference speakers. Three research questions follow. First, what
share of the variance of frames belongs to an accent-by-phone component,
relative to a placebo in which accent labels are shuffled across speakers?
Second, how many speakers per accent are required to estimate a per-phone
accent direction, compared with a single global direction? Third, does a
per-phone translation move accent evidence for unseen speakers while
preserving speaker similarity better than retrieval-based editing does?

The purpose of this paper is to test the hypothesis and to derive from it
an accent editor that requires no training. The objectives are threefold:
to decompose frames into phone, speaker, accent-by-phone and
speaker-by-phone terms and to measure each of them; to establish how the
error of an estimated accent direction depends on the number of speakers;
and to compare the per-phone translation with retrieval-based baselines and
with a placebo map, on speakers excluded from all estimates, by means of
automatic measures and a listening test. The experiments use L2-ARCTIC
[13], a corpus of 24 non-native speakers of English with six first
languages, together with a frozen WavLM-Large encoder and the HiFi-GAN
vocoder released with [4]. Accent evidence is measured against speakers of
the target accent that no method has seen. [The experiments are expected to
show that an accent-by-phone component exceeds its placebo level, and that
the per-phone translation moves accent evidence for unseen speakers at a
smaller cost in speaker similarity than retrieval. These statements are
predictions: the experiments have not yet been run.]{.expected} The
remainder of the paper is organised as follows. Section 2 reviews related work, Section 3 presents the model
and the editor, Section 4 describes the experimental setup, Section 5
reports the results, and Section 6 discusses their implications and
limitations.

# References

1. Q. Bai, S. Inoue, S. Wang, Z. Jiang, Y. Wang, and H. Li, "Accent normalization using self-supervised discrete tokens with non-parallel data," in *Proc. Interspeech*, 2025.
2. Q. Bai, Y. Du, T. Ko, S. Wang, Y. Wang, and H. Li, "Controllable accent normalization via discrete diffusion," arXiv:2603.14275, 2026.
3. S. Chen et al., "WavLM: Large-scale self-supervised pre-training for full stack speech processing," *IEEE Journal of Selected Topics in Signal Processing*, 2022.
4. M. Baas, B. van Niekerk, and H. Kamper, "Voice conversion with just nearest neighbors," in *Proc. Interspeech*, 2023.
5. A. Lobashev, A. Yermekova, and M. Larchenko, "Training-free voice conversion with factorized optimal transport," in *Proc. Interspeech*, 2025.
6. Y. Qu, M. Panariello, M. Todisco, and N. Evans, "Shared-state local translations for training-free voice conversion," arXiv:2610.01952, 2026.
7. Y. Qu, M. Panariello, M. Todisco, and N. Evans, "Partial accent-control editing in frozen speech representations for accent conversion," arXiv:2609.22031, 2026.
8. J. Sun, Y. Xiao, S. K. Chung, Q. Hu, G. Huang, E.-J. Holden, and T. Dang, "Activation steering for accent adaptation in speech foundation models," arXiv:2603.05813, 2026.
9. M. Yang and J. H. L. Hansen, "Activation steering for accent-neutralized zero-shot text-to-speech," arXiv:2603.05977, 2026.
10. A. Ostrovskii, A. Sheremet, and A. Karpov, "AccentFlow: Continuous accent transfer via accent delta vectors in speaker embedding space," in *Proc. SPECOM*, 2026.
11. M. Yang, R. C. M. C. Shekar, O. Kang, and J. H. L. Hansen, "What can an accent identifier learn? Probing phonetic and prosodic information in a wav2vec2-based accent identification model," in *Proc. Interspeech*, 2023.
12. Y. Qu, M. Todisco, and N. Evans, "Phoneme-aware pronunciation representations for L2-English L1-background accent identification," arXiv:2609.10466, 2026.
13. G. Zhao et al., "L2-ARCTIC: A non-native English speech corpus," in *Proc. Interspeech*, 2018.
