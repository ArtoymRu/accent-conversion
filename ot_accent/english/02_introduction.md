---
title: "Accent Is a Conditional: Speaker-Preserving Accent Editing in Frozen Speech Representations"
author: "Artem Ostrovskii, ITMO University"
date: "Draft of the Introduction"
---

<!--
Drafted by Claude on 16 Nov 2026 at Artem's request, from plans/02_introduction.md.
Rewritten by Claude on 18 Nov 2026 at his request: amendments A1-A8 (native group,
keep/add/remove/scale, strength, matched placebo, phone-recogniser metric), shortened
from about 1,040 to about 860 words, the related-work list compressed, simple style kept.
To check before use:
- On 16 Nov the sources [2], [4], [5], [7], [8], [9], [11], [12] were read in full through an
  automatic reader, and the text was corrected against them. [1] and [3] rest on abstracts.
  [6] was found on 18 Nov (arXiv:2610.01952); only its conclusions were read.
- CMU ARCTIC is named without a reference: adding one here would renumber [14]-[21] in
  the later parts. Add it when Methods is updated for A1.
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
one. In practice, one may want to keep this accent, remove it, add one, or
make it weaker or stronger.

Most accent conversion systems are trained for the purpose. Recent examples
normalise accent with discrete speech tokens and generative decoders [1, 2]
and need training data for every accent they cover. Voice conversion has
suggested an alternative. Self-supervised encoders such as WavLM [3] map a
waveform to a sequence of vectors, called frames, one for every 20 ms of
signal. Baas et al. [4] showed that these frames can be edited without any
training: each frame of a source utterance is replaced by the average of
its nearest neighbours among the frames of a reference speaker, and a
vocoder, a network that turns frames back into a waveform, renders the
result. Because both models stay frozen, one pair serves any target with some
reference speech.

Later work has edited frozen frames with transport maps [5] and with mean
shifts inside shared local states [6]. For accent, the closest study is
PACE [7], which moves frames inside a subspace that predicts accent and then
fuses them with retrieved frames of the target accent; it uses the same
encoder, vocoder and corpus as this work. Other studies steer accent along
directions in a recognition model [8], a speech synthesiser [9] or a speaker
embedding [10]. Analyses of accent identification, in turn, find that accent
is tied to individual phonemes [11, 12].

Two problems motivate the present study. The first is a trade-off. PACE
reports that the higher its accent score, the lower its speaker similarity,
that is, the closeness of the converted voice to the original as judged by a
speaker-verification model. Its authors attribute this to the entanglement
of accent and identity [7]. Yet most of the accent score comes from
retrieval, which brings in the frames, and with them the voices, of the
reference speakers, so the editing method may itself be part of the cost.
The second problem is one of measurement. Although accent appears to be
organised by phone [11, 12], existing editors either treat it as one global
direction or retrieve whole frames. To our knowledge, no study has measured
how much of a frozen representation accent occupies phone by phone, or how
many speakers are needed to estimate it. Evaluation adds a further
difficulty: in [7], accent is scored by a pretrained classifier whose
training data are not described, and accent classifiers trained on few
speakers have been observed to rely on speaker identity [11].

We start from the hypothesis that accent is conditional on the phone. An
accent does not move all frames in the same way; it changes how particular
sounds are realised. In a representation, this is an accent-by-phone
interaction: a change in the mean of each phone relative to the speaker's
own average. If the hypothesis holds, shifting speaker-centred frames along
this component, phone by phone, should change the accent and keep the
speaker-specific part of each frame, whereas retrieval replaces that part
with the reference speakers'. Scaling the shift should then also set the
strength of the accent. The first research question is what share of the
variance of frames this component holds, compared with a placebo in which
accent labels are shuffled across speakers. The second is how many speakers
per accent are needed to estimate it, compared with a global direction. The
third is whether a per-phone shift can change, add, remove or scale the
accent of unseen speakers while keeping speaker similarity better than
retrieval does.

The purpose of this paper is to test the hypothesis and to derive from it
an accent editor that needs no training. We decompose frames into phone,
speaker, accent-by-phone and speaker-by-phone terms, derive how the error
of an accent direction depends on the number of speakers, and compare the
per-phone shift with retrieval and with a placebo matched in the size of
the edit. The experiments use
L2-ARCTIC [13], with 24 non-native speakers of English from six first
languages, together with four native speakers from CMU ARCTIC, a frozen
WavLM-Large encoder and the HiFi-GAN vocoder released with [4]. Accent is
scored against unseen speakers of the target accent with a phone recogniser
that is independent of the edited model, and a listening test completes
the evaluation. [We expect an accent-by-phone component above its placebo level,
and a per-phone shift that moves the accent score of unseen speakers at a
smaller cost in speaker similarity than retrieval. These are predictions:
the experiments are still in progress.]{.expected} Sections 2 to 6 cover related
work, the model and the editor, the experimental setup, the results and
their discussion.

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
