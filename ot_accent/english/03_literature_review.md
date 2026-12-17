---
title: "Accent Is a Conditional: Speaker-Preserving Accent Editing in Frozen Speech Representations"
author: "Artem Ostrovskii, ITMO University"
date: "Draft of the Literature Review (Section 2)"
---

<!--
Drafted by Claude on 16 Nov 2026 at Artem's request, from 03_literature_matrix.md.
To check before use:
- Figures quoted from [5], [7], [9], [12] were read through an automatic reader, not by a
  person: check each against the PDF.
- [6] rests on the documentation of its code and the conclusions of the paper
  (found on 18 Nov), [15] on abstract and introduction, [1] and [16] on abstracts.
- 18 Nov (Claude, at Artem's request): numbered announcements removed ('three points'),
  amendments A1-A8 reflected in 2.5 and Table 1 (phone recogniser, strength control).
- [10] is described qualitatively; Artem to confirm and, if wanted, add it to Table 1.
- Reference numbers continue those of the Introduction. For the four-page paper this
  section must shrink to about 250 words.
- 17 Dec (Claude, at Artem's request): the wording points of
  reviews/2026-12-02_literature_review_and_methods.md applied (L1-L3, L5, L6); [14]
  dropped from the list in 2.5; 2.5 names both accent measures (A10). L4 ('roughly
  halved') and adding [10] to Table 1 (L7) are left for Artem.
-->

# 2. Related Work

## 2.1 Trained accent conversion

Accent conversion has mostly been approached by training a dedicated
generative model. Bai et al. [1] removed the need for parallel recordings by
converting sequences of self-supervised discrete tokens and synthesising
speech with a flow-matching decoder. Their later system, DLM-AN [2], replaces
the autoregressive converter with masked discrete diffusion and introduces
control over accent strength: source tokens judged to be native-like are
reused, and the more tokens are reused, the more of the original accent is
retained. These systems show that units as coarse as phone-like tokens
carry enough information to change an accent. Moreover, the listening tests
reported for DLM-AN indicate that retaining more of the source accent also
retains more of the perceived speaker [2].
Both systems, however, normalise towards a single native target, and each
new target accent would require new training data, which motivates
training-free alternatives.

## 2.2 Editing frozen representations

A common starting point for training-free editing is kNN-VC [4]. Baas et
al. asked whether complex models are necessary for voice conversion. They
showed that replacing each frame of WavLM [3] by the mean of its nearest neighbours in a
reference recording, followed by a pretrained vocoder, matched trained
systems in intelligibility and exceeded them in speaker similarity. Its
output, however, is assembled entirely from reference frames, so that
whatever those frames contain is transferred. Lobashev et al. [5] observed
that, in cross-lingual conversion, it carries the pronunciation of the
reference language into the output. The method also
needs minutes of reference speech [4]. Subsequent studies replaced
retrieval with parametric maps. MKL-VC [5] applies a closed-form Gaussian
transport map and needs only means and covariances, at some cost in speaker
similarity. Locally linear variants make the map depend on the region in
which a frame lies: SSL-GMMVC [16] uses posterior-weighted affine transforms
fitted on paired features, and StateVC [6] estimates a mean displacement for
each state of a small mixture fitted to one source and one reference
utterance. In contrast to retrieval, a translation keeps the detail of the
source frame and changes only its position. All of these methods were
designed to change the voice, and none of them conditions on phonetic
content obtained from a transcript.

## 2.3 Editing accent

PACE [7] is, to our knowledge, the only training-free method aimed at
accent, and it is the study closest to ours: it uses the same encoder layer,
the same vocoder and the same corpus. Frames are first shifted by a transport
plan computed inside a subspace that predicts accent, and are then blended
with retrieved frames of the target accent. Its operating points reveal a
clear pattern. With the transport shift alone, a pretrained accent
classifier recognises the target accent in 4.4% of conversions, and speaker
similarity remains at 0.833; with complete replacement by retrieved frames,
accuracy reaches 66.5% and similarity falls to 0.413 [7]. The accent score
therefore comes almost entirely from retrieval. The authors attribute
the loss of similarity to the entanglement of accent and speaker, and they
name listening tests and edits that better preserve the source as future
work. Moreover, accent is measured only by a classifier whose training data
are not described, no perceptual evaluation is reported, and neither stage
uses phonetic information.

A second group of studies steers accent with a single direction. Sun et al.
[8] added a mean-shift direction to the encoder activations of an audio
language model and reduced its word error rate on accented speech. Yang and
Hansen [9] subtracted an analogous vector inside a text-to-speech model in
order to neutralise the accent of a cloned voice, and our earlier work [10]
added one vector to a speaker embedding. In each case the direction is
computed from averages over utterances and is identical for every sound.
Yang and Hansen further report that speaker similarity decreased as the
accent was removed, and that about a quarter of this decrease disappeared
when similarity was measured in a subspace orthogonal to accent [9]. This
finding suggests a second explanation of the trade-off: speaker-verification
embeddings are themselves sensitive to accent.

## 2.4 Where accent is encoded

Evidence that accent is organised by phone comes from studies of analysis
and identification. Yang et al. [11] probed a wav2vec 2.0 model fine-tuned
for accent identification and observed that individual phonemes clustered by
accent most clearly in an intermediate layer. They also found that the
classifier initially relied on speaker identity, which they countered by
perturbing formants and pitch. Zhong et al. [14] measured how much accent
survives in discrete tokens and reported that it is best recovered from the
early-middle layers of HuBERT, that fine-tuning for recognition removes it,
and that tokens which retain accent yield lower speaker similarity. The most
direct evidence is provided by Qu et al. [12]. On L2-ARCTIC [13] with unseen
test speakers, pooling frozen features within aligned phonemes raised
accuracy from 77.1% to 81.4%; with WavLM features, removing the phoneme-level
units roughly halved the macro-F1 score, whereas speaker embeddings performed
near chance. Finally, Liu et al. [15] showed for two predictive-coding models
that speaker and phonetic variance occupy nearly orthogonal subspaces, which
supports an additive treatment of the two. These studies thus indicate that accent can be read from
phone-level structure. They do not
state how large this structure is relative to the variation between
speakers, how many speakers are needed to estimate it, or whether it can be
used to edit speech.

## 2.5 Summary and research gap

Table 1 compares the editing methods. A loss of speaker similarity
accompanies a change of accent in every system
that reports both [2, 7, 9], yet its cause is disputed: entanglement in
the representation [7], the sensitivity of the similarity measure [9], or,
as we argue, the import of reference voices by retrieval. The maps that
preserve the source frame, namely translations, have been conditioned
either on acoustic states [6] or on nothing at all [8–10], whereas the
evidence in Section 2.4 points to phones. The evaluation of accent, finally,
rests largely on classifiers, although such classifiers are known to exploit
speaker identity when speakers are few [11]. The present study responds to
each of these points. It conditions a translation on phones and removes each
speaker's own average before the translation is estimated. It measures
accent against speakers that neither the editor nor the reference set has
seen, both in the representation and with an independent phone recogniser,
rather than with an accent classifier. Like DLM-AN [2], it controls the
strength of the accent, but with one parameter of an edit that requires no
training.

\begingroup\small\singlespacing

Table: Editing methods discussed in this section. A dash means that the
property does not apply or was not evaluated.

| Method | Aim | Map | Depends on content | Training | Accent measured by |
|------|----|-------|-----|--|-----|
| DLM-AN [2] | accent | token diffusion | tokens | yes | listeners |
| kNN-VC [4] | voice | retrieval | through neighbours | no | — |
| MKL-VC [5] | voice | global Gaussian transport | no | no | — |
| StateVC [6] | voice | translation per state | acoustic states | no | — |
| PACE [7] | accent | subspace transport and retrieval | no | no | classifier |
| Steering [8, 9] | accent | one global direction | no | no | error rate; classifier and listeners |
| This study | accent | translation per phone, speaker-centred | phones from the transcript | no | phone recogniser, unseen speakers; listeners |

\endgroup

# References

Numbers [1] to [13] are those of the Introduction.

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
14. J. Zhong, Y. Wang, K. Richmond, and P. Bell, "Rethinking discrete speech representation tokens for accent generation," arXiv:2601.19786, 2026.
15. O. D. Liu, H. Tang, and S. Goldwater, "Self-supervised predictive coding models encode speaker and phonetic information in orthogonal subspaces," in *Proc. Interspeech*, 2023.
16. T. Tanabu, H. Nishijima, D. Saito, and N. Minematsu, "SSL-GMMVC: Interpretable voice conversion via locally linear GMM transforms in self-supervised representation space," in *Proc. Interspeech*, 2026.
