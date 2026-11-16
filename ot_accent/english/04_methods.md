---
title: "Accent Is a Conditional: Speaker-Preserving Accent Editing in Frozen Speech Representations"
author: "Artem Ostrovskii, ITMO University"
date: "Draft of the Methods (Sections 3 and 4). The protocol is described as it was fixed before the experiments; items marked [to be reported] depend on runs that have not yet been made."
---

<!--
Drafted by Claude on 16 Nov 2026 at Artem's request, from paper/paper.md (Sections 3 and 4),
JOURNAL.md (fixed protocol) and the code.
Status and what to check before use:
- NOTHING DESCRIBED IN SECTION 4 HAS BEEN RUN YET. The past tense follows the course's rule
  for Methods and describes the protocol fixed in JOURNAL.md. After the experiments, compare
  every sentence of Section 4 with the journal's logs and its deviations log, and correct
  whatever differs. The line under the title says this to the reader; remove it only then.
- Items marked [to be reported] are outcomes of runs (choices made on the development fold,
  the listening test, the code link, the ethics statement). Do not fill them by guess.
- The licence of L2-ARCTIC and the ethics requirement for the listening test are for Artem
  to confirm.
- References [17] to [21] were written from memory: check them.
- Reference numbers continue those of the Introduction and the Literature Review.
-->

# 3. Model and Editor

This section describes the model on which the study rests and the editor
that is derived from it.

## 3.1 Setting

A frozen encoder maps a waveform to a sequence of frames
$x_t \in \mathbb{R}^d$, one for every 20 ms of signal. Each frame carries
three labels: the phone $c$ that it should realise according to the
transcript and a forced alignment, the speaker $s$, and the accent $a(s)$ of
that speaker. Speakers are nested in accents, since each speaker has one
first language. The phone labels are canonical by design: a label inferred
from the frame itself, such as a cluster index, already reflects the accent
that is to be measured.

## 3.2 Decomposition of a frame

A frame is written as a sum of five terms,

$$x=\mu_c+u_s+v_{a(s),c}+w_{s,c}+\varepsilon,\qquad
\sum_c p_c\,v_{a,c}=0,\quad \sum_c p_c\,w_{s,c}=0, \tag{1}$$

where $\mu_c$ is the mean of phone $c$, $u_s$ is the offset of speaker $s$
that is common to all phones, $v_{a,c}$ is the way in which accent $a$
alters phone $c$, $w_{s,c}$ is the way in which speaker $s$ personally
alters it, and $\varepsilon$ is the residual. The weights $p_c$ form a fixed
distribution over phones. For the table of mean frames per speaker and
phone, equation (1) is not an assumption: it is the unique two-way
decomposition with speakers nested in accents. The two constraints make the
interaction terms vanish on average over phones. Consequently, any global
offset of an accent is absorbed by $u_s$, and an edit along $v$ cannot move
the centre of a speaker.

## 3.3 Accent directions and their error

Let $\bar x_{s,c}$ denote the mean frame of speaker $s$ on phone $c$,
$\bar x_s=\sum_c p_c\,\bar x_{s,c}$ the centre of the speaker, and
$r_{s,c}=\bar x_{s,c}-\bar x_s$ the speaker-centred profile. For a source
accent $a$ and a target accent $b$ with $S$ reference speakers each, two
directions are defined:

$$\hat\delta=\frac1S\sum_{s\in b}\bar x_s-\frac1S\sum_{s\in a}\bar x_s,
\qquad
\hat\Delta_c=\frac1S\sum_{s\in b}r_{s,c}-\frac1S\sum_{s\in a}r_{s,c}. \tag{2}$$

The global direction $\hat\delta$ is a difference of speaker centres; the
conditional direction $\hat\Delta_c$ is a difference of profiles, one vector
per phone.

**Proposition 1.** For independent speakers and many frames per cell,
$\mathbb{E}\lVert\hat\delta-\delta\rVert^2=\tfrac2S\,\mathrm{tr}\,\Sigma_u$
and
$\mathbb{E}\lVert\hat\Delta_c-\Delta_c\rVert^2=\tfrac2S\,\mathrm{tr}\,\Sigma_{w,c}$,
where $\Sigma_u$ and $\Sigma_{w,c}$ are the covariances of $u_s$ and
$w_{s,c}$ within an accent. Moreover, $\hat\Delta_c$ is invariant to any
translation applied to all frames of one speaker.

The global direction therefore inherits the full variance between speakers,
whereas the conditional direction inherits only the variance of personal
realisations of a phone.

## 3.4 The effect of a map on the speaker

**Proposition 2.** Let $x$ be a frame of speaker $s$ as in (1). (i) The
translation $x+\Delta_c$ equals
$\mu_c+u_s+v_{b,c}+w_{s,c}+\varepsilon$, so that the speaker terms are
unchanged. (ii) A barycentric map $\mathbb{E}_\pi[Y\mid X=x]$, for any
coupling $\pi$ with frames of the target accent, equals
$\mu_c+v_{b,c}+\mathbb{E}_\pi[u_{s'}+w_{s',c}+\varepsilon'\mid x]$, so that
the speaker terms are replaced by convex combinations of those of the target
speakers.

Nearest-neighbour retrieval is a barycentric map. It thus transfers the
accent together with the voices of the reference speakers, whereas a
translation alters the speaker only through the estimation error bounded by
Proposition 1.

## 3.5 The editor

The editor translates each frame according to its phone,

$$T_{\lambda,\kappa}(x,c)=x+\lambda\,\hat\Delta_c+\kappa\,\hat\delta, \tag{3}$$

where $\lambda$ sets the strength of the per-phone edit and $\kappa$ adds
the global direction. Unless stated otherwise, $\kappa=0$. Frames labelled
as silence are left unchanged. The edited frames are converted to a waveform
by a frozen vocoder. No parameter is trained: the editor consists of
differences of means.

# 4. Materials and Experimental Protocol

## 4.1 Study design

To test the hypothesis that accent is an accent-by-phone interaction, three
experiments were designed, one for each research question of Section 1. The
first measured the share of every term of (1) in the variance of frames. The
second measured the error of the two directions in (2) as a function of the
number of speakers. The third compared editing maps on speakers excluded
from all estimates. The design was a controlled comparison in which the
encoder, the vocoder and the corpus were held fixed and only the editing map
varied; since no model was trained, differences between systems arise from
the map alone. The encoder layer, the vocoder and the corpus were those of
the closest previous study [7], which allows a direct comparison. The
independent variables were the editing map, its strength, and the pair of
source and target accents. The dependent variables were accent evidence,
speaker similarity and intelligibility.

## 4.2 Corpus

All experiments used L2-ARCTIC [13], a public corpus of English read by 24
non-native speakers. Six first languages are represented (Arabic, Hindi,
Korean, Mandarin, Spanish and Vietnamese), with four speakers each, and all
speakers read the same prompts, about one hour of speech per speaker. The
corpus was selected for three reasons: identical prompts balance the
phonetic content across speakers, phone-level forced alignments are
distributed with the recordings, and its use in [7] and [12] makes the
results comparable. No further speech was collected.

## 4.3 Data preparation

The recordings were resampled to 16 kHz. Frames were extracted from layer 6
of a frozen WavLM-Large encoder [3], which yields one 1024-dimensional
vector per 20 ms; this is the layer inverted by the vocoder of [4]. Each
frame was assigned the phone whose aligned interval contains the centre of
the frame. Stress marks were removed, which gives 39 phone classes, and all
remaining labels were treated as silence. For every speaker, the number of
frames and the sum of frames were accumulated per phone, separately for two
disjoint halves of the utterances. All quantities of Sections 3.2 and 3.3
were computed from these statistics. The distribution $p_c$ was set to the
pooled share of frames of each phone, and a phone was excluded when any
speaker had fewer than five frames of it in either half.

## 4.4 Partition of speakers and utterances

Speakers were partitioned into four folds. Fold $f$ held out the $f$-th
speaker of every accent in alphabetical order, and a held-out speaker
entered no statistic, no map, no subspace and no retrieval pool. Fold 0 was
used for development and folds 1 to 3 for testing, which gives 18 test
speakers. The last ten sentences shared by all speakers served as test
utterances and were excluded from all statistics; the hundred shared
sentences preceding them formed the pool of frames for the retrieval-based
systems. Edits were made for all 30 ordered pairs of accents, so that each
test speaker was converted to five target accents.

## 4.5 Analysis of the representation

The variance of each term of (1) was estimated from averaged inner products
between speaker-level statistics: between the two halves of one speaker,
between two speakers of the same accent, and between two speakers of
different accents. Because the noise of different speakers and of different
halves is independent, the differences of these averages are unbiased
estimates of the components. The analysis was repeated for layers 3, 6, 9,
12, 18 and 24. Two controls were applied. As a placebo, the accent labels
were shuffled across speakers 200 times and the central 95% range of each
accent component was recorded. To assess dependence on individual speakers,
every component was recomputed with each speaker removed in turn.

The error of the directions in (2) was measured without reference to the
model. Each direction was estimated twice from disjoint sets of $S$
speakers; half the squared distance between the two estimates gives the
error of one estimate, and their inner product gives the squared norm of the
true direction. These values were compared with the prediction of
Proposition 1.

## 4.6 Editing systems

The following systems were compared. *Identity* vocodes the unedited frames
and serves as the reference for all differences. *Conditional shift* is the
editor (3) with $\kappa=0$, and *global shift* is the same editor with
$\lambda=0$. *Placebo* is a conditional shift whose two sides are disjoint
sets of speakers of the source accent; it has the form and the estimation
noise of the real map but no accent difference to carry. *Retrieval*
(labelled "global barycentre" in the tables) replaces each frame by the mean of its four nearest neighbours, by cosine
distance, among the pooled frames of the reference speakers of the target
accent, as in [4]. *PACE-like* is a reimplementation of [7] from its
description, since its code is not available: a subspace was fitted by
partial least squares against accent labels, frames were shifted inside it
by an unbalanced entropic transport plan (marginal relaxation 0.1, entropic
regularisation 0.01) towards a bank of 50,000 frames of the target accent, and the result was
blended with the mean of the four nearest bank frames with weight
$\gamma=0.7$. The dimension of the subspace, which is not stated in [7], was
selected on the development fold **[to be reported]**. For every map, the
strength was varied over a grid chosen on the development fold
**[to be reported]**, and the test folds were processed once with these
settings.

## 4.7 Measurements on edited speech

Edited frames were converted to waveforms by the HiFi-GAN vocoder [20]
released with [4] **[variant to be reported]**, and the waveforms were
encoded again, so that an edit had to survive synthesis in order to be
measured. *Accent evidence* was defined as the cosine between the
speaker-centred profile of the edited utterances and the profile of the
held-out speaker of the target accent, both taken relative to the mean over
accents. No map had access to that speaker. *Speaker similarity* was
measured as the cosine between embeddings of the converted and the original
recording, with a generalised end-to-end speaker encoder [18] and with
ECAPA-TDNN [19]. *Intelligibility* was assessed by the word and character
error rates of Whisper-base [17] against the prompts, and by the short-time
objective intelligibility measure [21] against the original recording.

## 4.8 Statistical analysis

Every measure was expressed as a difference from identity resynthesis of the
same utterances. The unit of replication was the source speaker, because
utterances and accent pairs of one speaker are not independent. Confidence
intervals at the 95% level were obtained by a percentile bootstrap that
resampled source speakers 2,000 times. Two systems were compared by the mean
of their paired differences over items, with an interval from the same
bootstrap. The criteria by which each hypothesis would be regarded as
supported or refuted were recorded before the experiments.

## 4.9 Listening test

Perceived accent, speaker similarity and overall quality were rated by
listeners for a fixed subset of the test items **[to be reported: number of
listeners, items, scales, exclusion criteria and analysis]**.

## 4.10 Tools, availability and ethics

The analysis was implemented in Python with PyTorch; partial least squares
was computed with scikit-learn and the transport plans with the POT library.
The code and the result files are available at **[to be reported]**.
L2-ARCTIC is distributed for research purposes **[licence to be
confirmed]**. **[To be reported: statement on the ethical review of the
listening test and on the consent of listeners.]**

# References

Numbers [1] to [16] are those of the Introduction and the Literature Review.

| [3] S. Chen et al., "WavLM: Large-scale self-supervised pre-training for full stack speech processing," *IEEE Journal of Selected Topics in Signal Processing*, 2022.
| [4] M. Baas, B. van Niekerk, and H. Kamper, "Voice conversion with just nearest neighbors," in *Proc. Interspeech*, 2023.
| [7] Y. Qu, M. Panariello, M. Todisco, and N. Evans, "Partial accent-control editing in frozen speech representations for accent conversion," arXiv:2609.22031, 2026.
| [12] Y. Qu, M. Todisco, and N. Evans, "Phoneme-aware pronunciation representations for L2-English L1-background accent identification," arXiv:2609.10466, 2026.
| [13] G. Zhao et al., "L2-ARCTIC: A non-native English speech corpus," in *Proc. Interspeech*, 2018.
| [17] A. Radford et al., "Robust speech recognition via large-scale weak supervision," in *Proc. ICML*, 2023.
| [18] L. Wan, Q. Wang, A. Papir, and I. Lopez Moreno, "Generalized end-to-end loss for speaker verification," in *Proc. ICASSP*, 2018.
| [19] B. Desplanques, J. Thienpondt, and K. Demuynck, "ECAPA-TDNN: Emphasized channel attention, propagation and aggregation in TDNN based speaker verification," in *Proc. Interspeech*, 2020.
| [20] J. Kong, J. Kim, and J. Bae, "HiFi-GAN: Generative adversarial networks for efficient and high fidelity speech synthesis," in *Proc. NeurIPS*, 2020.
| [21] C. H. Taal, R. C. Hendriks, R. Heusdens, and J. Jensen, "An algorithm for intelligibility prediction of time-frequency weighted noisy speech," *IEEE Transactions on Audio, Speech, and Language Processing*, 2011.
