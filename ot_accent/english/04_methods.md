---
title: "Accent Is a Conditional: Speaker-Preserving Accent Editing in Frozen Speech Representations"
author: "Artem Ostrovskii, ITMO University"
date: "Draft of the Methods (Sections 3 and 4). The protocol is described as it was fixed before the experiments; items marked [to be reported] depend on runs that are still in progress."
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
- 17 Dec 2026 (Claude, at Artem's request): Section 4 rewritten for amendments A1-A12 of
  JOURNAL.md (native group from CMU ARCTIC, one MFA alignment, three pair families,
  strength dial, channel check with accent retention, matched placebo, two-way bootstrap,
  position, phone-recogniser score, studio check, sex-balanced folds, listening test with
  tasks R and X, wer_native) and for what Results reports (channel check, controls,
  'conditional and global shift', 'PACE-like, transport stage only'); the review points
  M1-M3 applied. Section 3 unchanged. References [22]-[26] added; [24] checked online
  (Interspeech 2022), [22], [23], [25], [26] from memory: check them.
- The phone recogniser [24] is the candidate named in the journal; its checkpoint is
  fixed in the decisions log before E2-test. If another is chosen, change [24].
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
from all estimates. The design was a controlled comparison: the encoder, the
vocoder and the corpora were held fixed, and only the editing map varied.
Since no model was trained, differences between systems can be attributed to
the map. The encoder layer, the vocoder and the non-native corpus were those
of the closest previous study [7], which allows a direct comparison. The
independent variables were the editing map, its strength, and the pair of
source and target groups. The dependent variables were accent score,
speaker similarity and intelligibility. The protocol, including the
criterion by which each hypothesis would be regarded as supported or
refuted, was recorded before any experiment was run; every later change was
also made before any result was seen and was recorded with its reason.

## 4.2 Corpora

Non-native speech was taken from L2-ARCTIC [13], a public corpus of English
read by 24 speakers with six first languages (Arabic, Hindi, Korean,
Mandarin, Spanish and Vietnamese). Each first language is represented by two
men and two women. Native speech was taken from four speakers of CMU ARCTIC
[22], again two men and two women, who form a seventh group labelled
*native*. All speakers read prompts from the same set, about one hour of
speech per speaker. The corpora were selected for three reasons: identical
prompts balance the phonetic content across speakers, L2-ARCTIC includes a
manual annotation of mispronounced phones, and its use in [7] and [12] makes
the results comparable. A fifth CMU ARCTIC speaker, a man with an Indian
English accent, was used only in the check of recording conditions described
in Section 4.8. No further speech was collected.

## 4.3 Data preparation

All recordings were resampled to 16 kHz and aligned in a single run of the
Montreal Forced Aligner [23] with its English ARPAbet model and dictionary.
One aligner was used for both corpora because the alignments distributed
with them come from different aligners, and a systematic difference in phone
boundaries would appear as an accent-by-phone effect. Frames were extracted
from layer 6 of a frozen WavLM-Large encoder [3], which yields one
1024-dimensional vector per 20 ms; this is the layer inverted by the vocoder
of [4]. Each frame was assigned the phone whose aligned interval contained
the centre of the frame. Stress marks were removed, which gives 39 phone
classes, and all remaining labels were treated as silence. For every
speaker, the number of frames and the sum of frames were accumulated per
phone, separately for two disjoint halves of the utterances. All quantities
of Sections 3.2 and 3.3 were computed from these statistics. The
distribution $p_c$ was set to the pooled share of frames of each phone, and
a phone was excluded when any speaker had fewer than five frames of it in
either half.

## 4.4 Partition of speakers and utterances

Speakers were partitioned into four folds. Within every group, speakers were
ordered so that men and women alternated, and fold $f$ held out the $f$-th
speaker of every group. All speakers held out in one fold were therefore of
the same sex, and within a fold every set of reference speakers had the same
composition. Without this balance, the difference between male and female
voices would enter some accent directions and not others, as a change of
voice labelled as accent. A held-out speaker entered no statistic, no map,
no subspace and no retrieval pool. Fold 0 was used for development and folds
1 to 3 for testing, which gives 21 test speakers, 14 women and 7 men. The
last ten sentences shared by all speakers served as test utterances and were
excluded from all statistics; the hundred shared sentences preceding them
formed the pool of frames for the retrieval-based systems.

Edits were made for 42 ordered pairs of groups, which fall into three
families: *change*, from one non-native accent to another (30 pairs); *add*,
from native speech to a non-native accent (6 pairs); and *remove*, from a
non-native accent to native speech (6 pairs). Each family was summarised
separately. The analysis of the representation (Section 4.5) was based on
the six non-native accents only, because the native and the non-native
speakers were recorded in different studios.

## 4.5 Analysis of the representation

The variance of each term of (1) was estimated from averaged inner products
between speaker-level statistics: between the two halves of one speaker,
between two speakers of the same accent, and between two speakers of
different accents. Because the noise of different speakers and of different
halves is independent, the differences of these averages are unbiased
estimates of the components. The analysis was repeated for layers 3, 6, 9,
12, 18 and 24; layer 6, the layer that is edited, was fixed in advance for
the decision. Three controls were applied. As a placebo, the accent labels
were shuffled 200 times among speakers of the same sex, so that the shuffled
groups had the composition of the real ones, and the central 95% range of
each accent component was recorded. To assess dependence on individual
speakers, every component was recomputed with each speaker removed in turn.
Finally, the accent of each speaker was identified from statistics that
excluded that speaker: the profile of the speaker, and separately the
centre, was assigned to the nearest accent after the mean of each sex had
been subtracted. Chance level for this identification is one in six.

The error of the directions in (2) was measured without reference to the
model. Each direction was estimated twice, from disjoint sets of $S=1$ or
$S=2$ speakers with the same composition of sexes. Half the squared distance
between the two estimates gives the error of one estimate, and their inner
product gives the squared norm of the true direction. These values were
compared with the prediction of Proposition 1, computed from the components
of the first experiment.

## 4.6 Editing systems

All maps were estimated from the three reference speakers per group that
remained in a fold. *Identity* vocodes the unedited frames and serves as the
reference for all differences. *Conditional shift* is the editor (3) with
$\kappa=0$, and *global shift* is the same editor with $\lambda=0$.
*Conditional and global shift* sets $\lambda=\kappa=1$; it equals a
per-phone shift estimated without removing the centre of each speaker.
*Placebo* is a conditional shift between two reference speakers of the
source accent and of the same sex, one on each side. It has the form of the
real map but no accent difference to carry. Because it is estimated from
fewer speakers, its noise is larger. The *matched placebo* therefore
rescales it, for every item, so that the size of the edit,
$\sum_c p_c\lVert\hat\Delta_c\rVert^2$, equals that of the conditional
shift; every decision that involves a placebo used the matched one.

*Retrieval* replaces each frame by the mean of its four nearest neighbours,
by cosine distance, among the pooled frames of the reference speakers of the
target group, as in [4]. *Conditional retrieval, centred* searches only
among frames of the same phone, after the centre of each speaker has been
subtracted from all frames, and adds the centre of the source speaker back.
*PACE-like* is a reimplementation of [7] from its description, since its
code is not available. A subspace was fitted by partial least squares
against accent labels. Inside this subspace, frames were shifted by an
unbalanced entropic transport plan towards a bank of 50,000 frames of the
target accent, with a marginal relaxation of 0.1 and an entropic
regularisation of 0.01. The result was then blended with the mean of the
four nearest bank frames with weight $\gamma=0.7$. *PACE-like, transport
stage only* omits the blending. The dimension of the subspace, which is not
stated in [7], was selected on the development fold **[to be reported]**. On
the same fold, the published operating points of [7] were reproduced with
this system and with retrieval, in order to compare the channel and the
measures with theirs **[to be reported]**.

For every map, the strength was varied over a grid chosen on the development
fold **[to be reported]**. The strength of the conditional shift was set to
the largest value that raised the word error rate by at most two points and
was judged free of artefacts by two listeners. On the remove family, the
conditional shift and the matched placebo were also run at
$\lambda \in \{-1, -0.5, 0, 0.5, 1, 1.5\}$: values between 0 and 1 weaken
the speaker's own accent, and negative values exaggerate it. The test folds
were processed once with these settings.

## 4.7 Measurements on edited speech

Edited frames were converted to waveforms by the HiFi-GAN vocoder [20]
released with [4]. Before any edit, the channel itself was checked on the
development speakers: resynthesis without editing had to raise the word
error rate by at most five points, keep a speaker cosine of at least 0.80,
keep at least half of the accent margin of the original recordings, and be
judged free of robotic artefacts by two listeners. The
variant carried forward is reported with the results **[to be reported]**.
Every scored clip was saved, so that measures computed after the run did not
require the maps to be run again.

*Accent score* was measured in two ways. In the representation, the edited
waveforms were encoded again, so that an edit had to survive synthesis in
order to be measured. The score was the cosine between the speaker-centred
profile of the edited utterances and the profile of the held-out speaker of
the target group, both taken relative to the mean over groups. No map had
access to that speaker. Outside the representation, a wav2vec 2.0 model
fine-tuned for phone recognition [24], whose training data did not include
L2-ARCTIC, transcribed the edited audio. Its phone strings were aligned to
the canonical phones, which gives for each phone a distribution over the 39
phones and deletion; weighted by $p_c$, these distributions form a confusion
profile. The reference profile of each accent was obtained from the manual
annotation of its reference speakers, and the score was the cosine to the
reference of the target accent, again relative to the mean over accents.
Since the annotation covers non-native speech only, this second score was
computed for the change family. Before it was read on the test folds, it had
to identify the accent of natural test utterances above chance. *Position*
locates the profile of the edited utterances on the line from the source
speaker's own profile (0) to that of the held-out target speaker (1); it
was used to read the strength of the edit.

*Speaker similarity* was measured as the cosine between embeddings of the
converted and the original recording, with a generalised end-to-end speaker
encoder [18] and with ECAPA-TDNN [19]. *Intelligibility* was assessed by the
word and character error rates of Whisper-base [17] against the prompts, and
by the short-time objective intelligibility measure [21] against the
original recording. Since Whisper is trained to be robust to accents, the
word error rate was also computed with a wav2vec 2.0 recogniser [25]
trained only on LibriSpeech [26], a corpus of read audiobooks; this
recogniser was expected to be more sensitive to accent.

## 4.8 Controls

Four controls were run on the test folds. First, in a same-accent control,
each speaker was converted towards the other speakers of their own group, so
that the accent could not change. Here the accent score was computed against
the reference speakers themselves, to test whether a score measured against
the speakers that a map draws from partly measures their voices. Second, the
number of reference speakers per group was reduced from three to two and to
one. Third, the conditional and global shift was compared with the
conditional shift, which isolates the effect of removing the centre of each
speaker. Fourth, recording conditions were checked. The direction from the
two male native speakers to the Indian English speaker of CMU ARCTIC, all
recorded in the same studio, was compared by cosine with the six directions
from native speech to the non-native accents. If the native and the
non-native groups differ by accent rather than by studio, this direction
should be closest to the direction towards Hindi-accented speech.

## 4.9 Statistical analysis

Every measure was expressed as a difference from identity resynthesis of the
same utterances. The unit of replication was the speaker, because utterances
and accent pairs of one speaker are not independent. Each item involves two
speakers who were not used to fit its map, the source speaker and the
held-out speaker of the target group, and one person can play either role.
Confidence intervals at the 95% level were therefore obtained by a
percentile bootstrap with 2,000 resamples, in which speakers were resampled
and each item was weighted by the counts of both its speakers. Two systems
were compared by the mean of their paired differences over items, with an
interval from the same bootstrap. For the strength of the edit, the slope of
the change in position against $\lambda$ was estimated for each source
speaker by least squares, separately for $\lambda \ge 0$ and $\lambda \le 0$.
Results were also broken down by the sex of the fold, as a description.

## 4.10 Listening test

The listening test compared five versions of each item: the original
recording, identity resynthesis, the conditional shift at its selected
strength, conditional retrieval (centred) at strength 1, and the PACE-like
system. It consisted of two tasks. In task R, on the remove family,
listeners rated accentedness from 1 (no foreign accent) to 9 (very strong
accent); the items were the first test sentence of each non-native test
speaker. In task X, on the change family, listeners heard a clip X of the
held-out speaker of the target accent, of the same sex as the source, and
two versions A and B of another sentence, the identity resynthesis and an
edited version, in random order. They answered which of A and B had an accent more like that of
X. The 18 items paired each accent with the next in a fixed cycle, six per
test fold. In both tasks, listeners also rated similarity to the source
speaker and overall quality from 1 to 5. Versions were assigned by a Latin
square, so that each listener heard each item once. Degraded and repeated
clips served as attention checks, and the exclusion rules were fixed before
collection. After a pilot with five to ten listeners, at least 30 listeners
who reported English as their native language were to be retained
**[to be reported: number recruited and retained, platform]**.

Three contrasts were fixed in advance, with a Holm correction: the
conditional shift rated less accented than identity in task R; the
conditional shift chosen over identity in more than half of the trials of
task X; and the conditional shift rated more similar to the source speaker
than the PACE-like system on the change family. Ratings were analysed with
mixed models that include listener and item as random effects, a logistic
model for task X; a Wilcoxon signed-rank test on per-listener means was the
fallback.

## 4.11 Tools, availability and ethics

The analysis was implemented in Python with PyTorch; partial least squares
was computed with scikit-learn and the transport plans with the POT library.
The code and the result files are available at **[to be reported]**.
L2-ARCTIC and CMU ARCTIC are distributed for research purposes **[licences
to be confirmed]**. **[To be reported: statement on the ethical review of
the listening test and on the consent of listeners.]**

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
| [22] J. Kominek and A. W. Black, "The CMU Arctic speech databases," in *Proc. ISCA Speech Synthesis Workshop*, 2004.
| [23] M. McAuliffe, M. Socolof, S. Mihuc, M. Wagner, and M. Sonderegger, "Montreal Forced Aligner: Trainable text-speech alignment using Kaldi," in *Proc. Interspeech*, 2017.
| [24] Q. Xu, A. Baevski, and M. Auli, "Simple and effective zero-shot cross-lingual phoneme recognition," in *Proc. Interspeech*, 2022.
| [25] A. Baevski, H. Zhou, A. Mohamed, and M. Auli, "wav2vec 2.0: A framework for self-supervised learning of speech representations," in *Proc. NeurIPS*, 2020.
| [26] V. Panayotov, G. Chen, D. Povey, and S. Khudanpur, "Librispeech: An ASR corpus based on public domain audio books," in *Proc. ICASSP*, 2015.
