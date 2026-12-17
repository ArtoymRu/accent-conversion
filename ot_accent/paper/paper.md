<!--
DRAFT FOR INTERSPEECH 2027. Four pages of content plus references.

How this file works
- Text is written by hand. Numbers are not: every number is a placeholder in
  double braces (a key of paper/numbers.yaml, optionally with a format after
  a bar) filled by `python paper/build.py`. Only experiments/paper_assets.py
  writes numbers.yaml. Tables are included from paper/tables/ the same way.
- A sentence that reports a result is preceded by a comment naming the claim
  (C1..C6 in JOURNAL.md) it depends on and giving the text to use if the claim
  is not supported. Keep the sentence only if the journal's ledger says
  "supported". Never keep both.
- E1 shares are in percent of the total variance of frames.
- Do not submit the output of build.py while it contains "[TBD" or "[TO WRITE".
- Budget: about 3,000 words of body text. Abstract: at most 1,000 characters
  including spaces, after the placeholders are filled (check the 2027 author kit).
-->

# Accent Is a Conditional: Speaker-Preserving Accent Editing in Frozen Speech Representations

**Authors.** Artem Ostrovskii, [co-authors], Alexey Karpov <!-- anonymise for review -->

## Abstract

<!-- C3, C5, C6. If C6 is not supported, end the abstract after the comparison
with the baseline and replace "accent transfer" by "accent evidence" in the title sentence. -->

Editing frozen self-supervised speech representations can move an utterance
towards a target accent, but gains in accent evidence come with losses in
speaker similarity. We ask why. Decomposing frames into phone, speaker,
accent-by-phone and speaker-by-phone terms, we find that accent appears as an
accent-by-phone component that is estimable from a few speakers, whereas a
global accent direction is not. Retrieval-based maps replace the speaker terms
by those of their reference speakers; a per-phone translation of
speaker-centred frames leaves them unchanged by construction. On L2-ARCTIC
with held-out speakers, this training-free edit changes speaker similarity by
{{e2.conditional_shift.d_secs|+.2f}} against
{{e2.pace_like.d_secs|+.2f}} for a retrieval-based baseline, at an accent
gain of {{e2.conditional_shift.d_accent|+.2f}} against
{{e2.pace_like.d_accent|+.2f}}. **[TO WRITE after E8: one sentence on what listeners heard, or delete]**

**Index Terms:** accent conversion, self-supervised speech representations,
optimal transport, speaker identity, evaluation

## 1. Introduction

A speech-to-speech translator should translate the words and keep the
speaker. Accent is part of the speaker: a rendered voice that keeps a trace
of its accent is recognised as the same person. Controlling accent at
inference time, without training a generator for every accent, is therefore
useful for dubbing, for language learning and for translation cascades.

A recent line of work does this by editing the frames of a frozen
self-supervised encoder and vocoding the result. Voice conversion by nearest
neighbours [1] showed that frames of WavLM [2] can be replaced by frames of
another speaker and still be vocoded; transport maps [3] and local mean
shifts [4] followed. For accent, PACE [5] moves frames inside a subspace that
predicts accent and fuses them with retrieved frames of the target accent. Its
authors report a consistent pattern: the stronger the accent evidence, the
lower the speaker similarity, and they leave open whether this reflects the
method or the entanglement of accent and speaker.

This paper is about that pattern. We make three points.

First, accent is a *conditional*. A Hindi accent is not a displacement of
every frame; it is a different /t/ and a different /w/. In a representation
this is a statement about the mean of each phone relative to the speaker's
own average, an accent-by-phone interaction, and not about the average of an
utterance. Accent identification benefits from phoneme-aligned evidence
[6, 7]; we quantify how much of the representation the interaction occupies,
against a placebo, and how many speakers are needed to estimate it.

Second, the trade-off is partly built into retrieval. A map that replaces a
frame by an average of reference frames replaces the speaker's terms by those
of the reference speakers. Accent evidence then rises, and so does anything
else that distinguishes the reference speakers, including evidence measured
against those same speakers.

Third, a map that is a translation along the accent-by-phone term leaves the
speaker's terms where they were, by construction. It needs no training: its
parameters are differences of per-phone means of speaker-centred frames.

We test these points on L2-ARCTIC [8] and four native speakers of CMU
ARCTIC [19], with speakers held out from every statistic. Accent is scored
against speakers that no map has seen, in the edited space and with an
independent phone recogniser; a placebo map of matched size controls for
the noise of estimation, and a listening test asks what is heard.

## 2. Related work

**Editing frozen representations.** kNN-VC [1] replaces each WavLM frame by
the mean of its nearest target frames. MKL-VC [3] uses a Gaussian transport
map instead. StateVC [4] estimates mean shifts within states of a mixture
fitted to one source and one reference utterance, and applies them with
posterior weights: the same class of map as ours, used to change the voice.
We use per-cell translations to *keep* the voice: cells are phones given by
the transcript, statistics are pooled over speakers, and the speaker's centre
is removed first. PACE [5] is the closest work on accent; it has no phonetic
conditioning and no speaker centring, and evaluates accent with a pretrained
classifier whose training data are not described.

**Accent in self-supervised representations.** Speaker and phone variance
occupy nearly orthogonal subspaces in predictive-coding models [9]. Accent
identifiers develop accent-specific phoneme structure in middle layers [7],
and phoneme-aligned units improve speaker-disjoint accent identification [6].
Discrete tokens retain accent to a degree that depends on the layer [10].
None of these measures the share of an accent-by-phone term, or uses it for
editing.

**Accent conversion and control.** Trained systems normalise or convert
accent with discrete tokens and generative decoders [11, 12]. Steering
vectors adjust accent inside recognisers and synthesisers [13, 14]; AccentFlow
adds one delta vector to a speaker embedding [15]. These
directions are global; Section 3.3 explains why a global direction cannot be
separated from the speakers it was estimated on.

## 3. Method

### 3.1 Setting

A frozen encoder maps a waveform to frames $x_t\in\mathbb{R}^d$. Each frame
has a phone label $c$, the phone it should realise according to the
transcript and a forced alignment, a speaker $s$, and the speaker's accent
$a(s)$. Speakers are nested in accents. Labels are canonical on purpose: a
cluster index computed from the frames is already accented.

### 3.2 Decomposition

$$\begin{gathered}x=\mu_c+u_s+v_{a(s),c}+w_{s,c}+\varepsilon,\\
\textstyle\sum_c p_c\,v_{a,c}=0,\quad \sum_c p_c\,w_{s,c}=0\end{gathered} \tag{1}$$

Here $\mu_c$ is the phone, $u_s$ the speaker's offset common to all phones
(it absorbs any global accent offset), $v_{a,c}$ the way accent $a$ bends
phone $c$, $w_{s,c}$ the way speaker $s$ personally bends it, and
$\varepsilon$ the rest; $p_c$ is a fixed distribution over phones. For the
table of mean frames per speaker and phone, (1) is the unique two-way
decomposition with speakers nested in accents; it is not an assumption. The
constraints make the interaction terms vanish on average over phones, so an
edit along $v$ cannot move a speaker's centre.

### 3.3 What a few speakers identify

Let $\bar x_{s,c}$ be the mean frame of speaker $s$ on phone $c$,
$\bar x_s=\sum_c p_c\bar x_{s,c}$ the speaker's centre and
$r_{s,c}=\bar x_{s,c}-\bar x_s$ the speaker's profile. With $S$ reference
speakers per accent, define

$$\hat\delta=\tfrac1S\sum_{s\in b}\bar x_s-\tfrac1S\sum_{s\in a}\bar x_s,
\qquad
\hat\Delta_c=\tfrac1S\sum_{s\in b}r_{s,c}-\tfrac1S\sum_{s\in a}r_{s,c}. \tag{2}$$

**Proposition 1.** For independent speakers and many frames per cell,
$\mathbb{E}\lVert\hat\delta-\delta\rVert^2=\tfrac2S\,\mathrm{tr}\,\Sigma_u$ and
$\mathbb{E}\lVert\hat\Delta_c-\Delta_c\rVert^2=\tfrac2S\,\mathrm{tr}\,\Sigma_{w,c}$,
where $\Sigma_u$ and $\Sigma_{w,c}$ are the covariances of $u_s$ and
$w_{s,c}$ within an accent, and $\hat\Delta_c$ is invariant to any
per-speaker translation of the frames.

The global direction inherits the full variance between speakers. The
per-phone direction inherits only the variance of personal realisations.
Whether the global term is accent or the average voice of the people recorded
cannot be decided from the data.

![Figure 1](figures/fig1_idea.png)

*Figure 1: Schematic, drawn and not measured. (a) Frames of two accents,
three speakers each, four phones; the difference between group means is
dominated by who the speakers are. (b) After each speaker's centre is
removed, what remains is one displacement per phone.*

### 3.4 One problem, several maps

Moving accent without moving content is transport between the laws of
speaker-centred frames of two accents, phone by phone. Restricting the cells
and the class of map gives the methods in use: one cell and a translation is
a delta vector [13, 15]; one cell and a barycentric map is nearest-neighbour
retrieval [1, 5]; a few data-driven cells and translations is StateVC [4];
phones and a Gaussian map is a per-phone version of [3]. We study the case
of phones and translations on speaker-centred frames.

**Proposition 2.** Let $x$ be a frame of speaker $s$ as in (1).
(i) The translation $x+\Delta_c$ equals
$\mu_c+u_s+v_{b,c}+w_{s,c}+\varepsilon$: the speaker terms are unchanged.
(ii) A barycentric map $\mathbb{E}_\pi[Y\mid X=x]$, for any coupling $\pi$
with target frames, equals
$\mu_c+v_{b,c}+\mathbb{E}_\pi[u_{s'}+w_{s',c}+\varepsilon'\mid x]$: the
speaker terms are convex combinations of those of the target speakers.

So retrieval fetches the accent together with the reference speakers' voices,
and any evidence measured against those speakers rises with it. A translation
leaks only through the error of $\hat\Delta_c$, which Proposition 1 bounds
and a placebo map measures.

<!-- Exploratory pilot, not a claim of JOURNAL.md: ot-research/ (commit cac8e50),
utterance-mean HuBERT layer 6, 12 PCs per fold, four folds holding out one speaker
per L1 (sex-matched), 30 directed L1 pairs; intervals from its bootstrap over
speakers and prompts. Numbers via experiments/paper_assets.py (pilot.*). It
illustrates Proposition 2 and the evaluation argument; it does not test C1-C8. -->

*A pilot on utterance vectors.* An exploratory study shows both effects
before any vocoding (Figure 2). HuBERT layer-6 frames of L2-ARCTIC were
averaged over each utterance and reduced to 12 principal components; maps
between first-language groups were fitted on 18 speakers and applied to the
six held out in each of four folds. A probe trained on the fitting speakers
grows ever more confident of the target accent, up to
{{pilot.prob.end.entropic|.0%}} for the barycentric map, whereas the
distance to the held-out target speaker is smallest half-way and at full
strength is back where it started (change
{{pilot.w2.end_vs_identity.entropic|+.2f}}
[{{pilot.w2.end_vs_identity.entropic.lo|+.2f}},
{{pilot.w2.end_vs_identity.entropic.hi|+.2f}}]). The barycentric map also
averages the sentence away: the edited utterance retrieves its own sentence
in {{pilot.hit.end.entropic|.0%}} of cases, against
{{pilot.hit.identity|.0%}} unedited and {{pilot.hit.end.centroid|.0%}}
after a translation, and the spread of the edited cloud shrinks from
{{pilot.trace.identity|.1f}} to {{pilot.trace.end.entropic|.1f}}.

![Figure 2](figures/fig_pilot.png){.wide}

*Figure 2: Pilot on utterance-mean HuBERT vectors, held-out speakers, 30
group pairs. As the edit strength grows: (a) probability of the target group
under a probe fitted on the reference speakers; (b) distance $W_2$ to the
held-out target speaker; (c) retrieval of the same sentence. Dashed: unedited.
Shading: 95% intervals over speakers and prompts.*

### 3.5 The editor

$$T_{\lambda,\kappa}(x,c)=x+\lambda\,\hat\Delta_c+\kappa\,\hat\delta \tag{3}$$

$\lambda$ is segmental strength and leaves the speaker's centre untouched;
$\kappa$ adds the global direction. We use $\kappa=0$ unless stated. Frames
labelled silence are not edited. The edited frames are vocoded by a frozen
vocoder. Nothing is trained.

## 4. Experimental setup

### 4.1 Data and protocol

L2-ARCTIC [8] gives 24 speakers with six first languages, two men and two
women per language; four CMU ARCTIC speakers [19] (two men, two women) form
a seventh group, *native*. All read the same prompts, and all were aligned
in one run of the Montreal Forced Aligner [20]. The test folds hold
{{e2.source_speakers}} source speakers. Fold $f$ holds out one speaker of every
accent from all statistics, maps and retrieval pools; the speakers held out in
a fold are all of one sex, so that every map is fitted on sets of the same sex
composition and no accent direction carries a difference between the sexes. Fold 0 was used
to choose strengths; folds 1–3 are reported. Ten sentences shared by all
speakers are test utterances and enter no statistic. Edits are made for 42
ordered pairs in three families, summarised separately: *change* between
non-native accents (30), *add* from native to non-native (6) and *remove*
from non-native to native (6), giving {{e2.items}} test items. Section 5.1
uses the six non-native accents only, because the two corpora were recorded
in different studios; a CMU ARCTIC speaker of Indian English checks that
confound.

### 4.2 Channel

Frames are layer 6 of WavLM-Large [2]; the vocoder is the HiFi-GAN released
with kNN-VC [1]. Resynthesis without editing changes word error rate from
{{e0.original.wer|.3f}} to {{e0.resynthesis_prematched_vocoder.wer|.3f}} and
keeps a speaker cosine of {{e0.resynthesis_prematched_vocoder.secs|.2f}} to
the original. All results below are differences to this identity
resynthesis.

### 4.3 Systems

*Conditional shift* is (3) with $\kappa=0$. *Global shift* is (3) with
$\lambda=0$. *Placebo* is a conditional shift whose two sides are two
speakers of the same sex of the *source* accent, its effort matched to that
of the conditional shift: it has the form and the noise of the real
map and no accent difference to carry. *Global barycentre* is
nearest-neighbour retrieval [1]. *PACE-like* is our reimplementation of [5]
from its description, since its code is not available; <!-- R1: state the gap
to the published numbers here, plainly, in one sentence -->
**[TO WRITE after R1: one sentence stating how far our reimplementation is from the published numbers]** Affine and conditional retrieval variants are in the
table. On the remove family, $\lambda\in\{-1,-0.5,0,0.5,1,1.5\}$ weakens,
removes or exaggerates the speaker's own accent.

### 4.4 Measures

*Accent.* For the edited utterances of a source speaker we compute the
phone profile from frames re-encoded from the vocoded audio, and its cosine
to the profile of the *held-out speaker of the target accent*, both taken
relative to the mean over accents. No map has seen that speaker. Scoring
against the speakers a map was fitted on is circular for retrieval and is
reported only as a control (Section 5.4). Because this score lives in the
space that is edited, the change family is also scored outside it: a phone
recogniser [21] transcribes the audio, and its confusion profile is compared
with the manually annotated mispronunciations of the target accent's
reference speakers. *Position* reads the strength of an edit as the
coordinate of the edited profile between the source speaker (0) and the
held-out target speaker (1).
*Speaker.* Cosine to the original recording with Resemblyzer [16] and with
ECAPA-TDNN [17].
*Intelligibility.* Word and character error rate with Whisper [18]; STOI;
word error rate of a wav2vec 2.0 recogniser [22] trained only on
LibriSpeech [23], which is less robust to accent.
*Uncertainty.* 95% intervals from a bootstrap that resamples both the
source and the held-out reference speakers; comparisons between systems are
paired on items.
*Listening.* Section 5.5.

## 5. Results

### 5.1 Where accent lives

<!-- C1. If refuted: "At layer 6 the accent-by-phone share is
{{e1.L6.accent_x_content.share|.2f}}%, inside the range obtained when accent
labels are shuffled across speakers (up to
{{e1.L6.accent_x_content.placebo_hi|.2f}}%): phone means of this
representation do not carry a measurable accent term at this sample size."
and the paper becomes scenario D of the journal. -->

Figure 3 and Table 2 give the share of each term of (1) in the variance of
frames. At layer 6 the accent-by-phone term carries
{{e1.L6.accent_x_content.share|.2f}}% of the variance, above the
{{e1.L6.accent_x_content.placebo_hi|.2f}}% reached when accent labels are
shuffled across speakers, and it stays at or above
{{e1.L6.accent_x_content.loo_min|.2f}}% when any one speaker is removed. The
speaker-by-phone term carries {{e1.L6.speaker_x_content.share|.2f}}% and the
speaker term {{e1.L6.speaker.share|.2f}}%. The global accent term,
{{e1.L6.accent_global.share|.2f}}%, is to be read against a placebo range up
to {{e1.L6.accent_global.placebo_hi|.2f}}%. The accent of a left-out speaker
is identified from the phone profile in {{e1.L6.id_conditional|.2f}} of cases
and from the speaker centre in {{e1.L6.id_global|.2f}} (chance 0.17).

{{table:tab2_variance}}

*Table 2: Share of the variance of frames, in percent, by layer. In
brackets: the range under shuffled accent labels.*

![Figure 3](figures/fig2_variance.png)

*Figure 3: Left: the two accent terms by layer, with their range when one
speaker is left out and their placebo band. Right: accent of an unseen
speaker identified from the phone profile and from the speaker centre.*

### 5.2 How many speakers a direction needs

<!-- C2. If refuted (conditional ratio >= 1): say so, and say that the
per-phone direction is dominated by the reference speakers' personal terms at
this corpus size; this limits Section 5.3. -->

Estimating each direction twice from disjoint sets of $S$ speakers gives its
error and the size of the true direction without assuming the model. At
$S=2$ the measured error of the per-phone direction is
{{e4.S2.conditional.error|.3g}} against a prediction of
{{e4.S2.conditional.predicted|.3g}} from Proposition 1 with the components of
Section 5.1, and {{e4.S2.global.error|.3g}} against
{{e4.S2.global.predicted|.3g}} for the global direction. Relative to the
squared size of the direction itself, the error is
{{e4.S2.conditional.error_over_signal|.2f}} for the per-phone direction and
{{e4.S2.global.error_over_signal|.2f}} for the global one; at the three
speakers used below, Proposition 1 predicts
{{e4.S3.conditional.rho_predicted|.2f}} and
{{e4.S3.global.rho_predicted|.2f}}.

### 5.3 Editing on held-out speakers

{{table:tab1_main}}

*Table 1: Edits on held-out speakers, strength 1, differences to identity
resynthesis, test folds. Brackets: 95% intervals over source speakers. Δ
accent is measured against held-out speakers of the target accent; Δ accent
(fit) against the speakers the maps were fitted on.*

![Figure 4](figures/fig3_frontier.png)

*Figure 4: Accent evidence against speaker similarity as strength grows.*

<!-- C3. If refuted: "The conditional shift does not raise accent evidence
above the placebo ({{e2.contrast.conditional_shift__placebo.d_accent|+.3f}},
interval {{e2.contrast.conditional_shift__placebo.d_accent.lo|+.3f}} to
{{e2.contrast.conditional_shift__placebo.d_accent.hi|+.3f}}): a shift of
phone means of this size does not survive vocoding." Then drop the C5
paragraph and follow scenario C of the journal. -->

The conditional shift raises accent evidence by
{{e2.conditional_shift.d_accent|+.3f}}
[{{e2.conditional_shift.d_accent.lo|+.3f}},
{{e2.conditional_shift.d_accent.hi|+.3f}}], against
{{e2.placebo.d_accent|+.3f}} for the placebo; the paired difference is
{{e2.contrast.conditional_shift__placebo.d_accent|+.3f}}
[{{e2.contrast.conditional_shift__placebo.d_accent.lo|+.3f}},
{{e2.contrast.conditional_shift__placebo.d_accent.hi|+.3f}}]. The global
shift changes it by {{e2.global_shift.d_accent|+.3f}}, as expected of a map
that cannot change a speaker-centred profile.

<!-- C5. If refuted: report the two operating points and the curves without
the word "dominates"; say the curves coincide or cross. If the shift does not
reach the baseline's accent level (e2.iso.conditional_shift.reaches_level is
false), say so and compare only over the common range. -->

Retrieval reaches higher accent evidence,
{{e2.pace_like.d_accent|+.3f}} for the PACE-like system and
{{e2.global_barycentre.d_accent|+.3f}} for the global barycentre, at a cost
in speaker cosine of {{e2.pace_like.d_secs|+.3f}} and
{{e2.global_barycentre.d_secs|+.3f}}; the conditional shift costs
{{e2.conditional_shift.d_secs|+.3f}}, close to the placebo's
{{e2.placebo.d_secs|+.3f}}. On paired items the shift keeps
{{e2.contrast.conditional_shift__pace_like.d_secs|+.3f}}
[{{e2.contrast.conditional_shift__pace_like.d_secs.lo|+.3f}},
{{e2.contrast.conditional_shift__pace_like.d_secs.hi|+.3f}}] more speaker
cosine than the PACE-like system. Figure 4 shows the two as strength varies:
at the accent level of the PACE-like default
({{e2.iso.accent_level|.3f}}), the interpolated speaker-cosine change of the
conditional shift is {{e2.iso.conditional_shift.d_secs|+.3f}} against
{{e2.iso.pace_like.d_secs|+.3f}}. Word error rate changes by
{{e2.conditional_shift.d_wer|+.3f}} for the shift and
{{e2.pace_like.d_wer|+.3f}} for the PACE-like system.

### 5.4 Controls

<!-- C4. If refuted: "In this control the retrieval maps do not gain accent
evidence against their reference speakers
({{e2same.global_barycentre.d_accent_fit|+.3f}}); the circularity is not
visible at this scale." -->

*Same-accent control.* Converting each speaker towards other speakers of
their *own* accent changes no accent. Under the global barycentre, evidence
measured against the reference speakers nevertheless rises by
{{e2same.global_barycentre.d_accent_fit|+.3f}}
[{{e2same.global_barycentre.d_accent_fit.lo|+.3f}},
{{e2same.global_barycentre.d_accent_fit.hi|+.3f}}] while speaker cosine
falls by {{e2same.global_barycentre.d_secs|+.3f}}; for the PACE-like system
the figures are {{e2same.pace_like.d_accent_fit|+.3f}} and
{{e2same.pace_like.d_secs|+.3f}}. Accent evidence measured against the
speakers a retrieval map draws from is therefore partly voice evidence, which
is why Table 1 scores against unseen speakers.

{{table:tab3_same_accent}}

*Table 3: Same-accent control: source and target accent are the same. Here
Δ accent is measured against the edited speaker's own natural profile and
Δ accent (fit) against the reference speakers.*

*Ablations.* <!-- E5: two or three sentences, from tab_e2_S1, tab_e2_S2 and
the "conditional + global shift" row of Table 1. --> With one and two
reference speakers per accent instead of three, the accent gain of the shift
is {{e2[S1].conditional_shift.d_accent|+.3f}} and
{{e2[S2].conditional_shift.d_accent|+.3f}}. Without speaker centring
(conditional + global shift) the accent gain is
{{e2.conditional_global_shift.d_accent|+.3f}} and the speaker-cosine change
{{e2.conditional_global_shift.d_secs|+.3f}}.

### 5.5 Listening test

<!-- C6. Fill from E8. Report all three pre-registered contrasts whatever
their sign. If the test was not run, delete this section, remove C6 from the
abstract and the conclusion, and list the absence under limitations. -->

{{e8.listeners}} native listeners of English heard {{e8.items}} items from
the test folds. On the remove family they rated accentedness (1--9); on the
change family they chose which of identity and an edit sounds more like the
accent of a clip of the held-out target speaker (XAB). Both tasks also
rated similarity to the source speaker and quality (protocol in the
supplementary material). **[TO WRITE after E8: the three pre-registered contrasts with estimates and intervals, whatever their sign]**

## 6. Discussion and limitations

The decomposition is exact for phone means; the edit assumes that accent
changes the mean of a phone and not the shape of its distribution, and that
what happens inside a phone can be averaged. Accent carried by transitions,
timing and intonation is outside its reach, and a frame-wise map cannot
change durations. Four speakers per accent bound everything: the placebo
band and the leave-one-speaker-out range are the honest measures of that,
and the predicted fall of the error with more speakers remains to be seen on
a larger corpus. The primary accent measure lives in the space that is edited;
it shows that an edit survives vocoding and agrees with unseen speakers of
the target accent. The phone recogniser and Section 5.5 test whether the
change is also an accent outside that space. Speaker-verification embeddings are themselves
sensitive to accent [14], so part of any fall in speaker cosine is not a
change of voice; comparisons with the placebo are unaffected. The baseline
is our reimplementation. All speech is
read, from one prompt set.

## 7. Conclusion

<!-- Keep only the sentences whose claims are supported in the journal. -->

Accent in a frozen speech representation is, to a measurable degree, a
property of how each phone is realised relative to the speaker's own
average. Seen this way, the trade-off between accent and identity in
retrieval-based editing has a cause: retrieval brings the reference
speakers with it. A per-phone translation of speaker-centred frames does not,
and on unseen speakers it moves accent evidence at a small cost in speaker
similarity. **[TO WRITE after E8: one sentence, or delete]**

## Acknowledgements

<!-- funding line as in previous papers; omit for review -->

## Generative AI Use Disclosure

<!-- Interspeech asks authors to disclose the use of generative AI tools.
State truthfully what was used and for what (for example: drafting text,
writing analysis code), and that the authors verified all content and take
responsibility for it. Check the 2027 author instructions for the required
form. Do not delete this section without doing that. -->

Generative AI tools (Claude, Anthropic) were used to help write the
analysis code and to draft and edit parts of the text. The authors reviewed
all code and text and take full responsibility for the content of the
paper. **[TO CONFIRM by the authors: scope of use, as the 2027 instructions require]**

## References

<!-- Identifiers and venues must be checked against REFERENCES.md, which
records which of them were written from memory. -->

[1] M. Baas, B. van Niekerk, H. Kamper, "Voice conversion with just nearest neighbors," Interspeech 2023.
[2] S. Chen et al., "WavLM: Large-scale self-supervised pre-training for full stack speech processing," IEEE JSTSP, 2022.
[3] A. Lobashev, A. Yermekova, M. Larchenko, "Training-free voice conversion with factorized optimal transport," Interspeech 2025.
[4] Y. Qu, M. Panariello, M. Todisco, N. Evans, "Shared-state local translations for training-free voice conversion," arXiv:2610.01952, 2026.
[5] Y. Qu, M. Panariello, M. Todisco, N. Evans, "Partial accent-control editing in frozen speech representations for accent conversion," arXiv:2609.22031, 2026.
[6] Y. Qu, M. Todisco, N. Evans, "Phoneme-aware pronunciation representations for L2-English L1-background accent identification," arXiv:2609.10466, 2026.
[7] Yang et al., "What can an accent identifier learn? Probing phonetic and prosodic information in a wav2vec2-based accent identification model," arXiv:2306.06524, 2023.
[8] G. Zhao et al., "L2-ARCTIC: A non-native English speech corpus," Interspeech 2018.
[9] O. D. Liu, H. Tang, S. Goldwater, "Self-supervised predictive coding models encode speaker and phonetic information in orthogonal subspaces," Interspeech 2023.
[10] Zhong, Wang, Richmond, Bell, "Rethinking discrete speech representation tokens for accent generation," arXiv:2601.19786, 2026.
[11] Bai et al., "Accent normalization using self-supervised discrete tokens with non-parallel data," arXiv:2507.17735, 2025.
[12] Bai et al., "Controllable accent normalization via discrete diffusion," arXiv:2603.14275, 2026.
[13] J. Sun et al., "Activation steering for accent adaptation in speech foundation models," arXiv:2603.05813, 2026.
[14] Yang, Hansen, "Activation steering for accent-neutralized zero-shot text-to-speech," arXiv:2603.05977, 2026.
[15] A. Ostrovskii, A. Sheremet, A. Karpov, "AccentFlow: Continuous accent transfer via accent delta vectors in speaker embedding space," SPECOM 2026.
[16] L. Wan, Q. Wang, A. Papir, I. Lopez Moreno, "Generalized end-to-end loss for speaker verification," ICASSP 2018.
[17] B. Desplanques, J. Thienpondt, K. Demuynck, "ECAPA-TDNN," Interspeech 2020.
[18] A. Radford et al., "Robust speech recognition via large-scale weak supervision," ICML 2023.
[19] J. Kominek, A. W. Black, "The CMU Arctic speech databases," ISCA SSW 2004.
[20] M. McAuliffe et al., "Montreal Forced Aligner: Trainable text-speech alignment using Kaldi," Interspeech 2017.
[21] Q. Xu, A. Baevski, M. Auli, "Simple and effective zero-shot cross-lingual phoneme recognition," Interspeech 2022.
[22] A. Baevski et al., "wav2vec 2.0: A framework for self-supervised learning of speech representations," NeurIPS 2020.
[23] V. Panayotov et al., "Librispeech: An ASR corpus based on public domain audio books," ICASSP 2015.
