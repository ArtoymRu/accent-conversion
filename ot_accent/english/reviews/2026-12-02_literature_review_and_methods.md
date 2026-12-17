# Review of 03_literature_review.md and 04_methods.md, 2 Dec 2026

Written by Claude at Artem's request, against the five marking criteria of
[../guides/requirements.md](../guides/requirements.md) and against the other
parts (Introduction, Results, Discussion) and the journal's amendments A1–A8.
Nothing in the two texts has been changed; each point says what to do.

**Applied on 17 Dec 2026** (at Artem's request): L1–L3, L5, L6 and M1–M6. Open:
L4 (confirm the macro-F1 figures of [12]) and L7 (add [10] to Table 1).

## Verdict

| Part | Language (the five criteria) | Content and consistency |
|---|---|---|
| Literature review | Ready, after four small edits (L1–L4) | Two claims to correct (L5, L6); otherwise agrees with the Introduction and the Results |
| Methods | Ready, after three small edits (M1–M3) | **Not ready:** it predates the amendments of 17 Nov and does not describe several things that Results reports (M4–M6) |

## Literature review (Section 2)

Strong points: synthesis by theme, not source by source (as the course asks);
the gap in 2.5 answers each theme point by point; hedging is appropriate;
figures quoted from [7] agree with the journal's reading notes.

Language:

- **L1. Two over-long sentences.** 2.2, "Baas et al. asked whether ... in
  speaker similarity" (45 words): split after "voice conversion". 2.1,
  "These systems show ... perceived speaker [2]": split before "and the
  listening tests".
- **L2. A semicolon that joins two subjects.** 2.2, "... whatever those
  frames contain is transferred; Lobashev et al. [5] observed ...": make it
  two sentences ("... is transferred. Lobashev et al. [5] observed that, in
  cross-lingual conversion, ...").
- **L3. Two claims stronger than their evidence.** 2.2, "The training-free
  line of work began with kNN-VC [4]" → "A common starting point for
  training-free editing is kNN-VC [4]". 2.4, "These studies thus establish"
  → "These studies thus indicate".
- **L4. "roughly halved" (2.4).** The reading notes give about 72% and
  about 41% macro-F1; "reduced it from about 72% to about 41%" is more
  precise, once confirmed against the PDF of [12].

Content:

- **L5. [14] in 2.5.** "A loss of speaker similarity accompanies a change of
  accent in every system that reports both [2, 7, 9, 14]": [14] is not an
  editing system; it reports that tokens which *retain* accent give lower
  speaker similarity. Drop [14] here or say what it shows.
- **L6. DLM-AN in 2.5.** "Unlike DLM-AN [2], it sets the strength of the
  accent with one parameter" reads as if DLM-AN had no strength control,
  which 2.1 says it has. Suggested: "Like DLM-AN [2], it controls the
  strength of the accent, but with one parameter of a training-free edit."
- **L7. [10] (AccentFlow).** Its abstract confirms the description in 2.3
  (one delta vector between accent-group centroids in the XTTS v2 speaker
  embedding, scaled by λ in [0, 1]). It could be added to Table 1 as: accent
  | one global vector in a speaker embedding | no | no | HuBERT similarity
  and Whisper language identification. Artem's choice.
- **L8. Phone recogniser.** 2.5 and Table 1 say that accent is measured with
  a phone recogniser (A6). The Methods do not describe it yet (see M4).

## Methods (Sections 3 and 4)

Strong points: the three stages of the course's model are all present
(context and justification in 4.1–4.2, procedure in 4.3–4.7, analysis in
4.8); past simple for what was done and present simple for definitions and
general facts, used correctly almost everywhere; passive with the thing as
subject; every design choice has its reason. References [17]–[21] are
correct as written (Whisper, ICML 2023; GE2E, ICASSP 2018; ECAPA-TDNN,
Interspeech 2020; HiFi-GAN, NeurIPS 2020; STOI, IEEE TASLP 2011).

Language:

- **M1. Tense.** 4.3, "the phone whose aligned interval contains the centre
  of the frame" → "contained".
- **M2. One 55-word sentence.** 4.6, the PACE-like system: split into three
  (subspace; transport; blending).
- **M3. One overstatement.** 4.1, "differences between systems arise from
  the map alone" → "differences between systems can be attributed to the
  map".

Content (the main problem):

- **M4. Amendments A1–A8 are missing.** Introduction, Literature review and
  Discussion already describe the amended study; the Methods do not.
  - A1: four native speakers from CMU ARCTIC (28 speakers, 21 test
    speakers), one Montreal Forced Aligner run instead of the shipped
    alignments (4.2–4.3 still say the alignments come with the corpus),
    42 pairs in three families instead of 30 (4.4), the λ grid
    {−1, −0.5, 0, 0.5, 1, 1.5}. 4.4 says folds follow alphabetical order;
    the native speakers are in the order bdl, slt, clb, rms, which is not.
  - A2: the channel check with accent retention (threshold 0.5).
  - A3: the matched placebo.
  - A4: the bootstrap that resamples source and reference speakers.
  - A5: the `position` read-out for accent strength.
  - A6: the phone-recogniser accent score (primary), HuBERT secondary.
  - A8: the studio check with `ksp`.
  - References to add: CMU ARCTIC (J. Kominek and A. W. Black, "The CMU
    Arctic speech databases," in *Proc. ISCA Speech Synthesis Workshop*,
    2004) and the Montreal Forced Aligner (M. McAuliffe et al., "Montreal
    Forced Aligner: Trainable text-speech alignment using Kaldi," in *Proc.
    Interspeech*, 2017). Both written from memory: check.
- **M5. Results report things the Methods do not describe.** Resynthesis
  without editing (Results 5.1); identification of an unseen speaker's
  accent from the phone profile and from the speaker centre (5.2); the
  systems "conditional and global shift" and "PACE-like, transport stage
  only" (Table 4); the same-accent control and the reduction from three to
  one reference speakers (5.5). A reader could not repeat them from
  Section 4.
- **M6. Names.** 4.6 says retrieval is "labelled 'global barycentre' in the
  tables"; Table 4 calls it "Retrieval". Delete the parenthesis.

## Suggested order

1. Apply L1–L6 and M1–M3 (wording only, about twenty minutes).
2. Update the Methods for A1–A8 and M5, ideally after task T6 (alignment)
   so that the corpus description is final.
