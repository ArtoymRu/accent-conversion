# Plan for the Introduction

What the introduction has to say, in which order, and on what evidence.
This is content, in note form. The sentences are Artem's to write, in
`../02_introduction.md` (see "Who writes" in [../README.md](../README.md)).

**Length.** About 600 to 750 words: two and a half to three double-spaced
pages. Five or six paragraphs.

**Pattern.** General to specific overall; inside the review, grouped by
approach.

**Before writing.** Almost every paper below is known to us only from an
abstract, a summary or a search snippet (marked †; the status of each is in
`../../REFERENCES.md`). What this plan says about them is therefore
provisional. Read a paper before writing a sentence about it: a claim about
what a paper says must come from that paper.

## Terms to define at first use, and then never vary

| Term | Meaning to give |
|---|---|
| accent conversion | changing the accent of an utterance while keeping its words and its speaker |
| foreign accent | the trace of a first language in speech in a second one |
| self-supervised speech encoder; frozen representation | a network trained on unlabelled speech; its frame vectors, used without further training |
| frame | one vector per 20 ms of speech |
| vocoder | the network that turns frames back into a waveform |
| phone | one speech sound, as given by the transcript |
| speaker similarity | how close a converted voice is to the original, as scored by a speaker-verification model |
| accent evidence | how strongly a measure indicates the target accent; not the same as a heard accent |

Use "accent evidence" for what is measured and "accent" for what is heard.
Do not let them merge.

## Move 1. Why it matters, background, the current focus (paragraphs 1 and 2)

| # | Function | Content | Evidence |
|---|---|---|---|
| 1 | importance; the fact every reader accepts | a voice identifies a person, and accent is part of the voice; speech-to-speech translation and dubbing must render a speaker in another language without losing who is speaking | general; no citation needed, or a survey of speech-to-speech translation if one is at hand |
| 2 | background | what accent conversion is; where it is used: translation cascades, dubbing, pronunciation teaching | definition above |
| 3 | the same, in detail, with citations | trained systems convert or normalise accent with discrete tokens and generative decoders; they need a trained model per setting | Bai et al. 2025 †; Bai et al. 2026 † |
| 4 | current focus of the field | an alternative that needs no training: edit the frames of a frozen self-supervised encoder and vocode the result | WavLM (Chen et al. 2022) †; kNN-VC (Baas et al. 2023; we know its code, not yet its paper) |
| 5 | extension | why this is attractive: no training, any target for which some reference speech exists, the same frozen models for voice and for accent | as above |

## Move 2. The research map, by approach (paragraphs 2 and 3)

| Approach | What to report | Source |
|---|---|---|
| retrieval | each frame is replaced by an average of its nearest neighbours among reference frames; proposed for voice conversion | Baas et al. 2023 |
| transport maps | a Gaussian transport map between source and reference frames, for voice | Lobashev et al. 2025 † |
| local mean shifts | shifts estimated within states of a mixture and applied with posterior weights, for voice | Qu et al. 2026 (StateVC) † |
| accent subspace editing: **the key study** | frames are moved inside a subspace predictive of accent and fused with retrieved frames of the target accent; same encoder, vocoder and corpus as ours | Qu et al. 2026 (PACE) † |
| global directions | accent adjusted by adding one direction in an embedding or activation space | Sun et al. 2026 †; Yang and Hansen 2026 †; Ostrovskii et al. 2026 (our own) |
| where accent is encoded | accent-specific phoneme structure in middle layers of an accent identifier; phoneme-aligned evidence helps accent identification on unseen speakers; speaker and phone variance nearly orthogonal in predictive-coding models | Yang et al. 2023 †; Qu et al. 2026 (PAID) †; Liu et al. 2023 † |

Reporting verbs: these are reports of what was built and measured, so
neutral verbs fit (proposed, reported, observed, showed). "Proved" is wrong
for empirical work; Liu et al. *found* near-orthogonality in two model
families, they did not prove it, and not for WavLM.

## Move 3. The gap, the problem, the hypothesis (paragraph 4)

| # | Function | Content | Strength of claim |
|---|---|---|---|
| 8a | the gap, from the key study | in PACE's results, stronger accent evidence comes with lower speaker similarity; its authors leave open whether the method or the representation causes this | state as their report; check the wording in the paper † |
| 8b | the gap, measurement | how much of a frozen representation is taken by accent, phone by phone, has not been quantified; nor how many speakers are needed to estimate it | "to our knowledge" |
| 8c | the gap, evaluation | accent is usually scored by a classifier trained on the corpus that also supplies the reference speech; whether such scores respond to the accent or to the reference voices is not established | hedge: may, is not established |
| — | problem | change the accent and keep the speaker, with a few speakers per accent and no training | |
| — | hypothesis | accent is a property of how each phone is realised relative to the speaker's own average: an accent-by-phone interaction, not a displacement of the whole utterance | a hypothesis; say so |
| — | consequence to test | if so, a per-phone translation of speaker-centred frames should change the accent and leave the speaker-specific part of a frame untouched, whereas retrieval replaces that part with the reference speakers' | "should", "is expected to" |

Research questions, to state explicitly (the requirements ask for them):

1. What share of the variance of frames belongs to an accent-by-phone
   component, compared with a placebo in which accent labels are shuffled?
2. How many speakers per accent does a per-phone direction need, compared
   with a single global direction?
3. Does a per-phone translation move accent evidence on unseen speakers and
   preserve speaker similarity better than retrieval-based editing?

## Move 4. The present paper (paragraphs 5 and 6)

| # | Function | Content |
|---|---|---|
| 9 | purpose | to test the hypothesis and to build a training-free accent editor on it |
| — | objectives | (i) decompose frames into phone, speaker, accent-by-phone and speaker-by-phone terms and measure each; (ii) derive how the error of an accent direction depends on the number of speakers; (iii) compare the per-phone translation with retrieval-based baselines and a placebo on held-out speakers, with a listening test |
| 10 | method, one or two sentences | L2-ARCTIC, 24 speakers of six first languages; frozen WavLM-Large and HiFi-GAN; speakers held out from every statistic; accent scored against speakers no method has seen |
| 11 | main result | **cannot be written yet: nothing has been measured.** Leave one marked sentence to be written after the test run. Do not write an expected result as if it were found |
| — | overview of sections | one sentence: method, experimental setup, results, discussion |

## Language notes for this section

- **Tense.** The field in general: present perfect (has been studied, have
  been proposed). One study's finding: past (reported, observed). What this
  paper does: present (this paper examines). The hypothesis: present with a
  hedge.
- **Hedging.** Everything in Move 3 beyond what a cited paper states is our
  reading: may, appears, is not established, to our knowledge. The
  hypothesis is not yet a finding anywhere in this section.
- **Signposting.** Grouping by approach means each group opens by naming
  the approach; contrast is needed once, at the start of Move 3.
- **Openings.** Watch for repeated "This is", "It is", "There is/are".
- **Terms.** One term per concept, as in the table above.
- **Citations.** Numbered, in the order of first mention, as in the paper.
  Identifiers and venues are in `../../REFERENCES.md`, where several are
  still marked as written from memory: check them before use.
