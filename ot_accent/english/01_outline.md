---
title: "Research Paper Outline"
author: "Artem Ostrovskii, ITMO University"
date: "Article type: original research. Intended venue: Interspeech 2027."
linestretch: 1.15
---

<!--
Drafted by Claude on 16 Nov 2026 at Artem's request. Restructured by Claude on 18 Nov
2026 at his request: one part per section of the article (the order of the course and of
the files in this folder), no formula, protocol amendments A1-A8 of 17 Nov included.
Parts and files: III -> 02_introduction.md, IV -> 03_literature_review.md,
V -> 04_methods.md, VI -> 05_results.md, VII -> 06_discussion.md (not written),
II -> 07_abstract.md (not written).
-->

I.  **Research Title**

    **Accent Is a Conditional: Speaker-Preserving Accent Editing in Frozen
    Speech Representations**

II. **(Abstract: omitted at this stage)**

III. **Introduction**

     i.  What is accent conversion, and where is it needed: speech-to-speech
         translation, dubbing, language learning?
     ii. What are frozen self-supervised speech representations, and how is
         speech edited in them without training a new model?
     iii. The observed trade-off: the higher the accent score, the lower the
         similarity to the original speaker.
     iv. Problem statement: in English speech, keep, add or remove a speaker's
         accent, change it into another, or make it stronger or weaker, while
         keeping the voice, with a few speakers per accent and no training.
     v.  Hypothesis: accent is a property of how each phone is realised
         relative to the speaker's own average, an accent-by-phone interaction,
         and not a displacement of the whole utterance.
     vi. Purpose and objectives of the work.

IV. **Related Work**

     i.  Trained accent conversion: dedicated generative models that need
         training data and compute.
     ii. Editing frozen representations without training: nearest-neighbour
         retrieval, transport maps, local mean shifts.
     iii. Editing accent: accent subspaces and steering vectors; the closest
         published method.
     iv. Where accent is encoded: evidence that accent is organised by phone.
     v.  Research gap: a single global accent direction; retrieval that brings
         the reference speakers' voices with the accent; accent measured on the
         speakers the method was fitted on.

V.  **Materials and Methods**

     i.  Model of a frame: a sum of phone, speaker, accent-by-phone and
         speaker-by-phone terms.
     ii. Estimation of a global and of a per-phone accent direction from a few
         speakers; why both errors fall as $2/S$, but with different variances.
     iii. The editor: a per-phone translation of speaker-centred frames, with
         one strength parameter.
     iv. Data: L2-ARCTIC (six first languages) and four native speakers from
         CMU ARCTIC, 28 speakers in all, aligned with one forced aligner;
         speakers held out from all statistics; development and test folds.
     v.  Frozen models: WavLM-Large (layer 6) as the encoder, a HiFi-GAN
         vocoder; nothing is trained.
     vi. Systems compared: the editor; nearest-neighbour retrieval; a
         reimplementation of the closest published method; a placebo map with
         no accent difference, matched in the size of the edit.
     vii. Evaluation: accent measured against unseen speakers of the target
         accent, with a phone recogniser independent of the edited model;
         speaker similarity; intelligibility; intervals over speakers; a
         listening test.

VI. **Results**

     i.  Share of each term in the variance of frames, by layer, against a
         placebo with shuffled accent labels.
     ii. Error of the two directions as a function of the number of speakers,
         measured and predicted.
     iii. Editing speech of held-out speakers, for three kinds of pairs: change
         one accent into another, add an accent to native speech, remove it.
     iv. Strength of a speaker's own accent as a function of the strength
         parameter, in both directions.
     v.  Controls: conversion within one accent; fewer reference speakers; a
         check that native versus non-native differences are not differences
         of recording studio.
     vi. Listening test: perceived accent, speaker similarity, quality.

VII. **Discussion**

     i.  Why retrieval pays for accent with speaker identity.
     ii. What a shift of phone means cannot change: timing, transitions,
         intonation.
     iii. Limitations: four speakers per accent, read speech, native and
         non-native speakers recorded in different studios, a reimplemented
         baseline.
     iv. Use of the editor inside a staged speech-to-speech translation
         pipeline.

VIII. **Conclusion**

      i.  A brief summary of the findings, including those that did not
          confirm the hypothesis.
      ii. Potential applications and further work.

IX. **(Acknowledgements; Declaration of Competing Interests)**

X.  **(References)**
