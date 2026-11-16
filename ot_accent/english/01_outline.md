---
title: "Research Paper Outline"
author: "Artem Ostrovskii, ITMO University"
date: "Article type: original research. Intended venue: Interspeech 2027."
linestretch: 1.15
---

I.  **Research Title**

    **Accent Is a Conditional: Speaker-Preserving Accent Editing in Frozen
    Speech Representations**

II. **(Abstract: omitted at this stage)**

III. **Introduction**

     i.  What is accent conversion, and where is it needed: speech-to-speech
         translation, dubbing, language learning?
     ii. What are frozen self-supervised speech representations, and how is
         speech edited in them without training a new model?
     iii. What editing methods are available: nearest-neighbour retrieval,
         transport maps, local mean shifts, accent-subspace editing?
     iv. The observed trade-off: the stronger the accent evidence, the lower
         the similarity to the original speaker.
     v.  Shortcomings of existing methods: a single global accent direction;
         retrieval that brings the reference speakers' voices with the accent;
         accent measured on the speakers the method was fitted on.
     vi. Problem statement: change the accent and keep the speaker, with a few
         speakers per accent and no training.
     vii. Hypothesis: accent is a property of how each phone is realised
         relative to the speaker's own average, an accent-by-phone interaction,
         and not a displacement of the whole utterance.
     viii. Purpose and objectives of the work.

IV. **Body**

    a.  Materials and Methods

        **Description of the editing technique:**

        i.  Data: L2-ARCTIC, 24 speakers of six first languages; speakers
            held out from all statistics; development and test folds.
        ii. Frozen models: WavLM-Large (layer 6) as the encoder, a HiFi-GAN
            vocoder; nothing is trained.
        iii. Model of a frame: phone, speaker, accent-by-phone and
            speaker-by-phone terms,
            $x=\mu_c+u_s+v_{a(s),c}+w_{s,c}+\varepsilon$.
        iv. Estimation of a global and of a per-phone accent direction from
            $S$ speakers; why their errors decrease as $2/S$ times different
            variances.
        v.  The editor: a per-phone translation of speaker-centred frames.
            Baselines: nearest-neighbour retrieval and a reimplementation of
            the closest published method. A placebo map with no accent
            difference.
        vi. Evaluation: accent measured against unseen speakers of the target
            accent; speaker similarity; intelligibility; intervals over
            speakers; a listening test.

    b.  Results

        i.  Share of each term in the variance of frames, by layer, against a
            placebo with shuffled accent labels.
        ii. Error of the two directions as a function of the number of
            speakers, measured and predicted.
        iii. Editing on held-out speakers: accent evidence against speaker
            similarity for every method.
        iv. Controls: conversion within one accent; ablations.
        v.  Listening test: perceived accent, speaker similarity, quality.

    c.  Discussion

        i.  Why retrieval pays for accent with speaker identity.
        ii. What a shift of phone means cannot change: timing, transitions,
            intonation.
        iii. Limitations: four speakers per accent, read speech, a
            reimplemented baseline, an accent measure that lives in the
            edited space.
        iv. Use of the editor inside a staged speech-to-speech translation
            pipeline.

    d.  Conclusion

        i.  A brief summary of the findings, including those that did not
            confirm the hypothesis.
        ii. Potential applications and further work.

    e.  (Acknowledgements)

    f.  (Declaration of Competing Interests)

V.  **(References)**
