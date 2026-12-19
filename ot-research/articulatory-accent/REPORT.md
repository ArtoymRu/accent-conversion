# SPARC feasibility on accented English

**NO-GO at identity reconstruction.** The released English SPARC model ran on CPU and responded to a local edit. Before any accent swap, recognition and speaker similarity deteriorated and the two validated non-native accent comparisons lost their average preference for the original group. We stopped at the [precommitted gate](PLAN.md) from commit `f0d5657`. No human listening scores were collected. The result concerns this checkpoint, speech panel and decision rule.

[Download the offline gallery](listening.html) · [Listening instructions](README.md) · [Numerical gate](tables/gate.csv) · [Per-speaker data](tables/reconstruction.csv) · [Transcripts](tables/scores.csv)

## What ran

We used the public English checkpoint with full CREPE and the frozen WavLM inversion model. A pilot reconstructed one voice per group. We then completed the specified ten-speaker Speech Accent Archive panel and two separate L2-ARCTIC controls. Each person contributed one test sentence. Archive speakers read the same 20 words. The 20 gallery views reuse recordings. They do not increase the experimental sample size. There was no optimization, model training or second iteration.

| Domain and speaker count | WER | Enrollment cosine | Predicted UTMOS | Duration (s) | Voiced F0 (Hz) |
|---|---:|---:|---:|---:|---:|
| SAA, 10 | 5 → 17% | .782 → .358 | 3.49 → 3.69 | 7.25 → 7.23 | 150.9 → 147.2 |
| L2-ARCTIC, 2 | 3.85 → 11.54% | .858 → .513 | 4.00 → 3.87 | 3.94 → 3.92 | 193.5 → 193.2 |

Entries are speaker means for original → identity. Pitch is each clip’s median voiced Praat estimate. Whisper base.en made 10 word edits before and 34 after synthesis across 200 archive reference words. WER increased for nine voices and was unchanged for one. The absolute error ceiling of 30% passed, but the increase exceeded the permitted 10 percentage points. Predicted quality passed the one-point loss limit. A higher model-predicted score does not guarantee better listening quality.

**Voice evidence was mixed.** All ten archive cosines fell below the .50 gate on reconstruction. They used a separate passage from the same recording session. L2 used five independent enrollment recordings per voice. In an exploratory [closed-set check](tables/retrieval.csv) every original and reconstruction ranked its own enrollment first among ten archive candidates, although the smallest reconstruction advantage over another reader was only .024. The ranking is relative to this small set and does not establish a convincing voice match.

![Paired scores and round-trip correlations for every speaker](reconstruction.png)

## Accent check and listening guide

Each L1 prototype averages normalized CommonAccent embeddings from four other readers of a different passage. The signed margin is cosine to the reader’s own prototype minus cosine to the alternative. Both natural readers of both groups had to prefer their own group. English–Russian, English–French and Russian–Spanish failed that check, so we withhold reconstructed margins for those contrasts.

| Validated contrast | Group, two readers each | Original | Identity | Individual positive margins after |
|---|---|---:|---:|---:|
| English / Hindi | English | +.289 | +.298 | 2/2 |
| English / Hindi | Hindi | +.337 | −.100 | 0/2 |
| English / Spanish | English | +.142 | +.152 | 2/2 |
| English / Spanish | Spanish | +.047 | −.004 | 1/2 |

The [Spanish result](tables/validation.csv) is close to zero and differs by speaker. Both Hindi readers crossed zero. The English rows reuse the same two voices. Group sizes are too small for population claims. Synthesized speech could shift the accent encoder through changes in timbre, recording quality or pronunciation. These readouts give a reason to stop, without establishing an audible change of accent.

In **Hindi / English**, select **hindi6**. Whisper originally returned “she can scoop these things into 3 red bags and we will go meet her wednesday at the train station”. After synthesis it returned “she gets cool with these things into 3 red bags and really go meet her wednesday at the train station”. Listen to “can scoop” and compare with **hindi3**, where the errors occur later. For a contrast try **french12**. Its transcript remained correct while voice cosine fell from .772 to .245. These are normalized machine transcripts. The gallery’s canonical phone labels come from alignment and may disagree with actual pronunciation.

## What the channel preserved

All 12 saved reconstructions were finite, with no samples at or above .999 absolute amplitude. Peak amplitude was .419. Hooks verified every dynamic input, speaker vector and F0 rescaling. In the [first pilot](logs/pilot.log), replacing frames 158–167 of the 12 coordinates with the preceding ten frames produced a local RMS waveform difference of .00504, with zero difference in the distant comparison windows. The 64-dimensional vector, pitch and loudness were identical. This transient control was discarded. It demonstrates editability without establishing phonetic or perceptual specificity.

[Re-encoding](tables/recode.csv) with the same frozen inversion model gave mean per-coordinate correlations of .944 on SAA and .958 on L2, with RMSE .387 and .330 in template units. We compared corresponding frames and cropped the last input frame lost to feature extraction. High correlations coexist with substantial word and voice errors. These are estimates from a shared encoder and give no independent evidence of measured tongue movement or accent preservation.

On this two-thread CPU, mean archive encoding took 86.0 s and decoding 8.7 s per clip. The mean of per-clip runtime divided by duration was 12.86. L2 averaged 33.4 s and 3.4 s, or 9.32 times duration. Measured elapsed times include some competing evaluation workloads and exclude model loading. [Architecture](ARCHITECTURE.md) details the controllable channels. [Data notes](DATA.md) cover partitions and licenses.

## Decisions

| Question | Decision | Scope |
|---|---|---|
| A. Reconstruction feasibility | **NO-GO** | Technically executable, insufficient for the requested baseline under the locked tests. |
| B. Voice and articulation separation | **NOT TESTED** | Input control was verified. No cross-speaker decoding ran. |
| C. Continuous accent control | **NOT TESTED** | No interpolation, timing or prosody trials. |
| D. Generalizable transformation | **NOT TESTED** | No training-speaker delta or held-content test. |
| E. Potential scientific novelty | **INCONCLUSIVE** | Prior work covers movement interpolation, same-text conversion and graded codec editing. The specific transferable articulatory hypothesis remains unverified. See [literature review](LITERATURE.md). |

The 80–150 clip target depended on feasibility. The [ledger](tables/audio.csv) contains 12 saved syntheses. The [18 directions](tables/directions.csv) are planned comparisons only. The gallery includes both natural readers and their available reconstructions. No oracle, interpolation or generalization results are implied.
