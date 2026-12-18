# Phoneme-conditioned transport in temporal speech features

**A. Phoneme conditioning — NO-GO.** Conditioning changed vowel acoustics in both directions. Neither map family improved the accent–speaker trade-off in both directions under the [rules frozen before synthesis](PLAN.md) at `4ac27c9`.

**B. Higher-order entropic OT — NO-GO.** Within phones, OT lost substantial voice similarity and intelligibility relative to centroid displacement at full strength. It failed to beat both controls.

**C. Shrinkage was a partial explanation.** Scalar shrinkage reproduced much of the variance loss and the direction-dependent accent scores. It missed the preset margin tolerance in both directions. These data establish neither equivalence nor a practical OT advantage.

[Matched listening examples](listening.html) · [All strengths and originals](tables/summary.csv) · [Paired comparisons](tables/comparisons.csv) · [Replay and licenses](README.md) · [Logs](logs/)

Download the HTML and open locally for both original voices and all 11 resyntheses of the same first sentence. The clips retain their measured levels.

## What ran

At `a885f7c` the [pooled HuBERT](../results/OT_REPORT.md), [variance](../results/VARIANCE_PRESERVATION_REPORT.md) and [XTTS speaker-vector](../xtts-validation/XTTS_VALIDATION_REPORT.md) studies had results. The [temporal journal](../../ot_accent/JOURNAL.md) described a larger planned study. Its channel checks, nearest-neighbour code and separate PACE implementation supplied no completed factorial comparison. This isolated CPU experiment reused the channel and verified evaluation assets. No previous numerical results, tuning or model training entered this run.

* **Panel.** L2-ARCTIC English speech, Hindi → Chinese (SVBI) and Chinese → Hindi (NCC). ASI, RRBI, TNI and BWC, LXC, TXHC provided 21 fit and seven separate calibration prompts each. The two unseen speakers had five enrollment and eight common test prompts each, with 86 test words per voice. Prompt blocks were disjoint across roles.
* **Alignment.** We checked [226 forced TextGrids](tables/alignment.csv) against durations, words and manual canonical corrections. Among sequence-matched phones, 98.55% of midpoints agreed within 40 ms. Corrections share the original alignment. Four prompts failed the word or timing screen and were removed before fitting. [37 phones](tables/coverage.csv) had ≥6 frames for every training speaker. All methods copied silence, OY and ZH unchanged. 2,557 of 2,591 test speech frames were eligible.
* **Feasibility passed.** On eight separate ASI/BWC clips Whisper WER went from 10/72 to 7/72 and mean same-clip speaker cosine was .907. A three-frame substitution changed every local waveform (minimum RMS difference .00765, distant difference zero). This confirms signal transmission. [All 176 test resyntheses](logs/verification.log) passed waveform and length checks without clipping.
* **Maps.** We edited raw 1,024-dimensional WavLM-Large layer 6 frames at 20 ms intervals and decoded with the plain kNN-VC HiFi-GAN at 16 kHz. Each map used the same [1,767 frames per group](tables/bank.csv), balanced across speakers within phone. We subtracted each speaker's calibration or enrollment speech mean and restored the source offset before decoding. Using separate calibration avoids forcing global displacement to zero.
* **Fit.** Globally or within a canonical phone, translate by the training mean difference or average training targets with weights proportional to the fitted target Sinkhorn scaling times exp(−squared distance / ε). Uniform marginals, ε = 4,353.73 (one quarter of median pooled cross-cost), [residuals](tables/solvers.csv) below 10⁻¹⁰. The control scaled deviations around the translated phone mean to match the training OT trace. We interpolated from shared identity at λ = .5 and 1.

## Audio results

The independent CommonAccent margin is target minus source cosine to group prototypes from 63 fitting recordings each. [Real speech](tables/screens.csv) passed the 70% screen with 8/8 and 7/8 correct. Both identity means favored the source. Voice is VoxCeleb ECAPA cosine to independent enrollment. WER uses greedy Whisper base.en, quality uses UTMOS22 strong. Phone distance is defined below. Insertion errors can push WER above 100% (172 edits for 86 words on SVBI global OT, including [repeated text](tables/scores.csv)).

| Source | Endpoint (λ = 1 or identity) | Margin ↑ | Voice ↑ | WER ↓ | Quality ↑ | Phone distance ↓ |
|---|---|---:|---:|---:|---:|---:|
| SVBI | Identity | -0.333 | 0.770 | 4.7% | 3.33 | 0.248 |
| SVBI | Global centroid | -0.356 | 0.759 | 5.8% | 3.41 | 0.249 |
| SVBI | Global OT | 0.001 | 0.098 | 200.0% | 1.26 | 0.502 |
| SVBI | Phone centroid | -0.323 | 0.736 | 5.8% | 3.02 | 0.203 |
| SVBI | Phone OT | 0.131 | 0.126 | 22.1% | 1.77 | 0.226 |
| SVBI | Phone shrinkage | 0.102 | 0.179 | 24.4% | 1.76 | 0.275 |
| NCC | Identity | -0.071 | 0.752 | 5.8% | 3.72 | 0.232 |
| NCC | Global centroid | -0.075 | 0.753 | 7.0% | 3.66 | 0.201 |
| NCC | Global OT | -0.075 | 0.285 | 90.7% | 1.25 | 0.516 |
| NCC | Phone centroid | -0.022 | 0.721 | 5.8% | 3.35 | 0.220 |
| NCC | Phone OT | -0.092 | 0.435 | 58.1% | 1.55 | 0.309 |
| NCC | Phone shrinkage | -0.118 | 0.471 | 17.4% | 1.53 | 0.315 |

![Speaker and accent trade-offs at both strengths](figures/01_tradeoff.png)

### Decision checks

We matched the first crossing of half the smaller peak margin gain over identity if that gain at the crossing was ≥.02. A win required ≥.02 more speaker cosine. Otherwise we required ≥.02 more margin at full strength with ≤.02 cosine loss. Both tests allowed ≤3 percentage points more WER and ≤.15 quality loss and required lower phone distance than both comparator and identity. Matches interpolate means between measured points. Severe degradation between strengths makes those estimates uncertain.

* **A.** Global centroid had no positive gain in either direction. Full phone centroid improved margin over global by .033 and .053, but lost .022 and .033 cosine and .39 and .31 quality. For OT, SVBI passed at a shared gain of .167 (λ .581 vs .640, +.075 cosine). NCC lacked positive shared support and phone OT lost .017 margin at full strength.
* **B.** Phone OT and phone centroid shared only a tiny matched gain of .0049 on SVBI and none on NCC. At full strength OT lost .611 and .286 cosine and added 16.3 and 52.3 WER points. Phone distance increased in both directions.
* **C.** At the only informative match against shrinkage (SVBI, gain .218), OT had .012 lower cosine. At full strength shrinkage preserved .053 and .036 more cosine but trailed OT by .030 and .026 margin, beyond the .02 allowance. OT had lower phone distance than shrinkage in both directions, yet on NCC it made 50 word errors versus 15.

## Local evidence and contraction

Canonical AH, IH, N and T were chosen by coverage before synthesis (≥16 tokens each per voice lasting ≥40 ms). We aligned greedy TIMIT XLS-R phone predictions to the canonical sequence, counting deletions and excluding insertions. Phone distance averages the four total variation distances to the opposite real speaker's prediction distributions. These are recognizer outputs. Actual realizations have no human labels here.

At half strength phone centroid beat global centroid on this measure in both directions (.211 vs .249 and .185 vs .218), while SVBI's accent margin moved away from the target. At full strength the vowel predictions moved closer for both voices, but NCC's N worsened and T stayed unchanged. In a separate acoustic check, the gap to the real target's AH minus IH contrast in median midpoint log F1/F2 fell from .311 to .207 and .187 to .138 under full phone centroid. [Praat estimates](tables/local.csv) at the original boundaries remain sensitive to alignment, voice and vocoder artifacts.

![Per-phone distances](figures/03_phones.png)

Full strength [speech-frame geometry](tables/geometry.csv) below includes fallback frames. Each pair gives SVBI / NCC. Rank is the exponential of covariance spectral entropy. Displacement averages edit lengths. Drift measures the length of the mean edit after offset restoration.

| Method | Trace retained | Effective rank | Displacement | Centre drift |
|---|---:|---:|---:|---:|
| Identity | 100.00% / 100.00% | 130.34 / 127.76 | 0.00 / 0.00 | 0.00 / 0.00 |
| Global centroid | 100.00% / 100.04% | 130.36 / 127.72 | 7.36 / 7.34 | 7.36 / 7.34 |
| Global OT | 3.29% / 3.30% | 10.26 / 12.22 | 82.10 / 81.70 | 9.70 / 12.34 |
| Phone centroid | 105.16% / 103.97% | 128.61 / 130.71 | 26.63 / 26.27 | 7.43 / 7.45 |
| Phone OT | 25.18% / 26.10% | 15.75 / 16.95 | 78.52 / 78.67 | 9.73 / 11.44 |
| Phone shrinkage | 25.44% / 26.26% | 19.39 / 20.84 | 70.70 / 70.66 | 8.75 / 10.66 |

![Covariance contraction](figures/02_trace.png)

Phone OT preserved more between-phone structure than global OT, yet retained only 3.1% and 3.2% of within-phone variance. Full phone OT also reduced [RMS levels](tables/levels.csv) by 3.73 and 5.16 dB. Artifact, loudness and timbre changes can all influence the scores. With one held-out voice per direction, repeated sentences and no listener judgments, these decisions apply only to this bounded test. Perceptual accent conversion remains unverified.
