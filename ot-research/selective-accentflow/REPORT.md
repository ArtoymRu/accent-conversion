# AccentFlow 2.0 • selective phoneme transfer

**INCONCLUSIVE.** Selective editing concentrated the acoustic change on
chosen phones and reduced speaker-centre drift. The experiment did not
establish better voice preservation and naturalness at equal accent strength.
Only Spanish → Hindi gave enough shared accent gain for that comparison,
and it missed the voice and quality thresholds.

**[Download the offline listening room](listening.html)** and open the file
locally. Try the two US English voices with the same sentence and alternate
between the two Spanish, Russian or French references. Use Blind before
viewing metrics. [Listening and replay guide](README.md) · [All results](tables/summary.csv)
· [Comparisons](tables/comparisons.csv) · [Execution logs](logs/)

## Evidence and scope

**What ran.** Two separate recording domains, five distinct source voices,
15 direction–voice–sentence combinations, four methods at 25%, 50%, 75%
and 100% plus identity. The two US English identities are shared across
three targets. That gives 255 condition rows, 251 unique resyntheses
and 17 originals. All are in the gallery. Repeated conditions and pooled
frames add no speakers. There was no training, transport solver or tuning.

* **L2-ARCTIC.** Hindi and Chinese → Spanish, plus Spanish → Hindi.
  Three training voices and one unseen woman per L1, each test voice on
  three common, fit-disjoint sentences. Forced tiers had 98.4% matched
  midpoint agreement within 40 ms against related manual corrections.
  Five prompts failed the alignment screen. Thirty-seven phones remained
  supported. The [eight-clip Spanish pilot](tables/pilot.csv) passed
  with 7/72 identity vs 6/72 original word errors, .916 same-recording
  speaker cosine and local waveform responses on every clip.
* **Speech Accent Archive.** US English → Spanish, Russian and French.
  Four training and two held voices per L1, balanced by sex. No cross-domain
  pooling. Distinct parts of the common passage supply calibration or
  enrollment, fitting and final-sentence evaluation. Only one sentence
  per voice, with channel shared between enrollment and test. We
  force-aligned a fixed pronunciation with frozen phone CTC. Median
  greedy phone error was 25.7%. The final segment had at least 69%
  anchor agreement with the model's own frame predictions, a consistency
  check with no independent boundary validation. Thirty-three phones
  were supported. The [training-voice pilot](logs/SAA_render.log) passed
  level and duration checks and changed the waveform.
* The [partition and access record](DATA.md) gives exact IDs, license
  notices, exclusions and caveats. No listener evaluations were collected.

## A · Which shifts reproduce across speakers?

**Partly.** Selected phones reproduced better than the rest in all five
training contrasts. That ordering held on new voices for Hindi–Spanish
and English toward Spanish or Russian. It reversed for Chinese–Spanish
and English–French.

For each training voice subtract its separate calibration mean in frozen
WavLM-Large layer 6. For each canonical phone take the difference of the
two groups' equal-speaker means. Rank by the minimum cosine after omitting
one training voice at a time, floored at zero, multiplied by shift length
over pooled within-group speaker RMS. Select the top third (13 L2 or 11
archive phones). These rankings use training speech only. Reversing Hindi
and Spanish negates the same shifts.

Training leave-one-out agreement is optimistic because the means share
speakers. We also compared disjoint, sex-matched speaker contrasts. As a
secondary diagnostic, we compared the training shifts with **unseen real
voices** centered on enrollment, requiring three frames in each held
speaker. This check was added after the plan and never affected the maps,
selection or decision. The table shows mean cosines over phones, selected
/ remaining supported. The last column counts selected phones with positive
held cosine among those measured. These are descriptive counts.

| Contrast | Min leave-one-out | Disjoint training pairs | Unseen voices | Positive |
|---|---:|---:|---:|---:|
| Hindi → Spanish | .949 / .906 | .454 / .189 | .300 / .174 | 11/11 |
| Chinese → Spanish | .914 / .837 | .252 / .012 | .038 / .085 | 6/9 |
| English → Spanish | .950 / .921 | .222 / .083 | .203 / .120 | 9/9 |
| English → Russian | .928 / .878 | .090 / −.020 | .195 / .067 | 8/8 |
| English → French | .934 / .889 | .159 / .034 | .058 / .075 | 6/9 |

![Training pair agreement and validation on unseen voices](figures/stability.png)

## B · Voice and quality at comparable accent evidence

Every edit adds a training shift to each eligible 20 ms frame before
frozen kNN-VC HiFi-GAN decoding. The source offset cancels algebraically
when restored after translation. Global uses one shift averaged over
phones. Phoneme uses all supported shifts. Selective uses the binary
mask. Matched rescales all phone shifts to the selective edit's exact
Frobenius norm on each input. All methods leave silence and unsupported
phones unchanged.

CommonAccent margin is target minus source cosine to equal-speaker training
prototypes. The [screen](tables/screen.csv) requires correct mean signs on
real source and target recordings and source preference after identity.
Voice is VoxCeleb ECAPA cosine to separate enrollment, quality is predicted
UTMOS, and WER is total Whisper base.en edits divided by reference words.
A small gain on the classifier can reflect timbre, recording channel or
degradation. No metric provides a perceptual accent rating.

We [fixed the criteria](PLAN.md) at `9ca89fe` before the grid. Compare
first crossings at half the smaller peak positive margin gain, requiring
≥.01 at the crossing. Use linear interpolation of means, never extrapolate.
A win needs ≥.01 more voice cosine and ≥.05 more predicted MOS with ≤3
percentage points added WER, and at least the matched control's accent gain
at the selective strength. Require a majority of informative directions
within voice and a majority of informative voices, including two winning
voices and a Spanish win. Less than two informative voices or no informative
Spanish comparison leaves the decision inconclusive.

### What the comparison supported

* **Toward Spanish**, no voice reached the .01 shared crossing.
  The largest was .0042. On english10, full selective held voice cosine
  at .741 versus .726 for all phones, yet the margin gain fell from
  +.031 to −.002. The magnitude-matched alternative kept .747 cosine
  with +.023 gain. On english7, selective gained .008 versus −.010
  for all phones. These cases point in different directions.
* **Toward Russian**, the largest shared crossing was .0071. Only one
  of two real targets favored Russian. Their mean +.015 barely passed.
  **French** failed the natural-target screen (mean −.055), so both
  French rows are descriptive only.
* **Spanish → Hindi** reached +.0331 at interpolated strengths .720
  selective and .681 all-phone. Selective gained .0026 cosine, lost .132
  predicted MOS and reduced WER by 1.90 points. It beat the scaled control
  by .013 margin at the same nominal strength. At matched margin against
  that control (+.0134), selective lost .0096 cosine and .088 MOS.
  Interpolations are estimates between measured clips.

### Full strength by source voice

Margin gain is relative to identity. The delta columns compare
selective with all-phone editing at **equal nominal strength**. Positive
voice and MOS favor selective. WER is shown for selective. See
[the full table](tables/summary.csv) for identity and every strength.

| Voice → target | Global gain | All-phone | Selective | Matched | Δ voice | Δ MOS | WER | Δ WER points |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SVBI → Spanish | -0.026 | +0.003 | -0.023 | -0.015 | +0.031 | +0.019 | 10.5% | +0.0 |
| NCC → Spanish | +0.001 | +0.015 | +0.008 | +0.007 | +0.018 | +0.009 | 5.3% | +2.6 |
| NJS → Hindi | +0.019 | +0.067 | +0.066 | +0.027 | +0.017 | +0.135 | 5.3% | +0.0 |
| english10 → Spanish | -0.008 | +0.031 | -0.002 | +0.023 | +0.014 | +0.205 | 10.0% | +0.0 |
| english7 → Spanish | -0.005 | -0.010 | +0.008 | +0.001 | +0.013 | +0.237 | 5.0% | +0.0 |
| english10 → Russian | +0.012 | +0.011 | -0.004 | +0.012 | +0.011 | +0.091 | 10.0% | +0.0 |
| english7 → Russian | +0.009 | +0.034 | +0.014 | +0.020 | +0.046 | +0.129 | 5.0% | +0.0 |
| english10 → French | +0.007 | +0.025 | +0.019 | +0.028 | +0.005 | +0.120 | 10.0% | +0.0 |
| english7 → French | +0.020 | +0.015 | -0.006 | +0.016 | -0.004 | +0.044 | 5.0% | +0.0 |

![Trajectories by direction and source](figures/tradeoffs.png)

At full strength, selective preserved more speaker cosine in eight of nine
cells and had higher predicted quality in all nine versus all-phone edits.
The selective step was also smaller. Compared with the scaled control,
selective scored higher on both measures in only one cell (NCC → Spanish).
This is why the fixed-strength pattern alone cannot establish B.

**WER audit.** Across 268 transcripts, none reached 50% WER or contained
an immediately repeated trigram. The L2 maximum was 25% on SVBI a0097,
including full selective. Whisper rendered “these robes in the bow” as
“those ropes in the ball.” The archive maximum was 20% on the unedited
russian5 target, including “go mad for her” for “go meet her.” These were
substitutions and insertions without runaway repetition. See [L2](tables/L2_scores.csv)
and [SAA](tables/SAA_scores.csv) for all normalized ASR hypotheses.

## C · What changed locally, and can listeners recognize it?

At full strength selective edits had speech-frame RMS displacement
11.08–17.95 in WavLM units, equal to the scaled control within numerical
precision. The norm of the mean shift was lower for selective in all
nine voice–direction cells (2.57–5.71 vs 3.61–7.18). See the [L2](tables/L2_grid.csv)
and [archive](tables/SAA_grid.csv) per-clip geometry, including mean step.

We measured RMS change from identity in 20 log-power mel bands at fixed
phone intervals, removing mean log power per frame. Averaged over
phone–sentence observations within each voice and direction, full selective
changed selected phones by 1.84–2.64 dB and other supported phones by
.27–.57 dB. The latter can change through the vocoder's temporal context.
The selected phones' mean spectral distance to the same-text real target
fell in eight of nine cells, with the largest reduction for SVBI (.52 dB).
It increased .07 dB for NCC. [L2](tables/L2_phones.csv) and
[archive](tables/SAA_phones.csv) tables include every phone and strength.

![Local spectral changes](figures/spectra.png)

**Perceptual recognition remains unresolved.** The local measurements
also capture timbre and artifacts. Canonical phones mark intended content,
CTC predictions support timing, and Whisper hypotheses measure recognition.
None identifies the realized accent. The gallery is ready for human
judgments. Its 268 files were [decoded and checked](logs/verify.log).
The [browser test](logs/browser.log) used the HTML bytes in an offline
Chromium context because local file navigation is blocked on this machine.
