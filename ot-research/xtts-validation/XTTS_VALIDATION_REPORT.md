# XTTS speaker edits changed the accent score at a cost to voice similarity

Full centroid displacement moved the target score up on **9 of 10**
paired texts across the two speakers. Entropic OT erased more than
99% of the conditioning variance in each direction. Its extra movement
toward the target appeared for only one speaker, and its source-voice
similarity fell below centroid on **all ten** full-strength pairs.
Simple shrinkage recovered much of the same behavior.

The evidence concerns one decoder intervention, two voices and automated
scores. It does not establish that listeners would hear an accent change.
The [real-speech check](tables/real_check.csv) reached 28/28 for SVBI
and 24/28 for NCC on unseen prompts and speakers before we interpreted
synthetic scores. The check and its limitations are described below.

## What was tested

This independent implementation measures what the speaker route alone can
change. XTTS-v2 takes a unit 512-vector from its ResNet and a 32 × 1024
style prefix from a separate network. The prefix and synthesis text drive
GPT. Its output and the speaker vector drive the HiFi-GAN decoder. We
edited only the vector and checked its exact value at the input projection
and four upsampling projections. This keeps the upstream sequence and
duration fixed. Timbre can change even if pronunciation stays the same.
See the [implementation audit and frozen choices](AUDIT.md) committed at
`7de9502`. Earlier HuBERT and AccentFlow results supply no numerical baseline here.

We used L2-ARCTIC scripted speech. ASI, RRBI and TNI formed the Hindi
fit group and BWC, LXC and TXHC formed the Chinese fit group. SVBI and
NCC were held out completely. The two groups used the same 24 fitting
prompts, followed by disjoint blocks for conditioning, enrollment and
real-speech checks. Both directions used the same five new English texts.
Each text was paired with one fixed source recording and one seed.
We counted each shared identity once. One speaker per direction prevents
separating a group effect from an individual voice. Five prompts per
speaker are repeated measures, and conditioning and text vary together.

### Pilot and compute

All six [pilot clips](tables/pilot.csv) lasted 2.176–2.315 seconds,
with no samples at |amplitude| ≥ 0.999. At least 93% of 10 ms frames
exceeded RMS 0.005. The longest quiet run was 150 ms. Both controls
repeated bit for bit. Each edit changed the waveform while leaving GPT
states unchanged. Decoding the cached states reproduced all four edited
waveforms exactly. Whisper made zero errors on SVBI's three versions,
then one, one and two errors on NCC's seven-word sentence. These signal
and transcript checks cannot rule out audible artifacts.

The [benchmark](logs/pilot_check.log) gave 13.59 s per full synthesis
and 1.54 s per cached decode. Before implementing OT we budgeted 226 s
for remaining generation, 236 s for ASR and ten minutes for other
scoring and overhead. We retained all six pilot files. The two-CPU
machine ran real-speech scoring concurrently with part of the grid.

### Maps and alignment

Each training cloud has 72 vectors. In the original 512 coordinates let
μs and μt be the means and S and T the unbiased covariances. Interpolate
each endpoint F as (1 − λ)x + λF(x), with λ equal to 0, 0.5 or 1.

* **Identity** returns x. **Centroid** adds μt − μs.
* **Gaussian OT** returns μt + A(x − μs). Put P = S + rI and Q = T + rI.
  Use A = P⁻¹ᐟ²(P¹ᐟ² Q P¹ᐟ²)¹ᐟ²P⁻¹ᐟ². The shared ridge r = 0.03039
  is 5% of the average sample trace. The sample covariances have rank at
  most 71. This floor limits amplification in poorly observed directions.
* **Entropic OT** uses balanced uniform marginals, squared Euclidean cost
  and ε = 0.44630, one quarter of median training cross-cost. For unseen x
  the softmax of log vⱼ − ‖x − yⱼ‖²/ε weights the training targets yⱼ.
  Here v is the fitted target Sinkhorn scaling. The endpoint is their
  weighted average.
* **Shrinkage** returns μt + s(x − μs), where s is the square root of
  training barycentric trace divided by source trace, 0.1246 from Hindi
  and 0.1017 from Chinese. This uses one scalar from the barycentric fit.

The [fit checks](tables/fits.csv) give maximum marginal error below
3.3 × 10⁻¹¹ and regularized covariance residual below 3.1 × 10⁻¹⁶.
The display PCA uses only training rows. All alignment calculations
use full vectors. W₂ here compares Gaussian moments to the opposite
held-out speaker's 20 real conditioning vectors. For centered data
matrices D and E divided by √(n − 1), squared W₂ is the squared mean gap
plus both covariance traces minus twice the nuclear norm of D Eᵀ.
There is no scoring ridge. A lower value can reflect a closer mean or
a smaller covariance gap to one particular speaker.

![Conditioning geometry](figures/01_geometry.png)

### Spread and normalization

The encoder normalizes each reference before the map. The decoder does
not renormalize g. We preserved that behavior, including off-sphere edits.
Across all 18 clouds, float32 casting changed the trace by less than
5 × 10⁻¹⁰. [Path and injection statistics](tables/geometry.csv) cover all
20 clips per speaker. Only the first five were rendered. Their injection
digests link the projections to [waveform records](tables/audio.csv).
Effective rank is exp(entropy of normalized sample covariance eigenvalues),
with maximum 19 in these clouds. Displacement is mean Euclidean edit length.

| Source | Full endpoint | Mean norm | Trace | Rank | Displacement | Target W₂ |
|---|---|---:|---:|---:|---:|---:|
| SVBI | Identity | 1.000 | .23460 | 16.63 | 0 | 1.232 |
| | Centroid | 1.104 | .23460 | 16.63 | .763 | 1.252 |
| | Gaussian | 1.104 | .24333 | 16.50 | .772 | 1.269 |
| | Entropic | .630 | .00185 | 1.99 | 1.120 | .993 |
| | Shrinkage | .629 | .00364 | 16.63 | 1.040 | .977 |
| NCC | Identity | 1.000 | .30443 | 16.90 | 0 | 1.232 |
| | Centroid | 1.188 | .30443 | 16.90 | .763 | 1.252 |
| | Gaussian | 1.270 | .31285 | 16.82 | .836 | 1.318 |
| | Entropic | .650 | .00120 | 2.16 | 1.050 | .959 |
| | Shrinkage | .649 | .00315 | 16.90 | 1.003 | .952 |

![Trace and rank](figures/02_spread.png)

At half strength entropic OT retained 26.0% and 25.7% of trace,
with effective ranks still above 16.5. At full strength it retained
0.79% and 0.39%. Averaging training targets discards within-coupling
variation. Uniform scaling preserved rank and retained 1.55% and
1.03% of held-out trace. Matching the pooled training trace does
not guarantee matching within-speaker variance. The full-strength
W₂ advantage over translation was reproduced by shrinkage in both
directions. Both edits also reduced vector norms and moved the means,
so any audio differences cannot be attributed solely to contraction.

## Reading the audio scores

**Real-speech check first.** We used the frozen CommonAccent ECAPA
encoder because its pretraining task distinguishes accents *within
English*. Its original classes do not map directly to these L1s. We
normalized its 192-dimensional outputs, averaged them on each group's
72 fitting clips and normalized each mean. The difference in cosines
to target and source means gives a signed score. Positive favors the
target. There was no fine-tuning or classifier training.

On 28 separate real prompts for each unseen speaker, the true group
won **28/28 for SVBI** and **24/28 for NCC**, or **52/56 (92.9%)**
overall. Mean true-group margins were 0.390 and 0.098 respectively.
Both exceeded the 70% accuracy screen set before synthesis. The
[individual predictions](tables/real_check.csv) are repeated observations
of just two voices. This test cannot exclude speaker, channel or timbre
cues or establish calibration on synthetic speech. A change in cosine
contrast is not a perceptual accent rating.

**Other measures.** Greedy Whisper base.en and its English normalizer
give total word edits divided by total reference words per condition.
The [clip scores](tables/scores.csv) include normalized references and
hypotheses. Source similarity is the cosine to the normalized mean of
five disjoint unit enrollment embeddings from a separate VoxCeleb
ECAPA speaker encoder, independent of XTTS. The two evaluation encoders
share an architecture, so correlated errors are possible. UTMOS22 strong
estimates speech quality as a naturalness proxy. All three models receive
the saved PCM resampled to 16 kHz, as does the accent encoder. There
was no human listening panel.

### Results by speaker and direction

Each row represents five texts and 37 reference words. One word error
changes WER by 2.7 percentage points. Higher target margin favors the
intended group, higher speaker cosine favors source identity and higher
UTMOS predicts better quality. [Unrounded means](tables/summary.csv) and
[paired differences](tables/paired.csv) retain the two directions separately.

**SVBI · Hindi → Chinese**

| Method | λ | Target margin | Errors | WER | Speaker cosine | UTMOS |
|---|---:|---:|---:|---:|---:|---:|
| Identity | 0 | -0.0553 | 0 | 0.0% | 0.469 | 3.677 |
| Centroid | 0.5 | -0.0085 | 3 | 8.1% | 0.454 | 3.708 |
| Centroid | 1 | +0.0260 | 2 | 5.4% | 0.418 | 3.612 |
| Gaussian | 0.5 | -0.0235 | 3 | 8.1% | 0.435 | 3.665 |
| Gaussian | 1 | +0.0054 | 2 | 5.4% | 0.388 | 3.521 |
| Entropic | 0.5 | +0.0240 | 1 | 2.7% | 0.420 | 3.740 |
| Entropic | 1 | +0.1006 | 2 | 5.4% | 0.303 | 3.833 |
| Shrinkage | 0.5 | +0.0283 | 1 | 2.7% | 0.432 | 3.745 |
| Shrinkage | 1 | +0.0968 | 1 | 2.7% | 0.321 | 3.863 |

**NCC · Chinese → Hindi**

| Method | λ | Target margin | Errors | WER | Speaker cosine | UTMOS |
|---|---:|---:|---:|---:|---:|---:|
| Identity | 0 | -0.0514 | 1 | 2.7% | 0.625 | 3.788 |
| Centroid | 0.5 | -0.0325 | 1 | 2.7% | 0.618 | 3.829 |
| Centroid | 1 | +0.0155 | 2 | 5.4% | 0.587 | 3.771 |
| Gaussian | 0.5 | -0.0210 | 1 | 2.7% | 0.620 | 3.780 |
| Gaussian | 1 | +0.0334 | 4 | 10.8% | 0.587 | 3.755 |
| Entropic | 0.5 | -0.0310 | 1 | 2.7% | 0.596 | 3.964 |
| Entropic | 1 | +0.0089 | 1 | 2.7% | 0.448 | 4.023 |
| Shrinkage | 0.5 | -0.0356 | 1 | 2.7% | 0.596 | 3.952 |
| Shrinkage | 1 | -0.0039 | 1 | 2.7% | 0.470 | 4.007 |

![Accent margin and transcription](figures/03_wer.png)

**Centroid.** The mean target margin rose at each step. At λ = 1 the
gain over identity was +0.0813 on SVBI (five of five texts) and +0.0669
on NCC (four of five). Each ended with three positive scores out of five,
compared with one under identity. Speaker cosine fell by 0.051 and 0.037.
SVBI gained two word errors and NCC one. UTMOS changed by −0.065 and
−0.017. Neither the margin nor crossing zero has a validated perceptual
interpretation.

**Gaussian OT.** At full strength, compared with centroid, the margin
was lower on every SVBI prompt and higher on four NCC prompts. For NCC
this came with four errors versus two. Three Gaussian errors occurred on
the bicycle sentence alone. Whisper recognized “to read bicycle roll”
in place of “the red bicycle rolled”. This illustrates how one prompt can
drive a comparison. Gaussian OT showed no consistent advantage at half
strength either.

![Accent margin and source voice](figures/04_voice.png)

**Entropic OT.** At half strength on SVBI it nearly matched the full
centroid margin (+0.0240 vs +0.0260) and speaker cosine (0.420 vs 0.418)
with one fewer word error. On NCC its half-strength margin stayed negative.
At full strength it beat centroid's mean margin by 0.0746 for SVBI and
trailed by 0.0066 for NCC. NCC's +0.0089 mean included a +0.403 score
on the bicycle sentence, already target-positive at identity, and three
negative scores. A mean near zero hides large prompt differences.

Relative to full centroid, full entropic OT lost 0.115 and 0.139 speaker
cosine, tied word errors for SVBI and saved one for NCC. UTMOS rose by
0.221 and 0.252. Thus severe contraction coincided with a less similar
source voice and higher predicted quality. There was no consistent
transcription penalty versus centroid. The scores do not establish that
listeners preferred the changed voice.

**Shrinkage.** Its half-strength margins were within 0.005 of entropic
OT in both directions and its error counts matched. At full strength
entropic OT led shrinkage in margin by 0.0039 and 0.0128, but trailed
in speaker cosine by 0.018 and 0.022, losing on all ten pairs.
Shrinkage made one fewer word error on SVBI and tied NCC. Absolute
UTMOS differences were below 0.030. Similar audio trade-offs despite
different ranks weaken the case for the extra transport structure.
These descriptive comparisons do not prove equivalence.

### Scope and stopping rule

The 90 distinct files contained 235.68 seconds of speech. All passed
[PCM verification](logs/audio_check.log). The [grid](logs/grid.log)
took 494 s including loading, of which 447 s were inference. The
benchmark underestimated cost during shared CPU use. Real-speech
scoring took 394 s and [synthetic scoring](logs/evaluate.log) took
337 s. No settings were tuned after the pilot. The [replay guide](README.md)
includes a local listening gallery generator. Audio, speaker vectors
and model files remain outside Git.

Neither higher-order method improved the target score in both directions
over centroid while preserving intelligibility, source similarity and
predicted quality. The practical decision is limited to this bounded
comparison. It cannot rule out other speakers or other routes through
XTTS. No further iteration was started.

**NO-GO: higher-order transport provides no sufficient practical advantage.**
