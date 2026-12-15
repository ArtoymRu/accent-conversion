# Global and local information in Speech-JEPA

**NO-GO for INTERSPEECH 2027.** The striking final-layer result is reproducible. A shared offset compresses cosine margins, and the residual covariance really does become more concentrated. The extra energy does not imply more utterance-specific information. The division of phone and speaker readouts resembles that in other encoders. No primary effect reached the [frozen confirmation criteria](geometry/gates.csv).

[Protocol, 55e7ac2](../research/GEOMETRY_PROTOCOL.md) · [Literature](../research/GEOMETRY_LITERATURE_REVIEW.md) · [Numerical tables](geometry/) · [Commands](geometry/execution.csv) · [Reproduction](../REPRODUCE.md#geo-replay)

## Evidence levels and design

* **Post hoc at 6d0fc00.** The original [clean analysis](INVARIANCE_REPORT.md) mixed a 16-frame score and temporal fraction with all-frame centered rank. We reproduced each at its original resolution.
* **New development study.** Same selected long recordings from the L2-ARCTIC manual derivative, fit rows only, 12 speakers × four shared texts, six L1s. Folds 2 and 3 contain six men and six women respectively. Model releases, grid and thresholds were fixed before new inference. This panel cannot independently confirm the discovery. Only the [released Speech-JEPA Base](../configs/models.json) at 11d06c8 was tested against HuBERT Base LS960, WavLM Base and data2vec Audio Base.
* **Independent evidence.** None. Both stages failed their screens. GEO-03 and Figure 5 were skipped by design. We made no claims about a second checkpoint or pretraining independence.

Every estimate averages recordings equally. Intervals are paired crossed 95% percentile intervals over 5,000 independent resamplings of the six L1 speaker pairs and four query texts, using common weights across systems. They condition on the learned transformations, training sets and enrollment galleries. Only four prompts, overlapping fits, gallery reuse and one speaker of each sex per L1 limit generalization. These are exploratory intervals without multiple-testing correction. There are 48 query clips, never thousands of independent trials.

## 1 • Where the energy went

Estimate g by averaging the temporal means of 33 files sharing neither speaker nor prompt with the query. For per-frame energy E and utterance mean μ, decompose Z = g + u + R where u = μ − g. Only the zero-sum residual R is orthogonal over time to both constants. Define G = ‖g‖²/E, U = ‖u‖²/E and X = 2g·u/E. Then ρ = G + U + X. In particular, G need not be a variance fraction. The primary q = U/(U + 1 − ρ) measures mean energy relative to the remaining signal after translation. Ratios are computed before averaging.

| Full trajectories | ρ | G | U | X | q | Covariance rank |
|---|---:|---:|---:|---:|---:|---:|
| Speech-JEPA 6 | .1990 | .1741 | .0332 | −.0084 | .0398 | 53.62 |
| Speech-JEPA 12 | .8157 | .8147 | .0029 | −.0018 | .0153 | 21.97 |
| HuBERT 12 | .1416 | .1231 | .0256 | −.0071 | .0290 | 43.90 |
| WavLM 12 | .1182 | .0992 | .0275 | −.0085 | .0303 | 45.70 |
| data2vec 12 | .1788 | .1749 | .0130 | −.0091 | .0160 | 32.93 |

At layer 12, Speech-JEPA ρ is .816 [.809, .822], G is .815 [.790, .839], and q is .015 [.013, .019]. The mean squared projection of frames onto unit g accounts for .824 of E. Estimating the magnitude of a common mean and projecting onto its axis answer different questions. At layer 0 Speech-JEPA already has ρ = .857. At layer 11 data2vec reaches .563 before falling back to .179. Neither depth nor objective alone accounts for this pattern.

The change in q from 6 to 12 is −.0245 in Speech-JEPA, +.0025 in HuBERT, +.0038 in WavLM and −.0196 in data2vec. The Speech-JEPA excess over the comparator average is **−.0200 [−.0239, −.0161]**, opposite to the +.10 gate. Against data2vec alone the interval includes zero. Excesses remain small with 16 frames (−.0264), 64 (−.0204), row L2 (−.0193), pre-affine states (−.0128), top-PC removal (−.0198) and ridge whitening (−.0223). The covariance estimate for those last controls uses 16 training frames per clip around the full training mean. No test frame enters its fit. [All paired contrasts](geometry/geometry_contrasts.csv)

![Four energy ratios and paired intervals across 13 states](geometry/figures/1_geometry.png)

**Figure 1.** All frames. Shaded bands show pointwise intervals. The four panels have different denominators or scales. [PDF](geometry/figures/1_geometry.pdf) · [Values](geometry/layers.csv)

## 2 • Rank reduction survives translation

Within-file covariance RᵀR/T is exactly unchanged by subtracting any constant vector. Its effective rank is the exponential of the entropy of trace-normalized eigenvalues. Speech-JEPA falls from 53.62 [49.52, 58.30] to 21.97 [20.43, 23.55]. Leading residual variance share rises from .079 to .308. The rank of the **uncentered second moment** at layer 12 is only 2.73. After subtracting g it reaches 22.23, close to the covariance rank. This explains why a rank computed without specifying centering could be misleading.

Separately, across the 33 training means, average centered rank declines from 18.85 to 9.39 for Speech-JEPA and 12.22 to 4.42 for data2vec. These descriptive between-file spectra have at most 32 nonzero directions. [Between-file spectra](geometry/mean_covariance.csv) · [Per-file energies and variability](geometry/geometry.csv)

![Within-recording ordered variance shares and effective rank at layers 0, 6 and 12](geometry/figures/2_spectrum.png)

**Figure 2.** Mean ordered covariance shares through index 128 on log scales. Bars show mean full-spectrum rank with 95% intervals. [PDF](geometry/figures/2_spectrum.pdf) · [Spectrum means](geometry/spectrum_means.csv) · [Ranks](geometry/layers.csv). Per-model compressed tables retain the complete spectra, with trailing zeros for unequal lengths.

## 3 • Why frame identification looked broken

InsideSSL's code gives a soft score 1 − CE/log T, using cosine logits divided by 0.1 and including the positive. Here both views are the same clean file. Each positive has cosine 1. Many off-diagonal cosines close to 1 raise CE even when the correct frame remains first. The repeated mean by itself gives a uniform softmax and score zero.

| Final layer | 16 raw | 16 minus g | All raw | All minus g | All minus μ |
|---|---:|---:|---:|---:|---:|
| Speech-JEPA | .4652 | .9660 | .2589 | .8690 | .8724 |
| HuBERT | .9714 | .9755 | .8798 | .8966 | .9007 |
| WavLM | .9900 | .9938 | .8855 | .8982 | .9027 |
| data2vec | .9926 | .9978 | .8223 | .8458 | .8482 |

The original 16-frame Speech-JEPA ρ moves from .2172 to .8244. The final score gain is .5008 [.4880, .5112], with comparator gains ≤.0053. Using all 173–282 frames gives .6101 [.5993, .6214] and up to .0236 in the others. Sequence length and temporal redundancy matter. In the 16-frame sample mean off-diagonal cosine falls from .815 to −.010 after translation. Averaging within-clip 5th and 95th percentiles gives [.584, .924] before and [−.425, .347] after. Between files the same-index cosine falls from .889 to .172 and mean-vector cosine from .992 to approximately zero. The centered training deviations sum to zero, so that last comparison is partly constrained by construction. [Cosine distributions](geometry/cosines_jepa.csv)

Projection off unit g gives .8704 on all frames. Dropping just the largest one or five coordinates of g from all frames gives .2700 or .3458. The largest five account for 39.7% of squared g. The offset is distributed. L2 normalization alone leaves the raw cosine score unchanged by construction. With 64 samples the score moves from .3363 to .9757. [Sensitivity](geometry/sensitivity.csv)

![Effect of corpus and utterance centering on soft scores and second-moment rank](geometry/figures/3_centering.png)

**Figure 3.** Final-layer scores and second-moment ranks after each transformation. The last triangle in each group uses R, so its rank equals covariance rank. Horizontal intervals are often narrower than markers. [PDF](geometry/figures/3_centering.pdf) · [16 frames](geometry/sensitivity.csv) · [All frames](geometry/layers.csv)

### Architectural limits and an exploratory affine check

All four expose 12 blocks of width 768. Hooks confirmed that returned states 6 and 12 equal the respective final LayerNorm outputs. Speech-JEPA uses rotary attention and a projected input state. The comparator encoders use convolutional positional embeddings and input normalization, with gated relative position bias in WavLM. Processor waveform normalization is on except in WavLM. Speech-JEPA's LayerNorm epsilon is 10⁻⁶ versus 10⁻⁵ in the other three. Its maximum learned final scale is 5.40 versus 0.95–1.56. [Architecture measurements](geometry/architecture_jepa.csv) · [Release audit](../research/JEPA_ARCHITECTURE_AUDIT.md)

Recombining the standardized block output with its actual scale and bias separately at readout gives final ρ of .852 before either, .805 with scale alone, .858 with bias alone and .816 with both. The pre-affine score already moves from .240 to .872 after translation. With both parameters, the mean closest-negative cosine margin contracts from .108 at layer 6 to .015 at 12, yet strict clean top-1 remains 100% at both. This identity check has trivial positives. There is no evidence here of recovered phone or identity information from a higher soft score. The final learned affine map modulates the effect and cannot explain its onset. Earlier normalization, architecture, objective, positional treatment, training data and seed remain confounded. [Affine controls](geometry/affine_summary.csv)

## 4 • Which information remains accessible?

Folds and prompt exclusions follow the [protocol](../research/GEOMETRY_PROTOCOL.md). Phone and L1 training uses 18 clips from the opposite fold and other three texts. The 39-way ridge probe samples the nearest in-interval frame at manual perceived-phone midpoints. Of 1,757 intervals we retained 1,756, dropping one malformed label. None failed the center check. The 99 test tokens whose class was absent in training count as errors. Mean train-majority accuracy is 7.54%. The repeated mean has no within-file time resolution and does poorly even against this baseline. This comparison does not test sentence-level semantics.

Verification averages genuine-over-impostor cosine wins over three disjoint enrollment texts and five same-sex impostors each. Normalization uses 12 opposite-fold clips with both texts excluded. Within a gallery L1 is associated with speaker, so this cannot isolate identity from accent. L1 uses nearest training centroids and opposite-sex unseen test speakers. There is only one training speaker per class.

| Layer 12, raw task units | A/B | C mean | D residual | E mixed |
|---|---:|---:|---:|---:|
| Phone · Speech-JEPA | .553 | .060 | .542 | — |
| Phone · HuBERT | .566 | .072 | .563 | — |
| Phone · WavLM | .567 | .075 | .566 | — |
| Phone · data2vec | .396 | .081 | .397 | — |
| Verification · Speech-JEPA | .872 | .875 | .800 | .856 |
| Verification · HuBERT | .940 | .954 | .858 | .928 |
| Verification · WavLM | .915 | .903 | .747 | .900 |
| Verification · data2vec | .675 | .660 | .636 | .665 |
| L1 · Speech-JEPA | .417 | .396 | .292 | .333 |
| L1 · HuBERT | .292 | .250 | .229 | .333 |
| L1 · WavLM | .417 | .396 | .292 | .417 |
| L1 · data2vec | .167 | .167 | .146 | .125 |

A and B give identical scores throughout as expected from training-set standardization. The pre-affine sensitivity also gives the same primary estimates. Per-channel standardization removes fixed affine changes up to sign, so this is a consistency check. A/B pool mean and SD for speaker/L1 (1,536 dimensions). C and D use 768 dimensions apiece, with SD of residuals for those two tasks and actual residual frames for phones. E mixes standardized mean and signed SD at width 768. Phone features all have equal width.

![Chance-adjusted phone, verification and L1 estimates with crossed intervals](geometry/figures/4_information.png)

**Figure 4.** Layer 12 skill = (score − chance)/(1 − chance), with chance 1/39, 1/2 and 1/6 respectively. The dashed line marks chance. [PDF](geometry/figures/4_information.pdf) · [Estimates and intervals](geometry/information.csv) · [Clip scores](geometry/readouts.csv) · [Verification comparisons](geometry/verification_pairs.csv)

The frozen analysis asks how much larger the skill gap is in Speech-JEPA than the average of the other three. A difference of .10 with consistent signs across comparators was required.

* **Phones, D minus C.** Speech-JEPA .495, HuBERT .504, WavLM .504 and data2vec .324. Excess **+.051 [.019, .084]**. The positive average is driven by data2vec. Differences against HuBERT and WavLM are −.009 each. Mid-layer Speech-JEPA residual accuracy is .533 versus .542 at the end despite the rank loss.
* **Verification, C minus D.** Speech-JEPA .150, HuBERT .192, WavLM .311 and data2vec .047. Excess **−.033 [−.239, .154]**. Using mean absolute deviation for D changes the sign to +.059 [−.119, .235]. Residual variability still supports speaker matching.
* **L1, descriptive.** C minus D excess +.067 [−.208, .359]. Speech-JEPA and WavLM have identical final C and D aggregate accuracies. Sparse training and broad intervals preclude a distinctive accent claim.

[Paired estimates, both layers and controls](geometry/information_contrasts.csv) · [Machine-readable decision](geometry/gates.csv). The readouts show accessibility under specific probes. They cannot establish disentanglement, absence of other information or statistical equivalence.

## 5 • Publication assessment

InsideSSL already profiles intrinsic geometry alongside probes. Mohamed et al. (INTERSPEECH 2024) jointly analyze speaker and phone subspaces, isotropy and probing across closely related encoders, including untrained baselines. Liu et al. (INTERSPEECH 2023) already show speaker normalization in predictive models. Keyword-spotting work demonstrates useful word matching despite high random cosine. The [screen](../research/GEOMETRY_LITERATURE_REVIEW.md) found no priority basis for treating the generic pattern as new.

The magnitude of the offset and soft-score sensitivity stands out in this checkpoint. The consequential information split does not. A submission would require a practically important effect beyond standard calibration, independent corpus and checkpoint confirmation, and matched architecture and training controls to support an objective-level claim. None is established. No further investment in this direction is warranted.

## 6 • Preservation and verification

[Recovery log](logs/runs/geo-recovery/stdout.txt) · [Artifact inventory](geometry/artifact_inventory.csv) · [Prior availability](invariance/historical_availability.csv) · [Run ledger](geometry/execution.csv) · [Numerical replay](geometry/replay.csv)

* **Remote.** The private Hub bucket listed 794 objects in JEPA-f440cf3. Its re-downloaded SHA256SUMS matches the recorded digest. This check covers the manifest, without re-downloading every payload. The predictive prefix has 96 matching names and sizes with previously hash-checked local copies, no completion object. No conditional prefix was visible.
* **Local.** Rehashed all 414 prior inputs and caches (2,471,083,781 bytes), including source shards, audio, snapshots and sparse states. Prior historical paths were all absent. Of 776 historical private entries, 96 TLP-04 copies are available separately. Missing locally are 192 TLP-04, 64 TLP-05, 24 TLP-06 and 400 TLP-07. No deletion or upload.
* **New.** 192 atomic, digest-checked trajectory files (1,858,707,456 bytes), 10,084 frames per encoder and two pre-affine layers per clip, local only. Git carries numerical reductions, hashes, configurations and logs. There is no verified off-host feature backup.
* **Checks.** Every sampled vector exactly matched its reference. Across 2,496 model/clip/layer rows the largest absolute rank discrepancy was 2.71 × 10⁻¹³ or less. Full-score discrepancy was below 7 × 10⁻⁹ from precision conversion. [Checks](logs/runs/geo-check/stdout.txt) also recompute spectral ranks, score aggregation and energy identities. WavLM emitted a PyTorch attention-mask deprecation warning. All 12 recorded processes succeeded. Their summed elapsed time was 387 seconds including overlapping jobs and plotting. CPU only, no paid resources.

**Decision — NO-GO. Close this direction.**
