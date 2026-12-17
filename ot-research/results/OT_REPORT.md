# Optimal transport for continuous accent conversion

**Keep centroid displacement as the baseline.** Entropic transport moved pooled speech representations closer to held-out targets at moderate strengths. It also made different sentences harder to distinguish. Gaussian transport offered no consistent improvement. These conclusions concern frozen HuBERT vectors from 24 L2-ARCTIC speakers. We did not convert waveforms.

### The comparison at equal target probability

At a mean target L1 probability of 39.15%, centroid led on matched-text retrieval. Entropic OT improved verification against other L1s but lost against the same-L1 comparison speaker. Higher is better for the three percentages. Lower is better for target W₂ and displacement.

| Method | λ | Target W₂ | Text | Other L1 | Same L1 | Displacement |
|---|---:|---:|---:|---:|---:|---:|
| Centroid | 0.478 | 1.951 | 38.1% | 80.3% | 86.2% | 1.034 |
| Gaussian OT | 0.489 | 2.024 | 37.4% | 78.7% | 89.4% | 1.237 |
| Entropic OT | 0.455 | 1.849 | 27.8% | 82.7% | 83.1% | 1.249 |
| Text β = 0.25 | 0.454 | 1.849 | 27.7% | 82.8% | 83.1% | 1.250 |
| Text β = 1 | 0.452 | 1.851 | 27.4% | 82.8% | 83.1% | 1.257 |

![Figure 7. Alignment, retention and displacement](figures/07_tradeoffs.png)

**Magnitude of the trade-off.** Relative to centroid, entropic OT reduced W₂ by 0.102 (paired 95% interval 0.073 to 0.204) and lost 10.35 percentage points of text retrieval (6.68 to 14.47). Gaussian OT increased W₂ by 0.073 (0.017 to 0.130). Its retrieval difference of −0.78 points was uncertain (−2.61 to +1.02).

**How to read the match.** We used the first crossing of half the smallest peak gain across moving methods, interpolating scores on the λ grid. This matches group averages. It does not guarantee equal alignment for each speaker. Identity stays at 11.39% and cannot reach this comparison point. See [paired estimates](tables/contrasts.csv).

## What the latent space contains

The data contain 87 shared English prompts from each of four speakers in six first-language groups. We used the same 2,088-recording panel as earlier work. Each vector averages the 768 hidden coordinates at layer 6 of frozen HuBERT over time. This removes timing and much of the fine phonetic detail needed for synthesis.

![Figure 1. Training projections, means, ellipses and covariance spectra](figures/01_geometry.png)

**Fitting and evaluation.** In each of four folds we held out one speaker per L1, matched by recorded sex across groups. The other 18 speakers and prompts 0–47 supplied all fitting data. Prompts 48–54 supplied enrollment only. Prompts 55–86 supplied queries and held-out references. Each fold used a new 12-component PCA fitted on the 864 training rows. Dividing all scores by the root mean retained variance preserved relative axis scales. The PCs retained 49.4% of variance on average.

**Prompt variation was largest.** In a balanced decomposition of centered training sums of squares, prompt explained 48.1%, speaker within L1 18.8%, L1 17.1%, L1 by prompt 6.2% and the remaining speaker by prompt variation 9.8%. With one recording per cell, that remainder includes noise. The L1 component can absorb differences among sampled speakers.

Changing text within speaker gave mean Euclidean distance 3.80. Changing speaker within L1 at fixed text gave 3.12. Changing both gave 4.61. The displayed overlap is specific to two PCs. Neither separation nor overlap establishes disentanglement. See [variance](tables/variance.csv), [group distances](tables/groups.csv) and [moments](tables/moments.csv).

## Where the distributions differ

Mean coordinates differed more than covariance shapes. The average squared Gaussian distance comprised 4.90 from mean differences and 1.43 from covariance differences. Averaging the shape fraction within each pair and fold gave 24.7%. Raw covariance effective rank, the exponential entropy of normalized eigenvalues, averaged 8.80 of 12.

![Figure 2. Pairwise training distances and debiased entropic costs](figures/02_distances.png)

**Distances depend on the speakers.** Mean training W₂ ranged from 1.81 for Arabic and Spanish to 3.34 for Hindi and Mandarin. The average across groups was 2.48. Mean cross-group utterance distance fell from 4.86 to 3.59 when texts matched. Within groups it was 4.33 overall. The matrix describes this sample of speakers and prompts.

**Exploratory control.** We randomly reassigned whole training speakers to L1 groups 499 times, separately within each speaker slot to preserve sex and group size. The shuffled mean term averaged 2.67, below the observed 4.90. The shuffled covariance term averaged 2.19, above the observed 1.43. Arbitrary regrouping can create substantial shape differences with three fitting speakers per group. The covariance gap alone is weak evidence for accent-specific structure.

Each matrix entry averages four fold estimates. The Sinkhorn divergence subtracts half of each self-cost from the joint regularized cost. All entries in a fold share ε at 0.25 times the median pooled squared distance. It has squared units. See [geometry](tables/geometry.csv) and [regrouping draws](tables/regrouping.csv).

## How the maps move a sentence

We evaluated all 30 directed L1 pairs in each fold. The example uses the first two L1 labels alphabetically in fold 0, fixed before the sweep. Each arrow starts at the same held-out source utterance across panels. All maps use the full 12-dimensional fit.

![Figure 3. Shared source utterances and full-strength transport vectors](figures/03_vectors.png)

**Identity and displacement.** Identity returns x. Centroid adds the training difference μₜ − μₛ. Every utterance moves by the same vector, preserving all within-cloud differences. At full strength its mean displacement was 2.16.

**Gaussian OT.** Add 0.1 I to each unbiased training covariance S and T. The symmetric map sends x to μₜ + A(x − μₛ), with A = S⁻¹ᐟ² (S¹ᐟ² T S¹ᐟ²)¹ᐟ² S⁻¹ᐟ². Mean displacement was 2.53. The largest absolute covariance push-forward error across settings was 2.54 × 10⁻¹⁴ or less. Exact training moment transport did not carry over to unseen speakers.

**Entropic OT.** For each training pair we solved uniform balanced OT with squared distance cost and KL penalty relative to the product marginals. We fixed ε at 0.25 times the median training cross-cost. For an unseen x we evaluated softmax over target indices j of log vⱼ − C(x,yⱼ)/ε using the fitted target scaling vector v. The weighted average of training targets was the endpoint. No evaluation target entered this computation. Mean displacement was 2.75.

All fits were finite. Maximum marginal error was below 10⁻⁹. The largest training covariance condition number was 16.91 at the primary ridge and 33.93 across settings. See [solver diagnostics](tables/solvers.csv) and [example coordinates](tables/example.csv).

## Continuous control and loss of spread

Every point follows z(λ) = x + λ[T(x) − x]. The panels evaluate the same endpoints at exact quarter steps. The numerical sweep uses tenths including both endpoints. A straight path gives linear individual displacement, while scores along that path can reverse direction.

![Figure 4. Quarter-step trajectories with the same target reference and axes](figures/04_continuous.png)

**Why the entropic cloud contracts.** A coupling can distribute each source point over many targets. Replacing that distribution by its mean discards conditional variance. Mean raw covariance trace across held-out clouds fell from 5.54 to 2.43 at λ = 0.5 and 0.74 at λ = 1. Centroid preserved 5.54 and Gaussian OT reached 6.46. At full strength Gaussian OT increased the average Bures gap from 0.78 to 0.98, while entropic OT increased it to 1.36.

**Geodesic scope.** The Gaussian path is a W₂ displacement geodesic between the fitted regularized Gaussian laws. Translation is exact for a translated law. For empirical held-out speech and barycentric extensions we report interpolated trajectories without a geodesic guarantee. A more target-like mean can coincide with less target-like dispersion. See [curves](tables/curves.csv) and [directions](tables/directions.csv.gz).

## Confidence keeps rising as distances turn

The six-class logistic probe, fitted only on training PCs, classified 47.7% of 768 original held-out queries correctly. Fold accuracy ranged from 41.7% to 61.5%. Shuffling whole speaker labels within folds against fixed predictions gave 16.7% on average. This is a diagnostic of L1 information. The probe shares features with the maps and its confidence on edited data has no perceptual calibration.

![Figure 5. Target probability, distance and mean and covariance gaps](figures/05_alignment.png)

**Few individual paths kept improving.** Macro target W₂ began at 2.269. Its minimum was 1.947 at λ = 0.5 for centroid, 2.015 at 0.4 for Gaussian and 1.840 at 0.5 for entropic OT. Only 12, 6 and 2 of 120 respective paths were nonincreasing throughout. Target probability was nondecreasing on 112, 112 and 117. Source W₂ rose monotonically on every moving path.

At full strength the three target probabilities reached 68.5%, 66.9% and 87.7%. Target W₂ rose back to 2.181, 2.488 and 2.186. For every method the endpoint W₂ difference from identity had a paired interval spanning zero. See [monotonicity](tables/monotonicity.csv) and [validation](tables/validation.csv).

## Preservation depends on the reference

**Content.** Each edited query retrieved its nearest unedited utterance among all 32 prompts of the held-out target speaker. Original top-1 accuracy was 36.0% against 3.1% chance. At λ = 0.5, centroid achieved 38.1%, Gaussian OT 37.3% and entropic OT 26.0%. Their endpoints reached 34.3%, 32.1% and 8.8%. Retrieval can improve through a better cross-speaker match even when linguistic information is unchanged.

![Figure 6. Same-prompt discrimination and enrollment comparisons](figures/06_preservation.png)

**Speaker.** We compared each query’s cosine to the source enrollment mean with its cosine to each of five other held-out speakers of the same recorded sex. The genuine score won 90.3% of original trials against a 50% reference. At matched target probability, entropic OT gained 2.48 points over centroid (0.81 to 4.57). Against the one same-L1, same-sex foil it lost 3.07 points (−6.34 to −0.34). That foil contributed different prompts to fitting, so its comparison is secondary. Other-L1 trials can reward retaining source accent cues. Neither comparison isolates voice.

**Second alignment criterion.** At matched target W₂ of 2.142, centroid retrieved 37.1% of texts versus 35.3% for entropic OT, a 1.81-point gap (0.62 to 3.25). Entropic OT again gained on other-L1 verification, by 1.14 points (0.55 to 1.98). These early crossings at λ = 0.127 and 0.087 correspond to different target probabilities.

**Exploratory full-space check.** Adding the inverse PCA edit to each original vector preserved its orthogonal residual. A separately fitted 768-dimensional probe achieved 58.6% original accuracy. Full-strength entropic and centroid target probabilities were 72.0% and 64.2%. Retrieval was 52.8% and 69.1%, against 68.7% unedited. The magnitude depends on which information survives the edit. See [full-space scores](tables/lifted.csv.gz).

## Conditioning improves the fit to known text

Training costs add β times the median training cross-cost times transcript cosine distance to squared feature distance. We hashed character 2–4 grams with nonnegative counts and unit normalization. On unseen prompts only the source transcript and the training targets’ texts enter the extension. This is a soft lexical constraint, with no phonetic alignment.

![Figure 8. Prompt blocks from the actual training couplings](figures/08_coupling.png)

**Limited transfer.** Across directions, mass joining identical training prompts rose from 12.1% to 21.0% and 67.7% for β = 0, 0.25 and 1. At matched probe probability, β = 1 changed retrieval by −0.37 points against unconditioned OT (−1.59 to +0.80). The two positive weights gave no clear preservation benefit. The figure sums all nine speaker combinations per prompt pair and divides by the full source prompt mass before cropping.

**Regularization matters.** With ε fractions 0.125, 0.25 and 0.5, entropic endpoint retrieval was 13.9%, 8.8% and 5.5%. Gaussian endpoint target W₂ moved from 2.639 to 2.488 to 2.288 with ridge 0.01, 0.1 and 0.5. The heavier ridge moves the map toward translation. These sensitivity checks do not select a new setting.

**Publication direction.** The strongest evidence is the divergence of classifier confidence, held-out geometry and content under controlled interpolation. A follow-up should compare phone-conditioned translations with residual-preserving transport and an explicit shrinkage control on new speakers, then test intelligibility, speaker identity and perceived accent in compatible resynthesis. See [training plans](tables/plans.csv.gz) and [sensitivity](tables/endpoints.csv).

## Evidence boundaries and reproducibility

**Each speaker matters.** There are 24 speakers, 32 query prompts and 768 distinct query recordings. Reusing each query against five targets, six methods and eleven strengths produces 253,440 scored rows. Those rows are dependent. We report equal-weight means over four folds and 30 directions. Within a fold each target distribution represents one speaker reading the same 32 sentences as the source. Its W₂ combines accent, identity and finite-sample variation. Mean and covariance gaps are reported separately and W₂ uses the same ridge on both clouds.

### Paired uncertainty

For each of 1,000 draws we gave each speaker an independent unit exponential weight, multiplied source and reference weights within a direction and normalized across directions. We resampled 32 prompt indices with replacement once per draw and reused them for all paths. We recomputed weighted cloud moments for both sides, averaged query scores and recalculated first-crossing levels. All draws had common support for both matches.

The reported intervals are pointwise 2.5th and 97.5th percentiles of paired estimates. Fits, enrollment, impostor lists and retrieval galleries stayed fixed. The intervals omit refitting uncertainty, can be biased for nonlinear distance estimates and do not correct for multiple comparisons. The speaker regrouping and full-space checks were added after the main analysis. This dataset informed previous research. An independent replication would require new speakers.

### What was available

The repository documents an earlier HuBERT, d-vector and acoustic-feature model. The branch contains a separate WavLM and vocoder research plan. We found no compatible trained synthesis stack or XTTS conditioning cache. We verified a private pooled HuBERT snapshot against archived hashes and used only its HuBERT matrix and audio identifiers. Neither HuBERT means nor their edited PCs are valid XTTS speaker inputs. The study provides no WER, naturalness, listening-test or waveform conversion evidence.

### Reproduction files

The [study guide](../README.md) describes public figure regeneration and authorized replay. The [plan](../RESEARCH_PLAN.md), [literature review](../LITERATURE_REVIEW.md), [journal](../JOURNAL.md), [registry](../EXPERIMENT_REGISTRY.csv) and [configuration](../config.json) record design and provenance. The [partitions](tables/partitions.csv.gz), [trial scores](tables/trials.csv.gz) and [pair means](tables/pairs.csv) support inspection without private recordings.
