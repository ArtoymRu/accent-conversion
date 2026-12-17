# Does restoring variance preserve matched text?

**VP-01 · Exploratory follow-up on the frozen HuBERT panel**

At the same held-out distribution distance, **translation retrieved 37.46%** of matched prompts, ordinary barycentric transport retrieved **34.16%** and the strongest residual restoration retrieved **36.55%**. This last edit places three quarters of its weight on translation. Its paired gain over barycentric transport was **2.40 percentage points** [0.69, 4.41]. The interval spans the prespecified three-point threshold. Its difference from translation was **−0.90 points** [−2.15, 0.13].

The symmetric covariance correction quadrupled the full-strength trace, yet barely increased effective rank. Simple isotropic shrinkage reproduced nearly all the barycentric alignment advantage at matched classifier probability. This panel provides little evidence that modeling more of the distribution improves on translation for preserving text at comparable alignment.

## Design and decision rule

The [locked plan](../VARIANCE_PLAN.md) and [settings](../variance.json) were committed at 9ba36bd before applying the new maps. The [previous results](OT_REPORT.md) informed the question. Reusing the same speakers and prompts makes this exploratory. The thresholds express practical preferences for this study and have no established perceptual meaning.

We reused the verified 2,088 pooled layer-6 HuBERT vectors, the [original partitions](tables/partitions.csv.gz) and the [original configuration](../config.json). Each outer fold holds out one speaker from each of six L1 groups. In each fold we refitted the same 12-component PCA, divided all coordinates by the root mean training PC variance, and refitted the logistic L1 probe using 18 speakers × 48 fit prompts. Every method used these same coordinates and rows. **All accent means were recomputed per fold** from three training speakers × 48 prompts per group. Neither held-out speakers nor enrollment or query prompts entered a fit. The 7 enrollment prompts and 32 query prompts are disjoint. The fixed same-L1 foil contributes only to scoring on the enrollment prompts.

We evaluated 30 directed L1 pairs × 4 folds × 11 strengths from 0 through 1 in steps of 0.1. Identity and the three original moving baselines reproduced all 168,960 archived trial rows and 5,280 direction rows within 5 × 10⁻¹². Each direction has equal weight. We used the original metrics.

- **Alignment** uses Gaussian Wasserstein distance W₂ to the held-out target cloud with a 0.1 covariance ridge on both sides. Lower is better. The other axis is mean probability assigned to the target L1 by the training probe.
- **Retrieval** measures how often the nearest of 32 target queries by Euclidean distance has the same prompt. Speaker verification measures the fraction of cosine comparisons where the source enrollment beats one same-L1 foil or each of five other-L1 impostors.
- **Spread** uses raw sample covariance trace and effective rank, the exponential of the entropy of normalized eigenvalues, calculated per cloud. Displacement is the mean Euclidean edit length.

### Matching and uncertainty

We linearly interpolated macro scores at the first crossing of each target. We used only the intersection of gains reachable from identity by all eight moving maps. Gaussian OT limited both ranges. These are comparisons along fixed curves, with no test-based parameter fitting or extrapolation.

| Axis | Identity | Common limit | Primary match | Half-gain match |
|---|---:|---:|---:|---:|
| W₂ ↓ | 2.26876 | 2.01515 | 2.04051 | 2.14195 |
| Target probability ↑ | 11.394% | 66.915% | — | 39.155% |

All **1,000/1,000** paired draws had positive [common support](variance/tables/support.csv) on both axes. In each draw we multiplied independent unit exponential weights for the source and reference speakers, reusing each speaker's weight across roles. One multinomial sample of 32 prompt indices applied across all conditions. We recomputed cloud moments, common support and crossings in each draw, keeping fits, enrollment, foils and retrieval galleries fixed. Brackets give pointwise 95% percentile intervals. They omit refitting uncertainty and have no multiplicity adjustment. Repeated prompts in a draw can depress effective rank, so we interpret rank descriptively.

At 90% of the common W₂ gain we required a retrieval increase of at least 3 points over barycentric OT with paired lower bound above zero and no clear same-L1 decline. At half the common probability gain the upper bound on extra W₂ had to be ≤0.05. Against **each** of translation and shrinkage we required a clear retrieval gain at matched W₂ or a clear W₂ gain at matched probability with at least equal point retrieval there. The plan requires a clear miss for every correction to rule out the whole family. All four corrections were assessed separately, without selecting or tuning α.

## What the edits change

For source and target training means $\mu_s,\mu_t$, centroid displacement $C(x)=x-\mu_s+\mu_t$ is the translation-only OT baseline. Translating the source by this vector cancels the squared mean term in W₂² while leaving centered shape unchanged. Gaussian OT also transforms centered covariance. For ordinary entropic OT, $B(x)$ averages training targets using the fitted target dual and squared Euclidean costs. The entropy scale is 0.25 times the median training cross-cost. Each endpoint $F$ gives the path $F_\lambda(x)=(1-\lambda)x+\lambda F(x)$.

For the fitted coupling, the law of total covariance gives

$$
\operatorname{Cov}(Y)=\operatorname{Cov}(B(X))+\mathbb E[\operatorname{Cov}(Y\mid X)].
$$

The omitted term is positive semidefinite. Its mean training trace was 8.093 in population units. The conditional average can discard distinctions between individual queries. A global rescaling cannot separate two queries with identical barycentres.

**Covariance correction.** Let $S,T,H$ denote the sample covariances of the training source, target and barycentres, with barycentric mean $\mu_B$. Set $P=H+0.1I$ and $Q=T+0.1I$. Using the existing [symmetric matrix powers](../transport.py), we applied

$$
A=P^{-1/2}(P^{1/2}QP^{1/2})^{1/2}P^{-1/2},
\qquad F(x)=\mu_t+A(B(x)-\mu_B).
$$

This gives $APA^\top=Q$, hence $AHA^\top=T+0.1(I-AA^\top)$. Even the raw training covariance need only match approximately. This composition has no general optimality guarantee for the original clouds.

**Residual restoration.** Expanding the proposed residual gives

$$
R_\alpha(x)=B(x)+\alpha[(x-\mu_s)-(B(x)-\mu_B)]
=(1-\alpha)B(x)+\alpha C(x)+\alpha(\mu_B-\mu_t).
$$

A balanced coupling has $\mu_B=\mu_t$. At fixed λ, the same convex combination therefore holds for the two interpolated paths. We evaluated α of 0.25, 0.50 and 0.75. The source term can carry distinctions the average lost. This is a baseline interpolation of existing maps.

**Isotropic control.** We used $\mu_t+s(x-\mu_s)$ with $s=\sqrt{\operatorname{tr}(H)/\operatorname{tr}(S)}$, averaging 0.430. It uses one scalar from the fit and no transport structure in the edit. Both barycentric and control training traces averaged 1.862, versus 10.012 for the source and target and 6.575 for the covariance correction. Equality on the pooled training speakers need not persist within one unseen speaker.

**Numerical checks.** Across all 120 [fits](variance/tables/fit.csv), the worst condition number of H fell from 1,790 to 11.78 or less with the ridge. The maximum for A was 2.50. Maximum absolute errors were below 8.66 × 10⁻¹¹ for coupling marginals, 1.27 × 10⁻⁹ for the barycentric mean and 2.45 × 10⁻¹⁴ for the regularized covariance equation. Total covariance held within 1.54 × 10⁻¹⁴ under the numerical coupling. Its target population covariance differed from the uniform one by at most 4.25 × 10⁻⁹. All results were finite.

**Centroid stability.** Holding the fold PCA fixed, we dropped each of the three source or three target fitting speakers in turn and recomputed the displacement. Across [720 deletions](variance/tables/centroid_stability.csv), median cosine with the full vector was 0.951 (10th–90th percentiles 0.889–0.978), or a median angle of 18.0° (12.0°–27.3°). Median deleted/full length was 1.059 (0.926–1.207). The median within-direction coefficient of variation of the six lengths was 9.58%. Translation remained competitive despite measurable sampling sensitivity. This diagnostic changed no fit or setting used in evaluation.

## Full-strength spread and alignment

| Endpoint | Trace | Effective rank | Displacement | W₂ ↓ | Target probability | Retrieval |
|---|---:|---:|---:|---:|---:|---:|
| Identity | 5.54 | 7.34 | 0.00 | 2.269 | 11.39% | 35.99% |
| Centroid | 5.54 | 7.34 | 2.16 | 2.181 | 68.48% | 34.35% |
| Gaussian | 6.46 | 6.91 | 2.53 | 2.488 | 66.92% | 32.14% |
| Barycentric | 0.74 | 4.55 | 2.75 | 2.186 | 87.74% | 8.75% |
| Shrinkage | 1.03 | 7.34 | 2.49 | 2.110 | 84.11% | 14.17% |
| Covariance | 2.99 | 4.64 | 2.58 | 2.195 | 83.64% | 17.53% |
| Residual 0.25 | 1.41 | 5.96 | 2.44 | 2.048 | 85.97% | 16.22% |
| Residual 0.50 | 2.43 | 6.74 | 2.23 | 1.980 | 81.71% | 23.88% |
| Residual 0.75 | 3.81 | 7.13 | 2.13 | 2.021 | 75.40% | 30.34% |

![Raw covariance trace across edit strengths](variance/figures/01_trace.png)

**Figure 1.** Translation preserves trace exactly. Covariance correction increases spread while leaving the spectrum concentrated. [Vector PDF](variance/figures/01_trace.pdf) · [Curve data](variance/tables/curves.csv)

![Held-out target Wasserstein distance across edit strengths](variance/figures/02_wasserstein.png)

**Figure 2.** Every moving map reached its smallest distance before full strength. The best grid distances for shrinkage (1.834) and barycentric OT (1.840) were close. [Vector PDF](variance/figures/02_wasserstein.pdf) · [Curve data](variance/tables/curves.csv)

## Matched comparisons

At **W₂ = 2.04051**, each row is interpolated at its own λ. Verification columns name the impostor group. Differences are paired percentage points against uncorrected barycentric OT.

| Method | λ | Retrieval | Δ retrieval [95%] | Same L1 | Other L1 |
|---|---:|---:|---:|---:|---:|
| Centroid | .258 | 37.46% | +3.30 [0.95, 6.23] | 84.85% | 86.27% |
| Gaussian | .291 | 37.98% | +3.82 [0.94, 6.49] | 87.52% | 84.91% |
| Barycentric | .170 | 34.16% | — | 82.66% | 88.93% |
| Shrinkage | .181 | 34.81% | +0.65 [−0.28, 1.36] | 83.26% | 88.70% |
| Covariance | .189 | 35.40% | +1.24 [−0.11, 2.70] | 83.34% | 88.02% |
| Residual 0.25 | .179 | 34.94% | +0.78 [−0.08, 1.73] | 83.16% | 88.58% |
| Residual 0.50 | .192 | 35.98% | +1.82 [0.32, 3.15] | 83.57% | 88.13% |
| Residual 0.75 | .215 | 36.55% | +2.40 [0.69, 4.41] | 84.02% | 87.50% |

At half the common W₂ gain (2.14195), retrieval was 37.14% for centroid, 35.33% for barycentric OT, 35.94% for covariance correction and 35.70%, 36.17%, 36.72% for increasing α. The ordering among the corrections and centroid was similar.

No correction clearly harmed same-L1 verification relative to barycentric OT. Residual 0.75 gained 1.37 points [0.19, 2.84] on this measure. Relative to **centroid** the same edit lost 0.83 points [−1.88, −0.03] with the same-L1 foil and gained 1.23 [0.44, 2.51] with other-L1 impostors. These tests depend on impostor choice.

![Retrieval paths and paired retrieval contrasts at common alignment](variance/figures/03_retrieval.png)

**Figure 3.** Following increasing λ can reverse the direction of alignment. Panel C compares the first crossings and marks the practical three-point threshold. [Vector PDF](variance/figures/03_retrieval.pdf) · [Curves](variance/tables/curves.csv) · [Support](variance/tables/support.csv) · [Contrasts](variance/tables/contrasts.csv)

At **39.155% target L1 probability**, positive ΔW₂ means worse alignment than barycentric OT.

| Method | W₂ ↓ | ΔW₂ [95%] | Retrieval |
|---|---:|---:|---:|
| Centroid | 1.9513 | +0.1023 [0.0727, 0.2043] | 38.14% |
| Gaussian | 2.0240 | +0.1750 [0.1200, 0.2851] | 37.36% |
| Barycentric | 1.8490 | — | 27.79% |
| Shrinkage | 1.8490 | −0.0001 [−0.0144, 0.0289] | 30.35% |
| Covariance | 1.8793 | +0.0302 [0.0066, 0.0796] | 32.08% |
| Residual 0.25 | 1.8334 | −0.0156 [−0.0269, 0.0134] | 31.29% |
| Residual 0.50 | 1.8439 | −0.0051 [−0.0247, 0.0496] | 33.85% |
| Residual 0.75 | 1.8822 | +0.0332 [0.0076, 0.1114] | 36.38% |

**What shrinkage explains.** At matched probability, shrinkage recovered the observed 0.102 W₂ advantage over translation and improved retrieval by 2.56 points [0.71, 4.60] over ordinary barycentric OT. Contraction alone can account for much of the apparent alignment gain and part of the retrieval loss. This comparison does not prove equivalence or identify a unique mechanism. Residual 0.75 did beat shrinkage at matched W₂ by 1.75 retrieval points [0.42, 3.60], but still trailed translation in the point estimate.

**What the match changes.** Residual 0.75 gained 8.59 retrieval points [5.14, 12.42] over barycentric OT at matched probability. Its W₂ penalty could exceed the 0.05 tolerance. Compared with centroid, it reduced W₂ by 0.0691 [0.0612, 0.0964] while losing 1.77 retrieval points [−3.20, −0.55] at that probability. Classifier confidence and distribution distance measure different properties.

![Original, barycentric, covariance-corrected and residual endpoints in one PCA coordinate system](variance/figures/04_projection.png)

**Figure 4.** Arabic → Hindi, fold 0, λ = 1, using the prespecified middle α. Shared training axes show the tight cluster after barycentric averaging. This single example illustrates spread only. [Vector PDF](variance/figures/04_projection.pdf) · [Coordinates](variance/tables/projection.csv)

## Relation to existing work

This focused check supports a speech-specific empirical comparison. It establishes no mathematical priority.

- [Pooladian and Niles-Weed](https://arxiv.org/abs/2109.12004) study entropic map estimation by barycentric projection. Conditional averaging and its variance contraction follow directly from total covariance. [Debiaser Beware](https://arxiv.org/abs/2202.08919) studies centering via the source self-map, $B_{st}(x)+x-B_{ss}(x)$. That correction differs from both matching a global covariance and interpolating with translation.
- The symmetric covariance transformation is standard [Gaussian OT](https://github.com/PythonOT/POT/blob/master/ot/gaussian.py). Acevedo, de Wiljes and Reich's *Second-order accurate ensemble transform particle filters* also address second moments lost by ensemble transformation. The application and construction differ. The residual formula here is an elementary convex combination.
- The [project literature review](../LITERATURE_REVIEW.md) identifies [MKL-VC](https://arxiv.org/abs/2506.09709) for Gaussian voice transfer and [PACE](https://arxiv.org/abs/2609.22031) for entropic transport with accent representations and retrieval. Our contribution is to isolate contraction with a scalar control and compare translation and higher-order edits on the same held-out speech at two matched operating points. The brief search cannot exclude prior uses of these exact combinations.

## Evidence and stopping rule

The [frozen checks](variance/tables/criteria.csv) show that no correction met every criterion. Covariance correction and residual 0.25 had retrieval upper bounds below three points. Residual 0.50 trailed translation at both matches, by 1.48 points [−3.48, −0.16] at fixed W₂ and 4.30 [−6.60, −2.16] at fixed probability. Residual 0.75 fell short on point retrieval gain and failed to establish the W₂ tolerance. Its gain interval still includes three points, its primary gap to centroid includes zero and the extra W₂ interval spans 0.05. Thus the rule for clearly ruling out every correction was also unmet.

Translation remains a competitive baseline. With only 24 speakers, small within-speaker clouds and a reused panel, these pooled latent scores cannot establish perceptual accent conversion, intelligibility or speaker identity preservation. The single numerical pass and paired resampling took about 156 seconds on CPU. We stopped here.

[Reproduction guide](../README.md) · [Fitting](../variance.py) · [Bootstrap](../variance_bootstrap.py) · [Decision code](../variance_summary.py) · [Plotting script](../variance_figures.py) · [Tables](variance/tables/) · [Execution logs](variance/logs/) · [Checksums](../SHA256SUMS)

INCONCLUSIVE: Available evidence cannot distinguish the methods reliably.
