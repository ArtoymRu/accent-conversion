# VP-01 · Locked comparison

Frozen before applying any new map. The question is whether training-only variance restoration retains the alignment benefit of entropic OT while preserving more same-text information than translation and trace-matched shrinkage. This is exploratory reuse of a previously analyzed panel.

## Scope and estimands

- Use the panel, splits, preprocessing and metrics of cac8e500b5490dab3c5ec54da5d427f447dac21a. Fit the same 12 PCs, single scale, logistic probe, centroids and all maps separately in each fold, using exactly the same 18 × 48 training observations. Use the archived enrollment, foil and query roles. Verify the four recomputed baselines against the archived direction and trial tables. Leave those tables unchanged.
- Identity, translation-only OT, full Gaussian OT and barycentric entropic OT use config.json. Only add the regularized Gaussian correction of training barycentres (same 0.1 ridge), residual α = 0.25, 0.5, 0.75 and isotropic centroid shrinkage by the square root of the training barycentric-to-source raw trace ratio. No tuning or selection of α. Report each separately. Fit no test moment. Use the training target dual for every new row.
- Use all 30 directed pairs × four folds and the same 11 strengths. Effective rank is exp(entropy of the normalized raw covariance spectrum), computed per query cloud. For the diagnostic only, drop each of the three source or three target fitting speakers separately, recompute the translation in the fixed training PCA and compare its angle and length to the full translation. Report fold-direction magnitude CV, cosine and angle. No re-selection.
- Four figures only. Use the existing Arabic → Hindi, fold 0 example with full endpoints and the middle α. Keep colors, coordinates and limits fixed within each comparison.

## Common support, paired comparisons and stopping rule

For each axis compute the intersection of gains reachable from identity by **all eight moving maps**, from zero to the smallest peak gain on the observed grid. Use decreasing held-out W₂ or increasing target probability. Interpolate scores at the first crossing, never extrapolate. Match macro means, not speakers individually. Report each peak and the common range. Include the original half-common-gain comparison for each axis. The primary retrieval test is at **90% of the common W₂ gain** to probe substantial alignment while staying inside support. The earlier half gain was near identity. At **50% of the common probability gain**, check that a smaller λ or a change in dispersion has not simply traded away the distributional advantage. Endpoints and λ = 0.5 are descriptive.

Use the prior 1,000 crossed draws, speaker weights shared across source and reference roles and prompt multiplicities shared across all scoring rows. Recompute cloud statistics and common match points inside each draw. Keep fits, gallery, enrollment and foil fixed. Use paired pointwise percentile 95% intervals, conditional on overlap. No significance or multiplicity-adjusted claims. Require positive observed support and ≥95% supported draws on both axes for a decision. Report support counts. No inference from trace alone.

For each of the four corrections require all of the following.

1. At the primary W₂ match, retrieval exceeds ordinary barycentric OT by ≥3 percentage points with lower interval bound above zero.
2. At the probability match, the upper bound of the W₂ difference from barycentric OT is ≤0.05. This exploratory tolerance is about half of its earlier 0.102-unit advantage over centroid at matched probability.
3. At the primary W₂ match, no clear same-L1 verification decline versus ordinary barycentric OT (upper bound below zero means harm).
4. Demonstrate a credible trade-off advantage over **each** of centroid and shrinkage. For each comparator require either higher retrieval at the primary W₂ match (paired lower bound above zero), or lower W₂ at matched probability (paired upper bound below zero) with no lower point retrieval there and no clear retrieval loss there. A correction with lower retrieval than centroid at the primary match and no compensating advantage at matched probability cannot qualify.

Decision rules, applied once. GO if a specified correction passes all criteria. NO-GO if every correction is ruled out by at least one clear miss, including retrieval upper bound below 3 points against barycentric OT, clear same-L1 harm, W₂ lower bound above tolerance, or credible inferiority to translation or shrinkage (retrieval upper bound below zero at the primary match and either retrieval upper bound below zero or W₂ lower bound above zero at matched probability). Otherwise INCONCLUSIVE, including inadequate support. No retuning, extra models or rescue analysis. These thresholds are practical research choices only.
