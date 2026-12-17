# Continuous maps in pooled speech space

This is a separate, exploratory analysis on ot-paper. The existing ot_accent project has a different target (phone-level WavLM editing and resynthesis with listening gates). Its locked experiments, test runs, manuscript and claims ledger stay untouched. This pilot neither advances those gates nor supplies their numbers. The cached panel has been studied previously, so these are cross-validated estimates on a familiar corpus.

## OT-00 • Inventory

Audit the selected branch, the earlier scale experiment and the private cache. Use the common HuBERT layer 6 panel only after hash and panel checks. Do not synthesize without compatible conditioning and pretrained weights. Run synthetic invariants, then a reduced plumbing run using only the first 48 prompts before full analysis. No model selection on pilot or evaluation scores.

## OT-01 • Geometry

Use the archived prompt permutation and four sex-matched speaker folds. For each fold fit on the other 18 speakers × prompts 0–47. Enroll on 48–54. Evaluate the six unseen speakers on 55–86. Do not reuse enrollment speech for queries. Fit PCA (12 dimensions, single RMS scale, no whitening) only on fit rows. Estimate all six training Gaussians, raw and ridge spectra, Wasserstein distances with mean and shape contributions, and debiased Sinkhorn divergences with a common within-fold epsilon. Compare same-speaker different-text, different-speaker same-text and cross-L1 distances. Partition balanced squared variation into L1, nested speaker, prompt and interactions. L1 includes sampling variation from speakers. Report every directed pair. For illustrations use the first two L1s alphabetically, fold 0, first source prompts in order.

## OT-02 • Maps

On identical coordinates compare identity, mean shift, full symmetric Gaussian OT (+0.1 I), entropic barycentres (epsilon 0.25 times training pair median squared distance), and the latter with 0.25 or 1 times that median multiplying transcript cosine distance (fixed character 2–4 grams). Use the fitted target dual for new rows with only source text and training target text. No query support rebalancing. Audit finite values, marginals, conditioning, moment push-forward, and endpoint sensitivity at the other settings in config.json. No tuning.

## OT-03 • Paths

At all eleven strengths evaluate held-out Gaussian W2 to both speakers' clouds, target mean and covariance gaps, individual displacement, six-class logistic target probability (C=1), top-1 same-prompt retrieval among 32 target utterances by Euclidean distance, and source cosine verification against seven-prompt enrollment centroids. Compare each genuine score to the five same-sex held-out impostors and separately to the same-L1 same-sex other speaker (seen during map fitting). Validate on originals against chance, including an L1 speaker-label permutation check. Count non-reversing paths separately at direction and macro level. Individual trajectories are linear by design. Quarter steps for figure 4 are computed directly.

## OT-04 • Comparisons

Average equally over folds and 30 directions. Compare preservation at the first crossing of half the smallest positive peak macro target-probability gain shared by all moving methods, with linear interpolation between sampled scores. Repeat for reductions in held-out W2. If some method never improves, report lack of overlap and show pairwise overlap with centroid where possible. These matches describe curves, never tune a deployable strength. Also compare endpoints regardless of overlap.

Use paired crossed resampling of speakers (same weights for source and target roles) and shared query prompts, holding training fits, enrollment and reference galleries fixed. Recompute matches in replicates and report coverage. Use descriptive pointwise percentile intervals, no claim of population-level significance with four speakers per L1. Probability is a probe output, not a perceptual scale. Interpret weak readouts as diagnostics only. Preserve negative results.
