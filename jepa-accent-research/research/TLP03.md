# TLP-03 — frozen temporal corruption protocol

Status: preregistered before opening restored tensors or evaluating perturbations.
Parent: TLP-01. Data: exactly the 96 test examples in the SHA-256-pinned
`results/tlp01/export.csv`; 8 frames × 768 channels. Checkpoint and data revisions
remain those in configs/tlp01.json and configs/models.json. No fitting or selection.

Question: does gap-only same-speaker retrieval remain insensitive when local
trajectories are corrupted? The existing retrieval flattens the gap; it is NOT a
mean-pooling metric and is NOT invariant by construction to query permutation.
Mean-pooled retrieval and temporal variance ARE permutation invariant.

Both released predictions and clean references receive the same intervention
families, always scored against untouched clean references. Identity; reverse;
permutation seeds 17, 31, 47; adjacent swaps of 1, 2, 4 disjoint pairs; smoothing
h <- (1-a)h + a*mean(h) for a=.25,.5,.75,1; Gaussian noise of RMS .1,.25,.5,1
times the original per-example RMS, seeds 17,31,47; displacement ±1,±2 frames
with edge replication (no circular wrapping). The constant is each query's mean,
not a learned corpus mean. Progressive mean shrinkage is a temporal low-pass
control with an explicit closed-form variance curve, not a realistic blur model.

Primary endpoints: normalized squared error sum(h-t)^2/sum(t^2), flattened
first-difference cosine (zero for constants), and original flattened gap retrieval
R@1 among the eight clean same-speaker test gaps. Secondary: mean frame cosine,
within-gap variance ratio, mean-pooled gap retrieval, and temporally centered
flattened cosine. The last removes the per-channel temporal mean, retaining order.
All retrieval is restricted to the predicted region: no surrounding-context or
whole-utterance values exist in this minimal export. Thus unchanged context cannot
be directly inserted into scoring. Indirect context encoded in clean target and
query remains a competing explanation; corruption alone cannot prove it causal.

Save per-example values, per-speaker and per-fold means, paired changes versus
same-source identity, 95% percentile speaker-cluster bootstrap intervals (2000
resamples, seed 1703), and strength curves. Average perturbation seeds within
speaker before resampling; speakers receive equal weight. CIs are descriptive on
an already inspected cohort, not independent confirmation. Report all interventions.

Verification: digest, array shape/order, identity normalized errors against tracked
TLP-01 moments, exact clean identity, permutation invariance of means and variance,
and smoothing variance (1-a)^2. No claims of novelty for algebraic invariance.
Select error + velocity + centered sequence cosine for subsequent inference,
provided their negative controls pass; retain retrieval only as an identity proxy.
A practical diagnostic is a reversal velocity drop >.1 with retrieval change within
±5 percentage points; this threshold guides an external hypothesis, not publication.
Budget: five minutes wall time, one BLAS thread; stop and preserve partial outputs.
Command: python -m src.record tlp03-corrupt python -m src.temporal_corruption
cache/JEPA-f440cf3/exports/TLP01-gaps.npz
