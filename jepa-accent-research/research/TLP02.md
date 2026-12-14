# TLP-02 · Can a requested L1 steer cross-speaker temporal prediction?

[Parent decision](../results/tlp01/gate.json) · [Frozen settings](../configs/tlp02.json) · [Parent manifest](../results/tlp01/manifest.csv) · [Model pins](../configs/models.json)

Only the released Speech-JEPA predictor passed TLP-01. Its within-recording retrieval was almost saturated even for boundary baselines. Do not read that endpoint as linguistic recovery. This follow-up uses the release's cached EMA representation for a different prediction task. Given a **complete source reading**, predict a different speaker's temporal trajectory for the requested group reading the same text. This is cross-speaker prediction, with no claim about restoring deleted samples. A source reading never appears in its own target group. Full utterance timing is known on the source side. Never supply target duration, frames or speaker during inference.

~~~mermaid
flowchart LR
 S[Complete source reading] --> E[Frozen EMA features]
 E --> B[Average in normalized time bins]
 B --> H[Three-bin temporal predictor]
 A[Requested group] --> H
 H --> O[Predicted trajectory]
 T[Training voices reading same text] --> R[Normalized target time bins]
 R --> L[Squared error]
 O --> L
~~~

## Feasibility gate before conditional training

Use only parent training recordings for the screen. Average each trajectory in 24 equal-count bins to remove global speaking rate. Pauses and local phonetic timing can still differ. On each training speaker fold compare each source to each opposite-sex speaker of a different L1. Rank all texts for that target speaker by squared distance. Compare flattened first-difference cosine of matched readings with the average over wrong texts. Require above-uniform retrieval and positive matched-minus-wrong temporal similarity on each fold. These are necessary checks, insufficient for phone alignment.

EMA targets are temporally centered. To check whether an L1 probe has any signal, concatenate per-channel standard deviation and average absolute first difference of binned trajectories. Fit training-only standardization and logistic regression. Cross-fit within training by holding out an entire speaker fold and half the texts, using the opposite fold and other half to fit, then rotate both halves and folds. Require pooled accuracy strictly above uniform guessing. A failure of any screen blocks conditional fitting and test inspection. Record failure as insufficient evidence for this alignment/readout rather than absence of an accent signal. No alternative binning or probe search.

## If the screen passes

Keep original speaker and text intersections. Fit on every training source with each other requested L1 and a mean target over that group's training voices. At every time step concatenate the three adjacent source bins (replicate endpoints) with the requested one-hot. Compare an unconditional one-hidden-layer GELU regressor, conditional affine, conditional GELU, conditional GELU with permuted requests, and conditional GELU with deranged same-group target texts. Use full-batch AdamW and identical fixed schedules. No post-test tuning. Include unchanged source. Fit the same probe on all unedited training examples. Score original test accuracy, requested group rate, cross-speaker same-text retrieval, first-difference cosine and variance ratio. Assess per speaker, seed and fold.

For each conditional head require gains of five control points versus unconditional and both shuffles, retrieval within two points of unconditional and above the text shuffle, and positive derivative cosine in both folds. Require the held-out probe to beat chance. Failure closes this task. No waveform, identity or causal claims. Save the screen observations separately even on failure.
