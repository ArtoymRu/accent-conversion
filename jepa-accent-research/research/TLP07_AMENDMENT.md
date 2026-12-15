# TLP-07 amendment A — frozen before new model fitting or validation

The original research/TLP06_NEXT.md remains unchanged. This amendment supersedes
its small-cohort design for this session, following the new user request. Changes
are necessary to include a direct-head falsifier, stronger context-independent
capacity control, short-gap guardrails and genuinely new final-evaluation recordings.
It does not change any historical negative result.

## Question and model

Does calibrated conditioning add context-dependent predictive value to the frozen
released decoder, beyond equally sized query priors and a direct predictor?
Use q_i=m+UVB_i, d=768,r=8 (12,288 trainable weights, no biases), U=0 and
V~Normal(0,1/sqrt(768)). B_i interpolates the nearest valid visible student states
with u=(i+2)/(L+3). All encoder, EMA and original decoder weights stay frozen.
Penalize normalized query residual energy with lambda=.001:
NMSE + .001 mean((UVB/RMS(m))²). This makes the penalty meaningful in the measured
mask-query geometry after the prior large distribution-shift failure. No target
or hidden audio enters query construction.

## Minimum baselines

* Original released decoder and visible-FFN boundary interpolation (no fitting).
* Context-independent query prior:16 learned768-dimensional knots, linearly
  interpolated in normalized gap position;12,288 independent parameters, initialized
  zero. This replaces the old mean-input factorization, whose effective capacity
  would be much smaller than its nominal count. Same frozen decoder and regularizer.
* Shuffled-context UV: identical adapter/optimizer with a fixed within-role mapping
  that changes both speaker and utterance, preserving horizon and input shape.
  Only the conditioning B changes; the decoder's ordinary visible context remains.
* Correct-context UV.
* Direct lightweight cross-attention head: Q=B Wq, K=Zvisible Wk,
  V=Zvisible Wv; H=softmax(QKᵀ/sqrt(4))V Wo. Four768×4 or4×768 matrices =12,288
  parameters. It receives the SAME visible student tokens and B, but no pretrained
  decoder or teacher features. Wo=0; other matrices seeded fan-scaled normal.
  Same primary NMSE, data exposure, AdamW and update count; no query penalty because
  it produces targets rather than queries. Its compute advantage is reported.

## Data and caches

Use existing authorized L2-ARCTIC derivative, pinned b7261545bc4e4a02910e9c85c659eb866e00db7a.
Fit: folds2,3 (12 speakers),12 shared eligible old-panel prompts starting at
prompt16. Validation: fold1 (6 speakers),6 different eligible old-panel prompts
starting at prompt28. These previously analyzed speakers/prompts are DEVELOPMENT
material, not independent confirmation. Final test: fold0 (6 speakers), up to8
shared eligible utterance IDs absent from the entire old2088-recording panel, with
normalized transcripts absent from that panel. Sort candidates by ID; retain only
prompts for which all selected role speakers have mono16kHz clips of1.8–8s.
If fewer than8 qualify, retain the available count and report it before fitting.
No rebalancing after outcomes. Freeze manifests and all split hashes before fitting.
No old LibriSpeech test clips are used. No final-test features or predictions are
computed unless the validation gate passes.

For each training/validation clip, cache separate strictly deleted8-frame and
32-frame contexts and clean EMA references (clean pass reused across horizons).
Raw deletion precedes all normalization/convolution, exclude overlapping keys.
Cache only the decoder-relevant window of L+24 positions, original mask-filled
queries, B, target, original output and visible-FFN baseline. Prove cropped-window
parity with the full original decoder within1e-4; retain original positions in the
student encoder. Each key includes waveform SHA, checkpoint/extras/module hashes,
preprocessing contract, extraction-source hash, config hash and package versions.
Atomic writes, per-file checksum and input-substitution checks are mandatory.

Regions: whole; boundaries (all frames except structural blind interior); inner
long-gap offsets11:21, exactly10 frames. Short gaps have no blind interior; do not
invent an inner score for them. Metrics: NMSE, velocity cosine, centered cosine,
temporal variance ratio. Retrieval is optional and cannot establish intelligibility.

## Engineering pilot and fixed budget rule

Before training, use two FIT recordings only to verify initialization identity,
nonzero U gradients through the frozen decoder, zero frozen gradients, no frozen
updates, correct alignment, deterministic reconstruction, exact hidden-sample
exclusion and crop parity. Measure extraction and20 optimizer steps on FIT data;
these engineering steps are discarded and cannot choose hyperparameters by quality.
Record input/mask/residual geometry, peak memory and extrapolated runtime.

Batch12; AdamW lr1e-4, weight_decay.001; seeds17,31,47. Equal epoch/update schedules
for all four trained variants, both horizons equally weighted. Default200 epochs.
After timing only, freeze E=min(200, largest multiple of10 predicted to fit all
12 fits in45min), minimum50. If even50 is infeasible, pause and preserve rather
than silently reduce. No validation-based epoch/strength selection. Save every25
epochs and on budget exits; optimizer/RNG and cache fingerprints support exact
resume. Per-fit hard limit10min; total fitting limit60min. Record actual times.

## Validation decision (before examining any validation predictions)

Correct UV must improve long-inner NMSE by>.05 against EACH of original, boundary,
query-prior and shuffled UV, with upper95% paired speaker bootstrap CI below0 in
EVERY seed. Use2000 resamples,seed1707. It must improve inner velocity by>.05 over
the original predictor in every seed. Whole-long error may not worsen by>.02
against the better original/boundary baseline. Short whole NMSE may not worsen
by>.02 against original, upper95%CI <=.02, every seed. No metric or seed selection.

Direct-head attribution gate: correct UV must additionally improve long-inner
NMSE by>.02 over the direct head, upper95%CI below0, every seed, to establish useful
retention of the JEPA decoder in this pilot. If the direct head matches/exceeds it,
report that and stop this mechanism branch. Passing reconstruction endpoints is
not proof of meaningful linguistic/speaker information.

A failed gate stops test evaluation, TLP-08 and selective-control implementation.
No hyperparameter rescue. One engineering correction is permitted only for a
verified bug or identifiable optimization defect, with old outputs preserved and
an amended protocol committed before any retry. A negative scientific result is
not an engineering defect.
