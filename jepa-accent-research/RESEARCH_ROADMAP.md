# From pooled editing to temporal prediction

Use the [registry](EXPERIMENT_REGISTRY.csv) for recorded outcomes and [decisions](DECISIONS.md) for interpretation. Preserve the earlier pipeline as a historical branch of the investigation. No automatic restart.

1. Verify recovered evidence and identify missing provenance. Keep old score files immutable. Separate numerical checks from independently reproduced model runs.
2. Close pooled editing with a loss-matched affine falsifier and alternate evaluation geometry. No further architecture search.
3. Inspect the exact release and author implementation. Test whether the pretrained head can operate on context with acoustic samples removed before any normalization.
4. Screen a single masked temporal task. Proceed to requested-attribute prediction only if the screen yields a meaningful task. Stop on leakage, weak supervision or an invalid alignment.
5. Choose an external falsifier before making publication claims. No synthesis or large downloads in this round.

## External validation candidate

The [Edinburgh VCTK v0.92 record](https://doi.org/10.7488/ds/2645) documents speakers reading both shared material and different newspaper texts. Only metadata was inspected. No corpus download or external test occurred. Reserve a single microphone, check missing passages and duplicate or silent clips, split by speaker and passage, and keep passage duration balanced. Test frozen prediction on speech from another recording setup before introducing any new predictor. VCTK regional labels and L2-ARCTIC first-language groups describe different constructs. A shared passage is useful for content-controlled diagnostics but cannot by itself validate a common accent taxonomy. A stronger design would use within-speaker repeated renderings with randomized requested accent and independent listener judgements.

For missing-context prediction include paired holes of equal duration, balanced position and silence, a swapped-context control, and a reference less dependent on surrounding words. Hold out the entire new corpus until analysis code and margins are locked. Budget by timing a few authorized records first. Keep perceptual validation, waveform generation and translation evaluation out of scope until there is evidence of stable prediction and control.

## Current handoff

[CLP-02 and TLP-01](results/TEMPORAL_REPORT.md) are verified by recomputation. The TLP-02 training-only screen is complete. Conditional fits are NOT RUN. Select direction D in the [decision matrix](DECISIONS.md). Before further inference, preregister a paired temporal reversal of the stored decoder output and a rule for rejecting the shortcut explanation. If warranted, use a fresh cohort and a matched local reference. One pilot on a repeatedly inspected corpus is insufficient for a paper. A release-specific metric study needs evidence that the effect persists with other representations.

## Latest continuation

1. Unblock the published Cloud network policy for the authorized private Hugging
   Face bucket, then restore compact mode and verify every selected SHA-256.
2. Execute committed [TLP-03](research/TLP03.md) without changing its endpoints
   after inspecting results. The current implementation has no data-derived outputs.
3. If metric controls pass, freeze and run the bounded
   [TLP-04 context factorial](research/TLP04.md), preserving acoustic exclusion.
4. Only a nontrivial result justifies external replication and mechanism selection.
   Continue targeted primary-source literature verification before novelty claims.

[Current consolidated status](results/PREDICTIVE_MECHANISM_REPORT.md). This supersedes
the prior preference for a metric-only paper; the broader predictive-control
objective remains open. No new experimental phase has completed.

## Executed continuation — supersedes blocked recovery handoff

TLP-03, TLP-04, the support audit, the single-use external test and direct mask
seeding completed. Numerical checks passed; the external statistical gate and
seeding mechanism did not. Do not tune on external LibriSpeech. New private arrays
are preserved locally; their off-host backup is partial pending explicit approval
for the signed S3 transfer host; see the [report](results/PREDICTIVE_MECHANISM_REPORT.md)
and RESUME.md. [TLP-07](research/TLP06_NEXT.md) is NOT RUN and defines a training-only
calibration gate before any further test inference. No validated original method
or independent attribute-control result exists yet; no synthesis is scheduled.

## Latest handoff — TLP-07 gate failed, no test/control expansion

Twelve fixed-schedule calibrated/prior/shuffled/direct fits completed; all cache,
checkpoint, regional score and bootstrap/gate checks passed. Correct context did
not improve structurally blind interiors under the predefined practical margins.
The direct head was worse, but the unchanged near-zero original predictor was
already better than it. Do not call this evidence of a useful retained mechanism.

Stop the present formulation. Keep the 48 fresh recordings sealed. Do not run TLP-08,
probe searches or a two-source implementation to manufacture a positive result.
The [conditional protocol](research/TLP08_CONDITIONAL.md) records the necessary
readout and matched-context prerequisites; current six-speaker validation cannot
alone verify identity against same-L1/same-sex impostors. A later hypothesis needs
a new frozen decision and genuinely new validation data, not altered margins here.

Finish verified off-host preservation only after explicit S3 transfer authorization;
all current artifacts are retained locally and old remote snapshots are unchanged.
[Conditional report](results/CONDITIONAL_PREDICTION_REPORT.md) · [Recovery](RESUME.md).

## INV handoff • supersedes the conditioning roadmap

Use the [InsideSSL review](research/INVARIANCE_LITERATURE_REVIEW.md), [frozen design](research/INVARIANCE_PROTOCOL.md) and [development report](results/INVARIANCE_REPORT.md). Stop the predictive-invariance claim at the development gate. Preserve the layer geometry, target-switch and short-gap results. No adapter rescue, TLP-08, sealed-test use or large benchmark.

A future hypothesis could ask whether prediction error is minimized near the training recipe's ten mask tokens, controlling for overlapping convolution windows, the scored target positions, decoder reach and retained speech dynamics. The four/eight comparison motivated this hypothesis. It cannot confirm it. A new protocol must separate acoustic support from decoder token count and fix prompt and speaker splits before extraction. Only independently stable, nontrivial effects justify external confirmation.

## GEO closeout · 2026-12-15

The [development study](results/GEOMETRY_REPORT.md) reproduced the 6d0fc00 geometry and completed the controlled information tests. GEO-00, GEO-01 and GEO-02 are complete. GEO-03 was conditional and remains unrun. The direction is closed with NO-GO. Earlier suggestions are historical and have no active follow-up in this iteration.

## VOE closeout · 2026-12-16

[VOE-00](research/SURPRISE_LITERATURE_REVIEW.md), VOE-01 and VOE-02 complete. [Pilot evidence](results/SURPRISE_REPORT.md) fails the expansion gate. No held evaluation, linguistic or directional experiment follows. Close this direction. Preserve the stimulus protocol and negative results. Earlier hypotheses stay closed.
