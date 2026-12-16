# Decision record

* Preserve early [unpaired work](results/acoustic/mfcc/) for pipeline history. Missing prompt keys rule out paired content tests. The [matched pilot and extension](results/research_journal.md) motivated evaluation of the control–retrieval trade-off. Defer the unfinished encoder sweep. Its extra models do not resolve attribution.
* [CLP-01](results/conditional/REPORT.md) justified a narrow test of loss versus architecture. The two encoders differed at identity and reached different control rates. Neither relative improvement nor raw recall identifies a pretraining effect.
* Adopt a strict raw-sample exclusion test for temporal work. Convolutional overlap, per-record normalization, group normalization and self-attention can each make post-hoc masking misleading.

## CLP-02 · close pooled architecture work

[Direct counts](results/clp02/verification.csv) support the [paired results](results/clp02/effects.csv). A nonlinear advantage failed on both encoders. Under Speech-JEPA the nearest-mean probe also breaks control matching. Neither result establishes formal equivalence. Correct supervision helps both affine and nonlinear predictors relative to shuffled prompts. Gains from the discrimination term are smaller under cosine. Keep the supervision question and retire the pooled architecture claim.

## TLP-01 · retain the released mechanism as a diagnostic

The [original decoder and EMA](research/JEPA_ARCHITECTURE_AUDIT.md) made a strict acoustic exclusion test possible. We used the author's implementation after the failed equivalence attempts. [Prediction error and first differences](results/tlp01/summary.csv) distinguish the released head from the edge baselines, while retrieval saturates. The normalized error is relative to clean energy, so a zero predictor has unit error. A small trained head collapsed. It had much less supervision and different input access. No causal JEPA comparison is licensed.

## TLP-02 · stop before training

The [training-only screen](results/tlp02/screen.csv) supports coarse text alignment. Its held-out L1 readout failed the [locked requirement](research/TLP02.md). A model could exploit such a readout without demonstrating meaningful control. Stop the conditional test. Do not seek another probe on the same evaluation speakers. This leaves the scientific hypothesis unresolved.

## Choice for the next paper

| Direction | Closest precedent and novelty risk | Preliminary evidence and generalization | Cost and translation relevance | Publication decision |
|---|---|---|---|---|
| A · pooled content edits | LinearVC, PACE and shared-prompt prediction limit method novelty | Loss effect survives a linear head. Control is probe dependent on one corpus | Cheap, but removes word order | Close the architecture search |
| B · conditional temporal prediction | ContentVec conditions prediction. Voicebox already supports conditional infilling | L1 screen failed. No conditional estimate | Modest for stored sequences, highly relevant to attribute transfer | Defer until an evaluator generalizes independently |
| C · predictive properties of Speech-JEPA | data2vec 2.0 already uses a similar objective | Strong direct head versus trivial baselines in this checkpoint. No matched pretrained HuBERT head | CPU feasible. Relevant to timing, indirect to translation | Use as an instrument, drop the objective-superiority claim |
| **D · measurement validity in contextual speech prediction** | Bounded evaluation opportunity. Priority unverified | Retrieval tied despite large temporal differences. Check with order destruction and an external corpus | Cheapest falsifier reuses saved predictions. Translation needs order-sensitive preservation | **Preferred study**, contingent on an external test and a wider metric-literature search |
| E · abandon | No original architecture claim remains | Abandon this metric hypothesis if retrieval tracks temporal corruption consistently or fails to transfer | Prevents expensive synthesis on weak proxies | Explicit stopping option |

[Original literature](research/LITERATURE_REVIEW.md) · [Report and next falsifier](results/TEMPORAL_REPORT.md). None of these decisions authorizes a larger download or synthesis.

## Predictive control continuation — recovery blocked

The current authorized direction is predictive mechanism understanding and control;
metric validity is a prerequisite, not a commitment to a metric-only paper.
TLP-03 is preregistered and its implementation prepared, but NOT RUN because the
Cloud proxy denied Hugging Face and the published policy rejected the grant.
Do not substitute old scalar moments for the missing frame tensors. TLP-04's
availability × horizon factorial is proposed; TLP-05 and TLP-06 remain conditional.
No new scientific result or method novelty is established. See
[consolidated report](results/PREDICTIVE_MECHANISM_REPORT.md).

## Executed continuation — recovery resolved, gates retained

The user applied the missing network grants; private restoration and SHA checks
succeeded with a workspace Xet cache. This supersedes the earlier blocked status.
TLP-03 rejected the frozen reversal-insensitivity criterion, but constant outputs
still retrieved97.92%. TLP-04 showed horizon-dependent bilateral benefits at equal
key count; this does not identify speaker or linguistic control. The decoder-radius
check verified a known support limit, not novelty. TLP-05's external5-point transfer
gate failed despite high constant retrieval. TLP-06's direct mask seeding worsened
error at both fixed strengths. Stop that mechanism; no test-driven tuning.

Do not claim a validated original method or successful translation. Preserve the
broader predictive-control question and use the [TLP-07 gate](research/TLP06_NEXT.md)
only as a proposed next decision, not automatic authorization to train this round.
[Full evidence and costs](results/PREDICTIVE_MECHANISM_REPORT.md).

## TLP-07 — stop calibrated boundary-query conditioning after validation

The original next-session protocol was retained and a separate pre-fit amendment
added an expanded disjoint cohort, a full-capacity positional prior, a direct-head
falsifier, short-gap guardrails and sealed new recordings. Fit-only preflight passed
gradient, identity, exclusion, frozen-weight and crop checks; runtime selected the
fixed 200-epoch schedule. Twelve 12,288-parameter fits completed without a rescue.

Correct conditioning failed 12/27 checks. Every seed missed practical inner-error
gains over Original/prior/shuffled and the velocity gain. Pooled blind-inner NMSE
was 1.000064 versus 0.999873 Original; velocity 0.002101; variance ratio 0.000131.
Beating boundary interpolation and the direct head cannot rescue this failure.
The unchanged original also beats the direct head and is near the unit NMSE of a
zero predictor, so this comparison is not useful learned-context evidence.

Short gaps were protected, but the main inaccessible-interior objective failed.
Independent numerical checks passed; no implementation defect justified another
optimizer/architecture attempt. Stop this method branch. The 48 sealed test clips,
TLP-08 readouts/interventions and the two-source model are NOT RUN. This rejects
advancing one fixed formulation, not all predictive conditioning or the long-term
translation objective. No attribute-control or novelty claim is supported.

The complete local evidence is hash-inventoried and staged; off-host transfer still
requires the pending explicit S3 authorization. No workaround was attempted and no
old evidence was deleted. [Full report](results/CONDITIONAL_PREDICTION_REPORT.md).

## INV-00–05 • revise the hypothesis

InsideSSL covers layer-wise acoustic robustness. Our 48-clip paired development study found no reliable reduction of noise sensitivity from EMA target to masked prediction. The primary contrast changed sign by horizon, the eight-frame interval spanned zero, and the nearest prespecified smoother missed the fidelity tolerance. Constant-output retrieval remained saturated. Reject advancement, preserve exploratory rate profiles, and keep the TLP-07 test sealed. Clean vector geometry and differing mask lengths deserve controls in any redesign. No objective-level or linguistic abstraction claim follows. [Evidence](results/INVARIANCE_REPORT.md)

The original complete staging directories are absent from the current checkout. A read-only partial restore matched 96/390 predictive payload entries. No remote completion marker or conditional snapshot was found. No signed S3 grant was assumed.

## GEO-00 to GEO-03 · 2026-12-15

**NO-GO.** At the final layer a shared offset accounts for the large clean soft-score change. The residual covariance concentrates, while the post-translation temporal share actually falls. The paired excess in phone skill gap (+.051) falls short of .10 and differs in sign against individual peers. Verification excess (−.033) is uncertain. L1 transfer is descriptive. [Evidence](results/GEOMETRY_REPORT.md) · [Decision table](results/geometry/gates.csv). Close this direction. No independent run or submission.

## VOE-00 to VOE-04 · 2026-12-16

**NO-GO.** [Speaker-context pilot](results/SURPRISE_REPORT.md) at a fixed EMA target gave ΔS +.0819 and .667 directional accuracy. Nearest EMA tied, MFCC distance reached .750, and the restricted-support and isolated-reference controls failed .60 accuracy. The [gate](results/surprise/pilot/gate.csv) rules out expansion. VOE-03 and VOE-04 remain unrun. No claim about probability, streaming, semantics or causal training-objective advantages.
