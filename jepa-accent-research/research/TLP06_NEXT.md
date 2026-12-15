# TLP-07 — frozen next-session decision protocol (NOT RUN)

Question: can a very small calibrated query conditioner extract predictive value
from actual context, beyond context-independent query adaptation? This is a
conditional research proposal after the failed TLP-06 direct-seeding rule, not
an established original mechanism. Do not train merely to complete the roadmap.

Mechanism: q_i=m+U V B_i with rank8, U∈R^(768×8), V∈R^(8×768), no biases,
12,288 parameters, frozen student, EMA and upstream decoder. B_i interpolates
visible student boundaries with original timing; its construction never uses
hidden audio or targets. Initialize U=0, V with seed-dependent normal entries
scaled1/sqrt(768). Clean EMA gap references are training targets only.

A conditional input at the mask positions bypasses the original finite decoder
support. The failed parameter-free pilot motivates testing calibration rather than
assuming any boundary vector belongs in the mask-query distribution. ContentVec
and audio-conditioned infilling are close prior art. Low rank is not a novelty
claim; a paper would need a new useful predictive-control property.

No existing test outputs or external LibriSpeech clips may tune this conditioner.
Use only the TLP-01 training portion for this first gate:
* Fit: fold2 speakers, prompts0–5 (36 recordings).
* Validation: fold3 speakers, prompts6–7 (12 recordings), disjoint speakers and texts.
* Central32-frame gaps, whole and inner11:21 evaluation, strict acoustic exclusion.
* Correct context, deterministic cross-speaker/wrong-text context permutation,
  and training-mean context each receive identically sized conditioners and budgets.
  The mean context is computed only on fit rows, with its position interpolation
  retained. Shuffle seed1707. These controls test whether adaptation needs context.
* Seeds17,31,47; AdamW lr1e-4, weight_decay1e-3, batch12, exactly200 epochs;
  loss normalized target MSE +1e-3 mean(query residual²). No architecture or rate
  search, no validation-based epoch choice. Evaluate final epoch only.
* Baselines: released predictor and visible-FFN boundary interpolation, same deletion.

Freeze feature/checkpoint hashes and source before fitting. Decoder weights stay
frozen, but gradients may flow through the decoder to U,V. Save every50 epochs,
stop at10 CPU minutes per variant/seed and report incomplete rather than score
an unannounced shorter training schedule. If the total planned budget is infeasible,
revise and commit the design before examining validation outcomes.

Primary gate: correct-context inner NMSE must improve by>.05 against both the
shuffled-context and mean-context conditioners, with upper95% paired speaker-
bootstrap CI below0 (2000 draws, seed1707), in every fixed seed. Guardrails:
whole-gap NMSE no worse by>.02 than the better original/boundary baseline and
inner velocity improves by>.05 over released. Report all speaker/seed results.
If any condition fails, stop before test inference and record failure. This cohort
is small and the validation has only6 speakers; intervals are descriptive.

If the gate passes, freeze a separate confirmatory context-identity protocol on a
new licensed corpus with matched passages and sham substitutions, plus independently
validated speaker/content readouts. The existing LibriSpeech external cohort is
closed for tuning and is not the new confirmation set. Do not claim that the
previously inspected L2 test set is untouched. No waveform or translation claim
is possible without later direct evaluation.

Inference requires only available speech, gap timing and frozen model; extra work
O(Ldr) and memoryO(dr), with no target speech. The decisive failure mode is that
constant/shuffled adaptation matches the correct-context conditioner, demonstrating
query-distribution adaptation without controllable predictive information.
