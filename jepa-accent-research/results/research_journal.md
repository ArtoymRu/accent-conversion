# Research journal · Speech-JEPA and accent transport

Entries follow the actual order of the run. The [execution ledger](logs/execution.csv) records UTC timestamps. See [historical provenance](logs/original/README.md) for the distinction between exploratory and instrumented runs. This journal is regenerated from artifacts by [src/journal.py](../src/journal.py). The [protocol](../REPRODUCE.md) records the design.

## Starting point

We kept the earlier [synthetic vectors](pilot/synthetic/) and [unpaired acoustic results](acoustic/mfcc/) intact. The acoustic table lacked prompt IDs. It could not tell us whether a transformed vector still picked out the same sentence in another voice. We chose to recompute MFCC on exactly the same recordings as the neural encoders.

The [machine](environment.json) exposed 3 logical CPUs with a 2-core quota and 8 GiB of RAM. We used sequential CPU inference. The [audit](logs/audit.md) established the Speech-JEPA objective from the authors' code and model card. A separate publication for these exact weights remains unverified.

## Finding comparable recordings

We found a [manual derivative](../SOURCES.md) with time-aligned perceived phones. There were 3,599 scripted recordings and 99 shared prompt IDs. Reading the texts changed the plan. 12 shared IDs had more than one transcription. Some differences were contractions. One alternated between *quietly* and *quickly*. Accepting these pairs would make apparent content errors ambiguous. We retained 87 exact matches and 2,088 eligible files. [Transcript audit](logs/transcript_audit.csv) · [Sampling frame](dataset_manifest.csv)

## First real recordings

We processed the [same sample](logs/benchmark_sample.csv) twice per frontend. The [first benchmark](logs/original/runtime_benchmark.csv) measured neural forwards between 0.61 and 0.81 seconds per file and maximum repeat error 0. We stored mean vectors and retained frames at annotated phone centers for the initial prompt panel. The later [logged repeat](runtime_benchmark.csv) also checked exact agreement against the original cache. Timing varies with machine load. Private archive export overlapped the logged JEPA benchmark.

## A split can change the story

In the [Speech-JEPA pilot](pilot/jepa_probes.csv), mid-depth L1 accuracy ranged from 46.9% to 96.9% across held-out speaker folds. A single split could have told either a disappointing or a spectacular story.

At mid-depth Speech-JEPA scored 78.1% on L1 versus 76.6% for HuBERT. But cross-L1 prompt retrieval reversed the order at 67.2% versus 80.5%. The question mattered. [Pilot comparison](pilot/model_comparison.csv)

## Completed 128-recording pilot

The [pilot](pilot/layerwise_metrics.csv) used 8 speakers and 16 prompts. At state 6 data2vec retrieved the matching prompt in 96.9% of searches. Its phone accuracy was 53.9%, below Speech-JEPA at 66.0%. Matching two readings of a sentence and classifying individual phones measure different properties.

The strongest warning came from [transport](pilot/transport_comparison.csv). For Speech-JEPA at state 6 the target rates were 100.0% after centroid shift and 100.0% after entropic transport. Recall@1 was 67.2% and 29.7% respectively. Entropic transport reduced paired error while losing many nearest-neighbor matches. A single score would obscure the trade-off.

[Fold estimates](pilot/transport_folds.csv) · [Paired effects](pilot/paired_effects.csv) · [Figures](pilot/figures/) · [Original console output](logs/inference_pilot.txt)

## Can this be rerun if a host disappears?

A pinned revision identifies bytes but cannot keep a third-party host online. We added an [offline export](../REPRODUCE.md#private-offline-preservation). The [pilot manifest](logs/pilot.sha256) lists 657 verified files. An initial cross-device hard-link failure led to a copy fallback. Staging should be copied to separate storage for an independent backup.

## Replaying the analysis

We retained the exploratory logs and added per-process commands, source hashes, timestamps, separate stdout and stderr, split indexes and predictions. The [independent check](pilot/verification.csv.gz) performed 6,453 comparisons. Maximum absolute discrepancy was 3.76e-10. The most stringent comparisons use the per-sample predictions, while transport is independently aggregated from the directed-pair evaluations.

## First numerical failure

The [original extension run](logs/runs/extended-mappings-jepa/stderr.txt) stopped rather than accepting a Sinkhorn coupling outside tolerance. We preserved the original error and added a log-domain dual Newton fallback that solves the same training-only problem without changing epsilon or the stopping tolerance. The failed attempt contributes no reported metric.

## Extended · 384 recordings

With 6 L1s and 16 prompts, Speech-JEPA reached 48.2% mid-depth L1 accuracy. The best mid-depth neural cross-L1 retrieval was 94.5% for data2vec. The gallery size varies with the prompt count, so absolute recall is not directly comparable between panels.

At the same JEPA state, recall after centroid shift was 66.8%, compared with 62.6% for Gaussian OT and 35.5% for entropic OT. [Model metrics](extended/model_comparison.csv) · [Transport](extended/transport_comparison.csv) · [Verification](extended/verification.csv.gz)

## Scale

Full-panel per-encoder JEPA and HuBERT experiments completed; see [per-model records](pause.md). The five-encoder comparative analysis is incomplete and paused.

## Paused after HuBERT

Speech-JEPA and HuBERT reached the full matched panel and passed their per-encoder checks. WavLM was interrupted at the user’s request. [Pause inventory and numerical outputs](pause.md) · [Resume instructions](../RESUME.md). No automatic restart.

## CLP-01 · Frozen conditional prediction

2026-12-14 UTC · [Run order, commands, Git revisions and wall times](conditional/execution.csv) · [Scope and sources](../research/LITERATURE_REVIEW.md)

We recovered the [paused branch](pause.md) with no active extraction. The two complete caches made a direct experiment possible. We left the incomplete baseline work paused. The [input audit](conditional/cache_audit.csv) verified 4,176 files. The [first preparation](logs/runs/clp01-prepare/stderr.txt) stopped when hashing a configuration path. We normalized the path and [repeated the checks](logs/runs/clp01-prepare-retry/). A compact private panel contains only the needed means and audio hashes. An additional workspace copy shares the same storage lifetime.

We changed the question after reading the competing papers. Can correct prompt supervision add something beyond shifting a group mean? We [separated speakers and texts](conditional/splits.csv), fit residuals and shuffled controls, and recorded [validation choices](conditional/selection.csv) in 33.39 seconds. The [gate and strengths](https://github.com/ArtoymRu/accent-conversion/commit/c27f22506189abc69cf786e529c88eeaca3b3200) were pushed before testing. The [test](logs/runs/clp01-test/) took 45.29 seconds. The learned weights matched the validation fits.

The [first independent audit](logs/runs/clp01-verify/stderr.txt) asked a direction curve for cosine. Cosine exists only in the selected predictions. We checked the curve's recorded metrics and checked cosine in the selected-point tables. The [retry](logs/runs/clp01-verify-retry/) passed. Neither fix changed any fitted head or operating point.

The [paired comparison](conditional/effects.csv) gave a helpful split decision. Relative to centroid the change in recall was +4.11 points for Speech-JEPA and +1.46 for HuBERT. HuBERT had the stronger absolute retrieval. Some speaker folds were poorly matched for control. We will test the role of the objective and evaluator before expanding the architecture. [Full report and plots](conditional/REPORT.md) · [Next steps](../research/NEXT_STEPS.md)

## CLP-02 · Close pooled editing

[Recovery](../research/RECOVERY.md) found the complete private pooled panel and no independent backup evidence. Historical phone centers could not supply the sequences needed for temporal work. We preserved the paused five-way run.

[Validation](logs/runs/clp02-validation/) and [locked test](logs/runs/clp02-test/) reused the parent choices and added loss-matched affine heads. Adding text discrimination to the affine model changed Euclidean R@1 by +3.53 points on Speech-JEPA and +3.64 on HuBERT. The [alternate readouts](clp02/effects.csv) changed apparent comparability. We closed the nonlinear claim after [independent counting](clp02/verification.csv) and [selection replay](clp02/choice_check.csv).

## TLP-01 · Test the actual masked predictor

The [architecture audit](../research/JEPA_ARCHITECTURE_AUDIT.md) located the predictor and EMA transformer in separate weights. Two [functional](logs/runs/tlp01-smoke-jepa/) [attempts](logs/runs/tlp01-smoke-jepa2/) failed numerical parity. We loaded the actual upstream decoder and checked exact reloads and hidden-sample substitution. We committed the [raw-gap contract](../research/TLP01.md) before extraction.

The released head passed [both held-out folds](tlp01/fold.csv). Its normalized error was 0.405 versus 1.220 for interpolation, despite matching retrieval. That divergence moved the priority from editing architectures to testing measurement validity. [Checks](tlp01/verification.csv) · [Wall times](recovery/ledger.csv)

## TLP-02 · Stop at the training screen

Text matching survived normalized-time binning, but the [cross-fitted L1 probe](tlp02/screen_probe.csv) scored 16/96. The [independent recount](tlp02/verification.csv) confirmed the blocked decision. Conditional fits and evaluation are NOT RUN. The same corpus has now informed several research decisions. Require fresh material for confirmation. [Report](TEMPORAL_REPORT.md) · [Decision record](../DECISIONS.md)

## TLP-03–06 · Predictive mechanism continuation

Initial private recovery failed at the network proxy and then at the default
read-only Xet cache; after the user applied grants and a workspace cache path,
the compact and JEPA-only model snapshots passed SHA-256 checks. All failure logs
remain. No paused five-encoder run restarted.

TLP-03 evaluated96 saved gaps: reversal reduced retrieval 98.96%→85.42%, rejecting
the frozen reversal-insensitivity criterion; constant predictions retained 97.92%
with no temporal dynamics. TLP-04 ran 288 matched availability/horizon interventions
on 24 recordings, with exact raw-sample exclusion and original-forward parity.
Bilateral benefit varied with horizon. The decoder support audit confirmed its
known finite context reach; this is not architectural novelty.

The single-use 64-recording external test failed its locked 5-point transfer
criterion despite 95.31% constant retrieval. TLP-06's fixed mask-seeding mechanism
also failed; both strengths increased error. No new training, synthesis or
validated attribute control. [Report](PREDICTIVE_MECHANISM_REPORT.md) · [Checks](predictive_verification.csv)
· [Actual clocks](predictive_execution.csv) · [Next frozen gate](../research/TLP06_NEXT.md).

**Private off-host backup is incomplete.** Expected payload: 391 files, 184,452,657 bytes; 376 latent-feature NPZs plus source, configs, notices and manifests, no raw audio or weights. The new prefix `PREDICTIVE-01ba54851e83/` has 64 observed files and no completed remote checksum manifest. Hub upload redirected to `s3.us-east-1.amazonaws.com`; automatic approval review rejected allowing that destination because the private payload was not explicitly authorized to S3. The client was stopped (recorded exit−15). All local files still match the staged SHA-256 manifest; no remote roundtrip verification is claimed. [Planned inventory](predictive_backup_files.csv). The older verified HF snapshot is unchanged. Explicit approval for this signed transfer host is required before retrying a new immutable prefix.

## TLP-07 · Calibrated predictive context

The original next-session protocol was preserved and a separate amendment added
expanded disjoint data, a full-capacity positional-prior control, a direct attention
head and short-gap guardrails. Frozen manifests contain 144 fit, 36 validation and 48
sealed test recordings. Existing latents were insufficient as decoder input states;
strictly excluded student states were cached once per required horizon.

Fit-only preflight passed identity, gradient, frozen-weight, exclusion and crop
checks. The timing rule fixed 200 epochs without validation selection. Four models
with 12,288 trainable weights each use three seeds. The calibrated mechanism failed the frozen validation gate (12/27 checks failed). The sealed test and TLP-08 remain NOT RUN. No hyperparameter rescue or second architecture search was conducted.

[Generated report](CONDITIONAL_PREDICTION_REPORT.md) · [Checks](tlp07/verification.csv)
· [Actual commands and clocks](tlp07/execution.csv) · [Amended protocol](../research/TLP07_AMENDMENT.md).

**Off-host preservation remains blocked pending explicit S3 transfer authorization.** No new upload or endpoint workaround was attempted. The earlier PREDICTIVE prefix has 96 files in the new read-only audit (the earlier report observed 64); it still lacks a completed checksum manifest. The complete prior 390-file payload (plus its checksum manifest) passed local SHA checks. The latest immutable local `final` stage contains 1023 files, 341,832,064 payload bytes at `cache/conditional-preservation/CONDITIONAL-final-80861d5973c1-05eede5b2e`; manifest SHA-256 `05eede5b2e65abc2ca7f78618e530e3f47454b25207395d6a52b84fb8891ada9`. The supported authorization question was issued at session start and remains pending. The final-stage descriptor, when present, includes all new reusable arrays, heads, results and recovery/provenance files; it is not a remote completion marker. All old arrays, weights and new checkpoints remain local. No local evidence was deleted. A remote restoration test cannot be claimed before authorized transfer. The older verified JEPA-f440cf3 snapshot is unchanged.

## INV-00–05 • Invariance and temporal selectivity

Recovered the research tip with no old ignored caches. Verified the older private manifest, 96 partial predictive files and pinned model inputs. No completed newer stage was available. Direct publication access failed. The complete InsideSSL source text and released code differed on scoring and augmentation probabilities. We retained both equation variants and verified code parity. [Source audit](../research/INVARIANCE_LITERATURE_REVIEW.md).

After the waveform pilot, froze the [protocol](../research/INVARIANCE_PROTOCOL.md). Four Base encoders on 48 fit clips, strict masked prediction at 4/8 frames and a validated eight-clip rate screen ran without training. The expected invariance contrast failed to generalize across horizons. Clean discrimination collapsed near the last Speech-JEPA layers even with identical signals. Removing a mean from other speakers and texts recovered much of the sampled-frame score. An exploratory identical-target check yielded lower NMSE at eight frames than at four. These diagnostics motivate a geometry study, without changing the failed advancement rule. Constants again saturated retrieval. No independent test. [Report](INVARIANCE_REPORT.md) · [Ledger](invariance/execution.csv) · [Inventory](invariance/private_files.csv).

## 2026-12-15 · GEO development decision

We verified the INV inventory, checked the old bucket manifest and located only sparse clean frames. Mohamed et al. and earlier predictive-coding work narrowed the question to excess over other speech encoders. We froze [the protocol](../research/GEOMETRY_PROTOCOL.md) at 55e7ac2 before full extraction. All sparse reference states matched exactly. The 48 recordings yielded 1,756 usable manual phone intervals.

We found a shared offset plus a distinct reduction in within-recording covariance rank. Removing the offset restored the soft score. The utterance-specific share declined to .015 and the controlled content and identity contrasts failed. An exploratory scale and bias reconstruction confirmed that the final LayerNorm affine parameters alone cannot explain the offset. [Evidence and intervals](GEOMETRY_REPORT.md) · [Execution](geometry/execution.csv) · [Inventory](geometry/artifact_inventory.csv). NO-GO. No independent confirmation, external backup or new research direction.

## 2026-12-15 to 16 · VOE fixed-reference pilot

The video evaluation and speech perception screen motivated a reciprocal context swap. We selected 12 dyad-text events by manual triphone timing without scoring and reviewed the nearby phone sequences. Protocol 8781e54 preceded model extraction. Each of 24 fixed EMA references was reused across six contexts per support condition. Both the direct and independently reconstructed inputs passed hidden-sample checks. We resumed verification from saved tensors, without another teacher run.

The mean speaker contrast was positive in all four dyads. Matched reconstruction improved over linear interpolation but the swap contrast barely differed. Both the near-boundary restriction and isolated target reduced accuracy below the frozen threshold. [NO-GO report](SURPRISE_REPORT.md) · [Pilot matrix and contrasts](surprise/pilot/) · [Execution](surprise/execution.csv) · [Inventory](surprise/artifact_inventory.csv). No expansion or new private transfer.
