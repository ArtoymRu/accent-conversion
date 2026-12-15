# Support-aware conditional predictive speech representations

## Strongest supported conclusion

The calibrated mechanism failed the frozen validation gate (12/27 checks failed). The sealed test and TLP-08 remain NOT RUN. No hyperparameter rescue or second architecture search was conducted.

Correct-context blind-interior NMSE was 1.000064, versus 0.999873 for the original predictor. Its velocity cosine was 0.002101, and temporal variance ratio 0.000131. A zero predictor has NMSE=1 by definition; this is an analytical reference, not a newly selected comparator. In this run the conditioned interior remained at that unit-error scale with negligible dynamics. The unchanged original predictor also outperformed the direct head, so the passed direct-head comparison does not establish useful learned conditioning or an objective-level JEPA advantage. Small gains over a learned positional prior fell far short of the frozen practical margin; no equivalence or universal impossibility claim is made.

This is a bounded test of calibrated acoustic queries in one released Speech-JEPA
model. It is not evidence of accent conversion, speaker preservation, intelligible
speech generation, selective attribute control or translation. Improved latent
reconstruction alone would not establish originality.

## 1. Preservation and recovery

**Off-host preservation remains blocked pending explicit S3 transfer authorization.** No new upload or endpoint workaround was attempted. The earlier PREDICTIVE prefix has 96 files in the new read-only audit (the earlier report observed 64); it still lacks a completed checksum manifest. The complete prior 390-file payload (plus its checksum manifest) passed local SHA checks. The latest immutable local `final` stage contains 1023 files, 341,832,064 payload bytes at `cache/conditional-preservation/CONDITIONAL-final-80861d5973c1-05eede5b2e`; manifest SHA-256 `05eede5b2e65abc2ca7f78618e530e3f47454b25207395d6a52b84fb8891ada9`. The supported authorization question was issued at session start and remains pending. The final-stage descriptor, when present, includes all new reusable arrays, heads, results and recovery/provenance files; it is not a remote completion marker. All old arrays, weights and new checkpoints remain local. No local evidence was deleted. A remote restoration test cannot be claimed before authorized transfer. The older verified JEPA-f440cf3 snapshot is unchanged.

[Local preservation audit](tlp07/preservation_inventory.csv) · [Read-only remote audit](tlp07/remote_audit.txt) · [Versioned stage inventory](tlp07/snapshot_final_files.csv)
· [Artifact dependency inventory](tlp07/artifact_inventory.csv) · [Environment](tlp07/environment.txt)
· [Installed versions](tlp07/dependency_versions.txt). The protected HF_TOKEN binding
was checked only as a boolean and never displayed. All work stayed on the existing
research branch; no five-encoder sweep or paid resource restarted.

The staging/transfer helper copies immutable payloads, generates SHA-256 manifests,
verifies every local file, checks existing remote bytes before resuming, validates
remote inventory/sizes, downloads every file into a separate restoration directory,
and publishes COMPLETE only after full hash verification. These are implemented
capabilities; the remote steps are not executed without destination authorization.

## 2. What ran and what remains conditional

* Phase 0 audited 390 prior staged artifacts and the pinned older manifest, checked
  local storage, credentials binding, process state and remote Git head. New immutable
  local staging preserves the older evidence independently of later code changes.
* Metadata-only selection locked 144 fit, 36 validation and 48 test recordings.
* Extraction produced strictly excluded 8-frame and 32-frame contexts for all fit
  and validation recordings. One clean EMA pass per clip was reused across horizons.
  The old cached FFN proxies were insufficient as student decoder inputs; they were
  not silently substituted. Pilot versions are retained, not overwritten/deleted.
* A FIT-only pilot verified gradients, identity initialization and frozen weights,
  measured timing/geometry and fixed the common 200-epoch schedule without consulting
  validation. Its 20 optimizer steps per model were discarded.
* Four models ×3 fixed seeds form 12 main fits. Completed fits at generation: 12.
* Validation is scored only after all 12 fits complete. There is no epoch selection.
* Test inference, readout fitting and TLP-08 require the frozen validation gate.
  A selective two-source mechanism is a conditional protocol, not an implemented result.

[Original protocol](../research/TLP06_NEXT.md) · [Pre-fit amendment](../research/TLP07_AMENDMENT.md)
· [Locked configuration](../configs/tlp07.json) · [Fixed schedule](../configs/tlp07_training.json)
· [Recorded commands, commits and clocks](tlp07/execution.csv). The original next-session
protocol remains byte-identical to commit bb3aba7; changes were made in a separate
amendment before fitting. Pre-training compilation/pilot corrections are documented
in [engineering notes](tlp07/engineering_notes.md), not presented as scientific results.

## 3. Data separation and information access

| role | recordings | speakers | prompts | min_s | median_s | max_s |
| --- | --- | --- | --- | --- | --- | --- |
| fit | 144 | 12 | 12 | 1.9600 | 3.5708 | 5.6500 |
| test | 48 | 6 | 8 | 1.8944 | 2.8850 | 5.2081 |
| validation | 36 | 6 | 6 | 2.1458 | 2.8564 | 4.7985 |

Dataset: authorized L2-ARCTIC manual derivative at
`b7261545bc4e4a02910e9c85c659eb866e00db7a`, CC BY-NC 4.0. No new corpus download.
Fit uses folds 2,3; validation fold 1; sealed test fold 0. Speakers, utterance IDs,
normalized transcripts and audio hashes are disjoint across roles. The new test
clips are absent from the old 2,088-recording manifest and recorded temporal inputs.
Their headers/hashes were inspected for eligibility; no model outputs were used.
The older pooled panel makes the fit/validation cohort development material.
The previous LibriSpeech external test is never a training/tuning input.

The inherited folds make fit sex-balanced, validation female-only and test male-only;
this limits population inference. Common prompts create dependencies beyond the
speaker bootstrap. Duration was restricted to 1.8–8 s before outcomes. Availability
and preprocessing are identical within each paired method contrast. Targets remain
contextual and time-normalized teacher FFNs, not phonetic truth or clean waveforms.

For both horizons, unavailable raw samples are erased before processor/group
normalization and convolution. Overlapping convolution keys are excluded. Cached
student states retain original positions. Every extraction checks exact hidden-
sample substitution and crop/full decoder agreement within 1e-4. A window of L+24
positions preserves the radius 12 decoder's complete dependency support. Targets
and model inputs come from separate clean/deleted passes. Cache contracts include
audio, model/extras/source/config/preprocessing hashes and package versions.

## 4. Architecture and controls

`q_i=m+UVB_i`, U∈R^(768×8), V∈R^(8×768), B_i=(1-u_i)z_left+u_i z_right,
u_i=(i+2)/(L+3). U starts at zero and V at seeded fan-scaled Gaussian values.
The initial adapter is exactly the original predictor while U has nonzero gradients.
The encoder, EMA and 619,776-parameter original decoder remain frozen.

```mermaid
flowchart LR
 A[Strictly visible acoustic context] --> E[Frozen student encoder]
 E --> Z[Cached visible decoder states]
 E --> B[Boundary context B with original timing]
 B --> C[Correct or shuffled low-rank query conditioner]
 C --> Q[Mask token plus learned residual]
 Z --> P[Frozen upstream decoder]
 Q --> P
 P --> H[Predicted gap]
 B --> D[Parameter-matched direct attention head]
 Z --> D
 D --> J[Direct gap prediction]
 T[Separate clean EMA pass] --> Y[Teacher gap target]
 H --> L[Same primary normalized error]
 J --> L
 Y --> L
```

| Model | Trainable parameters | Information and purpose |
| --- | --- | --- |
| Original |0| Released decoder on deleted context |
| Boundary |0| Interpolated visible-only student FFN proxy |
| Query prior |12,288|16 independent 768-dimensional time knots, no acoustic conditioner |
| Shuffled UV |12,288| Same adapter; both donor speaker and text changed within role/horizon |
| Correct UV |12,288| Correct boundary context, original frozen decoder |
| Direct head |12,288| Four rank 4 Q/K/V/output matrices, same visible states and B, no decoder |

The query-prior control replaces a factorized constant-input model whose effective
capacity would be below its nominal parameter count. It can learn a full positional
template. The direct head is essential to testing retention of the pretrained
mechanism. Equal trainable counts do not equalize pretrained capacity, functional
rank, optimizer geometry or inference FLOPs. In particular, the direct head's
output projection has rank 4 while the adapter's query residual has rank 8 followed
by a pretrained nonlinear decoder. No causal JEPA-objective superiority follows.

Fixed within-role cyclic derangements change speaker AND text and preserve exact
input/horizon distributions. [Fit mapping](tlp07/shuffle_fit.csv) · [Validation mapping](tlp07/shuffle_validation.csv).
The shuffled model keeps ordinary original visible context and changes only B;
inside structurally blind positions, conditioning supplies the additional channel.
The timing pilot relaxed wrong-text only for two different-speaker fit examples;
its discarded outputs never train the main models or enter validation.

## 5. Optimization, geometry and costs

Every trained variant uses AdamW lr1e-4, weight_decay.001, batch12, seeds17/31/47,
and 200 epochs, with both horizons equally represented. This is 4,800 updates per
fit. All use the same primary per-example normalized squared error. Query-based
models add .001 mean(residual²)/RMS(m)²; the direct target predictor has no query
penalty. The regularizer controls query distribution shift, not target leakage.
There was no validation-based epoch, strength or architecture selection. A fixed
update budget does not establish optimizer convergence or equal functional capacity;
no slow-learning direct head was retuned or given an extra outcome-driven budget.

FIT-only preflight mask RMS=0.069219, B RMS=0.903258,
visible-state RMS=1.634608, teacher RMS=0.499521.
Initial U gradients were nonzero, V's initial gradient was zero as expected when
U=0, frozen gradients were absent and frozen decoder hashes stayed identical.
[Preflight](tlp07/preflight.csv) · [Timing](tlp07/pilot_timing.csv)
· [Geometry](tlp07/pilot_geometry.txt). Extrapolated fitting cost was
1316.85 s. Pilot peak RSS was 614.9 MiB.

| method | seed | epochs | parameters | elapsed_s |
| --- | --- | --- | --- | --- |
| prior | 17 | 200 | 12288 | 151.2118 |
| shuffled | 17 | 200 | 12288 | 150.6357 |
| correct | 17 | 200 | 12288 | 157.8817 |
| direct | 17 | 200 | 12288 | 18.2343 |
| prior | 31 | 200 | 12288 | 151.2204 |
| shuffled | 31 | 200 | 12288 | 169.2067 |
| correct | 31 | 200 | 12288 | 159.7555 |
| direct | 31 | 200 | 12288 | 20.5498 |
| prior | 47 | 200 | 12288 | 155.6852 |
| shuffled | 47 | 200 | 12288 | 152.9447 |
| correct | 47 | 200 | 12288 | 151.9349 |
| direct | 47 | 200 | 12288 | 17.7023 |

Recorded scientific extraction/pilot/fitting/evaluation invocations sum to
2122.42 s at generation time. Recorded preservation/check/
literature/report infrastructure sums to 124.55 s.
An active invocation is not counted until it records a completed elapsed time.
These are per-process wall times, not measured CPU core-seconds or the full session
clock. Dependency/source editing and approval waiting are not fabricated timings.
No foundation-model training, synthesis, paid resources or broad baseline sweep ran.

Every 25 epochs and at budget exits, atomic checkpoints store head, optimizer,
Torch RNG, full curves and config/cache/frozen-model fingerprints. A discarded FIT-only
serialized-resume test matched uninterrupted updates exactly (zero parameter error);
[resume check](tlp07/resume_check.txt). Resume restores
these states and deterministic epoch permutations. Incomplete fits cannot authorize
validation; cumulative budgets are retained. No checkpoints contain audio or the
frozen foundation-model weights. [Head hashes and provenance](tlp07/fits.csv).

## 6. Regional validation and paired comparisons

Short gaps have 8 frames (~160 ms stride;165 ms raw exclusion) and no blind interior.
Long gaps have 32 frames (~640 ms;645 ms raw exclusion), with 10 blind inner frames
at offsets 11:21 and 22 boundary frames. Boundary velocity excludes the artificial
jump between disconnected boundary segments. Metrics are normalized error,
first-difference cosine, centered cosine and temporal variance; constants receive
zero cosine by convention. Retrieval is not treated as evidence of intelligibility.

Pooled values below average seeds and prompts within speaker. Intervals in the
linked tables are 2,000 paired speaker-bootstrap draws, seed 1707; only 6 validation
speakers and shared prompts limit uncertainty claims. Seed-specific results and
all individual observations remain available; no best seed was selected.

| method | horizon | region | center_cosine | nmse | variance | velocity |
| --- | --- | --- | --- | --- | --- | --- |
| Boundary | 8 | whole | 0.1326 | 1.2438 | 0.1299 | 0.0642 |
| Boundary | 32 | inner | 0.0343 | 2.0814 | 0.0291 | 0.0205 |
| Boundary | 32 | whole | 0.0740 | 2.1064 | 0.1725 | 0.0072 |
| Original | 8 | whole | 0.6940 | 0.4176 | 0.5671 | 0.5773 |
| Original | 32 | inner | 0.0000 | 0.9999 | 0.0000 | 0.0000 |
| Original | 32 | whole | 0.3953 | 0.8223 | 0.2166 | 0.2193 |
| correct | 8 | whole | 0.6916 | 0.4154 | 0.5316 | 0.5731 |
| correct | 32 | inner | 0.0033 | 1.0001 | 0.0001 | 0.0021 |
| correct | 32 | whole | 0.3856 | 0.8326 | 0.2126 | 0.2101 |
| direct | 8 | whole | 0.0167 | 0.9939 | 0.0008 | 0.0116 |
| direct | 32 | inner | -0.0072 | 1.0355 | 0.0001 | -0.0033 |
| direct | 32 | whole | 0.0138 | 1.0217 | 0.0009 | 0.0023 |
| prior | 8 | whole | 0.6922 | 0.4142 | 0.5297 | 0.5732 |
| prior | 32 | inner | 0.0048 | 1.0036 | 0.0059 | 0.0079 |
| prior | 32 | whole | 0.3866 | 0.8278 | 0.1807 | 0.2238 |
| shuffled | 8 | whole | 0.6923 | 0.4149 | 0.5278 | 0.5737 |
| shuffled | 32 | inner | 0.0024 | 1.0007 | 0.0001 | 0.0010 |
| shuffled | 32 | whole | 0.3852 | 0.8324 | 0.2099 | 0.2117 |

![Learning curves from actual fit losses](tlp07/learning_curves.png)
![Short, long and blind-interior readouts](tlp07/validation_readouts.png)

Correct-minus-baseline blind-interior effects (negative NMSE favors conditioning):

| seed | baseline | metric | mean | low | high |
| --- | --- | --- | --- | --- | --- |
| 17 | Original | nmse | 0.0011 | 0.0000 | 0.0020 |
| 17 | Original | velocity | -0.0005 | -0.0102 | 0.0069 |
| 17 | Boundary | nmse | -1.0804 | -1.1861 | -0.9894 |
| 17 | Boundary | velocity | -0.0210 | -0.0480 | -0.0032 |
| 17 | prior | nmse | -0.0026 | -0.0056 | 0.0004 |
| 17 | prior | velocity | -0.0100 | -0.0250 | 0.0059 |
| 17 | shuffled | nmse | 0.0007 | -0.0003 | 0.0015 |
| 17 | shuffled | velocity | -0.0015 | -0.0112 | 0.0065 |
| 17 | direct | nmse | -0.0287 | -0.0375 | -0.0224 |
| 17 | direct | velocity | 0.0073 | -0.0043 | 0.0172 |
| 31 | Original | nmse | -0.0004 | -0.0030 | 0.0020 |
| 31 | Original | velocity | 0.0061 | -0.0031 | 0.0140 |
| 31 | Boundary | nmse | -1.0819 | -1.1892 | -0.9902 |
| 31 | Boundary | velocity | -0.0144 | -0.0311 | -0.0011 |
| 31 | prior | nmse | -0.0040 | -0.0061 | -0.0019 |
| 31 | prior | velocity | -0.0012 | -0.0144 | 0.0127 |
| 31 | shuffled | nmse | -0.0008 | -0.0027 | 0.0014 |
| 31 | shuffled | velocity | 0.0083 | -0.0042 | 0.0190 |
| 31 | direct | nmse | -0.0353 | -0.0456 | -0.0271 |
| 31 | direct | velocity | 0.0109 | -0.0009 | 0.0232 |
| 47 | Original | nmse | -0.0001 | -0.0024 | 0.0020 |
| 47 | Original | velocity | 0.0008 | -0.0039 | 0.0060 |
| 47 | Boundary | nmse | -1.0816 | -1.1891 | -0.9898 |
| 47 | Boundary | velocity | -0.0197 | -0.0411 | -0.0034 |
| 47 | prior | nmse | -0.0041 | -0.0071 | -0.0010 |
| 47 | prior | velocity | -0.0061 | -0.0231 | 0.0108 |
| 47 | shuffled | nmse | -0.0017 | -0.0041 | 0.0001 |
| 47 | shuffled | velocity | -0.0035 | -0.0106 | 0.0044 |
| 47 | direct | nmse | -0.0423 | -0.0561 | -0.0270 |
| 47 | direct | velocity | -0.0021 | -0.0167 | 0.0130 |

Correct-minus-direct inner NMSE by seed (negative favors retained decoder): 17: -0.0287 [-0.0375, -0.0224], 31: -0.0353 [-0.0456, -0.0271], 47: -0.0423 [-0.0561, -0.0270]. No formal equivalence is inferred from a failed superiority gate.

## 7. Frozen stopping gate and test status

Every seed must improve long-inner NMSE by >.05 versus original, boundary, prior
and shuffled, with upper 95% paired CI<0; improve inner velocity by >.05 over original;
protect whole-long NMSE within .02 of both original/boundary and short NMSE within .02
of original including its upper CI. The decoder-retention attribution gate additionally
requires >.02 inner NMSE improvement over the direct head, upper CI<0, every seed.
These margins were fixed before validation outputs.

| criterion | passed_seeds | required_seeds |
| --- | --- | --- |
| decoder_retention_vs_direct | 3 | 3 |
| inner_nmse_vs_Boundary | 3 | 3 |
| inner_nmse_vs_Original | 0 | 3 |
| inner_nmse_vs_prior | 0 | 3 |
| inner_nmse_vs_shuffled | 0 | 3 |
| inner_velocity_gain | 0 | 3 |
| short_guard | 3 | 3 |
| whole_long_guard_Boundary | 3 | 3 |
| whole_long_guard_Original | 3 | 3 |

No test features, predictions or scores were computed; the 48 recordings are preserved for a later independently frozen decision.

```mermaid
flowchart TD
 F[144 fit clips and 12 fixed fits] --> V[36 validation clips]
 V --> G[27 fixed per-seed checks]
 G -->|Any failure| S[Stop: test and control study remain sealed]
 G -->|All pass| T[48 untouched-recording test clips]
 T --> R[Independent readout gate before selective intervention]
```

A failed gate rejects advancing this specific conditioner under the stated margins;
it does not establish that all context conditioning lacks information. Conversely,
a passed reconstruction gate would not establish independent linguistic/speaker
control. Negative/ambiguous effects, seed failures and direct-head comparisons are
retained rather than rescued by a new search on the same validation material.

## 8. Verification and recoverability

| check | passed |
| --- | --- |
| Original protocol preserved; speaker/text/audio split disjointness | True |
| Cache hashes, strict exclusion, mask geometry, deterministic reload and sealed test | True |
| Speaker-and-text changed under fixed nuisance-preserving permutations | True |
| 12 complete atomic heads, exact parameter counts and unchanged frozen decoder fingerprint | True |
| validation raw tensor errors/velocity/centered-cosine/variance and all paired speaker-bootstrap effects recomputed independently | True |

[Artifact inventory](tlp07/artifact_inventory.csv) records per-file hashes, private
status, dataset/model contracts and explicit head/config/cache dependencies. No
private arrays, lightweight head weights, foundation weights, raw speech or
credentials are committed to Git. A local cache re-run is numerical recomputation,
not independent hardware/personnel reproduction. Remote restoration is separately
reported above and never inferred from local copies.

## 9. Context control, literature and next decisive question

[Conditional TLP-08 and two-source falsifier](../research/TLP08_CONDITIONAL.md)
requires passing TLP-07, then independently validating exactly one phone readout
and one enrollment verification readout before any selectivity interpretation.
The current six-speaker validation cohort cannot validate identity against
same-L1, same-sex impostors; that readout needs an additional held-out cohort.
Matched-text cross-speaker and same-speaker wrong-text donors would be separately
encoded with strict deletion and alignment/sham controls. No L1 classifier replaces
speaker verification. If the prerequisite fails, these are NOT RUN, not missing
positive results. No speculative two-source implementation is executed to fill
out the roadmap.

[Focused literature](../research/LITERATURE_REVIEW.md): Prefix-Tuning (Li & Liang,
ACL 2021), prompt tuning (Lester et al., EMNLP 2021), LoRA (Hu et al., ICLR 2022), and
SpeechPrompt (Chang et al., INTERSPEECH 2022, DOI10.21437/Interspeech.2022-10610)
are close frozen-model conditioning precedents. Official anthology/author-source
records and arXiv metadata were checked; the initial 404 lookups remain documented.
ContentVec and Voicebox further constrain broad conditioning/infilling novelty.
A low-rank map or extended effective support is not an original contribution by
itself. A useful contribution would need a reproducible context-specific advantage
beyond a direct predictor and validated selective interventions.

The cheapest next decisive experiment must target the actual failed contrast, on
new recordings under a new frozen protocol, not tune these validation results.
A single same-head true-B versus fixed speaker/text-permuted-B comparison on 12 new
recordings would directly falsify reliance on B without training another architecture.
It would diagnose context use, not rescue a failed gate or certify speaker/content
control. Do not execute it automatically after failure. If only the short-gap guard
fails, a support-gated query rule is a separate hypothesis requiring fresh validation;
its short-gap identity is true by construction and is not itself novel.

A method/publication claim remains conditional on these unmet evidentiary standards.
The long-term speech-to-speech translation objective is unchanged; this session
measures predictive latent behavior only.
