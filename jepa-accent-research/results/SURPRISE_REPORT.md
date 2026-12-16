# Contextual surprise in Speech-JEPA

**NO-GO for an INTERSPEECH 2027 paper on this evidence.** The released head responded to a speaker-context swap with a fixed target. The response was too dependent on nearby speech and on the choice of teacher reference to establish a distinctive contextual expectation. A nearest-frame baseline matched the head's discrimination and simple cepstral distance scored higher in this pilot. The experiment stopped before held-out evaluation.

[Screen](../research/SURPRISE_LITERATURE_REVIEW.md) · [Protocol frozen at 8781e54](../research/SURPRISE_PROTOCOL.md) · [Pilot tables](surprise/pilot/) · [Gates](surprise/pilot/gate.csv) · [Execution](surprise/execution.csv) · [Replay](../REPRODUCE.md#voe-replay)

## What was held fixed?

For a particular target from speaker A, compare the same clean EMA tensor against predictions made from A's and B's surrounding speech. Reverse the roles and average the differences. No waveforms were spliced. Each donor produced a prediction in its own aligned gap before pairing. The donor did not receive the test target. For a fixed reference Y and prediction P, define S = ‖P − Y‖² / ‖Y‖² and

**ΔS = ½ [(S(A|B) − S(A|A)) + (S(B|A) − S(B|B))].**

This is prediction-based surprise, a deterministic normalized error. It has no calibrated probability interpretation. Both flanks are visible, so it measures retrospective compatibility.

![Real RMS envelopes from text 1, one fixed reference and two deleted contexts](surprise/figures/1_paradigm.png)

**Figure 1.** Predetermined P1, text 1, target A. The visible traces show the two inputs after raw deletion. The top trace shows the local part of the original recording, with the 165 ms event highlighted. The clean teacher saw the entire original utterance and its time-normalization statistics. Only the scoring step sees the locked target. [Vector PDF](surprise/figures/1_paradigm.pdf) · [Envelopes](surprise/pilot/envelope.csv) · [Scores and reference hashes](surprise/pilot/scores.csv)

### Stimuli and leakage checks

* L2-ARCTIC manual v5 derivative, 16 kHz. Four disjoint same-sex dyads × three texts, 12 reciprocal events, 24 recordings. Two dyads per sex and two per L1-match stratum. TLP-07 prompts were excluded. Four of 69 remaining texts were eligible across all pilot dyads. Three were chosen by alignment quality before inference. This enrichment favors well-aligned readings. No model score entered selection.
* We inspected neighboring phone labels and transcripts. Each pair used a unique contiguous perceived triphone at the corresponding lexical location. Eight pairs matched all eight center labels. Four matched seven. Maximum relative center gap .077, whole-duration ratio 1.246 and triphone ratio 1.381. The same sentence can contribute different regions across dyads. No audio warping or target-conditioned amplitude matching. Individual recording, channel, pronunciation and timing remain possible confounds. [Candidates](surprise/pilot/candidates.csv) · [Events, boundaries and pairing](surprise/pilot/events.csv)
* The [frozen checkpoint](../configs/models.json) uses the [original EMA and released decoder](../configs/tlp01.json). One full clean reference per clip uses the last eight pre-residual FFNs, each standardized over time before averaging. Its eight vectors were reused byte-for-byte across donors. The clean target is contextualized, even though fixed.
* Each donor has 16 visible tokens per side, 10,400 retained samples in total and a constant 74-token canvas. We erased nonvisible samples before processor and convolutional normalization. A 400-sample convolutional field with 320-sample stride excludes one additional overlapping position on each side. The primary central mask has ten tokens, eight scored. Original rotary positions are preserved by slicing the donor's tables. Selection metadata only locates the event.
* Direct deletion and sham block reconstruction with all hidden samples replaced gave identical erased signals, predictor tensors and baseline outputs in **48/48** checks across primary and restricted support. The verifier rebuilt all support sets from original indices and found zero target-sample overlap. Independent reconstruction from saved tensors made 11,328 numerical comparisons with maximum absolute discrepancy below 1.1 × 10⁻¹⁴. [Checks](surprise/pilot/verification.csv) · [Verification log](logs/runs/voe-verify-pilot/stdout.txt) · [Tensor hashes](surprise/pilot/inventory.csv)

## Fixed-target response

| Clean EMA reference | Matched | Different speaker, same text | Paired change |
|---|---:|---:|---:|
| Normalized squared error | .6073 | .6892 | +.0819 |
| Mean frame cosine error | .3828 | .4439 | +.0611 |
| Normalized first-difference error | .7200 | .8191 | +.0992 |

Mean ΔS was **+.0819** with crossed 95% interval **[+.0245, +.1486]**. It was positive in 10/12 reciprocal events and in all four dyad means (.080, .024, .164, .059). Correct directional rankings occurred in **16/24**, or .667 [.500, .833]. These quantities differ because a strong effect in one direction can outweigh an opposite one. Pooled ROC-AUC was .592. Absolute errors vary considerably across targets.

The crossed bootstrap resampled four dyads and three prompts independently, preserving both directions together and sharing weights across systems over 5,000 draws. A separate one-sided sign flip of the four dyad means conditional on these prompts gave p = .0625, the smallest attainable value. The positive bootstrap interval cannot establish population-level significance. There are four independent speaker pairs at most. Clips, frames and matrix cells are not independent replications.

![Paired average errors and signed reciprocal effects](surprise/figures/2_paired.png)

**Figure 2.** Each line joins one reciprocal event. Diamonds and intervals show crossed means and 95% intervals. [Vector PDF](surprise/figures/2_paired.pdf) · [Reciprocal events](surprise/pilot/paired.csv) · [Directional observations](surprise/pilot/directions.csv) · [Intervals](surprise/pilot/summary.csv)

For exact 8/8 alignments the change was +.0638 across eight events. Same-L1 and cross-L1 means were +.0522 and +.1117, each from just two dyads and each with .667 directional accuracy. This cannot identify an L1 effect. [Subsets](surprise/pilot/subsets.csv)

### Text and identity

| Context relative to the target | Mean normalized error |
|---|---:|
| Same speaker, same text | .6073 |
| Same speaker, sham | .6073 |
| Different speaker, same text | .6892 |
| Same speaker, different text | 1.4728 |
| Different speaker, different text | 1.4725 |

When text already differs, the additional speaker contrast is −.0003 [−.0150, +.0192]. The large text contrast changes phone sequences, temporal evolution, relative position and prosody together. The data support sensitivity to local speech structure and some within-text compatibility. They cannot isolate phoneme identity, speaker identity, accent, prosodic expectation or meaning. In particular these are not independently validated linguistic violations.

![Four complete within-dyad error matrices](surprise/figures/3_matrix.png)

**Figure 3.** Rows hold a reference fixed. Columns reuse a single donor prediction per recording. White boxes are matched cells. Within each 2 × 2 diagonal block, the off-diagonal entries swap speakers at the same text. Other blocks change text. The numbers 1–3 are the ordered texts a0003, a0063 and a0010. [Vector PDF](surprise/figures/3_matrix.pdf) · [Full matrix data](surprise/pilot/scores.csv)

## Does the head add more than simple matching?

Entries in the first two columns use the same EMA target coordinates. Nearest, linear and local mean use only teacher representations of the erased donor with moments over valid tokens. The additional distance baselines use their own units, so only discrimination is compared. Equal scores count half. [All values](surprise/pilot/summary.csv) · [Paired differences](surprise/pilot/comparisons.csv)

| Method | Matched NMSE | Swap NMSE | Directional accuracy | ROC-AUC |
|---|---:|---:|---:|---:|
| Released predictor | .607 | .689 | .667 | .592 |
| Nearest EMA frame | 1.240 | 1.324 | .667 | .568 |
| Linear interpolation | 1.100 | 1.175 | .625 | .571 |
| Local EMA mean | .902 | .940 | .625 | .582 |
| Constant zero | 1.000 | 1.000 | .500 | .500 |
| MFCC cosine distance | — | — | .750 | .701 |
| Absolute log RMS difference | — | — | .583 | .559 |
| F0 distance with voicing rule | — | — | .729 | .721 |
| Acoustic composite | — | — | .667 | .646 |
| Visible EMA cosine | — | — | .625 | .580 |
| Speech-JEPA encoder cosine | — | — | .500 | .333 |
| HuBERT encoder cosine | — | — | .333 | .472 |

The head substantially improves matched prediction over linear interpolation (−.493 NMSE [−.649, −.288]). Its additional **swap contrast** relative to linear is only +.007 [−.020, +.038]. Nearest-frame and released-head decisions differ on six targets, with three wins apiece. Both give identical accuracy within every reciprocal cell. Against MFCC distance the head's accuracy difference is −.083 [−.375, +.250]. Reselecting the highest baseline accuracy in each draw gives [−.417, .000]. This is weak evidence for any ranking of methods, and fails the required +.05 advantage.

MFCCs exclude the DC coefficient. Energy and F0 use separate raw blocks, with one target lacking voiced pitch and no primary contexts lacking pitch. The acoustic composite averages the three distances without learned weighting. Frozen encoder cosine uses a separately encoded target patch and four closest available tokens per flank. A short patch and pooling can handicap this readout. HuBERT supplies no comparable pretrained prediction head in this design. [RMS and F0 measurements](surprise/pilot/acoustic.csv)

![Discrimination versus baselines with primary and outward-shifted support](surprise/figures/4_baselines.png)

**Figure 4.** Shared paired resampling, 95% intervals. Dashed line denotes chance. [Vector PDF](surprise/figures/4_baselines.pdf) · [Values](surprise/pilot/summary.csv)

## Boundary and reference dependence

| Support and reference | Matched | Swapped | ΔS [95% interval] | Accuracy |
|---|---:|---:|---:|---:|
| Primary, clean | .6073 | .6892 | .0819 [.0245, .1486] | .667 |
| Guard, clean | .7974 | .8273 | .0299 [−.0023, .0684] | .542 |
| Primary, target patch only | 1.0523 | 1.0678 | .0156 [−.0025, .0370] | .583 |
| Guard, target patch only | 1.0510 | 1.0595 | .0085 [−.0103, .0333] | .583 |

Moving the same quantity of evidence outward by 60 ms per side leaves 13/24 directional wins. It also changes the central mask from 10 to 16 positions. Thus a loss of nearby continuity and a geometry effect remain confounded. The separate patch control puts the exact original target samples in silence and recomputes one independent, fixed teacher reference per event. This removes the original flanks but changes normalization and the teacher's input distribution. Its matched error exceeds the zero predictor's 1. Neither control supports a robust independent effect. They do not prove either mechanism fully explains the clean result.

![Per-frame errors from four predetermined paired examples](surprise/figures/5_localization.png)

**Figure 5.** The first text for every dyad, with both directions averaged. Each position's MSE is divided by that target's overall mean square, so averaging the eight positions recovers the event score. Separation varies across both dyads and positions. P4 shows a large early difference, P2 little separation. These examples carry no frame-level significance claim. [Vector PDF](surprise/figures/5_localization.pdf) · [Profiles](surprise/pilot/profiles.csv)

## Decision and novelty

The [screen](../research/SURPRISE_LITERATURE_REVIEW.md) found precedents for context-dependent responses to identical sensory evidence in humans, video latent-error VoE, localization, acoustic anomaly scoring and speaker change detection. The narrow methodological distinction here is the reciprocal fixed-EMA comparison with raw exclusion and controls for teacher context. The proposed benefit over ordinary compatibility measures did not materialize. The exact candidate title “Measuring Surprisal in Sound Sequences” remains bibliographically unresolved. We make no first-in-field claim.

The [frozen gate](surprise/pilot/gate.csv) passed error magnitude, directional accuracy, matched fidelity and dyad consistency. It failed restricted-boundary accuracy, isolated-reference accuracy and advantage over baselines. Both the restricted-boundary and isolated-reference accuracy controls required .60 each. No held-out stimulus evaluation, linguistic VOE-03 or directional VOE-04 was warranted. No Figure 6. A claim about prospective expectation would require exclusion of future evidence. A paper would also require incremental discrimination under credible boundary and teacher controls, replicated on new speakers and texts. This pilot does not provide it.

## Preservation

Eight recorded processes used 130.94 seconds of summed elapsed time on CPU, including 93.05 seconds in model extraction. The time between sessions, literature searches and documentation is excluded. All model scoring was frozen. The [inventory](surprise/artifact_inventory.csv) distinguishes new local audio copies, 72 prediction/reference packs (5,394,096 bytes), sidecars and Git evidence. [Recovery check](logs/runs/voe-recovery/stdout.txt) rehashed 414 prior files and verified the private JEPA manifest by read-back. The 192 prior GEO trajectories were also verified locally. The earlier predictive prefix still showed 96 matching names and sizes with separately recovered copies. No completed predictive or conditional remote archive was demonstrated. [Historical availability](invariance/historical_availability.csv) still leaves 680 old private entries absent here. No private upload or deletion was performed. The new raw inputs and arrays have no verified off-host backup.

**NO-GO. Close the pilot without expansion.**
