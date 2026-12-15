# Speech-JEPA under acoustic change

**Development study · [protocol](../research/INVARIANCE_PROTOCOL.md) · [literature and novelty](../research/INVARIANCE_LITERATURE_REVIEW.md) · [numerical tables](invariance/)**

**Decision 2 — revise the hypothesis.** The released predictor showed no reliable advantage in noise invariance. Under full context at eight missing frames it moved **more** than the EMA target by 0.050 in normalized distance, with a 95% crossed interval of −0.007 to +0.124. At four frames the estimate was −0.008 [−0.043, +0.027]. The sign changed with the gap. More importantly, the shorter gap produced substantially worse reconstruction. Context geometry and the choice of reference change what looks invariant.

## What was tested

InsideSSL already compares robustness across layers, including single distortions. We ask whether robustness changes when the same pretrained system has to predict missing frames and whether any reduction survives comparable smoothing and retained dynamics. This addresses a different question from a new encoder ranking. The screen found no exact match among the sources checked, but cannot establish priority. The full arXiv v1 **text** and implementation were obtained. The publisher PDF was blocked, and only a subset of figure assets could be inspected visually. See the review for provenance and discrepancies.

~~~mermaid
flowchart LR
 X[Same recording] --> A[Controlled view A]
 X --> B[Controlled view B]
 A --> F[Shared frozen checkpoint]
 B --> F
 F --> T[13 aligned frame sequences]
 T --> C[Same-time identification vs other frames]
 T --> D[Paired displacement and variability]
~~~

[Panel](../configs/inv_panel.csv) from Zhao et al., L2-ARCTIC, via chikingsley's manual v5 16 kHz derivative [CC BY-NC 4.0](../SOURCES.md). Twelve fit speakers from six L1 groups, one man and one woman per group, four shared English prompts, 48 clips including the 4 × 2 pilot. Long prompts selected by minimum duration before outcomes. No TLP-07 validation or sealed test recordings entered this study. All results are exploratory. Within-file means precede paired crossed resampling of speakers and prompts (2,000 percentile draws, seed 2718). Galleries held fixed. Four prompts, or two for modulation, sharply limit inference. Intervals describe sampling dispersion conditional on this panel, without multiplicity correction or independent replication.

[Model pins](../configs/models.json) and [weight checks](invariance/restore.log) fix four Base releases with 12 transformer blocks, width 768, 16 kHz waveform convolution and LibriSpeech 960 h pretraining per the release descriptions and InsideSSL table. Native single-clip processing, no padding. CNN window 400 samples, stride 320. Time index i has center (320i+199.5)/16000 seconds. State 0 includes architecture-specific processing before the blocks. Depth does not ensure equivalent functions.

| Release | Key differences | Processor waveform normalization |
|---|---|---|
| labhamlet/speech-jepa-base | RoPE, visible-context latent prediction, EMA, separate grouped convolutional decoder | Yes |
| facebook/hubert-base-ls960 | Offline cluster labels, masked classification | Yes |
| microsoft/wavlm-base | Masked denoising, gated relative position bias | No |
| facebook/data2vec-audio-base | Contextual teacher regression during training | Yes |

The data2vec release has 230 keys, no equivalent EMA or prediction head in this distribution ([inspection](logs/runs/inv-checks/stdout.txt)). Comparisons across models concern encoders only. No training or external benchmark.

## INV-01 • What a layer curve measures

Same-index frame pairs, no warping. For T frames let qᵢⱼ = cos(Aᵢ,Bⱼ)/0.1. Use the released code's direction A→B, all other B frames in that recording as negatives. CE = meanᵢ[log Σⱼ exp(qᵢⱼ) − qᵢᵢ]. The plotted score is 1 − CE/log T. Higher means easier frame identification. Identity need not score one. The CSV also gives CE/log T and the printed equation excluding the positive from the sum. Direct [code comparison](logs/runs/inv-checks/stdout.txt) on a fixed input differed by 4.51 × 10⁻⁹ CE. Collapsed frames score zero, time permutation can score below zero. No mutual information estimate is claimed.

D²(X,Y) = meanᵢ ‖Xᵢ−Yᵢ‖². For whole trajectories S = D(X,Y)/D(X,roll(X,⌊T/2⌋)). Secondary normalization divides by RMS deviation from the time mean. Other readouts include mean 1−cos, mean coordinate variance, effective rank exp(−Σp log p) of normalized time-centered Gram eigenvalues, and between-recording D at 16 relative positions against different speakers and prompts. Scores use all frames unless explicitly sampled. Shift references can be small for redundant trajectories.

Static views use Gaussian noise σ=.005, global pitch +2 semitones and gain −6 dB in float. Secondary paired views use independent noise, opposite pitch and opposite gain. This isolates factors instead of reproducing the paper's stochastic augmentation chain. Native normalization can remove gain. Pitch uses Praat overlap-add with a zero-shift control. Every encoder reproduced all clean frames exactly on a second pass for each clip. [Acoustics](invariance/acoustic_dev.csv) show median +2.003 and −1.995 semitones. Sham alone produced 0.102 semitone median per-file mean absolute F0 error, 0.703 dB spectral change and 1.378 relative waveform RMS displacement, consistent with substantial phase or reconstruction changes. Spectral change also includes intended harmonic movement.

![Layer-wise results](invariance/layers_dev.png)

| Model | Noise score 6 → 12 | Identity score 12 | Two-noise score 12 | Noise S at 12 | Sham→pitch S at 12 | Gain S at 12 |
|---|---:|---:|---:|---:|---:|---:|
| Speech-JEPA | .788 → .239 | .259 | .259 | .305 | .101 | .000001 |
| HuBERT | .845 → .834 | .880 | .856 | .302 | .110 | .000001 |
| WavLM | .842 → .839 | .885 | .861 | .292 | .099 | .029446 |
| data2vec | .809 → .741 | .822 | .814 | .289 | .130 | .000002 |

[All layer estimates](invariance/layers_dev.csv) · [Paired changes](invariance/late_dev.csv) · [Mean-direction control](invariance/geometry_summary_dev.csv). A single noise view versus clean and two independent noise views answer different questions. HuBERT and WavLM largely maintain their identification scores, data2vec dips sharply at state 11 then partially recovers, and Speech-JEPA loses identification at states 11–12. Gain follows the processor normalization split. Even at the final layer the four normalized noise displacements are close. For Speech-JEPA, noise S **decreases** from .398 to .305, Δ −.093 [−.109, −.077]. Calling the drop in identification an increase in acoustic sensitivity would disagree with displacement.

For Speech-JEPA the identity score falls by .616 [.605, .628] from state 6 to 12, larger than the .549 [.525, .570] loss under noise. The paired change in noise score after subtracting identity is +.068 [.054, .083]. The clean effective rank drops from 53.6 to 22.0 while centered RMS grows from 8.68 to 16.30. Falling rank and vanishing variance are different phenomena.

**Post-hoc geometry check.** Using the same 16 equally spaced clean frames before and after centering, the time mean accounts for 82.4% of final-state energy, versus 21.7% at state 6. Subtracting a mean estimated from the other 33 different-speaker and different-prompt clips raises final self-identification from .465 to .966, Δ +.501 [.488, .511]. Each comparator improves by at most .006. This isolates a common-direction contribution to the cosine metric. Changing the number of candidates changes absolute scores. No centered perturbed frame sequences were retained, so this check cannot establish how much of the noisy curve centering would restore.


## INV-02 and INV-04 • Prediction and alternative explanations

~~~mermaid
flowchart TD
 X[Original] --> E[Erase unavailable raw samples]
 E --> P[Transform visible evidence and erase again]
 P --> N[Normalize and convolve]
 N --> V[Exclude overlapping keys and keep positions]
 V --> H[Student plus released masked decoder]
 X --> U[Transform full speech]
 U --> A[Full transformed EMA target A]
 X --> B[Fixed baseline EMA target B]
 H --> Q[Score same predictions against A and B]
 A --> Q
 B --> Q
~~~

Use the [verified implementation](../research/JEPA_ARCHITECTURE_AUDIT.md) with strict teacher and decoder loading. The baseline is original audio except for controlled pitch, where it is sham. A transforms the available signal and full reference. B leaves the reference fixed. These conditions reuse the same prediction, hence S is shared. For pitch, manipulation is estimated independently on deleted input to prevent a hidden-sample path through resynthesis. The transformed evidence need not equal a slice of full resynthesis. Replacing every unavailable sample by .8 produced identical erased inputs for every view. Repeated clean counterfactual predictions were bitwise equal. The 4/8-frame gaps exclude 85/165 ms of samples and invalidate one additional key on each side. Neither creates the known radius-12 blind interior.

At corresponding gap positions distinguish unmasked final student, unmasked EMA final state, training target (mean of eight time-standardized pre-residual EMA FFNs), and prediction. Visible student neighbors are a separate evidence diagnostic. Within each space, S divides D by the mean D from that baseline gap to the 33 other-speaker, other-prompt gaps in its gallery. Aggregate ratios across clips. NMSE = Σ‖prediction−target‖²/Σ‖target‖². Velocity is the cosine of flattened first differences, zero for constants. Variance ratio compares time-centered energy to the corresponding target. Only vectors in target coordinates receive fidelity scores.

![Noise response and fidelity controls](invariance/gaps_dev.png)

| Eight frames, full context | Noise S | D / temporal RMS | Clean variance per coordinate | Clean effective rank | Clean NMSE | Clean velocity |
|---|---:|---:|---:|---:|---:|---:|
| Student final | .243 | .555 | .111 | 2.43 | — | — |
| EMA final | .184 | .461 | .102 | 2.38 | — | — |
| EMA target | .174 | .377 | .121 | 2.53 | 0 | 1 |
| Predictor | .224 | .670 | .081 | 2.05 | .311 | .664 |
| Student smooth 3 | .241 | .593 | .084 | 2.06 | — | — |
| Target smooth 7 | .165 | .497 | .039 | 1.64 | .209 | .540 |
| Target gap mean | .162 | undefined | 0 | 0 | .460 | 0 |

[Individual results](invariance/gaps_dev.csv) · [Intervals](invariance/prediction_dev.csv) · [Paired effects](invariance/effects_dev.csv). A temporal RMS denominator increases the predictor-minus-target noise contrast to +.292 [.019, .931]. This measure inflates when temporal variability falls. The cosine difference was +.046 [−.006, .118]. The primary interval crossed zero. A lower score against the student is also compatible with a comparably variable three-frame student smoother (predictor minus smoother −.017 [−.082, .060]).

**Smoothing and collapse.** Target moving averages of widths 3, 7 and 13 see the full signal. The closest clean fidelity at eight frames missed the .10 tolerance (difference .102). At four frames the miss was larger (.167). A post-hoc [interpolation check](invariance/match_effects.csv) solves for a mixture of widths 7 and 13 matching mean clean NMSE on the other 33 clips, then applies it to the held-out cell and its gallery. Mean NMSE .312, S .168, predictor minus mixture +.056 [−.005, .130]. The mixture has lower velocity .468 and variance ratio .184. This conditional interval holds the fitted weights fixed. No matched advantage is established. A gap mean has zero dynamics despite low S. TLP-03 previously achieved 97.92% retrieval with constants. Velocity and fidelity here guard against that failure but do not validate phonetic content. No independent gap content probe was available.

**Targets and context.** Noise NMSE was .400 against A and .423 against B, paired A−B −.023 [−.071, .002]. Controlled pitch gave .346 and .350, difference −.005 [−.021, .013]. Predictor pitch S was .112, paired difference from target +.009 [−.025, .054]. Sham versus original alone gave predictor S .059 and gain about 10⁻⁶. Restricting context to 16 visible keys on either side raised noise S to .523 [.410, .638], clean NMSE to .948 and reduced clean velocity to .177. This intervention changes normalization statistics and available evidence jointly.

**Identical targets, different masks.** The unexpected direction of the pilot fidelity difference prompted a [post-hoc nested comparison](invariance/window_effects_dev.csv). The four target vectors were bitwise identical to the center of the eight. On those positions, enlarging the excluded interval decreased mean clean NMSE from .678 to .323, Δ −.355 [−.408, −.295]. Velocity rose from .511 to .664, Δ +.152 [.093, .204]. The corresponding noise NMSE difference was −.268 [−.370, −.153]. More available context did not guarantee better predictions here. One clue is the [upstream default ten-frame mask](https://github.com/labhamlet/SpeechJEPA/blob/9e5298f9f48be04ab8aeeed1e578936b758f2acf/configs/masker/LibriSpeechASR.yaml). Strict acoustic exclusion presents 6 versus 10 masked decoder tokens because each neighboring window overlaps the gap. The acoustic evidence, normalization statistics, token layout and boundary distances also change. We did not isolate the cause or verify the exact training-mask distribution for this weight file.

**Does information survive?** A separate [post-hoc check](invariance/discrimination_summary.csv) replayed same-speaker, four-prompt squared-distance identification against clean targets. At eight frames both predictions and their time-constant means scored 48/48. Matching by cosine of first differences gave 46/48 for predictions (.958 [.833, 1]), 9/48 for reversal (.188 [.042, .417]) and .25 for tied constants. With noisy evidence, actual predictions retained 44/48 (.917 [.750, 1]) by first differences. This confirms some trajectory-specific information within this gallery. Acoustic timing and prompt identity remain confounded. No validated linguistic or speaker-disentanglement claim follows.


## INV-03 • Empirical rate profiles

[Waveform checks](invariance/acoustic_dev.csv) · [Acceptance gate](invariance/gate.csv) · [Deleted-context checks](invariance/drive.csv) · [Profiles](invariance/profiles_pilot.csv) · [8 minus 0.5 Hz](invariance/rates_pilot.csv)

Impose 2 sin(2πft) semitones or multiply amplitude by 1 + .2 sin(2πft). All durations preserved. Across 48 clips, paired voiced coverage averaged .629–.632 for pitch and at least .977 of originally voiced frames remained voiced on average by rate. Median recovered amplitudes ranged from 1.872 to 1.996 semitones. Median fitted frequencies matched each requested rate to grid resolution. The ratio of largest to smallest median realized RMS was 1.065 for pitch and 1.006 for AM. Individual tracking failures remain, including a .5 Hz case fitted at 1.05 Hz. Mean spectral changes were 1.05–1.07 dB across pitch rates. Sham and manipulation share the algorithm. F0 tracking uses the same software family, so systematic errors remain possible.

![Modulation sensitivity and fitted oscillations](invariance/rates_pilot.png)

Eight clips only. Full trajectory displacement uses the half-shift denominator. Regress each channel of Y−X on an intercept and sine/cosine at f. The plotted oscillation is the Frobenius norm of the two coefficient rows divided by the same reference. This is a finite-window association. A larger response can include changes outside the imposed frequency.

* Student pitch S increased from .127 at .5 Hz to .196 at 8 Hz, paired Δ +.069 [.047, .097]. Its fitted oscillation was .053 at .5 Hz, .083 at 4 Hz and .028 at 8 Hz. AM S rose from .096 to .129 while the fitted term fell from .041 to .024. EMA final and target show a similar distinction. Neither readout alone identifies a low-pass mechanism.
* Predictor gap S for pitch was .140, .255, .264, .414 and .283 in rate order. AM gave .051, .063, .062, .069 and .092. These use within-gap four-frame shifts, unlike the other-speaker denominator above. The [visible-context audit](logs/runs/inv-drive/stdout.txt) found median pitch RMS 1.35–1.45 semitones over deleted-input visible speech and 1.33–1.48 near decoder support. Local phase still varies with clip duration. The intended sinusoid inside the missing span itself had mean RMS .49 at .5 Hz versus .69 at 8 Hz. Avoid attributing gap differences to a preferred frequency. A 160 ms gap cannot resolve the slow cycles.

No linearity or time invariance was tested. Fixed phase, finite-duration sampling, pitch tracking outliers, varying voiced coverage and a two-prompt panel preclude a frequency-selective abstraction claim.

## Costs, audit and preservation

[Execution ledger](invariance/execution.csv) · [Environment](invariance/environment.txt) · [Input and cache hashes](invariance/private_files.csv) · [Public manifest](invariance/SHA256SUMS) · [Replay instructions](../REPRODUCE.md#invariance--frozen-development-runs)

| Work | Measured process wall seconds |
|---|---:|
| Eight-clip acoustic pilot and 48-clip waveform calibration | 24.29 + 204.26 |
| Static eight-clip pilots, four models | 361.42 |
| Static expansion including reduction and geometry check | 1,354.99 |
| Predictor and temporal pilots, reductions and predictor expansion | 1,225.96 |
| Initial model and corpus restore | 126.40 |
| Read-only partial private restore | 23.12 |

The [projection](invariance/projection.csv) was 1,662.60 s for static expansion. The masked expansion projected 781.29 s and used 833.61 s for extraction. All 11 inference invocations together used about 5,065 process CPU seconds, peak single-process RSS 1,906,284 KiB, on a two-core quota with 8 GiB RAM. Inference logs include startup separately from inner timers. The 30 indexed processes sum to 3,267.06 s after excluding the nested budget wrapper. Some jobs overlapped. First acoustic run through plot completion spanned about 52 min 37 s. Preparation, reading, download retries, writing and final inventory are outside that span or separately accounted. No GPU, paid service or training. All indexed processes exited successfully. PyTorch warned about WavLM attention mask type compatibility. No silent file exclusions. [Setup and access limitations](invariance/setup.md).

The recovered checkout lacked ignored prior stages. [Bucket audit](invariance/remote.txt) confirmed privacy and verified the old JEPA manifest. A separate read-back matched **96 of 390** expected predictive payload files, all TLP-04, against the prior hashes. No final predictive manifest or conditional prefix appeared. None of the 400 private TLP-07 entries was present here. [Historical availability](invariance/historical_availability.csv). The previous complete local stage must be recovered from its original host before any separately authorized transfer. No workaround, upload or deletion. The inventory check hashed 414 selected inputs and cached artifacts totaling 2,471,083,781 bytes. New arrays remain local only. Git retains numerical observations and hashes. Cache verification is distinct from independent re-extraction or off-host recovery.

## Publication assessment and INV-05

The data support a caution about interpreting InfoNCE and a geometry-dependent reconstruction observation. They do not justify a paper claiming preferential preservation of slowly varying features. The prespecified gate failed, so no external benchmark was opened. One checkpoint, four shared prompts and developmental selection cannot establish a property of JEPA training. A credible next study would decouple decoder mask count from visible acoustic support, keep scored targets fixed, test multiple phases and validate a content measure on disjoint speakers and prompts. The new mask observation would need its own frozen replication. INTERSPEECH 2027 readiness remains unestablished.
