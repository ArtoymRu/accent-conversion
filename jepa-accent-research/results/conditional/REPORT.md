# Conditional latent prediction on L2-ARCTIC

**CLP-01 · Modify and replicate.** On Speech-JEPA the content objective cleared the prespecified pilot gate. Against centroid shift the predictor improved same-text retrieval by 4.11 percentage points while increasing requested-group predictions by 3.79 points. HuBERT had higher absolute retrieval, but its gain over its own centroid was only 1.46 points and its target rate fell by 3.77 points. [Paired effects](effects.csv) · [Decision](gate.csv)

## What was tested

The [earlier matched comparison](../extended/experiment_report.md) remains intact. The [larger five-way run](../pause.md) is paused, with the full comparison **NOT RUN**. We confirmed 4,176 [feature hashes](cache_audit.csv) across the two complete frozen encoders and reused their utterance means. No new encoder inference. Earlier OT results used a different candidate pool, so we refit those algorithms under the new split.

On [L2-ARCTIC](../../SOURCES.md) we used 24 speakers in 6 first-language groups and 87 exact common prompts. Each of 4 [outer splits](splits.csv) separates both speakers and texts among training, validation and test. The prompt counts were 39, 16 and 2 × 16 respectively. State 6 passes through a 12-dimensional training-only PCA. A [residual MLP](../../research/METHOD.md) with 1,500 [parameters](test_fit.csv) sees a source vector and requested group. It predicts the average of training voices reading the same text in that group. **Content** adds discrimination against other texts in the same group. All neural heads use matched seeds from the [configuration](../../configs/clp01.json).

**Target** is the share of edits classified as the requested L1 by a fixed training probe. **R@1** asks whether the closest of 16 recordings by the held-out target speaker has the right text. On unmodified test speech [L1 accuracy](probe_scores.csv) was 43.10% for Speech-JEPA and 47.14% for HuBERT. An edit can exploit this imperfect probe. Retrieval can exploit duration, speaker or recording cues and is insensitive to many word errors.

## Held-out results

| Method | JEPA target | JEPA R@1 | HuBERT target | HuBERT R@1 |
|---|---:|---:|---:|---:|
| Identity | 11.38% | 26.64% | 10.57% | 46.30% |
| Centroid | 60.65% | 26.17% | 61.04% | 47.42% |
| Gaussian OT | 60.89% | 25.42% | 59.27% | 46.95% |
| Entropic OT | 61.02% | 21.07% | 61.98% | 36.51% |
| Ridge | 60.36% | 27.40% | 59.22% | 45.18% |
| MLP | 66.77% | 27.40% | 59.61% | 45.39% |
| **Content** | 64.44% | 30.29% | 57.27% | 48.88% |
| PairShuffle | 61.97% | 18.45% | 64.08% | 28.41% |
| LabelShuffle | 18.02% | 24.34% | 19.52% | 36.02% |

[Means, ranges, MRR and source cosine](summary.csv) · [Selected predictions and ranks](selected_predictions.csv.gz) · [Strength grid](test_curves.csv) · [Figure PDF](tradeoff.pdf)

![Measured target and retrieval trade-offs](tradeoff.png)

Each diamond averages test results at the [fold-specific choices](selection.csv) locked in [the pre-test commit](https://github.com/ArtoymRu/accent-conversion/commit/c27f22506189abc69cf786e529c88eeaca3b3200). Fixed-strength curves are descriptive. The validation target was 60% ± 5 points. Content missed the band on 0/4 Speech-JEPA folds and 1/4 HuBERT folds. We kept the predefined closest-rate fallback. No test retuning.

### Content minus comparator in percentage points

| Encoder | Against | Δ target | Δ R@1 ± fold SD | Positive folds | Block A / B | Largest absolute fold target gap |
|---|---|---:|---:|---:|---:|---:|
| Speech-JEPA | Centroid | +3.79 | +4.11 ± 3.07 | 4/4 | +5.02 / +3.21 | 10.28 |
| Speech-JEPA | Ridge | +4.08 | +2.89 ± 0.78 | 4/4 | +3.19 / +2.59 | 12.47 |
| Speech-JEPA | MLP | -2.33 | +2.89 ± 0.33 | 4/4 | +3.14 / +2.64 | 4.27 |
| HuBERT | Centroid | -3.77 | +1.46 ± 2.23 | 3/4 | +1.53 / +1.39 | 12.92 |
| HuBERT | Ridge | -1.94 | +3.70 ± 0.87 | 4/4 | +3.45 / +3.94 | 4.83 |
| HuBERT | MLP | -2.34 | +3.49 ± 0.74 | 4/4 | +3.33 / +3.65 | 3.96 |

[Fold scores](folds.csv) · [By source speaker and block](speakers.csv) · [Blocks](blocks.csv) · [Paired effects](effects.csv) · [Figure PDF](paired.pdf)

![Fold changes in requested L1 and text retrieval](paired.png)

The [gate](../../configs/clp01_gate.json) requires an absolute **mean** target gap ≤5 points and a recall gain ≥2 points against each of centroid and ridge, positive in ≥3 folds and both galleries, plus directional shuffle checks. Speech-JEPA passed both comparisons. HuBERT fell short against centroid. Some individual folds had far larger target gaps. Training speakers overlap across folds, so SD describes variation and supplies no independent replication. Across [training seeds](seeds.csv), Content R@1 ranged over Speech-JEPA 30.16%–30.42% and HuBERT 48.75%–48.96%.

* Correct pairing improved recall over PairShuffle on both encoders. LabelShuffle weakened target control. The HuBERT pairing comparison and both label controls exceed the rate tolerance. Treat them as diagnostics. See [effect and comparability flags](effects.csv).
* Against the plain MLP, Content increased recall but lowered control on each encoder. Part of that difference could simply reflect a weaker edit. Neither OT variant beat centroid on recall at its selected setting.
* Speech-JEPA Content predicted the requested group 7.17 points more often than HuBERT Content, with 18.59 points lower recall. These rates are **unmatched** and the probes are different. The relative gain on Speech-JEPA does not demonstrate superior predictive pretraining. Its unedited retrieval was already lower.
* [Source cosine](summary.csv) fell from 0.635 to 0.420 on Speech-JEPA and from 0.553 to 0.398 on HuBERT. This is a warning about source resemblance. Voice identity, intelligibility, perceptual accent and waveform conversion remain **NOT RUN**.

## Scientific decision

[PACE, LinearVC, AccentFlow and AccentCanvas](../../research/LITERATURE_REVIEW.md) already cover frozen editing, linear prediction, vector shifts and shared prompts. A supervised residual on frozen speech features has weak architectural novelty. The useful question is whether matching the *content* of training pairs improves control beyond an equally supervised linear correction, and whether that survives a change of evaluator. Group averages do not identify the same person's counterfactual accent.

[Next falsification test](../../research/NEXT_STEPS.md) · [Reproduction](../../REPRODUCE.md#clp-01) · [Run ledger](execution.csv)

Validation plus test took 78.69 s on CPU with peak process RSS 651.3 MiB, excluding preparation and reporting. [Validation log](../logs/runs/clp01-validation/) · [Test log](../logs/runs/clp01-test/) · [Environment and cache fingerprints](inputs.json). The [independent audit](../../src/clp_verify.py) rebuilt validation choices from per-direction records and test rates from individual ranks and predictions. Across 31,138 [numeric comparisons](verification.csv.gz), maximum absolute discrepancy was 1.11e-16. This checks aggregation and split integrity. It cannot independently establish validity of the representations or probe.
