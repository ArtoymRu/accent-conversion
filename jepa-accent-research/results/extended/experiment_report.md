# Does Speech-JEPA improve latent accent transfer?

## 1. Abstract

We compared four frozen speech encoders and MFCC on [the matched L2-ARCTIC panel](splits.csv), with 384 recordings from 24 speakers. At the fixed middle state, the strongest neural L1 balanced accuracy was WavLM (57.3%), while cross-L1 sentence retrieval was highest for data2vec (94.5%). For Speech-JEPA the [centroid and entropic maps](transport_comparison.csv) respectively yielded 68.8% and 96.5% target predictions and 66.8% and 35.5% prompt recall. These are representation-level outcomes. They do not establish audible conversion.

## 2. Research questions

Does Speech-JEPA differ in geometry (H1), offer a better control–content compromise (H2), or benefit more from transport than a linear shift (H3)? We examine how this depends on depth (H4) and whether the probes can identify an objective-specific information distribution (H5).

## 3. Related work

[Original sources and licenses](../../SOURCES.md) document HuBERT's masked unit prediction, WavLM's speech pretraining and data2vec's contextual target prediction. Speech-JEPA predicts masked latent targets from an EMA speech teacher. We use its released encoder. Gaussian optimal transport moves both mean and covariance. Entropic transport instead smooths a sample coupling and extends its barycentric projection to unseen points.

## 4. Methodology

We use reported first language (L1) as a proxy for accent. The [manifest](../dataset_manifest.csv) identifies identical inputs, local annotation paths and hashes. We average individual encoder states in time, then fit 12-dimensional PCA and a common within-space scalar normalization using training speakers only. Logistic regression measures L1. A separate ridge classifier reads aligned phone frames. Verification enrolls speakers with other prompts and compares cosine scores. Retrieval searches a different L1 speaker's gallery of 16 prompts. The source and requested target labels select an ordered mapping. All transformations train exclusively on training speakers.

The [exact protocol](../../REPRODUCE.md) specifies the covariance ridge, training-derived entropic scale, distances, fold-specific preprocessing and interpolation strengths. Every strength was evaluated directly. We report mean directed-pair outcomes within each fold, then weight speaker folds equally. Ranges and paired fold standard deviations are descriptive. No independence of utterances is assumed.

## 5. Experimental setup

[Configuration](../../configs/real.json) · [Model revisions](../../configs/models.json) · [Host](../environment.json) · [Commands and times](../logs/execution.csv) · [Raw logs](../logs/runs/) · [Forward benchmark](../runtime_benchmark.csv)

There are 6 L1 groups and 4 held-out speaker folds. Chance balanced accuracy is 16.7%. State 0 precedes the transformer stack. State 6 was fixed for cross-model comparison. The aligned phone panel uses the first 16 prompts and is held constant across the six-L1 analyses. All computations used the same local CPU environment. We executed the data pipeline, benchmark, pilot and progressively larger runs. The following commands reproduce the analysis from the research directory after [environment setup](../../REPRODUCE.md).

```bash
bash trace.sh corpus extract-smoke environment tests
bash trace.sh extract-pilot pilot extract-extended extended extract-scale scale
python -m src.record verify-extended python -m src.verify_real extended
python -m src.record index-extended python -m src.index_run extended
bash trace.sh figures-extended
python -m src.record report-extended python -m src.paper extended
```

## 6. Results

### Probes and depth

[Fixed-depth estimates](model_comparison.csv) · [All states and fold ranges](layerwise_metrics.csv) · [Layer plots](figures/depth.pdf)

| Encoder | L1 BA | Fold range | Macro F1 | Unseen BA | Phone accuracy | Cross-L1 R@1 | MRR | EER ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Speech-JEPA | 48.2% | 35.4%–61.5% | 46.3% | 42.7% | 68.0% | 66.8% | 0.784 | 19.3% |
| HuBERT | 50.8% | 45.8%–54.2% | 49.3% | 52.6% | 68.4% | 70.7% | 0.817 | 21.1% |
| WavLM | 57.3% | 53.1%–64.6% | 54.3% | 54.2% | 70.4% | 63.6% | 0.761 | 19.2% |
| data2vec | 28.1% | 24.0%–30.2% | 26.5% | 33.9% | 57.3% | 94.5% | 0.967 | 38.3% |
| MFCC | 28.1% | 10.4%–51.0% | 24.7% | 29.2% | 29.7% | 14.9% | 0.323 | 13.8% |

The following [observed maxima](layerwise_metrics.csv) are exploratory, with ties resolved by first state. These are not validated layer choices.

| Encoder | L1 BA | Unseen BA | Phone accuracy | R@1 |
| --- | --- | --- | --- | --- |
| Speech-JEPA | 5 (54.2%) | 5 (52.1%) | 5 (71.3%) | 11 (94.1%) |
| HuBERT | 11 (53.9%) | 10 (56.8%) | 11 (74.0%) | 9 (94.4%) |
| WavLM | 6 (57.3%) | 6 (54.2%) | 12 (74.7%) | 9 (87.6%) |
| data2vec | 3 (49.5%) | 1 (42.2%) | 3 (69.6%) | 10 (99.7%) |

### Geometry and speaker confounding

[Per-fold geometry](jepa_probes.csv) · [Matched speaker trials](matched_speaker_trials.csv) · [Spectra and distances](figures/geometry.pdf) · [PCA and UMAP](figures/jepa_projection.pdf)

| Encoder | Rank | TwoNN | Within speaker | Within L1 | Across L1 | Sil. L1 | Sil. speaker | W₂ | Matched EER ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Speech-JEPA | 10.82 | 6.98 | 4.05 | 4.51 | 4.83 | 0.006 | -0.012 | 2.36 | 30.2% |
| HuBERT | 10.38 | 7.42 | 3.98 | 4.47 | 4.80 | 0.030 | 0.024 | 2.43 | 32.0% |
| WavLM | 10.73 | 7.17 | 3.93 | 4.46 | 4.80 | 0.034 | 0.025 | 2.53 | 25.8% |
| data2vec | 10.56 | 6.33 | 4.77 | 4.87 | 4.89 | -0.032 | -0.089 | 1.16 | 43.8% |
| MFCC | 5.55 | 5.96 | 3.02 | 4.46 | 4.66 | 0.007 | 0.071 | 3.09 | 13.8% |

Distances compare distinct prompts and match recorded gender. The within-L1 distance excludes same-speaker pairs. The silhouettes are from training speakers. The main EER uses cross-L1 impostors. Matched EER instead compares unseen same-L1, same-gender speakers with preprocessing fit on the other gender. It is a separate, harder-to-interpret distribution shift.

### Full-strength transformations

[All strengths](transport_comparison.csv) · [Fold means](transport_folds.csv) · [Trade-offs](figures/tradeoff.pdf) · [Directed pairs](figures/directions.pdf) · [Before and after](figures/before_after.pdf)

| Encoder | Transform | Target | Energy ↓ | MMD² ↓ | R@1 | Paired RMSE | Move | Source cos. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Speech-JEPA | Identity | 10.4% | 1.379 | 0.141 | 66.8% | 0.821 | 0.000 | 0.468 |
| Speech-JEPA | Centroid | 68.8% | 1.338 | 0.135 | 66.8% | 0.814 | 0.569 | 0.223 |
| Speech-JEPA | Gaussian OT | 63.9% | 1.608 | 0.167 | 62.6% | 0.922 | 0.712 | 0.229 |
| Speech-JEPA | Entropic OT | 96.5% | 1.351 | 0.103 | 35.5% | 0.718 | 0.741 | 0.071 |
| HuBERT | Identity | 9.8% | 1.228 | 0.123 | 70.7% | 0.757 | 0.000 | 0.490 |
| HuBERT | Centroid | 78.0% | 1.137 | 0.113 | 72.4% | 0.740 | 0.593 | 0.229 |
| HuBERT | Gaussian OT | 71.5% | 1.374 | 0.142 | 68.8% | 0.827 | 0.713 | 0.234 |
| HuBERT | Entropic OT | 99.2% | 1.243 | 0.092 | 38.6% | 0.664 | 0.750 | 0.055 |
| WavLM | Identity | 8.5% | 1.372 | 0.138 | 63.6% | 0.819 | 0.000 | 0.503 |
| WavLM | Centroid | 74.9% | 1.250 | 0.123 | 64.5% | 0.796 | 0.614 | 0.240 |
| WavLM | Gaussian OT | 68.9% | 1.546 | 0.159 | 61.3% | 0.901 | 0.749 | 0.250 |
| WavLM | Entropic OT | 99.7% | 1.373 | 0.102 | 34.5% | 0.711 | 0.781 | 0.073 |
| data2vec | Identity | 14.4% | 0.405 | 0.031 | 94.5% | 0.535 | 0.000 | 0.036 |
| data2vec | Centroid | 37.6% | 0.416 | 0.032 | 94.6% | 0.541 | 0.231 | -0.014 |
| data2vec | Gaussian OT | 35.1% | 0.445 | 0.036 | 92.8% | 0.564 | 0.328 | -0.009 |
| data2vec | Entropic OT | 60.3% | 0.500 | 0.030 | 75.2% | 0.511 | 0.491 | -0.064 |
| MFCC | Identity | 14.4% | 3.691 | 0.410 | 14.9% | 1.263 | 0.000 | 0.738 |
| MFCC | Centroid | 64.7% | 3.572 | 0.399 | 14.7% | 1.237 | 0.759 | 0.483 |
| MFCC | Gaussian OT | 59.8% | 4.463 | 0.500 | 13.9% | 1.449 | 0.985 | 0.473 |
| MFCC | Entropic OT | 98.9% | 3.267 | 0.330 | 10.1% | 1.065 | 0.954 | 0.211 |

Paired differences at full strength use OT minus centroid. Each entry gives the mean ± sample SD across folds. pp means percentage points. [Effect table](paired_effects.csv)

| Encoder | Relative to shift | Δ energy | Δ target (pp) | Δ R@1 (pp) |
| --- | --- | --- | --- | --- |
| Speech-JEPA | Gaussian OT | +0.27 ± 0.04 | -4.84 ± 2.97 | -4.17 ± 1.47 |
| Speech-JEPA | Entropic OT | +0.01 ± 0.10 | +27.71 ± 2.47 | -31.25 ± 0.45 |
| HuBERT | Gaussian OT | +0.24 ± 0.12 | -6.46 ± 3.96 | -3.65 ± 2.46 |
| HuBERT | Entropic OT | +0.11 ± 0.17 | +21.25 ± 6.81 | -33.75 ± 6.94 |
| WavLM | Gaussian OT | +0.30 ± 0.13 | -6.04 ± 3.99 | -3.28 ± 1.69 |
| WavLM | Entropic OT | +0.12 ± 0.10 | +24.84 ± 4.79 | -30.05 ± 6.58 |
| data2vec | Gaussian OT | +0.03 ± 0.03 | -2.55 ± 2.97 | -1.87 ± 1.48 |
| data2vec | Entropic OT | +0.08 ± 0.01 | +22.66 ± 2.20 | -19.43 ± 4.83 |
| MFCC | Gaussian OT | +0.89 ± 0.28 | -4.95 ± 5.15 | -0.78 ± 0.60 |
| MFCC | Entropic OT | -0.30 ± 0.14 | +34.11 ± 4.21 | -4.64 ± 1.87 |

The following [post hoc diagnostic](joint_effects.csv) counts states with lower energy and no decrease in either target rate or prompt recall. Each state contributes once per method. The counts are correlated comparisons, not independent wins.

| Method | Model-states | Lower energy | Higher target | Higher recall | Joint | Joint locations |
| --- | --- | --- | --- | --- | --- | --- |
| Gaussian OT | 52 | 0 | 0 | 2 | 0 | None |
| Entropic OT | 52 | 7 | 52 | 0 | 0 | None |

## 7. Discussion

**H1 and H4.** The probes vary with depth. At the fixed comparison state, Speech-JEPA led on none of the listed probe metrics among neural encoders. Its speaker silhouette was -0.012 and its L1 silhouette was 0.006. [The fold measurements](jepa_probes.csv) give no basis for attributing clusters solely to accent. Same-L1 verification and matched distances test residual speaker structure. They do not prove disentanglement.

**H2 and H3.** Relative to the centroid shift, full-strength entropic transport on Speech-JEPA changed target rate by +27.71 pp and retrieval by -31.25 pp. Gaussian OT changed energy by +0.271 and retrieval by -4.17 pp. [Source](paired_effects.csv). The sign of the retrieval trade-off depends on the model and state. Lower paired error alone can reward contraction toward the target population. Loss of within-gallery distinctions is a possible explanation for worse recall. That mechanism has not been isolated experimentally.

**H5.** The best mid-depth phone score was WavLM (70.4%). [Speaker, prompt and phone probes](model_comparison.csv) address different aspects of information. None establishes a causal effect of JEPA pretraining or measures semantic understanding directly.

## 8. Limitations

See [limitations and NOT RUN conditions](limitations.md). Four overlapping speaker folds, familiar text in the main experiment and automatic probe scores constrain generalization. The [independent audit](verification.csv.gz) made 26,293 checks against saved predictions, phone counts, directional outcomes and timings, with maximum absolute discrepancy 1.62e-10. This validates the reductions, not the assumptions behind the probes.

## 9. Conclusions

The results do not establish a consistent Speech-JEPA advantage or justify committing to a specialized JEPA conversion architecture. A high target prediction rate does not establish that the same words or speaker would survive synthesis. Keep centroid shift as a required comparator.

## 10. Recommended next experiments

Use speaker-disjoint validation to select strength at a predefined retrieval budget. Repeat on unseen prompts and a separate corpus. Compare content-conditioned transport with the same controls. Consider synthesis only alongside intelligibility, identity and blinded accent judgments.
