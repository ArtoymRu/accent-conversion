# From pooled edits to acoustic gap prediction

## CLP-02 · What changed when the losses matched?

[Protocol](../research/CLP02.md) · [Test source and locked choices](https://github.com/ArtoymRu/accent-conversion/commit/278bf0aaefb9c79e4d61ff80fdc9c9a8b8d807c3) · [Raw ranks and predictions](clp02/test.csv.gz) · [Summary](clp02/summary.csv) · [Effects](clp02/effects.csv)

The nonlinear advantage failed on both encoders. Under Speech-JEPA the second probe also makes the comparison inconclusive at matched control. Under HuBERT the mean rates match and the nonlinear head delivers essentially the same Euclidean retrieval. This small pilot does not establish statistical equivalence. The strongest positive signal is the effect of correct text pairing and an explicit discrimination loss in an affine model. Relative gains shrink under cosine retrieval. This is a diagnostic on an already inspected cohort.

| Original speech | Logistic L1 | Nearest mean L1 |
|---|---:|---:|
| hubert | 47.14% | 41.02% |
| jepa | 43.10% | 42.06% |

[Original probe scores](clp02/probe.csv). The [audit](clp02/choice_check.csv) recovered all 56 choices, including 11 validation fallbacks. The [test replay](logs/runs/clp02-test/stdout.txt) checked parent decisions and ranks sample by sample. Values below are left minus right in percentage points. The first two columns measure requested group rate and the last two measure prompt retrieval. Comparisons exceeding the [control tolerance](../configs/clp01_gate.json) on either probe are descriptive. Inspect individual [folds](clp02/fold.csv), [text blocks](clp02/block.csv), [seeds](clp02/seed.csv) and [independent counts](clp02/verification.csv).

| Encoder | Left | Right | Δ logistic | Δ nearest | Δ Euclidean | Δ cosine |
|---|---|---|---:|---:|---:|---:|
| jepa | Content | AffineContent | +1.15 | +7.62 | -0.17 | -0.32 |
| jepa | AffineContent | Affine | -0.92 | -0.14 | +3.53 | +2.14 |
| jepa | AffineContent | AffineShuffle | +1.06 | -2.55 | +11.19 | +10.28 |
| jepa | Content | PairShuffle | +2.47 | +2.73 | +11.83 | +9.90 |
| jepa | Content | MLP | -2.33 | -2.02 | +2.89 | +2.11 |
| jepa | Content | Centroid | +3.79 | +6.77 | +4.11 | +7.11 |
| hubert | Content | AffineContent | -1.86 | -2.65 | +0.06 | -0.62 |
| hubert | AffineContent | Affine | -0.22 | -1.02 | +3.64 | +1.08 |
| hubert | AffineContent | AffineShuffle | -0.06 | -4.24 | +18.51 | +9.64 |
| hubert | Content | PairShuffle | -6.81 | -11.33 | +20.47 | +7.07 |
| hubert | Content | MLP | -2.34 | -3.09 | +3.49 | +0.60 |
| hubert | Content | Centroid | -3.77 | -5.56 | +1.46 | +1.89 |

![Same edits under two classifiers and two distances](clp02/readouts.png)

## What was released?

The [source and checkpoint audit](../research/JEPA_ARCHITECTURE_AUDIT.md) found a separate EMA transformer and an independently usable 619,776-parameter [convolutional decoder](tlp01/checkpoint.csv). It predicts masked, time-normalized teacher feedforward representations. The ordinary encoder interface omits this head. We used the hash-pinned author decoder on CPU after two failed functional parity tests. Its [direct reload check](logs/runs/tlp01-smoke-direct/) passed. These are checkpoint observations. We have no evidence that a different pretraining objective caused the differences between encoders.

## TLP-01 · What survives deletion before normalization?

[Contract](../research/TLP01.md) · Extraction source [de5c18e](https://github.com/ArtoymRu/accent-conversion/commit/de5c18eb64c74a35c8780a61613144a7a7734b2c) · [Dataset and splits](tlp01/manifest.csv) · [Moment and gallery records](tlp01/moments.csv.gz) · [Summary](tlp01/summary.csv)

Each of 192 recordings contributed one central acoustic hole. The 96 test examples use different speakers and prompts from the training set. The clean teacher reference and masked context were computed separately. All baselines predict the same hidden interval within each encoder. Only Speech-JEPA supplies a pretrained regression head. The small learned predictor has 443,264 parameters per encoder [by construction and fit log](tlp01/fit.csv). Compare relative to each encoder's baselines. The teacher and hidden geometries differ.

| Encoder | Method | Normalized error ↓ | Velocity cosine ↑ | Variance ratio | Retrieval ↑ |
|---|---|---:|---:|---:|---:|
| hubert | Linear | 1.317 | 0.102 | 0.157 | 64.58% |
| hubert | MLP | 1.090 | 0.001 | 0.001 | 15.28% |
| hubert | Mean | 1.007 | 0.000 | 0.000 | 12.50% |
| hubert | Nearest | 1.666 | 0.024 | 0.903 | 71.88% |
| jepa | Linear | 1.220 | 0.078 | 0.107 | 98.96% |
| jepa | MLP | 1.005 | -0.000 | 0.000 | 12.50% |
| jepa | Mean | 1.008 | 0.000 | 0.000 | 12.50% |
| jepa | Nearest | 1.395 | 0.060 | 0.618 | 98.96% |
| jepa | Released | 0.405 | 0.599 | 0.602 | 98.96% |

[Gate](tlp01/gate.json) · hubert/MLP FAIL, jepa/MLP FAIL, jepa/Released PASS. The uniform reference for text retrieval is 12.5%. Variance is within-gap temporal variation relative to clean targets. Velocity is cosine between flattened first differences. It is set to zero for a constant. [Speaker scores](tlp01/speaker.csv) · [Folds](tlp01/fold.csv) · [Seeds](tlp01/seed.csv) · [Independent checks](tlp01/verification.csv)

![Paired held-out results](tlp01/gaps.png)

## Resource record

[Command and timing ledger](recovery/ledger.csv) · [Environment](recovery/inventory.json) · [JEPA extraction](tlp01/extract_jepa.csv) · [HuBERT extraction](tlp01/extract_hubert.csv)

CLP-02 validation and test took 61.45 s combined. The main extraction jobs took 200.74 s for JEPA and 213.88 s for HuBERT, reusing smoke examples. Gap scoring took 13.46 s. Total logged stage time across CLP-02 and TLP-01 including the failed decoder comparisons, smoke runs, checks and plots was 541.29 s. Peak process RSS among pooled test, extraction and scoring jobs was 1758.4 MiB. Downloads, development and narrative generation are excluded. No baseline sweep, foundation training or synthesis ran.

## TLP-02 · Feasibility screen only

[Protocol](../research/TLP02.md) · Screen source [d3d86ee](https://github.com/ArtoymRu/accent-conversion/commit/d3d86ee8955bac01964ffda788326141240fbf3a) · [Summary](tlp02/screen.csv) · [Training pairs](tlp02/screen_pairs.csv.gz) · [Probe predictions](tlp02/screen_probe.csv) · [Verification](tlp02/verification.csv)

Using complete training readings, we compared normalized-time trajectories across different speakers and L1 groups. We also cross-fitted an L1 probe on trajectory statistics, excluding the evaluated speakers and texts. No conditional predictor received these examples. The screen and audit took 5.91 s combined.

| Training fold | Text retrieval | Matched velocity | Wrong text velocity | L1 accuracy |
|---|---:|---:|---:|---:|
| 2 | 80.42% | 0.165 | 0.019 | 16.67% |
| 3 | 81.67% | 0.165 | 0.019 | 16.67% |

The matched comparisons reverse the same pairs across folds, explaining identical mean temporal similarities. Even the positive average does not certify local alignment. The probe classified 16 of 96 readings correctly (16.67%), exactly uniform guessing for 6 groups. The [gate](tlp02/screen_gate.json) required a strictly higher rate. Conditional training, shuffled-condition comparisons and conditional test evaluation are **NOT RUN**. This blocks the chosen readout on this cohort. It cannot show that the features contain no accent information. The screen used a different prediction task and data reduction from CLP-02.

![Training-only feasibility checks](tlp02/screen.png)

## Scientific decision · test the metric before extending the model

**The surprising result is a dissociation.** The released head had first-difference cosine 0.599 versus 0.078 for interpolation. Yet the released head, interpolation and nearest boundary all reached 98.96% same-speaker retrieval. The fixed MLP lost almost all within-gap variance. Its failure is specific to this small fit. The pretrained head has access to globally contextualized states and much more training. HuBERT has no matched pretrained regression head. No JEPA-family advantage follows.

The clean reference shares visible speech, position and length with the input. Global context can identify the recording even when the local trajectory is poor. The acoustic intervention and [smoke checks](tlp01/smoke_jepa.csv) guard against direct signal reuse. They do not show that the model recovered particular words. High retrieval in a small gallery is therefore a weak safeguard for translation.

[Pertinent work](../research/LITERATURE_REVIEW.md) already establishes teacher prediction, visible-token encoding, conditional speech prediction and infilling. The defensible paper candidate is a controlled evaluation of what latent speech prediction metrics reward. No claim of architectural novelty, accent conversion, preserved identity or independent replication is warranted.

**Cheapest next falsifier · NOT RUN.** Freeze a temporal-order ablation on stored predictions. Reverse the predicted frames within each gap, preserving the mean and all frame values. Compare paired changes in retrieval and velocity against the same clean references. If retrieval drops alongside velocity, weaken the shortcut explanation. If retrieval stays high, test same-text references from different speakers and context-swapped targets on an untouched corpus. The reversal needs no new audio, training or encoder forward pass. Reserve one CPU minute as a planning limit. See [decision matrix](../DECISIONS.md) and [external validation](../RESEARCH_ROADMAP.md).

[Experiment registry](../EXPERIMENT_REGISTRY.csv) · [Recovery limitations](../research/RECOVERY.md) · [Reproduction](../REPRODUCE.md#clp-02-and-temporal-work)
