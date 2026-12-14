# CLP-01 · Conditional residual prediction

**Question.** Does correct prompt pairing improve retrieval at similar requested-L1 success over a simple shift and linear prediction? Does the effect differ between frozen Speech-JEPA and HuBERT? Competing explanations include learning the mean target voice, losing between-sentence variance, and moving along an easy classifier direction. No new JEPA pretraining or waveform synthesis is proposed.

## Contract before validation

[CLP-01 configuration](../configs/clp01.json) · [Original revisions](../configs/models.json) · [Manifest, split and cache SHA-256](../results/conditional/inputs.json) · [Split assignments](../results/conditional/splits.csv)

Use the historical state 6 chosen in the branch protocol. Use only pooled, unpadded, float32 state means on exact common transcripts. All input files were checked against the two existing per-model hash catalogs. No encoder inference is required. The older fixed-depth results have familiar prompts, different fit pools and a larger gallery. Refit the same centroid and OT algorithms under this experiment's stricter split. Never pool old scores with CLP-01.

In outer fold f, speaker index f within each L1 is test, (f+1) mod 4 validation and the other two train. Indices alternate sex. Thus training has one male and one female speaker per L1. Validation and test are of opposite sex within a fold. Use the original seed-17 prompt order, training IDs 0–38, validation 39–54, test A 55–70, test B 71–86. Use only matching speaker/phrase split intersections. The two test galleries are disjoint, each with 16 candidates per target speaker. Every role is disjoint within a fold. Across folds the same speaker rotates roles, so decisions must be fold-local and the analysis descriptive. Previously published baseline probes have already touched this corpus. The pilot tests new predictors on withheld combinations and is not an external replication.

```mermaid
flowchart LR
    S[Source mean] --> P[Training PCA and scalar scale]
    P --> Z[12-D source z]
    A[Requested L1 one-hot] --> G[Residual head]
    Z --> G
    G --> R[Predicted z plus residual]
    Z --> R
    T[Two training speakers reading same text] --> M[Mean target for requested L1]
    M --> L[Prediction and optional retrieval loss]
    R --> L
    B[Other texts of same target L1] --> L
```

## Predictors and controls

Fit PCA only to the training intersection per encoder and fold, dividing all projected coordinates by the square root of the mean retained training variance. Use a separately fitted multinomial logistic evaluator on **original training** data with C=1. It has no role in fitting the residual or its loss. Validation uses its decisions to choose a strength. This evaluator is independent of the predictor weights but shares its training cohort.

Let z be a source vector and y(a,p) the training mean for L1 a and prompt p. Each source is paired with all five other L1s, with equal speaker and prompt weights. For squared error, using the two-speaker mean is equivalent to averaging both target losses up to an additive constant. This weak label averages over different people. It does not reveal how the same speaker would sound under a causal intervention.

* Identity, source-aware centroid shift and the two existing [OT maps](../src/mappings.py) receive oracle source and target groups. Gaussian ridge 0.1, entropic scale 0.25 times the median squared training cross-cost, out-of-sample Gibbs barycenter. No test distributions are used for fitting.
* Predict r from [z, onehot(a)] using multioutput ridge (penalty 5, intercept) or linear–GELU–linear with 48 hidden units. The learned heads receive no explicit source label. The output is z + r. Both encoders have the same head sizes. Full-batch AdamW, 60 epochs at 0.008 with weight decay 0.001, no early stopping. Seeds 17, 29, 41 use matched initializations across MLP variants.
* Ridge and MLP minimize mean square error against y(a,p). Content adds a sentence discrimination loss. For prediction h let logits be −||h−y(a,q)||² / (2 d τ) for every training prompt q within a, with d=12 and τ=0.15. Add 0.25 times cross-entropy for p. The extra term rewards identifying a sentence among same-L1 alternatives without penalizing every deviation from z. The training gallery uses mean voices, while test galleries contain individual voices.
* PairShuffle uses the same content head and objective but deranges the training prompt index independently within each source-speaker/target-L1 combination, keeping the correct target group and all marginal counts. LabelShuffle randomly permutes the target conditions across training examples while retaining the original matched target vectors and contrastive galleries. Incidental matches are allowed. The two controls break different links. Inference always supplies the real target condition.

## Selection and evaluation

```mermaid
flowchart LR
  X[Train speakers and prompts] --> F[Fit geometry, probes, baselines and heads]
  F --> V[Validation on separate speakers and texts]
  V --> D[Choose strength per encoder, method and fold]
  D --> H[Freeze selection and practical gate]
  H --> U[Two unseen test galleries]
  U --> R[Paired fold effects and verification]
```

Evaluate the actual points z + λr for λ from 0 to 2 by 0.1, including extrapolation. No numerical interpolation of scores. Identity only uses zero. Fit and measure deterministic comparators once. Average MLP seeds before choosing one operating point per method, encoder and outer fold. Choose highest mean validation recall among settings within 5 percentage points of 60% target success. Break ties by absolute rate gap then smaller strength. If none qualify, choose closest rate, then higher recall and smaller strength. Keep misses in the record. No adaptation using the test curves.

Target rate is the fraction classified as the requested L1. Recall@1 and MRR rank the same prompt in the held-out target speaker's gallery by Euclidean distance. Ties use stable prompt order. Report the original probe's accuracy and confusion. Test-only source cosine compares each output with the mean of the same speaker's **other** test block. It measures latent resemblance and may also encode L1. It is never an input to mapping or selection.

Aggregate equal prompt sets, directions, seeds and blocks within each speaker fold before comparing folds. Report paired effects, fold ranges, SD and block stability. No independent-sample claims for repeated seeds, utterances, directions or overlapping folds. Set the practical gate in a separate committed record after validation and before evaluating the test folds.

Compute budget is about 30 CPU minutes wall time. Stop on any cache, split, numerical or verification failure and retain logs. Preserve validation choices and fold-level checkpoints atomically. Outputs include commands and source snapshots, per-direction curves, selected predictions, probe quality, timings, uncertainty, plots and a decision report under results/conditional. No acoustic output, phoneme expansion, paid service or new baseline inference.

## Practical gate frozen after validation, before test

[Machine-readable contract and selection fingerprint](../configs/clp01_gate.json) · [Validation decisions including misses](../results/conditional/selection.csv)

Primary head **Content** must beat both centroid and ridge separately for a given encoder. Each comparison requires absolute aggregate target-rate difference ≤5 percentage points, ≥2 points higher mean recall, positive recall change in at least three of four speaker folds and positive average change in each of two text blocks. Two points correspond to one additional correct retrieval per fifty directed queries. Five points bound mismatch at the validation tolerance given the finite strength grid. Report mismatches as unmatched, never as confirmed gains. Require greater recall than PairShuffle and greater target rate than LabelShuffle as direction-only manipulation checks. Compare with plain MLP to separate evidence for the loss from evidence for prediction. Report per-seed results. Controls with failed matching are diagnostics only.

This gate asks whether to try a replication. A pass for one frozen encoder cannot identify a pretraining effect or establish publishable novelty. A failed gate rules out scaling this formulation on these data. No model, threshold, operating point or seed changes after the test. Test comparisons use fixed validation choices including any fallback. Read the full curves descriptively, without post hoc test retuning.
