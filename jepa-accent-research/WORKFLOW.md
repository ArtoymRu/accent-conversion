# Research workflow — controllable speech representations

Living protocol. Proposed experiments are not completed results. The research lead approves scientific pivots and resource escalation; agents may execute bounded experiments autonomously.

## 1. End-to-end research loop

```mermaid
flowchart TD
 Q[Scientific question] --> L[Literature and novelty audit]
 L --> H[Hypothesis and falsification criteria]
 H --> P[Freeze experimental protocol]
 P --> S[Small CPU pilot]
 S --> V[Verify outputs and leakage controls]
 V --> D{Evidence supports hypothesis?}
 D -->|Yes| R[Replicate and scale]
 D -->|No| N[Record negative result and diagnose]
 N --> Q
 R --> G{Robust and novel?}
 G -->|Yes| W[Paper and optional synthesis]
 G -->|No| N
```

Every experiment must answer a question. No metric expansion, model expansion or expensive training without a reason. Literature audit must identify nearest competing methods, publication venues, exact differences and credible baselines. Never infer novelty merely from the JEPA label.

## 2. Current execution priorities

| Stage | Status / action | Exit condition |
|---|---|---|
| Baseline | Paused; inspect RESUME.md and actual caches | Verified comparable results, or documented resource-limited subset |
| Literature | [Reviewed](research/LITERATURE_REVIEW.md) | Evidence table with primary sources and explicit novelty gap |
| Conditional predictor | [Pooled work complete, temporal gate blocked](results/TEMPORAL_REPORT.md) | Small CPU experiment with held-out speakers and prompts |
| Robustness | Conditional | Consistent improvement over strong baselines |
| Synthesis | Deferred | Evidence and explicit resource approval |

Do not repeat completed inference if verified caches exist. Full five-way comparison is desirable but not a prerequisite for a cheap predictor pilot on the completed JEPA/HuBERT embeddings. Do not silently mix different panels.

## 3. Data and training architecture

```mermaid
flowchart LR
 A[Matched speech corpus] --> B[Audit transcripts and licenses]
 B --> C[Speaker and prompt splits]
 C --> E[Frozen encoders]
 E --> K[Versioned embedding cache]
 K --> T[Train pairs only]
 K --> V[Validation pairs]
 K --> U[Held-out test pairs]
 T --> P[Fit conditional predictor]
 V --> P
 P --> F[Frozen selected predictor]
 F --> M[Independent test evaluation]
 U --> M
 M --> R[Results and provenance]
```

Use exact shared transcripts, disjoint train/validation/test speakers and a held-out prompt condition. Fit PCA, normalization, probes and predictor only on permitted training data. Select hyperparameters on validation, never test. Pair source and target speakers by transcript; sample pairs without letting prolific speakers dominate. L1 is an accent proxy, not a causal attribute label. Different-speaker targets are weak supervision, not same-speaker counterfactuals.

```mermaid
flowchart LR
 X[Source utterance] --> E[Frozen speech encoder]
 E --> Z[Source latent z]
 Z --> P[Residual predictor]
 A[Target attribute] --> P
 P --> H[Predicted latent]
 Y[Same transcript target utterance] --> F[Frozen target encoder]
 F --> R[Target latent]
 H --> L[Prediction loss]
 R --> L
 Z --> C[Content consistency loss]
 H --> C
 L --> O[Optimize predictor only]
 C --> O
```

Candidate: z_hat = z + g(z, target_attribute). Start with conditional linear/ridge regression, then a small residual MLP. Candidate loss: target prediction error plus weighted content consistency and optional displacement regularization. Content constraint must not simply force identity; test the trade-off. Target averaging or contrastive objectives are candidates if paired regression collapses toward a centroid. All are proposals, not established improvements. Frozen encoder + predictor is JEPA-inspired; a genuine JEPA-specific claim requires matched objective/architecture ablations.

## 4. Evaluation and decision gate

```mermaid
flowchart TD
 A[Same held-out test set] --> B[Identity and centroid]
 A --> C[Gaussian and entropic OT]
 A --> D[Conditional linear predictor]
 A --> E[Residual MLP]
 B --> F[Attribute and content trade-off]
 C --> F
 D --> F
 E --> F
 F --> G[Speaker guardrail and uncertainty]
 G --> H{Robust Pareto improvement?}
 H -->|Yes| I[Replicate across encoders]
 H -->|No| J[Diagnose or pivot]
```

Primary outcomes: target L1 score and matched-prompt retrieval on unseen speakers/prompts, with identical gallery sizes. Use independently trained evaluation probes and report their held-out quality. Speaker similarity/verification is a guardrail, not proof of identity preservation. Phoneme probing is optional diagnostics only. Compare at matched attribute success or matched content retention; report full trade-off curves and speaker-level uncertainty, not cherry-picked operating points. Include shuffled-pair and shuffled-label controls, multiple seeds, and parameter-matched encoder comparisons. Pre-register practical improvement thresholds after validation and before test evaluation. If no robust improvement over centroid/linear baselines, do not scale blindly.

Latent retrieval is not intelligibility; target L1 prediction is not perceptual accent conversion. Waveform claims require a separate synthesis study with ASR, speaker similarity and perceptual evaluation.

## 5. Human / agent collaboration

```mermaid
flowchart LR
 U[Artem: research lead] --> Q[Question and resource limits]
 Q --> S[Chat: scientific design and critique]
 S --> W[Work: implementation and execution]
 W --> G[GitHub: code logs results]
 G --> S
 S --> D[Decision and next bounded task]
 D --> U
 D --> W
```

GitHub is the durable source of truth, not chat history. Work executes the approved bounded task, checks actual resources, preserves caches, logs failures, and commits to the research branch. Scientific discussion reviews evidence and proposes next steps. The research lead approves major pivots, paid compute, large training and external submission. Do not assume a Work session is still running; check actual job state. No automatic restart of paused runs without authorization.

## 6. Experiment contract and handoff

Before a run record: experiment ID, question, hypothesis, competing explanations, dataset and split hashes, encoder revisions, baseline, primary metrics, validation selection rule, resource budget, stop conditions and expected artifacts.

During a run record actual commands, timestamps, exit codes, stdout/stderr, seeds, source revision, environment, cache counts and failures. Checkpoint atomically. Never invent results or silently replace a failed run.

After a run commit numerical outputs, per-fold/sample predictions where licensing permits, generated figures, verification results and a concise journal entry. Keep audio, weights, credentials and large caches outside Git. Record backup location privately. Independent recomputation is distinct from independent inference on another machine.

Progress update format:

- Stage and experiment ID
- Completed / running / paused / failed
- Actual work units completed and denominator
- Runtime and remaining estimate
- Findings and uncertainty
- Blockers, cache location/status, next action
- Commit and artifact links

## 7. Publication gate

A paper requires a verified novelty gap, a clear method, strong matched baselines, leakage controls, robust uncertainty reporting, limitations and reproducible evidence. Candidate venues: INTERSPEECH, ICASSP, ASRU. No venue acceptance or novelty is assumed. Negative results remain valuable if they answer a meaningful question. Avoid broad claims about emotion, prosody, translation or waveform quality until those tasks are tested.

See [README](README.md), [journal](results/research_journal.md), [resume](RESUME.md), [reproduction](REPRODUCE.md), [sources](SOURCES.md).
