# Decision after CLP-01

**Modify.** Retain matched-prompt prediction as a hypothesis. Drop any claim that the benefit is specific to JEPA. Leave the larger encoder sweep and synthesis paused. The [held-out comparisons](../results/conditional/REPORT.md) justify a cheaper test of the loss, the head and the evaluator.

## CLP-02 · original plan

Completed as a diagnostic. [Results](../results/TEMPORAL_REPORT.md) · [Live roadmap](../RESEARCH_ROADMAP.md). The text below records the plan before execution.

**Cheapest falsifier.** Give a single affine residual head the same sentence discrimination term as Content. The existing ridge baseline used squared error alone. If a linear map closes the retrieval gap, nonlinear conditional prediction is unnecessary here. A positive effect for both heads over prompt-shuffled training would instead support a question about which supervision preserves text.

1. Freeze this as a separate experiment before inspection. Reuse the private state panel, split intersections and strength grid. Use the same inputs, optimizer schedule and seeds as the neural head. Compare affine heads trained with squared error, with the extra text loss and with shuffled pairings. Retain the original MLP, Content and centroid controls. Keep [CLP-01](METHOD.md) intact.
2. Select each strength on validation only with the original probe and record all misses. Freeze decisions before test. For a second readout, fit a nearest-class-centroid L1 classifier on unedited training features. Record its accuracy and confusion on original speech. Score the very same edits with both probes. Use cosine retrieval over unit-normalized projected vectors as an additional check on Euclidean geometry. Do not select anew per evaluator.
3. Reuse the [practical margins and fold rule](../configs/clp01_gate.json) for Content versus the affine head with the same loss. Require paired gains in both text galleries and comparable target rates under each evaluator. Report whether individual folds meet the rate tolerance. A rate mismatch or ineffective second probe leaves the comparison inconclusive. If the affine control matches or beats Content, discard the nonlinear claim. If gains disappear when changing distance or probe, investigate evaluation sensitivity before more modeling.
4. The same test speakers and texts make this a diagnostic follow-up. A publishable generalization claim still needs a fresh cohort with matched text, multiple speakers per group, an independent content measure and a speaker guardrail. Decide on a new data source before any synthesis. The [literature review](LITERATURE_REVIEW.md) identifies the prior claims to distinguish.

**Resource estimate for planning only.** Reserve five minutes on one CPU thread with two GiB RAM and no GPU, downloads or paid services. This budget allows several passes of the scale measured in the [validation and test records](../results/conditional/execution.csv) and [peak memory logs](../results/logs/runs/clp01-test/stdout.txt). Checkpoint if exceeded. No CLP-02 result is reported.
