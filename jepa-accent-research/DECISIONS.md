# Decision record

* Preserve early [unpaired work](results/acoustic/mfcc/) for pipeline history. Missing prompt keys rule out paired content tests. The [matched pilot and extension](results/research_journal.md) motivated evaluation of the control–retrieval trade-off. Defer the unfinished encoder sweep. Its extra models do not resolve attribution.
* [CLP-01](results/conditional/REPORT.md) justified a narrow test of loss versus architecture. The two encoders differed at identity and reached different control rates. Neither relative improvement nor raw recall identifies a pretraining effect.
* Adopt a strict raw-sample exclusion test for temporal work. Convolutional overlap, per-record normalization, group normalization and self-attention can each make post-hoc masking misleading.

## CLP-02 · close pooled architecture work

[Direct counts](results/clp02/verification.csv) support the [paired results](results/clp02/effects.csv). A nonlinear advantage failed on both encoders. Under Speech-JEPA the nearest-mean probe also breaks control matching. Neither result establishes formal equivalence. Correct supervision helps both affine and nonlinear predictors relative to shuffled prompts. Gains from the discrimination term are smaller under cosine. Keep the supervision question and retire the pooled architecture claim.
