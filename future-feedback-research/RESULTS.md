# Null result in 1,000 frozen-model trials

**No-go for expansion.** SmolLM2-135M-Instruct chose **1 on every trial**.
The primary endpoint therefore compares the frequency of target 1 across
randomized arms. It remains a valid chance check but says little about
models that vary their guesses. The probability endpoint retains variation
across digits.

|Actual model outcome|True feedback (486)|Neutral (514)|True minus neutral, pp (95% CI)|Permutation p|
|---|---:|---:|---:|---:|
|Initial hits|54 (11.11%)|55 (10.70%)|+0.41 (−3.47 to +4.33)|.8394|
|Mean target mass|10.79%|10.72%|+0.07 (−2.06 to +2.20)|.9497|

Wilson 95% accuracy intervals were 8.62–14.22% and 8.31–13.67%.
Exact two-sided binomial p against 10% was .4055 and .6065 respectively,
pooled 109/1000 (.3426). Mean probability intervals were 9.27–12.31%
and 9.24–12.21%. Differences use Newcombe and independent normal
intervals respectively. Only the hit contrast was confirmatory.
No evidence of an association. The intervals allow small effects.

![Arm estimates, cumulative contrasts and permutation distributions](experiment.png)

The ten-pair benchmark averaged 139.27 ms, locking the cap of 1,000.
Recorded trial span was 142.86 s on CPU. All commitments, timestamps,
normalizations and argmax checks passed, with zero exclusions.
Plan c788722 and sample lock 642f08e were committed locally before
collection and pushed with results. The observed label counts were
preserved for 9,999 random permutations. Cumulative curves are descriptive.

## Design sensitivity

Approximate two-sided power at 5% with 500 per arm is 8.1%, 17.3%
and 66.7% for improvements of 1, 2 and 5 percentage points over 10%.
About 5.95 points are needed for 80% power. This uses normal critical
values with pooled null and separate alternative variances, ignoring
discreteness. One quantized checkpoint and prompt template, local
commitments and limited power preclude broad conclusions.

![Design power](power.png)

## Simulation only

100,000 common simulated rows, no model calls. Entries are accuracy percentages.

|Predictor|True|Neutral|
|---|---:|---:|
|Uniform|10.001|10.069|
|Constant zero|9.735|9.903|
|80% forced seven, otherwise uniform|10.336|9.963|
|Copied target|100|100|
|Shuffled copy|10.210|10.011|
|Uniform with 10% feedback replacement|18.977|10.069|

Injection recovered +8.91 pp against +9 expected. Symmetric leakage
escaped the contrast but was obvious in absolute accuracy. These are
pipeline checks, not evidence about the model or a calibration study
of repeated-test error rates. No follow-up model runs were performed.
