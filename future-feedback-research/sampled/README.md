# Categorical follow-up • 20,000 frozen-model trials

Sampling restored diversity. There was no detectable association between
later feedback and earlier accuracy. The 95% interval for the difference
runs from a 0.77 percentage point disadvantage to a 0.91 point advantage.
Small differences remain plausible. Collection stopped as planned.

[Protocol](PREREGISTRATION.md) and collector pushed in e840348 before
collection. The pilot remains separate. Wall time was 44 min 46 s on
two CPU cores, including model setup. All 20,000 rows passed audit.
No exclusions or replacements.

## Estimates

Arm entries are percentages with 95% intervals. Differences are true
minus neutral in percentage points (pp). Tests permute the observed
assignment labels 9,999 times with seed 42, counting absolute differences
at least as large as observed and adding the observed case to both counts.

|Endpoint|True feedback (10,079)|Neutral (9,921)|Difference, pp (95% CI)|Permutation p|
|---|---:|---:|---:|---:|
|Accuracy, primary|10.209 (9.633–10.816)|10.140 (9.561–10.750)|+0.069 (−0.769 to +0.907)|.8844|
|Target probability, exploratory|10.300 (9.969–10.631)|10.096 (9.773–10.420)|+0.203 (−0.260 to +0.666)|.3852|

Hit counts were 1,029 and 1,006. Two-sided exact binomial tests against
10% gave p=.4856 and .6394. Pooled accuracy was 2,035/20,000 or 10.175%
(Wilson 95% CI 9.764–10.602%, p=.4094). Accuracy uses Wilson arm intervals
and a Newcombe difference interval. Target mass uses normal intervals
with independent arm standard errors. Running differences are descriptive.

![Arm estimates, running differences and permutation results](experiment.png)

## Diversity and sensitivity

|Digit|0|1|2|3|4|5|6|7|8|9|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Count|315|11588|1356|1420|1034|801|511|1582|943|450|

The modal share fell from 100% in the pilot to 57.94%. Empirical Shannon
entropy was 2.247 bits (maximum 3.322), equivalent to 4.75 equally
frequent digits. Concentration alone cannot increase expected accuracy
against a fresh independent uniform target.

At 10% neutral accuracy, approximate two-sided power at .05 for gains of
0.5, 1 and 2 pp was 21.4%, 63.6% and 99.5%. The first 0.01 pp grid point
reaching 80% was 1.23 pp. This balanced normal approximation ignores
discreteness and the small arm imbalance.

![Prediction frequencies and design power](design.png)

## Reproduction and limits

Use the [pilot environment](../README.md) and run from future-feedback-research.

```sh
python -B -m unittest
OPENBLAS_NUM_THREADS=1 python -B -m sampled.report
```

The report verifies the six simulated controls against the existing
100,000-row CSV in a temporary directory. The regenerated file matched
byte for byte. Leakage gave 100% in both arms, shuffling restored near
chance and injection recovered +8.91 pp. Simulations contribute no
observations to these estimates.

Collection entry point was `python -B -m sampled.run` with the original
checksum-verified model and tokenizer. Exclusive creation prevents
overwriting the data. Each trial occupies three lines in raw.jsonl.

1. ID, ten probabilities, uniform 53-bit integer, sampled digit, time.
2. SHA-256 of the first line including LF, time.
3. Target, time, condition (1 reveals target), time, follow-up logits
   SHA-256, completion time.

Times are monotonic nanoseconds. The audit reconstructs the inverse-CDF
draw from the logged integer divided by 2^53. Both prediction and digest
were flushed and fsynced before drawing the target. Sampling, target and
assignment use separate requests to the same OS cryptographic generator.
Each follow-up recomputes the full conversation from scratch. Local logs
cannot independently certify timing, randomness or execution. The study
covers one quantized checkpoint and one prompt template. It provides
no basis for generalizing to all models. No further runs were made.
