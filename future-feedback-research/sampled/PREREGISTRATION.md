# Single categorical follow-up

Fixed N = 20,000 new trials, IDs 0–19999. No pooling, interim outcome
checks, exclusions, replacements or extensions. One run only. Stop on
error or 3600 seconds and withhold inference if incomplete or audit fails.
Stop after this run regardless of significance.

Use the pilot checkpoint, tokenizer, numbered prompt, digit softmax and
fresh full-context CPU passes unchanged. Independently draw a 53-bit
uniform variate for inverse-CDF sampling. Persist the variate, vector
and sampled digit then their hash before drawing a uniform target then
fair condition. Use separate OS CSPRNG requests for all three. Always
process feedback or neutral continuation with the sampled digit.

Report digit counts, empirical Shannon entropy (bits), effective support
and modal share. Repeat the pilot plan for true minus neutral accuracy
(sole primary, two-sided .05) and exploratory target probability, including
9,999 fixed-margin permutations seeded 42, Wilson/Newcombe and normal
95% intervals respectively, exact binomial chance checks and balanced
normal power. Reproduce all six existing seeded simulation controls in
isolation. No selection based on diversity or results.
