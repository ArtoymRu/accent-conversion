# Prespecified comparison

Base b926798. One run, no training. Fit and evaluate each corpus separately.
Use the prior temporal channel. The L2 Spanish pilot runs on separate
training speakers and prompts before grid synthesis. Require its logged
gate and valid non-clipping pilot audio. Use one SAA identity and full
selective pilot on training speech before expanding that domain.

## Partition and map

Use settings.json, original L2 forced tiers and the b926798 alignment
screen. For SAA join archive file stem, L1 and numeric speaker ID, with
US-born English speakers as sources. Take two fitting speakers of each
sex per L1, then one of each sex held out, earliest numeric suffix first
among valid candidates. Split the passage at store / six and kids / she.
Use the first part solely to estimate speaker means and enroll voices,
the middle for training and the final sentence for the test. No held-out
target audio contributes to fitted maps, weights or prototypes.

Use each training voice's mean of all available centered frames per
canonical phone. Subtract a separate speaker speech mean for every
speaker and restore the source mean before decoding. Balance speakers
equally. Use ≥6 frames per training voice on L2, ≥2 on the shorter SAA
fit text. Silence and unsupported phones are identity for every method.
Global displacement averages phone displacements with equal phone weight.

For each phone compute the target minus source mean d, and all directions
omitting one training speaker at a time. Rank by minimum cosine to d
(clipped below at zero) times ||d|| divided by pooled within-group RMS
distance of speaker centroids to group means. Use binary weights, one on
the top third rounded up with positive scores, zero elsewhere. Break ties
alphabetically. No test evidence enters this rule. Also report the mean
cosine between disjoint same-sex speaker-pair contrasts, since leave-one-out
directions share most observations and agreement with the full mean is
optimistic. Pair by sorted ID within sex. This second measure never enters
selection. Report A descriptively, including negative values.

Interpolate from identity at .25, .5, .75 and 1. The nonselective control
multiplies all supported phone edits by the ratio of selective to all-phone
Frobenius displacement on that input, before strength scaling. It uses
only the input phone counts and frozen shifts. No reference outputs enter.

## Decision

Use frozen CommonAccent ECAPA target minus source cosine to equal-speaker
training prototypes. Validate separately for each pair on unseen natural
voices. Require a negative mean source score and positive target score,
and source preference after identity for each evaluated voice. Treat
failed screens as unavailable accent evidence. Compare speaker means at
the first interpolated crossing of half the smaller positive peak accent
gain over identity, only if that crossing is ≥.01. No extrapolation.
Require selective vs all-phone to gain ≥.01 in enrollment cosine and ≥.05
in predicted MOS with WER increasing by ≤3 percentage points. Also require
no lower accent gain than the magnitude control at the selective crossing.
Show the control at the same nominal strength and matched accent gain
where supported. Interpolations are descriptive, never rendered clips.

GO for B requires wins for a majority of informative distinct source
voices (majority of informative directions per voice), at least two
winning voices, and a win toward Spanish. With fewer than two informative
voices or no informative Spanish target use INCONCLUSIVE. Otherwise use
NO-GO if the rule fails. The overall technical decision follows B. C stays
unresolved pending judgments. No significance tests or claims of
perceptual transfer. Flag WER ≥.50 and repeated three-word runs for review.
