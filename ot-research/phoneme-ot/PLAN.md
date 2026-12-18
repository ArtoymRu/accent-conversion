# One bounded temporal comparison

This is a separate pilot requested at a885f7c, outside the journal's larger
seven-group study. No decision is made on that study's human listening gates.
The published tree has an empty results directory apart from its README,
unfilled logs and planned claims. The channel had a one-clip check and a
fabricated-alignment smoke test. Its conditional retrieval function takes k
nearest neighbours. PACE-like stage one uses a different subspace and
unbalanced objective. The completed pooled HuBERT and XTTS runs neither
edited temporal phone states nor tested this factorial. We borrow no scores.

## Design locked before the pilot

Use settings.json and the verified L2-ARCTIC derivative, matching the earlier
Hindi/Chinese split. Index into the sorted shared prompts of duration ≥2 s for
all eight speakers. The original release textgrid/phones tiers supply canonical
labels. Compare them to the manual canonical sequence via minimum edit distance.
Remove whole prompts if any normalized word string differs or fewer than 80%
of matched midpoints agree to 40 ms. Manual labels are corrections of alignments,
not independent ground truth. The coverage audit removes four prompts.
The four diagnostic phones maximize minimum test token count (duration ≥40 ms)
among supported phones, ties alphabetically. No generated audio enters selection.

Use plain kNN-VC HiFi-GAN, trained to invert raw WavLM-Large layer 6.
Gate on four separate prompts for each of ASI and BWC. Compare identity to
original by corpus Whisper WER and same-recording VoxCeleb ECAPA cosine.
Require WER ≤30%, increase ≤5 points, mean cosine ≥.70, valid duration
and waveform, and a three-frame same-utterance replacement changing local
waveform RMS by ≥.002 and ≥3 times far-field RMS on every clip. No tuning.
This checks signal transmission only. No human judgments are inferred.

Fit each training speaker's offset on disjoint calibration speech,
and use only separate enrollment speech for the unseen source offset.
Use mean speech frames. Subtract before mapping and restore after.
Centering directly on the fitting rows would force a balanced global
centroid to zero. Use the same seeded balanced bank for all maps.
Take up to 16 frames per phone per speaker, limited by the smallest
of the six counts. Require at least six for each speaker, otherwise
all methods use identity. No edit to silence. Interpolate linearly.
Use uniform balanced Sinkhorn with squared Euclidean cost and one shared
epsilon per direction, 0.25 times pooled cross-cost median. Apply its
training target dual to unseen frames. Within each phone match the
training barycentric trace by scalar shrinkage about the translated mean.

## Practical rules

Use the previous fixed accent encoder and cosine margin protocol, with group
means recomputed on retained fit prompts. Require ≥70% correct for each real
held-out voice on the eight evaluation prompts. Require a positive average
source margin on identity for both. If either check fails the accent-based
decisions are inconclusive. Use independent five-clip ECAPA enrollment,
Whisper base.en corpus WER and UTMOS. On diagnostic phones align greedy
TIMIT CTC predictions to canonical phones by minimum edits. Compare the mean
per-phone total variation distance to the corresponding real held-out target
prediction distributions (including deletions). Also report how the AH–IH
midpoint log F1/F2 contrast changes in audio. These diagnostics have no
perceptual calibration.

For each paired comparison interpolate per-direction means at the first
crossing of half the smaller positive peak gain over identity. Report tiny
matches but use them for decisions only at gains ≥.02. Never extrapolate.
At informative matches a win needs ≥.02 more speaker cosine. If the
comparison lacks informative support, require ≥.02 more accent margin
at full strength with speaker loss ≤.02. In both cases tolerate ≤3 WER
points and ≤.15 predicted MOS loss, and require a strictly lower phone
profile distance than the comparator at the chosen point. Also require
movement toward the real target versus identity in the phone measure.
Margins are practical pilot choices. No interpolation is a synthesized clip.

A requires wins in both directions for the same map family versus its
global counterpart. B requires both directions versus conditional centroid
and versus shrinkage. Call no practical advantage if the screens pass,
both directions are measured and no such consistent win occurs. Missing
evidence is inconclusive. For C, call shrinkage sufficient to reproduce
the endpoint trade-off if it trails conditional OT by ≤.02 each on margin
and cosine, ≤3 WER points and ≤.15 MOS, in both directions. Report the
phone result separately and do not infer causal equivalence.
