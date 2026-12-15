# TLP-08 — conditional matched-context falsifier (NOT RUN unless TLP-07 passes)

Dependency: ALL frozen TLP-07 validation checks must pass, then lock and evaluate
the untouched TLP-07 test without tuning. Proceed here only if context-dependent
prediction and the direct-head comparison remain supported. A failed gate stops
this phase. This document does not report any attribute-control result.

## Readout prerequisite, not a probing campaign

Use two necessary fixed readouts only. No L1/accent probe is permitted as a stand-in
for speaker identity. Keep readout development off the sealed test cohort.

1. Content: a single ridge phone classifier (alpha100), channel standardization
   fitted on FIT teacher frames only. Use the derivative's perceived-phone intervals
   and frame centers12.5ms+20ms*k; discard frames outside annotated non-silence.
   Fit on TLP-07 fit speakers/prompts and assess on disjoint validation speakers/
   prompts. Lock label vocabulary from fit. Require balanced accuracy>.25 AND lower
   95% speaker-bootstrap bound above label-uniform chance+.10. Report exclusions,
   unseen phones and majority baseline. If it fails, no alternative probe search.
2. Speaker: enrollment cosine verification using clean teacher gap statistics,
   with three enrollment prompts and three disjoint probe prompts per held-out
   speaker. Include same-L1, same-sex impostors so the readout cannot pass merely
   by identifying L1 or sex. The current six validation speakers (one per L1, all
   female) cannot alone provide this control; an additional independently held-out
   matched-speaker cohort is a prerequisite, not permission to reinterpret L1. Any channel scaling is FIT-only. Require AUC>.75, lower95% speaker
   bootstrap bound>.5 and EER<.25 for both unrestricted and matched impostors. No enrollment/probe duplicate or shared audio.
   If it fails, report that these targets cannot support this speaker readout.

Fix actual readout manifests/hashes before fitting these readouts. Their apparent
accuracy does not certify perceptual identity or intelligibility. Both readouts
must work before a two-property selectivity claim is evaluated.

## Paired context intervention

Select a fresh bounded matched-passage cohort with exact normalized transcript
matches (not merely shared file IDs), multiple held-out speakers and phone timing.
Do not repurpose the previous LibriSpeech test for development. Freeze identities,
all pairings and exclusion counts before adapted-predictor outputs.
For each source compare conditioning B from:
A original speaker/text; B different speaker/same text;
C same speaker/different text; D different speaker/different text.
Use separately encoded, strictly deleted contexts, so no waveform splice is needed.
Preserve source decoder-visible states, gap length and positions; change only the
conditioning channel. Match retained support duration within20%, use annotation-
aligned corresponding boundaries for same-text donors, and include an original-
context encode/reload sham. No hidden samples may enter any donor's encoding.
Reject ambiguous alignments before results, rather than tuning alignment on scores.

Compare original and adapted predictors. Primary selectivity contrast B−A must
move enrollment similarity toward the donor by>.05 without reducing phone accuracy
by>.02; C−A must alter the corresponding phone-distribution evidence while preserving
source-speaker similarity within.02. Report both contrasts and all failures with
paired speaker intervals. These provisional practical margins must be frozen with
actual manifests before the readouts or interventions run; no metric replacement
on the same evaluated speakers is allowed. Effects from duration/channel mismatch
or failed shams invalidate the attribute interpretation. Budget20–30min; no synthesis.

## Concrete two-source hypothesis for a later mechanism

If the above selective effects exist, test
q_i=m+UcVc B_content,i+UaVa c_speaker with two rank8 residual maps,
24,576 trainable weights, frozen encoder/decoder. Content comes from an aligned
visible-context donor; speaker condition is an independently validated enrollment
representation from other passages. Fit targets are same-text recordings of the
requested speaker, aligned using training annotations only. At inference, target
speech or target hidden frames are unavailable. This weak cross-speaker supervision
is not a same-speaker counterfactual.

Falsifier: a2×2 exchange of content and enrollment donors on held-out speakers AND
passages must show the preregistered separate effects above. Compare identical-
capacity one-source, shuffled-speaker and constant-speaker controls and a direct
24,576-parameter predictor. Stop if the two sources interact uncontrollably, the
readouts fail, or a direct predictor matches the mechanism. No disentanglement,
originality, accent conversion or translation claim follows from reconstruction.
This later hypothesis is not implemented merely to complete the roadmap.
