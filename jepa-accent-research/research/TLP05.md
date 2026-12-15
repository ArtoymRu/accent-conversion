# TLP-05 — locked external falsifier before any external model results

Motivation: TLP-03's constant per-gap representation has zero dynamics yet retains
97.92% same-speaker gap retrieval versus 98.96% for the unmodified predictor.
This is an empirical counterexample to using retrieval as a dynamics safeguard,
not novel algebra. Reversal did reduce retrieval beyond the frozen five-point
margin, rejecting complete practical insensitivity to reversal.

External choice: LibriSpeech test.clean (CC BY 4.0), openslr/librispeech_asr at
71cacbfb7e2354c4226d01e70d77d5fca3d04ba1. The card and file tree were inspected:
all/test.clean/0000.parquet is 350452636 bytes, 2620 recordings. Download only this
bounded shard, never the 61 GB full dataset. It supplies new speakers, texts and
audiobook recording conditions relative to L2-ARCTIC. It does NOT provide matched
passages for speaker swaps; no swaps or accent-taxonomy claim will be made.
The predictor was pretrained on LibriSpeech, so this is external to the development
corpus, not proof of out-of-pretraining-domain transfer or unseen training texts.

The inspected CSTR-Edinburgh/vctk 31539806e8a6ee3b0c0fef88659ed518542bc564 loader
points to one entire VCTK 0.92 ZIP; its HF repository has no audio shards. Alternate
ZIP mirrors had no declared license in inspected metadata. A bounded official
VCTK subset was not established; this motivates the available licensed alternative.
No VCTK audio download or inference occurred.

Selection fixed before outputs: sort test.clean by numeric speaker_id then string
id. For each speaker take the first eight mono 16 kHz clips with duration 2–6 s,
nonzero RMS and normalized transcripts absent from the L2 manifest. Take the first
eight speakers with eight eligible recordings. No substitutions after scoring.
No speaker or prompt tuning. Save all selected audio hashes and the shard hash.

Use the original full-context raw-deletion predictor and EMA teacher, central
eight-frame gaps. Enforce hidden-sample substitution on each recording. Compare
identity prediction with its repeated within-gap mean; include untouched clean
gap and clean-gap mean controls. No networks are trained. No new parameters.
Same-speaker galleries have eight gap-only clean references, as in TLP-03.

Primary endpoint: paired constant minus original retrieval R@1, speaker weighted.
Secondary: velocity and centered cosine loss, normalized error change. Fixed
criterion for transferred retrieval saturation: lower bound of the descriptive
95% speaker bootstrap interval for R@1 change > -.05 and velocity drop > .1.
Use 2000 resamples, seed 1705; no threshold adjustments. Report every speaker
and the full interval even if inconclusive. The null is not rejected by failure
to achieve this noninferiority-like criterion. No p-value claim.

Budget 30 minutes wall time after data preparation; atomically preserve arrays and
partial tables. Do not reuse the external corpus for tuning or a second mechanism
experiment this session. Code and protocol must be committed before inference.
