# TLP-04-RADIUS — frozen decoder-support audit

Motivation after TLP-04: bilateral benefit depends on horizon. Before proposing
context control, verify an architectural ceiling already implied by the audited
four kernel-7 decoder blocks (radius 12). This is an implementation check of a
mathematical consequence, NOT a novelty claim or speech-quality experiment.

Use only original decoder/mask weights; no encoder, audio or training. At total
length128, insert central gaps of4,8,16,24,32,48 frames, also masking the two
convolution-overlap neighbors as in the acoustic protocol. Compare two random
visible latent contexts, seeds17 and31; all missing positions use the same learned
mask token and decoder validity is all ones, as in TLP-01. Save framewise RMS and
maximum change. Expected strict blind positions satisfy distance to either visible
context >12: relative offsets11 through L-12 inclusive, or max(L-22,0) frames.
Verify changes are exactly zero there, and at least one reachable position changes.

Record actual numbers and a figure of context influence versus gap position.
A match confirms a finite support constraint, not temporal speech recovery or
causal superiority of a learning objective. This audit supplies a cheapest
falsifier for context-only steering of long-gap interiors: selection outside the
head's support cannot control them. Budget30 seconds after imports, CPU only.
