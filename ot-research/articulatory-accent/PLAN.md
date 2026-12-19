# Bounded feasibility protocol

Lock before rendering. Use the English SPARC checkpoint, default full CREPE and CPU.
The unit is a voice, with one evaluation sentence per voice. Two held speakers
per language on the common SAA final sentence, plus two L2-ARCTIC voice checks.
Fit no network. Keep the corpora separate. Source means the requested voice.
Donor means the same-text target-accent speaker. Match by recorded sex for SAA.
Use all English ↔ Russian, Spanish, French and Hindi directions. Also use the first
female Russian ↔ Spanish pair if available, for 18 directed cases. No selection
based on automatic scores.

A. First encode and reconstruct one SAA voice per language, then verify both
voices and the L2 controls before any swaps. Check decoder inputs and a small
within-utterance perturbation. Reject invalid or clipped signals. On the ten
SAA identities require mean Whisper WER ≤30% and ≤10 points above originals,
mean independent speaker cosine ≥.50 and mean predicted MOS drop ≤1.
Use a frozen accent encoder with independent training-speaker prototypes.
Report an accent comparison only if both natural speakers of **each** group
prefer their own L1. On these validated pairs, stop if a group loses its mean
identity preference. Without validated evidence, preservation is unresolved.
These proxy checks cannot certify preservation by ear.

B. Swap the complete donor time series with the source embedding. The reverse
case supplies the reciprocal swap. No F0 conversion. Require WER ≤30%, cosine
to independent source enrollment ≥.35 and greater than to donor enrollment for
a plausible individual swap. Proceed to C on passing directions only, provided
at least half of the 16 primary directions pass. Report failures. GO for
separation requires that majority and both directions for at least one pair
of speakers. It indicates speaker evidence retained with the opposite
trajectory, without asserting full disentanglement.

C. Anchor each time warp on the same ordered canonical phones. Hold source
timing, pitch, loudness and embedding fixed while mixing the 12 coordinates
at .25, .5, .75 and 1 from a shared zero. Also warp source dynamic channels
to donor time and separately substitute donor pitch and loudness on source
time. B is the joint endpoint. Check channel values by hooks. Compare against
natural ranges, since true training extrema are unavailable. For a promising
automatic trend require strictly increasing target margins at all four steps,
≤.10 WER increase over identity and ≤.10 speaker cosine loss at full strength
on both voices in both directions of at least one validated language pair.
Only such a trend with time left justifies the optional D probe. Perceptual
control remains unresolved without listening judgments. No parameter search.
