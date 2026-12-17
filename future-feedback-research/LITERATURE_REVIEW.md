# What would count as prior evidence?

**Verification is partial.** The network denied access to the CIA Reading
Room, DOI resolver, journal site, Crossref and OpenAlex. The historical
references below are bibliographic leads and a provisional synthesis from
prior knowledge. I could check author abstracts for the two ML papers
below, not full texts. This is neither a systematic review nor a priority claim.

## From human experiments to a machine test

* SRI International, *Advanced Threat Technique Assessment* (1978,
  attribution supplied in the brief). Treat an intelligence assessment of
  potential capabilities separately from a controlled replication. For
  free-response remote viewing, the timing of target selection, blind
  ranking, possible cues in transcripts, completeness of sessions and
  availability of decoys matter. Without authenticating the archive copy
  I cannot establish which protections were present or even whether the
  relevant targets were selected after responses. A hidden existing target
  would test a different proposition.
* [Bem (2011), Feeling the Future](https://doi.org/10.1037/a0021524)
  reported positive results across several time-reversed human tasks.
  Later practice on a randomly selected subset of words after recall is
  conceptually close to a future intervention. It differs from revealing
  a digit after a guess. Combining different endpoints and allowing
  flexibility in analysis makes nominal significance difficult to interpret.
  [Wagenmakers et al.](https://doi.org/10.1037/a0022790) questioned the
  exploratory analyses and evidential strength. Bayesian conclusions also
  depend on the effect prior.
* [Ritchie, Wiseman & French (2012)](https://doi.org/10.1371/journal.pone.0033423)
  reported three failed attempts to replicate retroactive recall facilitation.
  [Galak et al.](https://doi.org/10.1037/a0029709) likewise found no
  reliable recall benefit. These address specific human paradigms.
* The [Transparent Psi Project](https://doi.org/10.1098/rsos.191375)
  used a consensus protocol, multiple sites and unusually extensive
  safeguards in a replication of Bem's erotic-picture location task.
  Performance was near 50%, inconsistent with the originally proposed
  advantage. Prospective methods, automated logging and adversarial
  checks are the transferable findings. Its binary task gives no direct
  estimate for a ten-way machine prediction.
* [Boyle (2025), Testing Noetic Potential in Large Language Models](https://doi.org/10.31275/20253739)
  is the closest candidate supplied. I could not independently confirm the
  citation, methods, results or subsequent specific critiques. It would
  be misleading to attribute any of the following possible flaws to Boyle
  without that check. A proper comparison needs the actual prompts,
  denominator including invalid replies, model version, target generator
  and timestamps, feedback assignment, and all attempted comparisons.
  Even strong above-chance performance cannot identify a feedback
  contrast without an independently assigned comparison arm.

## ML evidence and search boundary

Hugging Face Papers API searches for “precognition” and “noetic” returned
no hits and “retrocausality” surfaced unrelated physics. Searching “random
number generation language models” identified these author abstracts:

* [Deterministic or probabilistic?](https://huggingface.co/papers/2502.19965)
  reports concentrated responses and sensitivity to prompt language and model.
* [Base Models Beat Aligned Models at Randomness and Creativity](https://huggingface.co/papers/2505.00047)
  reports narrow number preferences in aligned models, including preference
  for 7. An instruction to be random provides no uniformity guarantee.

Neither abstract describes this experiment. Whether anyone already ran
it remains unresolved, particularly outside arXiv. Generating random-looking
text, forecasting predictable sequences and guessing independent future
draws are distinct tasks. Conditional on any fixed guess, a fresh uniform
digit matches with probability 1/10. For any normalized vector p, expected
target mass is sum(p)/10. Even an always-seven strategy therefore has both
null expectations. Nonuniform targets, shared seeds, repeated selection
of favorable prompts, cached conversations or outcome-dependent retries
could compromise inference. Identical leakage in both arms could raise
accuracy while leaving the contrast zero, hence the separate chance checks.
