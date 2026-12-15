# Engineering-only corrections before main fitting

* Python compilation caught an unclosed parenthesis in the NMSE expression before
  the training module was executed. It was corrected before the gradient pilot.
* The first extraction-only pilot selected two fit clips from one speaker. The
  second selected different speakers so the timing-only shuffled path could run.
  These pilot clips share a prompt; the discarded timing pilot relaxes only the
  wrong-text check. Full fit/validation shuffles require BOTH speaker and text to
  change. No main model or validation result used this pilot relaxation.
* A naive random permutation search would be inefficient for a full crossed panel.
  It was replaced before training with seeded cyclic derangements satisfying the
  full constraints. No performance-driven hyperparameter correction occurred.
* Both original pilot feature versions remain in the private feature cache, with
  their source-contract hashes and recorder source snapshots. No historical array
  or negative result was deleted.
