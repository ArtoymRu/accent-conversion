# Research journal

## Before the study

- The environment started at work / a3328a8. Fetched ot-paper and the reference branch explicitly. The narrow remote refspec prevented automatic tracking, so switched to a clean local ot-paper at 0ec4663b734478a2b0ca832a75723a55a2987e31 without upstream tracking. No changes to either other branch.
- Inspected root model, inference, configs, empty checkpoints, accent_l2 coursework, ot_accent journal, config, references, maps and tests. No equivalent pooled OT protocol. Kept this study in a sibling directory to avoid conflating two experiments.
- Read the earlier registry, corpus, real, study, mappings, transport, clp_prepare and recovery records via Git at the revision in config.json. Verified private bucket status and snapshot checksum read-only. The compact export is sufficient. No training, audio download, remote write or unrelated encoder analysis.
- The baseline ot_accent suite first lacked POT and soundfile in the analysis interpreter. Installed test-only dependencies in scratch. This does not change the research code.

## Numerical gate and pilot

- Original ot_accent suite passed 32 tests after the dependency repair. Its own unbalanced PACE smoke test warned about nonconvergence. This pilot uses a separate balanced solver with explicit residual checks.
- A synthetic near-disconnected translation stalled at the iteration cap. Added gauge-fixed Newton refinement following the historical implementation, preserving the tolerance and cost. Rechecked exact affine push-forward, rectangular marginals, translation divergence, barycentric consistency and text conditioning. All passed before loading speech.
- At 52b0c0f verified the private archive, matrix and audio-key order. Reduced run used only prompt indices 0–35 (20 fit, four enrollment, twelve query), fold 0, Arabic to Hindi. All six paths completed. Source-vs-itself W2 showed roundoff at about 4e-8. Return the mathematical zero for identical arrays before the full run. No score-based adjustments.
- Crossed bootstrap implementation will use one independent exponential weight per speaker, shared across roles, multiplied within each scored dyad and normalized globally, and one multinomial query-prompt draw shared across paths. Recompute both cloud moments per prompt draw. Matched thresholds will be recalculated inside draws. Enrollment, impostor set, gallery and fitted objects remain fixed.

## Full run and two exploratory checks

- Ran the locked sweep at 804d27a, then crossed resampling at cf1e22a. All paths and all draws completed. The same calculation from trial tables and from full-precision vectors agreed at the original sample. The macro target classifier and W2 trajectories diverged. The matched verification comparison also changed sign with impostor choice.
- After seeing the main tables, added two diagnostics, separate from all planned estimands. First, lift each frozen edit back into the original 768 dimensions, leaving orthogonal residuals untouched. Fit a separate full-feature logistic classifier on the same training rows and check Euclidean retrieval with the same held-out gallery. Second, benchmark the apparent covariance difference against 499 random speaker regroupings within each training speaker slot, preserving sex, size and text balance. Compare fold-averaged squared terms. Neither check changes a map or selects a setting.

## Delivery

- The four primary stages completed on CPU using a compact verified archive. The cached sweep took 21.66 s, uncertainty computation 48.49 s and exploratory checks 6.71 s. These wall times exclude development, environment setup and presentation. Cache reuse made further model downloads and prolonged compute unnecessary.
- The upstream ot-paper branch advanced to 06a26b7 while the study ran. Integrated that independent paper update without changing its files, preserving the exact source commits referenced by the logs. Study changes relative to that tip are confined to ot-research.
- Reviewed all eight individual PDF renderings and the illustrated report pages. The first artifact check caught pending links to the guide and registry during assembly. Completed them before final verification. Numerical source tables are generated. The Markdown report is an interpretation of those measurements.
- The image-object audit found that Matplotlib rasterized the continuous color scale in Figure 8. Disabled rasterization of the scale, regenerated the figure set and report and retained the vector-only assertion.

## VP-01 · Before running the variance correction

Verified the clean cac8e50 baseline and all checksums. Fast-forwarded ot-paper to ff4247b (paper changes only), with an empty diff for ot-research versus the reference. Verified the existing private panel, matrix and audio order using panel.py. No recovery, encoder inference or downloads of research data were necessary. Read the previous report, code, protocol, instructions and tables. A short literature check covered the previous review, public OT implementation references and a targeted paper index search. The comparison plan in VARIANCE_PLAN.md and settings in variance.json precede the new runs. No correction strength will be tuned. The old pipeline and output files remain intact.
- Synthetic tests covered conditional covariance, the Gaussian correction, exact trace scaling, query batch independence, the residual identity and speaker deletions. A synthetic covariance comparison differed by 2.1e−9 when measured against exactly uniform targets. The total covariance test now uses the actual fitted marginal, with a separate error to uniform target covariance. No fit or threshold changed.

## VP-01 · Evaluation and closeout

- Locked the criteria in 9ba36bd. At 7fdf431 ran variance.py once (21.321 s) and variance_bootstrap.py once (134.636 s). Each library used one CPU thread. Archived direction and trial scores agreed to within 5 × 10⁻¹². The training-only trace control matched each fitted barycentric trace. All 720 speaker deletions were diagnostic only.
- Implemented the frozen comparisons in 23ae5a2 and the four plots in 5636766. Ran variance_summary.py (1.636 s) and variance_figures.py (3.955 s). The four stages together took about 162 seconds wall time. See results/variance/logs. No second fitting or optimization pass, GPU, synthesis or new feature extraction.
- All 1,000 draws supported both axes. At matched W₂ the largest residual weight gained 2.40 retrieval points over the ordinary map. Its interval includes the three-point target and its difference from translation includes zero. No correction met every condition and one could not be clearly ruled out. The prespecified result is inconclusive. Stopped at that decision.
- Reviewed all four rendered vector figures. The public verifier checks the original and added trial aggregates, archived intervals, controls, common support, first crossings, criteria, figure formats and final report decision. Its initial assembly check reached the pending report link. Completed the report before the final checks. The raw panel, full query vectors and bootstrap arrays stay in ignored private storage. The original results and figures are unchanged.
- In a separate copy containing only tracked files, 11 tests and the VP-01 verifier passed. The original link checker also needed the eight linked project files outside ot-research. Included those in the temporary copy and verified the full set. Replotting from CSVs reproduced all four PNGs and four vector PDFs byte for byte.
