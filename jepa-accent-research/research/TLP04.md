# TLP-04 — context availability × horizon (frozen before inference)

Gate passed: TLP-03 corruption controls validated error, velocity and centered cosine. Retrieval reversal exceeded the 5-point margin, rejecting the specified insensitivity criterion.
Lock exact file list and hashes before inference. Start with the first two test
prompts per speaker in the existing manifest (24 utterances, 12 speakers); this
is development evidence on previously inspected speakers. No trained heads.

Within each recording cross horizon {4,8,16 frames} and availability {full,
short bilateral, left-only, right-only}. Short bilateral retains at most 16 frames
per side; unilateral conditions retain at most 32 frames on one side. Compare
short bilateral versus unilateral at matched visible-token count; full is a
separate context-volume contrast. Fix central gap position. Reject clips too short
for every condition, then report the excluded IDs and durations. No context
identity swaps, pitch/rate changes or attribute claims in this initial experiment.

Erase ALL unavailable raw samples BEFORE processor/group normalization and
convolution. Mark a frame visible only if its complete 400-sample receptive field
lies in retained audio; preserve original indices, length and positional encoding.
Use the upstream hash-pinned decoder and EMA target. Compute the clean target once
per recording with the original normalization contract; score gap only. An
independent clean reference's contextual dependence remains a limitation.

Run hidden-sample substitution checks for every availability/horizon condition:
replacing excluded raw samples must leave every predicted frame unchanged.
An all-retained sham must equal the original forward. Track valid-key counts,
raw support, silence RMS and gap duration. Do not mask only after convolution.
Compare nearest and interpolated visible boundary proxy baselines. If a boundary
is unavailable, report nearest available rather than fabricating a second edge.

Primary contrasts: short bilateral minus unilateral at matched token count;
left-only minus right-only at each horizon. Outcomes: normalized error, velocity
and centered sequence cosine, pending TLP-03. Report all paired speaker effects,
cluster intervals and horizon interactions; no test-driven selection. Pilot two
recordings, extrapolate actual wall time, stop at 30 minutes and preserve partials.
No new training, no five-encoder sweep. Exact manifest and configuration are now frozen in configs/tlp04.json before inference. Baseline means/normalization are derived from student visible FFNs, matching TLP-01. The all-retained sham checks preprocessing identity; full-context horizon 8 will additionally be compared with the older exported forward within tolerance 1e-4. Hidden-sample substitution is checked for every condition. Stop on any exclusion failure. No decisions are tuned on the upcoming effects.
