# TLP-06 — frozen parameter-free context-conditioned mask seeding pilot

Motivation from executed evidence: TLP-04 shows a bilateral advantage at160/320ms
under matched32 visible tokens, not a uniform effect at80ms. TLP-04-RADIUS confirms
10 context-blind inner frames in a32-frame gap. These are developmental observations;
finite convolution support itself is not novel. No independent attribute control
or waveform result exists. The following cheap falsifier tests a possible route
past that support limit, without claiming a new architecture.

Candidate: preserve the original visible student states and change only the hidden
mask queries to q_i=m+gamma*rms(m)*B_i/(rms(B_i)+1e-8), where
B_i=(1-u_i)z_L+u_i z_R, u_i=(i+2)/(L+3), and z_L,z_R are the nearest valid student
hidden states. P(q,z_visible) is the original frozen upstream decoder. This
broadcasts globally contextualized boundary information to every mask position;
it is not an edit of pooled output embeddings. Gamma is fixed at0,.25,1, with no
selection or retraining. Gamma0 is an exact sham of the released predictor.

Same24-recording frozen TLP-04 cohort, central L32 gap, full context, original EMA
reference, strict deletion of raw hidden samples before processing. Hidden-sample
substitution must leave student states identical. Save raw arrays privately and
numerical scores publicly. Compare all gamma conditions against both the original
predictor and TLP-01-style linear interpolation of visible FFN proxy boundaries.
Score entire gap and inner offsets11:21 separately. The clean reference is reused
across all conditions. Primary: inner normalized error; guardrails: inner velocity,
centered cosine, whole-gap error. Report paired speaker intervals seed1706,2000
resamples. Fixed feasibility criterion for gamma1: inner NMSE improvement >.05
against BOTH gamma0 and the Boundary baseline, with upper95%CI <0 for both paired
contrasts; inner velocity must improve against gamma0. Report gamma.25 regardless.
Failure stops this particular mechanism; no tuning on these outputs or external
corpus. This is a development falsifier, not independent validation.

Training/inference information: no trainable parameters or target audio at
inference; only retained acoustic context, original timing and gap duration.
Complexity: one original encoder forward and O(Ld) query construction plus the
unchanged decoder. The separate clean teacher is evaluation only. Out-of-distribution
mask queries are a concrete failure risk. This is closely related to conditional
masked prediction and context-conditioned infilling (ContentVec/Voicebox); no
verified priority or novelty gap is claimed. Potential translation relevance would
be controllable context injection into predictive latents, but linguistic, speaker,
accent and waveform consequences require independent matched-context experiments.
Budget:10 CPU minutes. No model training or synthesis. Stop on exclusion failure.
