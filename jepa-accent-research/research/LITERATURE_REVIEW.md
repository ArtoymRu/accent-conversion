# What could be new in conditional speech prediction?

**Scope.** Search of OpenAlex title records, the ISCA archive, publisher records and arXiv before CLP-01 implementation. Queries included *accent conversion*, *accent vector*, *speech attribute*, *speech JEPA*, *audio JEPA*, *conditional JEPA*, *counterfactual speech*, *voice conversion linear* and *accent editing*. We followed references from PACE and SSL-GMMVC. This is a targeted comparison, not an exhaustive priority search. Numbers below describe cited studies and are not measurements of CLP-01. Preprints are identified by the version consulted. Hardware is given only where verified.

## Closest competition

| Work and status | Operation and resources | What the authors measured | Consequence for our claim |
|---|---|---|---|
| [Ostrovskii, Sheremet & Karpov, AccentFlow](https://doi.org/10.1007/978-3-032-37870-5_25), SPECOM 2026, online 2026, proceedings marked 2027 | Training-free population centroid delta scaled in XTTS v2 speaker space. Requires reference embeddings and synthesis. Publisher abstract and metadata checked, full text unavailable. | Reports increasing automatic accent scores across six directions on L2-ARCTIC, with a WER cost. HuBERT is an evaluation signal. | Direct precedent for the shift baseline and strength sweep. We test whether prompt-paired prediction adds anything in frozen speech encoders, without TTS. No novelty in scaling a vector. |
| [Qu et al., PACE](https://arxiv.org/abs/2609.22031), 2026 preprint v1, Tables I–II | Constrained edit in an accent-predictive subspace of frozen WavLM, then nonparallel frame-bank retrieval and fusion. Requires a reference bank and frozen synthesis modules, no new accent generator. | On L2-ARCTIC, fusion drives most of the target-classifier gain. Increasing reference influence incurs preservation costs including speaker similarity. | **Closest direct threat.** Already studies frozen accent editing and preservation curves. Our test asks whether correct text pairing helps a compact predictor. PACE's waveform metrics cannot be compared numerically to ours. |
| [Kamper et al., LinearVC](https://www.isca-archive.org/interspeech_2025/kamper25_interspeech.html), INTERSPEECH 2025 | Least-squares SSL feature mapping with source–target frame correspondences. Orthogonal and low-rank variants, followed by vocoding. No large mapping network. | Objective and listening tests show useful conversion with constrained projections. Low rank can preserve phones while losing speaker transfer. | Strong threat to generic linear editing claims. Our pooled target-L1 ridge has no target speaker enrollment and changes the attribute being tested. |
| [Tanabu et al., SSL-GMMVC](https://www.isca-archive.org/interspeech_2026/tanabu26_interspeech.html), INTERSPEECH 2026, Tables 1–2 | Nearest-neighbor frame alignment followed by a joint GMM and a posterior-weighted mixture of affine maps. Cost depends on mixture count and covariance form. | Objective and listening results report better speaker similarity with comparable intelligibility and naturalness. Phonetic structure affects mixture selection. | Even content-dependent local maps have precedent. An MLP alone is a weak novelty claim. Their target is voice identity, ours a requested L1 group. |
| [Jia et al., PSDN](https://www.isca-archive.org/interspeech_2023/jia23_interspeech.html), INTERSPEECH 2023 | Pseudo-Siamese content/accent separation over ASR bottleneck features, separate timbre encoder and generator. Authors report two days on four V100s. | Bidirectional conversion of unseen speakers with stronger target accentedness and comparable naturalness. | Establishes the value of explicitly separating content and timbre. Our weaker paired means cannot identify a same-speaker counterfactual. |
| [Bai et al., DLM-AN](https://www.isca-archive.org/interspeech_2026/bai26b_interspeech.html), INTERSPEECH 2026 | Predict common speech tokens and selectively reuse them in masked diffusion, with duration modeling and synthesis. Reports 32 greedy sampling steps. | Controllable accent retention and lowest WER among systems in their comparison. | Threatens a broad claim about content-preserving prediction and control. Our continuous utterance-level screen is much cheaper and lacks token timing and listener evidence. |
| [Lee et al., AccentDrift](https://www.isca-archive.org/interspeech_2026/lee26g_interspeech.html), INTERSPEECH 2026 | Sparse semantic tokens, accent adapter and timbre adapter in a streaming system. Reports two days on eight A6000s. | Reports 520 ms latency and favorable comparisons with prior parallel systems. | The idea of a conditional accent adapter on linguistic features already exists. We isolate marginal predictive benefit before any decoding. |
| [Kim et al., AccentCanvas](https://arxiv.org/abs/2611.08972), 2026 preprint v1 | Cross-paired shared prompts plus synthetic pairs, activity-guided discrete diffusion, about 55.4M trainable parameters, RTX 4090. | Better requested-accent similarity and boundary timing came with worse L1-to-L2 WER than some alternatives. | Strong precedent for shared-prompt supervision. Our contribution would need to concern the incremental information in pairing, not its use alone. |

## Predictive and counterfactual precedents

| Work and status | Operation and resources | Evidence and relevance |
|---|---|---|
| [Baevski et al., data2vec](https://proceedings.mlr.press/v162/baevski22a.html), ICML 2022 | Masked student predicts contextual EMA teacher representations. Requires SSL pretraining, not just a frozen readout. | Speech recognition, image and text results support latent prediction as a general mechanism. No intervention on an accent. Predictive objectives predate this pilot. |
| [Tuncay et al., Audio-JEPA](https://arxiv.org/abs/2507.02915), 2025 preprint | Spectrogram-patch prediction, momentum teacher, AudioSet pretraining. Reports four V100s for 14 hours. | X-ARES speech, music and environmental probes. A useful architecture precedent, not the speech checkpoint evaluated here. |
| [Ioannides et al., S-JEPA](https://arxiv.org/abs/2606.19398), 2026 preprint v2, Table 1 | Masked soft GMM targets via KL, static MFCC then online encoder clusters. A 51.8M speech encoder with large-scale pretraining. | SUPERB ASR, emotion and slot-filling probes show that target design matters. This is a different release from labhamlet. No evidence here that its accents are easier to edit. |
| [Assran et al., V-JEPA 2-AC](https://arxiv.org/abs/2506.09985), 2025 preprint v1 | A conditional predictor over frozen video representations, pretrained on web-scale video and adapted using robot interaction data. | Action-conditioned planning on robots demonstrates that frozen representations plus conditional prediction are established. Robot actions have temporal consequences. Our cross-speaker pairs lack that causal interpretation. |
| [Mohanty, Causal Prosody Mediation](https://arxiv.org/abs/2603.11683), 2026 preprint | Emotion-conditioned FastSpeech2 with indirect-path and counterfactual penalties over duration, pitch and energy. Requires multispeaker acoustic training and synthesis. | Reports prosody and emotion improvements in TTS ablations. A useful counterfactual framing, not proof that observational L1 groups identify interventions. |
| [Lertpetchpun et al., Accent Vector](https://arxiv.org/abs/2603.07534), 2026 preprint v1 | Scaled task vectors from multilingual TTS fine-tuning with LoRA. Reports eight A40 GPU hours. | Human and objective evaluations of accent strength and mixing. Parameter-space steering differs from paired prediction of speech features but rules out a general claim of novel continuous control. |

The exact [Speech-JEPA release and source audit](../SOURCES.md) identifies a LibriSpeech masked latent predictor. A separate original paper for these precise weights remains unconfirmed. No paper above is used as a surrogate citation for the checkpoint.

## Boundary of the evidence

The reviewed methods establish frozen feature editing, linear and conditional prediction, controllable normalization, and shared-prompt training separately. In the reviewed experiments we did not find the specific test of target-conditioned pooled residual prediction versus prompt- and condition-shuffled supervision under simultaneous speaker and text exclusion, at matched control across these two encoders. That is a **bounded evaluation gap**, not evidence of first publication. A credible contribution would need robust paired effects, controls against a content-independent shift and a change of evaluation probe or corpus. The hypothesis that predictive pretraining itself enables a better edit is speculative until pretraining objectives are compared with confounders controlled.

## Temporal prediction and conditioning · follow-up

Primary texts checked alongside the [source audit](JEPA_ARCHITECTURE_AUDIT.md). These are mechanism comparisons. No claim of a comprehensive priority search or a direct quantitative replication.

| Primary work | Closest mechanism and evidence | Implication |
|---|---|---|
| [Baevski et al., data2vec 2.0](https://arxiv.org/abs/2212.07525), ICML 2023 | Visible-only encoding, multiple masks per EMA teacher pass, convolutional prediction of contextual continuous targets with L2. Large pretrained systems evaluated on speech, vision and language. | Closest mechanism. Original [data2vec](https://proceedings.mlr.press/v162/baevski22a.html), ICML 2022, already predicted normalized contextual teacher features with a masked student. An EMA plus a light decoder cannot serve as the novelty claim. |
| [Hsu et al., HuBERT](https://arxiv.org/abs/2106.07447), IEEE/ACM TASLP 2021 | Masked classification of offline clustered hidden units with iterative label improvement, evaluated on ASR. Requires clustering and SSL training. | A frozen HuBERT FFN sequence is a useful comparison under matched data deletion. It has no corresponding pretrained continuous EMA decoder. Normalization does not remove this asymmetry. |
| [Chung et al., autoregressive predictive coding](https://arxiv.org/abs/1904.03240), INTERSPEECH 2019 | Train a recurrent model on LibriSpeech to predict future spectrum frames. Phone and speaker evaluations probe transfer. | Temporal prediction has a long history. A bidirectional hole has both boundaries and gives no streaming or causal forecast evidence. |
| [Qian et al., ContentVec](https://arxiv.org/abs/2204.09224), ICML 2022, §3.5 | Speaker-conditioned masked prediction during representation learning, with teacher and student disentanglement. Evaluates transfer and phone discrimination. Requires SSL training. | Direct precedent for feeding an attribute embedding to a speech predictor. Changing the requested group in a frozen-head experiment asks about intervention and preservation rather than nuisance removal during pretraining. |
| [Le et al., Voicebox](https://arxiv.org/abs/2306.15687), NeurIPS 2023 | Large multilingual conditional flow matching for text-guided speech infilling, tested on synthesis and editing. | Contextual speech infilling and cross-lingual conditioning are established. Our no-text latent diagnostic cannot claim synthesis or translation. |

The strongest opening in this bounded set is an evaluation of the released predictor's sensitivity to unavailable acoustics, target contextualization and content-matched controls. The task itself and the component architectures have direct precedents. A claim of priority or a causal JEPA effect remains unsupported.

## Predictive mechanism continuation — verified metadata and boundaries

[Capture records](../results/literature/paper_metadata.txt) contain identifiers,
authors, arXiv submission dates and abstracts retrieved through Hugging Face's
paper index. Author repository READMEs and PMLR source records are preserved
beside them, with URLs and Git commits. An arXiv submission date is not a venue
publication date. A failed lookup is retained, never treated as a missing paper.

| Work and verified identifier | Bibliography/status checked this round | Relevance and novelty threat |
|---|---|---|
| Baevski, Hsu, Xu, Babu, Gu & Auli, *data2vec: A General Framework for Self-supervised Learning in Speech, Vision and Language*, arXiv:2202.03555 | Submitted 2022-02-07; ICML 2022, PMLR 162, source record baevski22a and author list checked | Contextual teacher prediction is established. Our target's dependence on the full recording is a measurement confound, not a new learning principle. |
| Baevski, Babu, Hsu & Auli, *Efficient Self-supervised Learning with Contextualized Target Representations for Vision, Speech and Language*, arXiv:2212.07525 | Submitted 2022-12-14; ICML 2023, PMLR 202:1416–1429, source record baevski23a and official fairseq README checked | Closest architectural precedent: visible tokens, convolutional decoder and contextual targets. No novelty in reusing that mechanism. |
| Qian, Zhang, Gao, Ni, Lai, Cox, Hasegawa-Johnson & Chang, *ContentVec: An Improved Self-Supervised Speech Representation by Disentangling Speakers*, arXiv:2204.09224 | Submitted 2022-04-20; ICML 2022, PMLR 162:18003–18017, qian22b and official repository checked | Speaker disentanglement trades against content and already enters predictive learning. Attribute conditioning alone cannot establish a new method. |
| Le et al., *Voicebox: Text-Guided Multilingual Universal Speech Generation at Scale*, arXiv:2306.15687 | Submitted 2023-06-23; title, authors and abstract rechecked. NeurIPS 2023 status is in the earlier review; proceedings were not independently rechecked this round | Abstract explicitly describes audio-context/text-conditioned flow-matching infilling. Audio context selection and infilling are established; our latent-only diagnostics lack waveform evidence. |
| Hsu et al., *HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units*, arXiv:2106.07447 | Submitted 2021-06-14; title, authors and masked-prediction abstract rechecked. Earlier TASLP status not independently rechecked | Masked classification and continuous EMA regression differ; separate pretrained models cannot identify an objective-level causal effect. |
| Chen et al., *WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing*, arXiv:2110.13900 | Submitted 2021-10-26; abstract and official Microsoft repository checked. Source README cites the 2021 preprint, so no newly verified journal venue is asserted | Masked prediction plus denoising addresses both content and speaker tasks. Mixed-context methods face prior art in speech SSL augmentation, not just voice conversion. |
| van den Oord, Li & Vinyals, *Representation Learning with Contrastive Predictive Coding*, arXiv:1807.03748 | Submitted 2018-07-10; metadata and abstract checked; cited here as preprint | Future latent prediction and information-sensitive representations predate this project. Bidirectional infilling is a different information-access task. |
| Baevski, Zhou, Mohamed & Auli, *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations*, arXiv:2006.11477 | Submitted 2020-06-20; metadata/abstract checked; no fresh venue assertion | Masked contextual prediction and quantized contrastive targets precede our intervention design. |

The APC arXiv:1904.03240 lookup returned 404 in this particular index; this does
not invalidate the existing APC citation. Initial incorrect repository paths also
returned 404; corrected primary records were captured separately. No exhaustive
2026 literature or priority search was completed. Temporal metric priority remains
unresolved. The exact squared-distance mean/residual decomposition and permutation
invariances are elementary identities, not paper contributions. Dynamic-time
warping would allow time distortion and cannot replace a fixed-alignment endpoint
without a separate question; this round retains centered fixed-order similarity.

Publication gate: a robust corruption counterexample may motivate evaluation
practice, but does not by itself support a new predictive-control method. Context
availability effects are expected in masked predictors. A method paper needs a
falsifiable context-composition mechanism, matched information budgets, independent
content/speaker readouts and a clear comparison against conditional infilling and
speaker-conditioned SSL. An INTERSPEECH/ICASSP study is plausible only if those
checks reveal a useful controllable interaction; current evidence does not justify
claiming an original architecture, accent conversion or translation. A journal
submission would need broader models, tasks and perceptual validation.

## TLP-07 — closest frozen-model conditioning precedents

[Captured metadata and primary sources](../results/tlp07/literature/). ArXiv
submission dates are separated from verified venue years. The initial anthology
URL errors and the SpeechPrompt miss in the Hugging Face paper index are preserved;
the latter is not absence of the paper. Its author repository was verified through
the connected GitHub reader, including blob SHA and full citation.

| Work | Verified bibliography/status | Mechanism and consequence |
|---|---|---|
| Xiang Lisa Li & Percy Liang, *Prefix-Tuning: Optimizing Continuous Prompts for Generation*, arXiv:2101.00190 (2021-01-01) | ACL-IJCNLP 2021, long paper353; official anthology XML confirms authors, title and venue | Continuous trainable conditioning of frozen generative models predates this work. Learning query vectors or a reparameterization does not alone establish novelty. |
| Brian Lester, Rami Al-Rfou & Noah Constant, *The Power of Scale for Parameter-Efficient Prompt Tuning*, arXiv:2104.08691 (2021-04-18) | EMNLP 2021, paper243; official anthology XML checked | A learned context-independent query prior is a substantive baseline, not merely a nuisance ablation. Improvements can come from task adaptation without acoustic conditioning. |
| Edward J. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 (2021-06-17) | ICLR 2022 confirmed by author repository citation | UV factorization, frozen backbone and low parameter count are established. Our map acts on acoustic mask queries rather than updating a pretrained weight matrix; that distinction is not proof of priority or usefulness. |
| Kai-Wei Chang, Wei-Cheng Tseng, Shang-Wen Li & Hung-yi Lee, *An Exploration of Prompt Tuning on Generative Spoken Language Model for Speech Processing Tasks*, arXiv:2203.16773 | INTERSPEECH 2022:5005–5009, DOI10.21437/Interspeech.2022-10610, verified in author repository | **Closest speech-prompt precedent.** Adapts a pretrained spoken-unit language model through prompts for classification and sequence generation. Frozen speech-model prompting is not new; our continuous EMA-target regression and support-specific diagnostic are a different task, not automatic method novelty. |
| Menglin Jia et al., *Visual Prompt Tuning*, arXiv:2203.12119 (2022-03-23) | Metadata/title/authors verified this round; cited here by arXiv identifier rather than a newly verified venue | Prompt-based frozen-backbone adaptation is not speech-specific. A generic prompt adapter is insufficient as an original architecture claim. |
| Qian et al., ContentVec, arXiv:2204.09224 | Previously verified ICML 2022/PMLR record; metadata rechecked | Speaker-conditioned masked prediction and content/speaker trade-offs are close predictive-learning precedents. L1 labels remain an invalidated readout in this project. |
| Le et al., Voicebox, arXiv:2306.15687 | Metadata and context/text-conditioned infilling abstract rechecked; prior NeurIPS2023 venue record not newly reverified | Acoustic-context and content-conditioned infilling are established at waveform level. Our latent prediction task cannot claim translation, synthesis or selective attribute control. |

The finite support of the pinned convolutional decoder is established by its source
and the prior synthetic audit; no priority claim is made for that architectural
fact. The potentially useful question is whether correct acoustic conditioning adds
value beyond a learned positional prior, shuffled conditioning and a parameter-
matched direct prediction head. Equal trainable counts do not equalize pretrained
capacity or decoder FLOPs. Even a positive result would establish a release-specific
inductive-bias observation, not a causal advantage of a JEPA pretraining objective.

A defensible control mechanism would additionally require separately validated
content and speaker readouts and selective matched-context interventions. The
TLP-07 validation gate decides whether that further investigation is justified;
no existing keyword combination or small NMSE improvement proves originality.
