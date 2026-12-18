# Feasibility and locked design

Base commit `8d77b64719051695ca079fdf5d4843b6bc630659` on ot-paper. I read
[OT_REPORT](../results/OT_REPORT.md) and
[VARIANCE_PRESERVATION_REPORT](../results/VARIANCE_PRESERVATION_REPORT.md).
Both concern pooled HuBERT. Neither supplies a synthesizer, a compatible
conditioning cache or an audio baseline. The root model uses a different
HuBERT and speaker pipeline. The XTTS mentions elsewhere are literature
or discussion. This is an independent centroid experiment inspired by
AccentFlow. No historical scores, representations or weights from that work enter it.

## Checkpoint and data

[sources.json](sources.json) fixes every public Hub revision and file.
Coqui XTTS-v2 model.pth is 1,867,929,118 bytes with SHA-256
`c7ea20001c6a0a841c77e252d8409f6a74fb423e79b3206a0771ba5989776187`.
Use only for noncommercial research subject to [CPML 1.0.0](https://huggingface.co/coqui/XTTS-v2/blob/6c2b0d75eae4b7047358e3b6bd9325f857d43f77/LICENSE.txt).
This covers outputs and requires passing on the terms or https://coqui.ai/cpml.txt.
No commercial use or paid compute assumed. Source code inspected in
coqui-tts 0.29.0, Python 3.12.14, torch and torchaudio 2.6.0+cpu,
transformers 4.57.6. See requirements.lock for the environment.
Two CPU equivalents, 8 GiB cgroup memory, no GPU, about 7.5 GiB free
at start. Stream individual assets, load weights with restricted memory-mapped
torch.load (skip Coqui's legacy on-disk rewrite), run models in stages.

Zhao et al., [L2-ARCTIC](https://doi.org/10.21437/Interspeech.2018-1110),
Interspeech 2018. [chikingsley manual v5.0 derivative](https://huggingface.co/datasets/chikingsley/l2-arctic-manual-v5.0-16k/tree/b7261545bc4e4a02910e9c85c659eb866e00db7a)
supplies 16 kHz mono FLAC under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
Downloaded three scripted shards. Exclude spontaneous speech. Repartition
by speaker regardless of upstream shard names. Select first 77 common
utterance IDs in lexical order with duration ≥2 s for all eight people.
Use disjoint blocks of 24 fit, 20 held-out conditioning, 5 source enrollment
and 28 held-out real accent checks. Each direction uses the first five
conditioning clips in order, one per new synthesis text. Both held-out
speakers are female and each fit group has two men and one woman.
Chinese and Hindi are the derivative's group labels.

## Why edit only the speaker input

* TTS/tts/models/xtts.py, get_speaker_embedding and get_conditioning_latents.
  The decoder's ResNet processes 16 kHz audio and returns a unit L2
  vector of shape [1,512,1]. The high-level routine averages multiple
  references without reprojecting. Use one clip at native rate, no trims
  or loudness normalization. Inject the linear edit directly in float32.
* get_gpt_cond_latents resamples to 22.05 kHz, computes log mels divided by
  mel_stats, averages chunk style embeddings (4 s, skip tails below 0.33 s).
  layers/xtts/gpt.py and perceiver_encoder.py give 32 learned latents with
  final RMSNorm, transposed back to [1,32,1024] for the prefix. No unit
  projection after averaging. compute_embeddings prepends these to the text.
* Xtts.inference generates the audio codes and GPT states independently of
  the speaker argument. layers/xtts/hifigan_decoder.py interpolates the states.
  vocoder/models/hifigan_generator.py adds projections of g at cond_layer
  and each of four conds. There is no mandatory normalization after editing.
  Measure endpoint-path spread in double precision and after float32 injection.
  The norm can change. The speaker route offers a verifiable single-vector
  intervention. Changes to timing and pronunciation planned upstream are
  out of reach, and timbre may affect an accent classifier.

## One planned pass

Freeze config.json before generating anything. Pilot two source/text
pairs with identity and half/full centroid plus repeat and cache checks.
Stop for invalid intervention or unusable audio. Estimate cost before
the remaining grid. If valid, use all 512 coordinates. Gaussian covariance
ridge is 5% of the mean of both sample traces, a shared positive floor
comparable to one of 20 equal-variance directions given only 72 rows and
three speakers per side. Balanced entropic penalty is a quarter of the
median squared training cross-distance. Match isotropic shrinkage to the
barycentric training trace. No tuning. Count shared zero once per pair.

Use frozen CommonAccent ECAPA features with a nearest-L1-mean cosine
contrast on fit speech. No classifier training. Require at least 70% sign
accuracy for **each** held-out real speaker before interpreting synthetic
scores. This is a descriptive screen, without perceptual calibration.
Use a separate VoxCeleb ECAPA encoder, Whisper base.en and UTMOS22 strong.
Look for consistent target movement in both directions relative to centroid
without worsening transcription, speaker similarity or quality. Two speakers
cannot establish population effects. A failed accent check makes audio-level
conversion evidence insufficient.
