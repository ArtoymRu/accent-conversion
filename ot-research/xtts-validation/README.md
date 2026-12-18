# XTTS conditioning validation

Read the [report](XTTS_VALIDATION_REPORT.md), the [pre-synthesis design](AUDIT.md)
and the [configuration](config.json). This is one noncommercial,
speaker-disjoint research pilot. The speaker-vector baseline was built
independently. No historical AccentFlow artifacts or scores are needed.

## Reproduce

Use Linux x86-64, Python 3.12.14 and uv 0.13.9. Run from this directory
in a fresh checkout of the results commit. Check the archived files first.
The following commands regenerate tables and logs in place. Timing fields,
environment details and hashes from different hardware or math libraries
may differ. Preserve the original checkout for comparisons.

Review the [checkpoint terms](https://huggingface.co/coqui/XTTS-v2/blob/6c2b0d75eae4b7047358e3b6bd9325f857d43f77/LICENSE.txt)
and [data license](https://creativecommons.org/licenses/by-nc/4.0/) before downloading.
Use only where these terms permit. The fetch uses pinned public URLs,
requires no token and stores about 3 GB in ignored private/. Allow additional
space for the Python environment, uv cache and generated files.

```bash
set -euo pipefail
sha256sum -c SHA256SUMS
uv venv --python 3.12.14 .venv
source .venv/bin/activate
uv pip install --index https://download.pytorch.org/whl/cpu --no-deps torch==2.6.0+cpu torchaudio==2.6.0+cpu
uv pip install -r requirements.lock
uv pip check
source run.env
python audit.py | tee logs/audit.log
python fetch.py | tee logs/fetch.log
sha256sum -c inputs.sha256
python panel.py | tee logs/panel.log
python synth.py pilot 2>&1 | tee logs/pilot.log
python evaluate.py pilot 2>&1 | tee logs/pilot_asr.log
python pilot_check.py | tee logs/pilot_check.log
python evaluate.py real 2>&1 | tee logs/real.log
```

The runtime flags disable Hub auto-fetch. Only fetch.py requests model
or dataset files. The lock records the entire Python environment, including
pre-existing packages unused by these scripts. No model training is involved.

Inspect the six pilot outputs and their logs first. Abort for a failed
conditioning check, unusable speech or excessive cost. Inspect real_check.csv
before attributing meaning to synthetic contrast scores. A failed accent screen
precludes an accent conversion conclusion. Do not adjust the split or settings.

If the pilot passes, finish the fixed grid and regenerate all summaries.

```bash
python synth.py grid 2>&1 | tee logs/grid.log
python evaluate.py grid 2>&1 | tee logs/evaluate.log
python summarize.py
python figures.py
python gallery.py
python verify_audio.py | tee logs/audio_check.log
python -m unittest -v test_validation 2>&1 | tee logs/tests.log
```

Open `private/gallery.html` locally. The page embeds the first text for
both speakers across all nine distinct conditions. Keep the accompanying
attribution and license notices with outputs. Neither audio, conditioning
arrays nor model files are committed. The gallery is a listening aid,
without human ratings.

## Inspect without weights or recordings

With NumPy, SciPy and Matplotlib installed, `python -m unittest -v test_validation`,
`python summarize.py` and `python figures.py` work from the committed tables.
The tests check singular-covariance examples, transport invariants, panel
separation, per-clip injection digests and matched synthesis controls.

| Files in tables/ | Unit of observation |
|---|---|
| panel, extraction | Selected recording, then XTTS input vector with optional style digest |
| pilot, pilot_asr, pilot_qc | First six unique synthesis conditions, retained in the grid |
| real_check | One held-out real recording, signed toward its true L1 |
| fits | One directed training fit |
| projection | One held-out conditioning vector per path point, with the float32 hash |
| geometry | One 20-vector cloud before casting or at injection precision |
| audio, scores | One unique waveform, then its transcript and proxy scores |
| summary | Five utterances per speaker, method and strength |
| paired | Within-text differences against the named baseline at matched strength or zero |

The generation log includes checkpoint loading and excludes interpreter startup.
Each audio row times inference only. Identity supplies all λ = 0 conditions
and every strength for the constant identity map. Duration is fixed by GPT.
No PCM is reused across distinct grid rows. The six pilot files are reused
in place. `audio.csv` measures RMS differences on decoded PCM while
`pilot.csv` records them before quantization.

## Model references

* [CommonAccent ECAPA](https://huggingface.co/Jzuluaga/accent-id-commonaccent_ecapa)
  (MIT), trained for English accent identification on Common Voice.
  Use the feature extractor, without interpreting the original regional
  label set as the L2-ARCTIC L1s.
* [SpeechBrain VoxCeleb ECAPA](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb)
  (Apache-2.0), separate speaker-verification weights. Both encoders use
  sentence-mean-centered 80-bin features. Follow the respective YAMLs'
  LeakyReLU and ReLU activations.
* [Whisper base.en](https://huggingface.co/openai/whisper-base.en)
  (Hub metadata Apache-2.0), English recognition with the checkpoint's
  own text normalizer.
* [UTMOS22 strong](https://huggingface.co/OpenVoiceOS-Model-Exports/utmos-onnx)
  (MIT ONNX export of Saeki et al., Interspeech 2022). Feed one 16 kHz
  clip at a time and read the graph's rescaled output directly.

See [sources.json](sources.json) for immutable revisions, [inputs.sha256](inputs.sha256)
for exact file hashes, [the audit](AUDIT.md) for XTTS and corpus provenance
and [the environment log](logs/audit.log) for source-file fingerprints.
