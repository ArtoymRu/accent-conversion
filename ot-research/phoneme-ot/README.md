# Phone-conditioned temporal transport

See [PHONEME_OT_REPORT.md](PHONEME_OT_REPORT.md) and the
[pre-output plan](PLAN.md) at `4ac27c9`. Work is confined to this
directory. It depends on unmodified Python modules in this repository.
No paper journal run, model training or listening study is implied.

## Replay the tables and plots

Run in this directory on Linux x86-64. Use CPython 3.12.14 with NumPy,
SciPy and Matplotlib, or use the full pinned environment below. Check
the archive before overwriting logs. Results may depend on numerical
libraries, interpreter and platform.

```bash
set -euo pipefail
sha256sum --check SHA256SUMS
source run.env
python summarize.py
python figures.py
python -m unittest -v test_maps test_results
```

## Full replay on CPU

Use a clean checkout containing this directory, ot_accent and the previous
XTTS validation. Allow approximately 7 GB for model, data and intermediate
files in addition to Python and the installation cache. Only public artifacts
are needed. Review the licenses below. Do not run Python with assertions
disabled. Use a fresh private/ directory and clean generated tables for a
new run. The following commands stage a fresh run without touching the
original checkout, from the repository root.

```bash
set -euo pipefail
dest=$(mktemp -d "$PWD/../phone-replay-XXXXXXXX")
git archive HEAD ot_accent ot-research/xtts-validation ot-research/phoneme-ot | tar -x -C "$dest"
cd "$dest/ot-research/phoneme-ot"
sha256sum --check SHA256SUMS
mv tables archived_tables
mkdir tables
uv venv --python 3.12.14 .venv
source .venv/bin/activate
uv pip install --no-deps --index https://download.pytorch.org/whl/cpu torch==2.6.0+cpu torchaudio==2.6.0+cpu
uv pip install -r requirements.lock
source run.env
python reuse.py | tee logs/reuse.sha256
bash downloads.sh
python alignments.py | tee logs/archives.log
python panel.py | tee logs/alignment.log
cmp tables/alignment.csv archived_tables/alignment.csv
python -m unittest test_maps test_results.Comparison
python channel.py pilot 2>&1 | tee logs/pilot_channel.log
python channel.py gate 2>&1 | tee logs/gate.log
```

The gate exits nonzero on failure. Stop there in that case. On success
run the following once. Separate processes keep memory bounded. We
overlapped feature extraction and generation with preparation of the
independent references, and ran phone decoding and audio scoring in
parallel. The sequential commands use the same inputs and thread counts.

```bash
python channel.py extract 2>&1 | tee logs/extract.log
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scoring.py prepare 2>&1 | tee logs/natural.log
python generate.py 2>&1 | tee logs/generate.log
python verify.py | tee logs/verification.log
python gallery.py | tee logs/gallery.log
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scoring.py score 2>&1 | tee logs/score.log
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python phones.py 2>&1 | tee logs/phones.log
python summarize.py | tee logs/decisions.log
python figures.py
python -m unittest -v test_maps test_results 2>&1 | tee logs/tests.log
```

Open [listening.html](listening.html) locally after downloading the file. Full replay writes a copy in `private/`. The page contains original recordings and
all conditions for the first prompt, with attribution. Do not commit the
private directory. Reusing the existing sibling validation cache is optional.
The script verifies files against its pinned manifest before reading them.
A fresh export downloads just the needed files, without XTTS. For cached
replay, symlink the existing sibling validation's private/ directory into
the exported validation folder before running reuse.py.

## Provenance

* Zhao et al., [L2-ARCTIC](https://doi.org/10.21437/Interspeech.2018-1110).
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
  Use the 16 kHz manual derivative by chikingsley in
  [the input manifest](../xtts-validation/sources.json). The
  [v5.0 release mirror](https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/tree/cc02fd37197966e5de11ad737f7affd577c61992)
  supplies the original TextGrids. Range reads check ZIP member CRCs.
  Archive digests in logs/archives.log are publisher metadata. The panel
  records measured hashes of decoded samples and individual TextGrids.
* Baas et al., [kNN-VC](https://github.com/bshall/knn-vc/tree/c616845c4e309e24d5927f15adbdf277a3d65358),
  MIT code and release v0.1 WavLM-Large and plain HiFi-GAN. Checkpoint
  hashes are in logs/channel.sha256. No nearest-neighbor retrieval.
* The [prior evaluation guide](../xtts-validation/README.md) documents
  CommonAccent, SpeechBrain VoxCeleb, Whisper base.en and UTMOS22 strong.
  The pinned inputs used here are in logs/reuse.sha256. Only evaluator
  code and verified public inputs carry over, with no cached scores.
* [TIMIT phone recognizer](https://huggingface.co/vitouphy/wav2vec2-xls-r-300m-timit-phoneme/tree/efb7ae9b88f13db0d42eac8cedbba19739e2a278)
  (Apache-2.0). Use greedy CTC with its own blank and vocabulary,
  preserving flap DX and mapping the two affricate symbols explicitly.
  The code reuses otaccent.metrics alignment and IPA tables. Exclude
  inserted predictions from canonical rows and count deletions separately.

## Table guide

| CSV | Unit |
|---|---|
| alignment, coverage | Recording with exclusion flag, then phone counts per fitting speaker in frames and test speaker in tokens ≥40 ms |
| pilot_channel, pilot | Local intervention and ASR/voice checks on eight separate recordings |
| features, bank | Frame archive digest and sampled indices into concatenated fitting frames, in panel order per speaker |
| solvers | Direction and cell, with scaling residuals and trace checks |
| audio, levels | One resynthesis with signal checks and SHA-256, then paired RMS levels |
| natural, scores | Real validation and independent audio measurements including transcripts |
| ctc, local | Greedy strings and aligned tokens with available vowel formants |
| geometry | Speech-frame cloud per direction and condition |
| phone_summary, summary | Per-phone distributions, then eight-clip speaker summaries |
| comparisons, screens | Pairwise full and first-crossing contrasts, real/identity checks and shrinkage criterion |

The first-crossing tables use changes in means, with test minus comparator
signs. The `used` flag selects the prespecified match or endpoint. The
`win` indicator on an unused row does not enter either decision.
