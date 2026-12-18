# AccentFlow 2.0 • selective phoneme transfer

[Listening room](listening.html) · [Findings](REPORT.md) · [Frozen criteria](PLAN.md) · [Speaker partitions](DATA.md)

**Download the HTML file and open it in a recent browser with FLAC support.**
GitHub's code viewer cannot play embedded audio. The single file needs no
server or internet connection. All speech is in English. Accent labels refer
to the corpus native-language field. Listen on headphones at a comfortable
level. Start with the original, then the target. Change the direction,
speaker or sentence above the text. The same voices reappear in several
pairs. Avoid drawing population conclusions from repeated observations.

* A and B start at full phoneme and selective edits. Each can also play
  identity, global or magnitude-matched edits. Use **Switch** to compare
  the same instant. Select a canonical phone to loop it in context.
* **Blind** draws two distinct methods and a common nominal strength at
  random. Identity always has zero strength. References remain labeled.
  Rate before revealing. Random draws can repeat. This tool supports
  informal listening and does not counterbalance a formal study.
* **Match loudness** applies playback attenuation only. The reference is
  the quieter of −23 LUFS or the quietest recording for this item. Download
  links supply lossless FLAC at the original measured level. Packing checks
  decoded PCM against every source and resynthesis.
* Ratings use a five-point scale for target similarity, voice preservation
  and naturalness. Save each pair. Export after listening because CSV names
  the methods. Two rows share a timestamp. Blanks mean skipped ratings.
  Browser storage for local files varies. Keep the export before closing.
  No ratings are transmitted. The test harness uses a temporary profile.
  The original waveform, ASR and model scores remain available independently
  of playback settings.

## Rebuild the report tables and figures

Run commands from this directory, in a clean checkout of the results commit.
The numerical replay needs CPython 3.12, NumPy and Matplotlib. Keep the sibling
directories from this branch. No downloads of data or models are needed
for this step. Exact figure hashes depend on library and font versions.

```bash
set -euo pipefail
sha256sum --check --quiet SHA256SUMS
source run.env
python summarize.py
python plots.py
python -m unittest -v test_run
```

For a browser check, install Playwright for Node.js with Chromium and set
CHROME to its executable if needed. Run `node browser-test.cjs` to open
the file offline. On managed Chromium that blocks file URLs,
`node browser-test.cjs --memory` supplies the same bytes from RAM to
an offline browser, without a server. Create private/ first for screenshots.

## Full CPU replay

Use a fresh directory. Check [licenses](DATA.md) before downloading.
Allow several GB beyond the Python environment for weights and working
files. No authentication, training or GPU is required. The run used
Linux x86-64 and CPython 3.12.14. Assertions must remain enabled.
From the repository root, stage a replay outside the checkout.

```bash
set -euo pipefail
dest=$(mktemp -d "$PWD/../selective-XXXXXXXX")
git archive HEAD ot_accent/otaccent ot-research/xtts-validation ot-research/phoneme-ot ot-research/selective-accentflow | tar -x -C "$dest"
cd "$dest/ot-research/selective-accentflow"
sha256sum --check --quiet SHA256SUMS
mv tables published
mkdir tables private
uv venv --python 3.12.14 .venv
source .venv/bin/activate
uv pip install --no-deps --index https://download.pytorch.org/whl/cpu torch==2.6.0+cpu torchaudio==2.6.0+cpu
uv pip install -r ../phoneme-ot/requirements.lock
source run.env
python ../phoneme-ot/reuse.py | tee logs/assets.sha256
bash ../phoneme-ot/downloads.sh
python grids.py | tee logs/grids.log
python ../phoneme-ot/panel.py | tee logs/l2.log
cmp tables/alignment.csv published/alignment.csv
python -m unittest -v test_run.Methods
python ../phoneme-ot/channel.py pilot 2>&1 | tee logs/pilot.log
python ../phoneme-ot/channel.py gate 2>&1 | tee logs/gate.log
```

Stop on gate failure. The run overlapped retrieval, feature extraction and
independent scoring on two CPU cores. Sequential commands use the same
frozen configuration. The SAA pilot runs inside render.py on calibration
audio before the grid. Scoring and rendering append to separate manifests.
Never reuse a partial run after changing data, models or configuration.

```bash
python archive.py 2>&1 | tee logs/archive.log
cmp tables/archive.csv published/archive.csv
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python force.py 2>&1 | tee logs/force.log
cmp tables/passages.csv published/passages.csv
for domain in L2 SAA; do
  python extract.py "$domain" 2>&1 | tee "logs/${domain}_features.log"
  python audit.py "$domain" | tee "logs/${domain}_audit.log"
  bash execute.sh "$domain"
  python validation.py "$domain" | tee "logs/${domain}_validation.log"
  python acoustics.py "$domain" | tee "logs/${domain}_acoustics.log"
done
python summarize.py | tee logs/decision.log
python plots.py
python -m unittest -v test_run 2>&1 | tee logs/tests.log
python gallery.py | tee logs/gallery.log
python verify.py | tee logs/verify.log
```

Optional cache reuse follows the layout in the adjacent studies. This run
read the sibling XTTS validation cache through reuse.py and linked
private/{knn,torch,phone} to the corresponding phoneme-ot directories
before checking their hashes. grids.py uses cached forced tiers when
present. extract.py reuses prior frame archives only when the waveform,
tier, frame archive and frame labels agree. Rebuilding without caches
does not require the old experiments to run. See the [prior dependency
notes](../phoneme-ot/README.md) for model sources.

## Reading the CSV archive

| Files in tables/ | Unit and interpretation |
|---|---|
| alignment, coverage, pilot, pilot_channel | L2 alignment exclusions, coverage and feasibility |
| archive, anchors, passages | SAA candidate files, CTC checks and retained segment boundaries |
| L2 or SAA suffixes below | Files beginning with the corresponding corpus name |
| inputs, features, coverage | PCM quality, feature archive digests, per-speaker frame counts |
| weights, held | Training-only rankings, then a secondary natural-speech check on unseen speakers |
| audio, grid | Unique saved WAV, then each condition with geometry over all speech frames |
| scores | One raw or synthetic recording, normalized Whisper reference and hypothesis, errors, voice cosine, predicted quality and accent cosines |
| phones, acoustics | Per-phone spectral changes, then within-speaker means. Selected = −1 denotes unsupported. Positive closer_db means reduced target distance |
| screen, stability, summary | Accent validation, training reproducibility and per-voice outcomes |
| comparisons, extreme | Common-support comparisons and transcripts flagged for WER or repetition |

Scores link to grid by id, and grid to input key. In comparisons the
delta columns are selective minus comparator. WER is a fraction.
The same two archive identities appear once per target direction in grid
and once each in audio. No across-corpus prototypes or speaker pools are used.
