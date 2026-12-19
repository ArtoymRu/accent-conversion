# SPARC articulatory feasibility study

[Offline listening room](listening.html) · [Results](REPORT.md) · [Architecture](ARCHITECTURE.md) · [Prior work](LITERATURE.md) · [Audio permissions](DATA.md) · [Frozen protocol](PLAN.md)

**Stage A stopped at reconstruction.** The 20 paired views reuse 12 speakers. The file contains 12 original excerpts, 12 identity reconstructions and 12 enrollment references. No donor swap, interpolation or transformation is presented. A quick starting point is SAA Hindi / English, source hindi6.

## Listen first

Download **listening.html** and open the saved file in a recent browser with FLAC support. The GitHub source viewer does not play it. No installation, network or server is needed. Use headphones at a comfortable level. All recordings are English.

1. Choose an accent comparison and a source ID. The second reader is a same-text reference. The same sources recur across comparisons.
2. Press S or T to hear the two references. Use A, B, Space and **Switch** to compare the selected versions. Select a phone to repeat a short region, then **Clear loop** to leave it. Switching across different speaking rates uses the common sequence of approximate canonical phone anchors. Playback runs at the recorded speed.
3. Choose one of the six articulators and its X or Y coordinate. **Estimate from playback** shows tracks obtained from the output waveform. Turn it off to see what the decoder received. Identical traces share a line. See [interpretation limits](ARCHITECTURE.md).
4. **Match loudness** attenuates to the quieter of −23 LUFS and the quietest available clip in the context. Measured levels and lossless downloads remain unchanged.
5. Use **Blind** before hearing labeled examples. In reconstruction trials it randomizes the original and reconstruction and substitutes an enrollment excerpt as the voice reference. Compare accent and identity to that reader. Score 1–5 or skip uncertain fields. Save each pair before revealing. Export after listening because CSV identifies the methods. Keep the download before closing. Browser storage can be unavailable for local files. No ratings are sent anywhere. This informal tool cannot establish a perceptual result by itself.

## Offline checks

Use the extracted study folder or a clean checkout. Only the full inference replay needs sibling experiments. From this directory, CPython 3.12 with NumPy, SoundFile and Matplotlib suffices for the following checks. No data or weight download is required.

```bash
set -euo pipefail
sha256sum -c --quiet SHA256SUMS
source run.env
python verify.py
python summarize.py
python plots.py
```

The summary uses speaker-level rows and writes the same CSVs. The PNG can vary with fonts and software versions. For the optional UI smoke test, use Playwright for Node.js and set CHROME to the Chromium executable if necessary. Run `mkdir -p private` and `node browser-test.cjs`. On managed browsers blocking file URLs, `node browser-test.cjs --memory` feeds the identical file to an offline Chromium context in memory.

## Full CPU replay

See [licenses and provenance](DATA.md) first. Allow several GB for the Python environment, speech and weights. This run used CPython 3.12.14, two CPU threads and an 8 GiB memory limit. Inference can be much slower than real time. Keep assertions enabled. Use a fresh copy so no append-only results or caches from different model versions are mixed.

From the repository root run the following in Bash. The staged workspace leaves the original checkout untouched.

```bash
set -euo pipefail
dest=$(mktemp -d)
git archive HEAD ot_accent/otaccent ot-research/{xtts-validation,phoneme-ot,selective-accentflow,articulatory-accent} | tar -x -C "$dest"
cd "$dest/ot-research/articulatory-accent"
sha256sum -c --quiet SHA256SUMS
mkdir published
mv tables logs listening.html reconstruction.png published/
uv venv --python 3.12.14 .venv
source .venv/bin/activate
uv pip install --no-deps --index https://download.pytorch.org/whl/cpu torch==2.6.0+cpu torchaudio==2.6.0+cpu
uv pip install -r ../phoneme-ot/requirements.lock
uv pip install --no-deps torchcrepe==0.0.23 resampy==0.4.3
export SPARC_ASSETS="$PWD/private/weights"
bash prepare.sh
bash run.sh
```

The official code is imported from a pinned checkout. The optional PENN dependency is unused. This run kept the two extra packages and SPARC assets in temporary memory and used the existing verified sibling corpus cache. The script can build those assets from scratch. It does not require running the previous conversion experiments. Natural scoring and the first pilot overlapped here, so the first identity row appears in logs/real.log. The replay schedules these sequentially to lower peak RAM. Numerical last bits and elapsed times may vary. A failed feasibility criterion is a normal scientific stop. The script accepts only the defined gate exit codes and still builds the available results. The optional generalization study is never launched automatically.

## Result files

* [panel](tables/panel.csv), [references](tables/references.csv), [Hindi excerpts](tables/passages.csv) and [planned directions](tables/directions.csv) describe the inputs. The direction list is a design, not an execution ledger.
* [audio](tables/audio.csv) records every saved synthesis, its clock, channel and file hashes, validity checks and decoder time. [encoding](tables/encoding.csv) records pre-crop lengths, audio hashes, seeds and encoding time. [recode](tables/recode.csv) contains the diagnostic channel correlations and root mean square errors.
* [scores](tables/scores.csv) gives normalized reference and ASR hypothesis, word edits, enrollment cosine, predicted quality, voiced F0 and durations. [retrieval](tables/retrieval.csv) checks identification within this small archive panel.
* [validation](tables/validation.csv) screens accent comparisons. [reconstruction](tables/reconstruction.csv), [summary](tables/summary.csv) and [gate](tables/gate.csv) show the speaker-level differences, domain means and decision criteria.
* [Logs](logs/) include the CPU pilot and input audit. [literature_search.py](literature_search.py) is a separate optional title search using the pinned metadata mirror.
