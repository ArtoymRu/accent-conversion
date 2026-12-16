# Real-speech protocol

Run from `jepa-accent-research` on Linux with Python 3.12, curl and about 6 GiB of free storage. A GPU is unnecessary. No training service, synthesis, private data or paid endpoint is involved. The supplied configuration reads the publicly redistributed, [manually annotated 16 kHz derivative](https://huggingface.co/datasets/chikingsley/l2-arctic-manual-v5.0-16k/tree/b7261545bc4e4a02910e9c85c659eb866e00db7a) of [L2-ARCTIC v5](https://psi.engr.tamu.edu/l2-arctic-corpus/). Credit Zhao et al. (2018) and the derivative maintainer chikingsley. Original data and adapted corpus metadata including transcripts are subject to [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). This panel excludes spontaneous speech, non-shared prompts and text mismatches. Review [model terms and JEPA code](SOURCES.md) before running extract.sh, which explicitly enables that pinned model's custom code.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r research.txt
export OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
bash trace.sh corpus extract-smoke environment tests
for stage in pilot extended scale
do
  bash trace.sh "extract-$stage" "$stage"
  python -m src.record "verify-$stage" python -m src.verify_real "$stage"
  python -m src.record "index-$stage" python -m src.index_run "$stage"
  bash trace.sh "figures-$stage"
done
python -m src.record journal python -m src.journal
python -m src.record paper python -m src.paper scale
```

The traced commands above require a clean committed source tree and rebuild the numerical analyses even in a checkout containing published CSVs. They reuse cached encoder files, repeating the short benchmark to verify determinism. Use bash analyze.sh for a quick resume that skips already computed tables. The [run ledger](results/logs/execution.csv) and individual run.json records contain the actual commands, environment settings, timestamps, wall times, source and Git hashes for the instrumented run. Use the recorded hashes for exact versions. The [exploratory log notes](results/logs/original/README.md) explain the first runs. For an offline model mirror set SNAPSHOTS to a directory with jepa, hubert, wavlm and data2vec subdirectories, each containing its exact Hub snapshot. We used this route and verified weight and JEPA Python hashes. The standard path downloads the pinned revisions. Never add the cache to git. When changing extraction code, data or package versions start with a fresh cache. For a minimal experiment stop after analyze.sh pilot and run python -m src.visualize pilot. The previous synthetic and MFCC exercises use run.py independently.

## Design

The raw Parquet partitions are pooled to construct new speaker-disjoint folds. The manifest indexes local audio and perceived phone intervals rebuilt by src.corpus. Speaker tuples in src.datasets determine fold membership. The corpus's Chinese label maps to Mandarin per the original L1 table. Split names from the derivative are provenance only. The prompt order is a NumPy seed-17 permutation of sorted, shared IDs with identical transcripts. The first 16 define the pilot and expansion. The pilot includes all four speakers per Arabic and Mandarin group and states 0, 6 and 12. The expansion adds four more L1 groups and all states. Scale uses all available exact matches up to 128. The same files and folds apply to every model. For benchmarking, pandas samples ten pilot rows with random_state 17, repeated twice for determinism. Benchmark load includes imports within build, verification and initialization. Per-file timing includes waveform processing and network forward, excluding FLAC read, disk writes, duplicate check and subsequent pooling. Peak RSS covers the process. The initial exploratory timing file also contained extrapolations. They are not measured full-panel durations and are omitted from the controlled benchmark.

Each utterance is 16 kHz mono. Use native checkpoint processors with per-file normalization except WavLM, which requests no normalization. No padding. The 13 states contain the transformer input and 12 block outputs, with architecture-specific normalization and positional encodings. Mean over all frames, including pauses. MFCC uses a 400-sample Hann window every 320 samples, 512-point FFT, 40 triangular mel bands over 0–8 kHz, log and orthonormal DCT-II including coefficient zero. All representations use the same 12 train-only principal axes per model, layer and split, normalized by the square root of the mean retained training variance. Axes are fitted separately. Distances vary with geometry even after common scaling.

### Probes and geometry

Each fold leaves out one sex-matched speaker per L1. Standard evaluation reuses prompts between training and test. The unseen-text condition trains on the first floor(P/2) prompts only and evaluates the remaining prompts on held-out speakers, refitting PCA and logistic regression (C=1). A separate linear ridge probe (alpha 100, train-only channel standardization, native width) labels the frame whose center is closest to the midpoint of each perceived phone. Drop intervals without a frame center inside. Frame centers are 12.5 ms plus multiples of 20 ms. Cache float16 for those frames and float32 utterance means. Use prompts 0–7 for phone training and 8–15 on test speakers. Scale retains this 16-prompt phone panel. MFCC has 13 channels and the encoders have 768, so phone probe capacity differs.

Cross-L1 recall@1 and reciprocal rank search each other held-out speaker's prompt gallery by Euclidean distance and average over directions. Same-L1 retrieval uses a different, sex-matched speaker from the fit pool. Verification enrolls held-out speakers with their first ceil(P/2) prompts, then scores remaining probes against all enrollment means using cosine. Approximate EER averages false accept and false reject rates at the closest empirical ROC crossing. The main impostors speak other L1s. A supplementary control fits PCA on the opposite sex and compares two unseen speakers of the same L1 and sex, with both gallery and query speakers excluded from fitting.

Training geometry includes covariance eigenvalues, entropy effective rank, a trimmed TwoNN estimate (origin-constrained slope, top 10% ratios removed), silhouette and mean Euclidean distances. Distance contrasts use different prompts and match gender. The test silhouette is confounded by one speaker per group. W₂ uses regularized Gaussian training moments. PCA/UMAP figures display fold 0 training points only. UMAP operates on the same 12 coordinates, with 15 neighbors, min_dist 0.1 and seed 17. Indices on the prompt color scale indicate identity only.

### Transformation and inference

Map each source L1 to each other L1 within fold. Training data supply the two centroids and covariances. Gaussian OT uses a 0.1 identity ridge. Entropic OT uses a uniform Sinkhorn coupling, squared Euclidean cost and epsilon 0.25 times the median training cross-cost. Use a marginal error tolerance of 1e-9. If 1,000 iterations do not meet it, solve the same log-domain dual with a fixed gauge and damped Newton steps, checking column errors after row normalization. Extend to a new point by softmax over log target scaling minus squared distance divided by epsilon, then take the target barycenter. There is no test-time refitting. Interpolate x + λ(T(x) − x) at 0, .25, .5, .75, 1, 1.25, 1.5. Identity is stored once at zero. Values over 1 extrapolate.

Energy is the empirical 2 E||X−Y|| − E||X−X′|| − E||Y−Y′|| with diagonals included. MMD² uses a Gaussian kernel with squared bandwidth equal to the same median training cross-cost, including diagonals. Both are biased V-statistics. Paired RMSE uses the same target prompt. RMS displacement quantifies movement. Source cosine compares each transformed point to original enrollment from the other half of that speaker's prompts. This proxy also captures L1 and channel characteristics. A fixed training probe supplies target prediction rate. Held-out source labels select the direction. This is an oracle-label study.

Compare methods at λ=1. First average directions within fold, then average four speaker folds equally. Report ranges and paired differences with fold SD. Training sets overlap. Neither folds nor prompt rows are independent replicates. No utterance-level significance tests. Mid-depth (state 6) is fixed for model comparison. Layer maxima are descriptive only.

## Private offline preservation

Once an extraction stage is complete, export only the required artifacts to a private directory **outside** this repository. Keep it alongside a clone of this branch. This does not send files anywhere. Originals remain subject to their distribution terms. Each archive includes the three source Parquet files with audio and interval annotations, model configs, exact weights, Speech-JEPA Python files, the numerical cache, checksums and source notices. It excludes credentials, unrelated Hub cache files and installed dependencies. Preserve the software environment separately if you require a fully disconnected installation.

```bash
python -m src.archive pilot ../private-run
python -m src.archive verify ../private-run
# For the larger run, repeat with extended or scale instead of pilot.
tar -C ../private-run -cf ../private-run.tar .
```

From the research directory in a clean checkout, with dependencies already installed, point SNAPSHOTS at the unpacked snapshots directory and copy its cache into the working tree. Use your own trusted copy only, since the model snapshot includes executable Python.

```bash
python -m src.archive verify ../private-run
export SNAPSHOTS="$(realpath ../private-run/snapshots)"
export HF_HUB_OFFLINE=1
cp -R ../private-run/cache .
python -m src.corpus
export RECOMPUTE=1
bash analyze.sh pilot
```

Run `sha256sum -c /absolute/path/to/results/logs/pilot.sha256` inside the private folder to compare with the archived pilot bytes. Hashes validate identical artifacts. Numerical reruns on different CPUs, libraries or kernel implementations may not reproduce the same byte sequence. The optional --hardlink flag is for temporary staging on small disks. It shares underlying files where possible, so always copy the staged data to separate storage for an independent backup.

## CLP-01

Use a fresh clone of this branch for replay. Run from jepa-accent-research. The commands write derived artifacts in that clone. The [execution ledger](results/conditional/execution.csv) links each original stage to run.json with command, UTC time, wall duration, environment, source hashes, git SHA and checkpoint revisions. Each directory contains raw stdout and stderr. The [report run](results/logs/runs/clp01-report/) follows the ledger. The recorder's config field describes the common corpus pipeline. The experiment parameters are in [clp01.json](configs/clp01.json) and [clp01_gate.json](configs/clp01_gate.json), fingerprinted in the source list for the relevant stages.

### Audit without any model downloads

The independent audit needs only Python 3.12 and the tracked files. It reads the selected predictions, the per-direction grids, split and manifest, probe predictions and fit hashes. It recalculates the summary and gate for comparison. Use normal Python with assertions enabled.

~~~bash
python -m src.record replay-audit python -m src.clp_verify
~~~

### Replay heads on CPU

Install the pinned packages at the top of this file. Skip the earlier five-encoder pipeline. Restore the compact private CLP01-state6.npz to cache/clp01/state6.npz. Its audio array contains SHA-256 identifiers only. The other arrays hold pooled float32 features. The [panel digest](results/conditional/inputs.json) and [matrix hashes](results/conditional/cache_audit.csv) travel with the repository. This file remains subject to the [source terms](SOURCES.md). A local workspace copy is temporary. Save it separately to keep a private backup.

~~~bash
set -e
mkdir -p cache/clp01
cp /path/to/CLP01-state6.npz cache/clp01/state6.npz
python -c 'import hashlib,json,pathlib; p=pathlib.Path; assert hashlib.sha256(p("cache/clp01/state6.npz").read_bytes()).hexdigest()==json.loads(p("results/conditional/inputs.json").read_text())["panel"]'
~~~

If the compact panel is missing but the original feature directories are available, run only the preparation step below. From scratch, use the complete block after reviewing the pinned custom code and licenses. These extraction commands follow the [original JEPA](results/logs/runs/extract-scale-jepa/run.json) and [HuBERT](results/logs/runs/extract-scale-hubert/run.json) runs. Use an offline mirror through SNAPSHOTS if required.

~~~bash
set -e
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
python -m src.record replay-corpus python -m src.corpus
python -m src.record replay-jepa python -m src.real scale jepa --trust-jepa
python -m src.record replay-hubert python -m src.real scale hubert
python -m src.record replay-prepare python -m src.clp_prepare
~~~

Then replay the new experiment or start at summary to regenerate the analysis from the published CSVs.

~~~bash
set -e
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl XDG_CACHE_HOME=/tmp/cache
python -m src.record replay-validation python -m src.clp validation
python -m src.record replay-test python -m src.clp test
python -m src.record replay-summary python -m src.clp_summary
python -m src.record replay-verify python -m src.clp_verify
python -m src.record replay-figures python -m src.clp_figures
python -m src.record replay-report python -m src.clp_report
~~~

The gate checks the published validation CSV digest before testing. The fit fingerprints must match across phases. Hardware, library or thread changes can prevent byte-identical recovery. Investigate a mismatch in a separate clone and preserve logs. Do not replace the locked selection or original hash catalogs. The narrative generator is specific to the published decisions and cites original CLP-01 timings. New replay times appear under results/logs/runs/replay-*. No inference or private files are needed for the summary, audit or figures.

## CLP-02 and temporal work

Use a separate clone of the research branch, Python and pinned packages from above. Set single-thread CPU execution except where the extraction command overrides it. [Recovered package versions](results/recovery/inventory.json) include the safetensors version. Reference numerical claims only after verification. The tests run without credentials in the Python process when using the local mirror.

~~~bash
set -e
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl XDG_CACHE_HOME=/tmp/cache
python -m unittest test_entries
python -m src.record replay-choices python -m src.check_choices
python -m src.record replay-clp02 python -m src.clp2_reduce
python -m src.record replay-temporal python -m src.gap_verify
python -m src.record replay-plots python -m src.gap_plots
~~~

These checks need only published data and dependencies. CLP-02 regenerates the plots and primary tables and recounts individual hits. The temporal audit independently uses energies, cross-products and candidate distances. It cannot reconstruct private frame tensors or test the original encoder calls from those statistics.

### Rerun CLP-02 predictors

Restore the CLP-01 private panel exactly as above. Locked selection and fit checks require the published reference artifacts. Output paths are fixed to the experiment in the replay clone. Never change a published lock for a divergent platform.

~~~bash
python -m src.record replay-c2v python -m src.clp2 validation
python -m src.record replay-c2t python -m src.clp2 test
python -m src.record replay-c2check python -m src.clp2_reduce
python -m src.record replay-c2choices python -m src.check_choices
~~~

### Temporal source material and extraction

Use the audio reconstructed by src.corpus. The two ordinary checkpoints are pinned in configs/models.json. Set SNAPSHOTS to their parent directory when using offline snapshots, or leave it unset for the Hub. Inspect the pinned JEPA code and [terms](SOURCES.md) before executing. The decoder loader checks the upstream commit and exact module digest before loading just the reviewed decoder definitions. The larger extras file is distinct from the ordinary encoder. No training software from the upstream clone is installed.

~~~bash
set -e
export JEPA_ROOT="$PWD/cache/jepa"
mkdir -p "$JEPA_ROOT"
git clone https://github.com/labhamlet/SpeechJEPA.git "$JEPA_ROOT/code"
git -C "$JEPA_ROOT/code" checkout --detach 9e5298f9f48be04ab8aeeed1e578936b758f2acf
url=https://huggingface.co/labhamlet/speech-jepa-base/resolve/11d06c8e2193c390d4cbef888a56383c12796036
curl -fsSL "$url/training_config.json" -o "$JEPA_ROOT/train.json"
curl -fsSL "$url/jepa_pretraining_extras.safetensors" -o "$JEPA_ROOT/extras"
for key in jepa hubert
do
  python -m src.record "replay-smoke-$key" python -m src.temporal smoke "$key"
  MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m src.record "replay-extract-$key" python -m src.temporal extract "$key"
done
python -m src.record replay-gap python -m src.gap
python -m src.record replay-gap-audit python -m src.gap_verify
python -m src.record replay-gap-plot python -m src.gap_plots
~~~

The fixed manifest comes from src.temporal.panel. Source audio and cache bytes are hashed per recording. Interrupted extractions resume from paired NPZ and JSON files under cache/tlp01. Use a fresh cache after code, environment or configuration changes. Temporal arrays contain full clean references, the masked context neighbors and, for Speech-JEPA, the released head prediction. The released decoder executes during extraction. Its entry in fit.csv times stacking cached predictions only. Do not add it as another decoder pass. Sum logged elapsed seconds including smoke failures for the CPU budget. Private files are excluded from version control.

### Records and status

[Registry](EXPERIMENT_REGISTRY.csv) rows are hypotheses. [Process ledger](results/recovery/ledger.csv) rows are recorded invocations, with separate raw streams beside each run.json. Recreate the indexes with python -m src.registry in the source checkout. The recorder's config field is the shared corpus configuration. Experiment configs are separately fingerprinted under source_sha256. Each timing is the sum of observed elapsed times for the listed runs, including any failures. Stages overlap only conceptually. The legacy extraction cannot be timed retrospectively. UNRECORDED means unavailable, distinct from NOT RUN. A paused or failed stage is visible by exit code. A fully verified reduction is distinct from independent reproduction with different hardware or personnel. The generated report cites the original logs, not private replay clocks.

### TLP-02 screen and publication

The screen uses only training rows of the JEPA temporal cache. For an audit from tracked outputs alone skip src.alignment. The failed prerequisite means there is no conditional test run. Generate the report only after all checks succeed. As with CLP-01 the narrative uses the original named runs.

~~~bash
python -m src.record replay-align python -m src.alignment
python -m src.record replay-screen python -m src.screen_verify
python -m src.record replay-note python -m src.continuation
~~~

Run python -m src.registry to regenerate the family list and process index after logging. The CLP-01 and continuation generators use section-bounded replacement. The baseline generator preserves the later journal suffix beginning at the pause. The journal regression test exercises replacement followed by an unrelated entry. See the [audit](research/RECOVERY.md) for the limits of the historical capture.

### Clean checkout and optional private export

The [cache-free replay](results/logs/runs/temporal-clean-audit/) ran python -m src.replay_checks through the recorder in a separate detached checkout without cache/. It checks regeneration of both later journal sections and tracked numerical tables. This verifies reductions on the same machine. It is not a fresh model run.

To keep the minimum data for the proposed order test, after JEPA temporal extraction run python -m src.gap_export /private/path/TLP01-gaps.npz with a new output path. The [digest and dimensions](results/tlp01/export.csv) describe an archive with only test audio identifiers (SHA-256), predicted frames and EMA reference frames, in manifest test order. It omits waveforms, weights, training features, HuBERT and full trajectories. It does not replace the full archive. Keep it privately, subject to [source terms](SOURCES.md), and verify its digest after copying to independent storage. An export on the current host alone provides no off-host redundancy.

## TLP-03 continuation

Use huggingface_hub 1.33.0 and the protected HF_TOKEN binding. The Cloud policy
must allow Hugging Face before restoration; a proxy 403 is not evidence of a bad
token. No token values belong in commands or logs.

```bash
python -m src.record predictive-restore python restore_jepa.py --mode compact --out cache/JEPA-f440cf3
python -m src.record tlp03-corrupt python -m src.temporal_corruption cache/JEPA-f440cf3/exports/TLP01-gaps.npz
```

Both commands completed after network access was applied. Protocol: research/TLP03.md. Outputs are separate
from TLP-01. To regenerate only the corrected scale status and this continuation's
journal entry without unavailable raw corpus partitions, use
`python -m src.predictive_status`. It now consumes verified TLP-03–06 outputs and
leaves historical logs intact.


### Predictive context and control continuation

All protocols were committed before their respective inference/evaluation runs.
For exact invocation environments, use results/predictive_execution.csv and the
linked run.json records. Inference requires raw selected audio, original JEPA
weights/EMA and pinned upstream source; no paused encoder sweep is necessary.
Use `restore_jepa.py --mode predictor` for the smallest model restore, then the
same pinned upstream checkout and extras arrangement as TLP-01. Reuse cached
predictions for numerical replay instead of rerunning models.

New private arrays are currently preserved locally; off-host upload is incomplete
and the helper refuses it. Automatic approval review rejected the S3 transfer
host, so explicit approval is needed before retrying. After complete roundtrip
verification, restore with `HF_HOME=/workspace/hf-cache HF_XET_CACHE=/workspace/hf-cache/xet
python restore_predictive.py --out cache/recovered-predictive`. The immutable prefix
and manifest digest are pinned by results/predictive_backup.txt. The downloaded
inner cache/tlp04, cache/tlp05 and cache/tlp06 folders may be copied into the
project ignored cache only after ensuring existing files agree; never overwrite
differing caches. Original TLP-03 inputs remain in the earlier compact snapshot.

```bash
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/jepa-mpl python -m src.predictive_verify
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/jepa-mpl python -m src.predictive_reduce
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/jepa-mpl python -m src.predictive_reduce results/tlp04
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/jepa-mpl python -m src.predictive_report
```

The verifier reads private tensors plus public tables; it is not new inference.
The external test and parameter-free seeding both failed their locked gates. Do
not change locks or tune a second external condition during replay. TLP-07 is a
future proposal, NOT RUN. No source instructions permit waveform claims here.

## TLP-07 calibrated conditioning

The original research/TLP06_NEXT.md is preserved; use the separately committed
research/TLP07_AMENDMENT.md and configs/tlp07{,_training}.json for this session.
The manifest fixes 144 fit, 36 validation and 48 sealed test recordings. Data/model
revisions, extraction source/config/preprocessing/package hashes and per-cache
checksums are recorded in results/tlp07. No previous LibriSpeech external test is
used for fitting or selection.

First inspect running processes and checkpoint files; never launch a duplicate
training process. The matching Python environment is recorded in
results/tlp07/dependency_versions.txt. Preserve existing files before any replay.
Do not alter package/config/source hashes to force an old cache to match.

```bash
export HF_HOME=/workspace/hf-cache HF_XET_CACHE=/workspace/hf-cache/xet
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MPLCONFIGDIR=/tmp/jepa-mpl
python -m src.conditional_preserve audit
python -m src.conditional_verify
python -m src.conditional_train train
```

The training command resumes matching atomic heads, optimizer state, RNG and
completed epochs. It does not refit complete checkpoints. Validation cannot be
scored unless all 12 fits finish the same locked 200 epochs. Commands that generate
or change experimental outputs must be invoked through src.record in a clean
committed source tree, with a fresh run name. The exact original commands/source
revisions and wall times are in results/tlp07/execution.csv and recorder logs.

```bash
python -m src.record tlp07-replay-validation python -m src.conditional_evaluate validation
python -m src.record tlp07-replay-check python -m src.conditional_verify
python -m src.conditional_inventory
python -m src.conditional_report
python -m src.registry
```

Use these only in a replay checkout, preserving original numerical tables. Cached
predictions avoid repeated decoder inference. The evaluator applies the fixed
per-seed practical margins and speaker intervals; it never selects a best seed,
epoch or threshold. Test extraction/evaluation refuses a failed validation gate.
TLP-08 and the two-source hypothesis are conditional on the gate and valid readouts.

If latent caches are missing, use existing authorized raw Parquet partitions and
the JEPA-only snapshot restoration/pinned upstream decoder arrangement documented
above. Run conditional_data fit/validation through src.record; never run prepare
again over a different manifest without a new experiment/protocol. Test caches are
not necessary when the validation gate fails. New feature inputs use strictly
erased audio and original positions, with crop/full and hidden-sample checks.

### Conditional artifact preservation

The phase0 staging descriptor and file list are in results/tlp07/snapshot_phase0.txt
and snapshot_phase0_files.csv. Staged payloads are immutable copies, independent of
subsequent source/checkpoint changes. Old verified and partial remote prefixes are
never overwritten. The signed S3 transfer destination requires explicit user
approval; do not retry, use another endpoint or change bucket privacy without it.

After authorization and an applied network grant, the supported helper is
`python -m src.conditional_preserve transfer /path/to/immutable/plan.json`.
It checks pre-existing remote bytes before skipping them, uploads missing files,
verifies remote sizes, restores every file into a separate directory and verifies
SHA-256 before publishing COMPLETE. Failed/incomplete stages remain resumable.
The final stage also includes new latent arrays, all lightweight head/optimizer
checkpoints, splits, configs, dependency records, raw results and run provenance.

Only a descriptor at results/tlp07/snapshot_verified.txt authorizes restoration:
`python restore_conditional.py --out cache/restored-conditional`.
The helper refuses absent/unverified snapshots; local staging is not off-host
preservation. Never delete the source cache before verified remote preservation.

## Invariance • frozen development runs

Start in `jepa-accent-research` with the research branch and a clean tracked source tree. Use a new environment and a fresh output checkout for exact replay. Preserve existing evidence. Commands assume Linux x86-64, Python 3.12 and two CPU threads. The recorded run reused installed CPU Torch 2.6.0+cpu from the workspace environment via a site-packages path after the pinned libraries. See [environment and provenance](results/invariance/). The checkout does not include private arrays. Numerical figures can be regenerated from summary tables alone.

~~~bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt transformers==5.2.0 huggingface_hub==1.33.0 soundfile==0.14.0 pyarrow==22.0.0 praat-parselmouth==0.4.7
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HOME="$PWD/cache/hf" HF_HUB_DISABLE_PROGRESS_BARS=1
export SNAPSHOTS="$PWD/cache/invariance/snapshots" JEPA_ROOT="$PWD/cache/invariance/jepa"
export MPLCONFIGDIR=/tmp/inv-mpl
git clone https://github.com/samsad35/insideSSL /tmp/inside
git -C /tmp/inside switch --detach aa4123f4330f5184c6835f41d705dbc1077cbba9
python -m src.inv_audit
python -m src.inv_restore
python -m src.record inv-audio-pilot python -m src.inv_audio pilot
python -m src.record inv-audio-dev python -m src.inv_audio dev
python -m src.record inv-checks python -m src.inv_checks /tmp/inside
for model in jepa hubert wavlm data2vec
do
  python -m src.record inv-static-pilot-$model python -m src.inv_run static pilot "$model" || break
done
python -m src.record inv-static-check python -m src.inv_reduce static pilot
python -m src.record inv-plan python -m src.inv_plan
python -m src.record inv-geometry-pilot python -m src.inv_geometry pilot
python -m src.record inv-predict-pilot python -m src.inv_run predict pilot jepa
python -m src.record inv-predict-check python -m src.inv_reduce predict pilot
python -m src.record inv-temporal-pilot python -m src.inv_run temporal pilot jepa
python -m src.record inv-temporal-check python -m src.inv_reduce temporal pilot
~~~

Use the protected HF_TOKEN binding per [recovery](RESUME.md) for the private read-only manifest and weights. The optional `python -m src.record inv-partial python -m src.inv_partial` is a read-back audit, never a backup or training input. Inspect the pinned upstream code and model licenses first. Public reconstruction can instead populate the same directories from the revisions in configs/models.json, configs/tlp01.json and src.corpus. Map the extras file to jepa/extras, training_config.json to jepa/train.json and the source checkout to jepa/code. Check hashes against restore.log including the two processor/config JSONs per model. The corpus partition named test in the source is unrelated to the protected TLP-07 split. The loader writes only selected fit FLACs.

For a fresh timed replay use an **empty inv-* run namespace**. src.record appends timestamp suffixes to existing names, while src.inv_plan and src.inv_budget read the original names. To retain previously published logs, run from a separate filesystem copy excluding results/logs/runs/inv-* and results/invariance/*, create results/invariance, and preserve tracked code, config and TLP-07 manifest. Stop on any failed check. Review the projection and gate.csv before expansion. The budget runner uses recorded pilot times, so never use archived timings in place of a new pilot on another system. Repeat a single interrupted extraction command to resume completed per-record NPZs. Checksum mismatch stops the run. The final CSV is rebuilt only when all panel entries return. For each file the key binds input SHA, source/config versions, model key, processor configuration and dependency versions. A changed contract uses a new directory. Caches hold sparse references, sufficient statistics and selected gap arrays. They cannot recover the unsaved full frame sequences.

Once the pilots succeed, run the expansion from the same environment. The panel is nested. The eight initial caches are reused. The temporal screen stays at eight. The two window commands score identical targets without new inference. Both the window check and the clean-geometry check are post-hoc.

~~~bash
python -m src.record inv-window-pilot python -m src.inv_window pilot
python -m src.record inv-budget python -m src.inv_budget
python -m src.record inv-window-dev python -m src.inv_window dev
python -m src.record inv-plot python -m src.inv_plot dev dev pilot
~~~

To reproduce the upstream text audit, read the latex column at row 6391 of the pinned [public partition](https://huggingface.co/datasets/scholarweave/arxiv-latex/resolve/ec84d740ee21a502ebaa330dc450d777d5b027a8/arxiv_part_0046.parquet), using a Parquet range reader (row group 3, offset 391). Verify the ID, version and UTF-8 hash in the review before relying on the equations. No publisher PDF or copyrighted figures are bundled.

Supplementary diagnostics (run after the corresponding caches exist) and final audit follow. Window, drive, discrimination, geometry and interpolation checks were exploratory. They do not change the frozen decision rule. The execution index is generated after the scientific runs, excluding the inventory process itself. SHA256SUMS covers the final invariance tables, figures, config, code, report, protocol, review and execution logs. Verify it from this directory.

~~~bash
python -m src.record inv-drive python -m src.inv_drive
python -m src.record inv-match python -m src.inv_match
python -m src.record inv-discrimination python -m src.inv_discrimination
python -m src.record inv-inventory python -m src.inv_inventory
sha256sum -c results/invariance/SHA256SUMS
~~~

Use the last command on the distributed checkout before rerunning. New clocks and machine metadata will change hashes. The historical private-file check reflects the state of this workspace. A different recovery environment may have different prior files. Retain those differences.

The INV result tables intentionally keep every layer, raw and normalized loss, and individual clip. For example, static_dev_jepa.csv contains all states and conditions, gaps_dev.csv excludes unsupported fidelity values, effects_dev.csv contains paired predictor-minus-reference contrasts, and profiles_pilot.csv is based on eight clips. Temporal extraction marks harmonic=0 as an unused placeholder for isolated short gaps. The reduction excludes those entries. The matched smoothing diagnostic fits its interpolation on clean inputs only. No post-hoc diagnostic changes the original pass criterion.

## GEO replay

Use the research branch from this directory. Verify the distributed checkout before replay. Runs replace derived tables and update machine-dependent timings. To verify the older INV manifest after the evolving registry and handoff documents changed, use their original Git versions. The second command checks the old tree entirely in memory, with no checkout changes.

~~~bash
sha256sum -c results/geometry/SHA256SUMS
python - <<'PY'
import hashlib, subprocess
base = '6d0fc00ec923ad02e81d7a8ea7e90576b11e7c0d'
def blob(path):
    return subprocess.check_output(['git', 'show', base + ':jepa-accent-research/' + path])
for row in blob('results/invariance/SHA256SUMS').decode().splitlines():
    h, name = row.split(maxsplit=1)
    assert hashlib.sha256(blob(name)).hexdigest() == h, name
PY
~~~

Use the [INV environment](results/invariance/environment.txt) on x86 Linux, Python 3.12 and a two-core CPU. Allow ~6 GiB free for fresh public data and local caches. Read [terms and pinned custom encoder source](SOURCES.md) before enabling the Speech-JEPA loader. The recorded run used verified, already-present weights and corpus shards. The public preparation script rechecks these hashes and can fetch missing pinned inputs. The network download path was not exercised in GEO. No private bucket is needed for the numerical replay.

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt transformers==5.2.0 huggingface_hub==1.33.0 soundfile==0.14.0 pyarrow==22.0.0 praat-parselmouth==0.4.7 safetensors==0.8.0 tokenizers==0.22.2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export SNAPSHOTS="$PWD/cache/invariance/snapshots" HF_HOME="$PWD/cache/hf"
export HF_HUB_DISABLE_PROGRESS_BARS=1 MPLCONFIGDIR=/tmp/geo-mpl
python -m src.geo_public
~~~

GEO consumes the 192 earlier sparse reference NPZs indexed by results/invariance/static_dev_*_inventory.csv. Skip the following block when they are present and verified. On a fresh host only, rebuild the original INV static archives first. They bundle the clean references with previous static reductions. This extra reconstruction cost is outside the recorded GEO runtime. Use a disposable copy for this step so the immutable old Git tables remain available. Save the original inventory bytes in memory and restore the tracked static tables after rebuilding. Exact NPZ hashes and paths are enforced by GEO, so differences in library versions or numerical kernels may block strict replay.

~~~bash
python - <<'PY'
import subprocess
from pathlib import Path
for m in ('jepa', 'hubert', 'wavlm', 'data2vec'):
    paths = list(Path('results/invariance').glob('static_dev_'+m+'*.csv'))
    original = {p:p.read_bytes() for p in paths}
    try:
        subprocess.run(['python','-m','src.inv_run','static','dev',m],check=True)
    finally:
        for p, data in original.items():
            if p.read_bytes() != data:
                p.write_bytes(data)
PY
~~~

Run the clean GEO stages. The extraction contract includes source, software, processor, model, panel and audio hashes. Completed trajectories are reused only with matching sidecars and sampled states. The original public-check process ran after analysis to validate the preparation utility. See [exact chronology](results/geometry/execution.csv) and [per-run metadata](results/logs/runs/geo-geometry/run.json). The optional read-only geo_recovery audit separately requires the historical private inputs and an authorized HF_TOKEN binding. It is not a reconstruction prerequisite.

~~~bash
set -e
export HF_HUB_OFFLINE=1
for model in jepa hubert wavlm data2vec
do
  python -m src.record geo-extract-$model python -m src.geo_extract "$model"
done
python -m src.record geo-geometry python -m src.geo_geometry
python -m src.record geo-information python -m src.geo_info
python -m src.record geo-affine python -m src.geo_affine
python -m src.record geo-check python -m src.geo_check
python -m src.record geo-plot-final python -m src.geo_plot
~~~

For a figures-only rebuild, run just python -m src.geo_plot after installing requirements.txt. It reads the tracked CSV and gzip tables. Compare [replay errors](results/geometry/replay.csv), [paired contrasts](results/geometry/information_contrasts.csv) and [gates](results/geometry/gates.csv). The historical artifact inventory and frozen registry are maintained by src.geo_inventory on the original host. The command verifies local caches, includes literature scratch hashes, and assumes the 12 original run names. It is unnecessary for replay. The [inventory](results/geometry/artifact_inventory.csv) and companion SHA256SUMS distinguish ignored local data from tracked evidence. A local checksum is insufficient evidence of a remote backup.

## VOE replay

Use the research branch and run in jepa-accent-research. Verify the release first. The earlier GEO SHA manifest covers living documents, registry and ledger as of a802a9a. Check the historical version from Git for that manifest. Use a disposable checkout for replays because derived tables include machine-specific timings. Rendering the five figures alone requires only the CSV tables and plotting dependencies.

~~~bash
sha256sum -c results/surprise/SHA256SUMS
python -m src.voe_plot
~~~

For numerical replay use the [pinned Linux CPU environment](results/invariance/environment.txt) and Python 3.12. The package setup in GEO replay applies. Use the original 16 kHz manual corpus and [model revisions](configs/models.json), with the [EMA, decoder and source digests](configs/tlp01.json). Credit Zhao et al. and chikingsley, CC BY-NC 4.0. Read [source terms](SOURCES.md) and the [code audit](research/JEPA_ARCHITECTURE_AUDIT.md) before enabling this pinned custom encoder.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HOME="$PWD/cache/hf" HF_HUB_DISABLE_PROGRESS_BARS=1
export SNAPSHOTS="$PWD/cache/invariance/snapshots" JEPA_ROOT="$PWD/cache/invariance/jepa"
export MPLCONFIGDIR=/tmp/voe-mpl
~~~

Check the 14 required files against the input rows of [artifact_inventory.csv](results/surprise/artifact_inventory.csv). The original run reused all of them. On a fresh host follow the earlier authorized INV restoration procedure (src.inv_audit, src.inv_restore) with the protected HF_TOKEN binding for private read-back. It also restores additional comparator snapshots. No prior experimental latent caches are needed. The author repository must remain a Git checkout of the pinned revision under JEPA_ROOT/code. To recheck just the local input bytes run

~~~bash
python - <<'PY'
import csv, hashlib
for r in csv.DictReader(open('results/surprise/artifact_inventory.csv')):
    if r['stage'] == 'input':
        with open(r['path'], 'rb') as f:
            assert hashlib.file_digest(f, 'sha256').hexdigest() == r['sha256'], r['path']
PY
~~~

Use a clean source tree for the recorded commands below. Check the [event manifest](results/surprise/pilot/events.csv) after selection. A rebuilt manifest must match the original hash before proceeding. Repeat names get timestamp suffixes. VOE-01 uses only the pilot partition.

~~~bash
set -e
export HF_HUB_OFFLINE=1
python -m src.record voe-alignment python -m src.voe_select pilot
git diff --exit-code HEAD -- results/surprise/pilot/events.csv
python -m src.record voe-extract-pilot python -m src.voe_extract pilot
python -m src.record voe-score-pilot python -m src.voe_score pilot
python -m src.record voe-reduce-pilot python -m src.voe_reduce pilot
python -m src.record voe-verify-pilot python -m src.voe_verify pilot
python -m src.record voe-figures python -m src.voe_plot
~~~

Extraction writes each reference once, with donor packs stored separately. Cache keys incorporate audio hash, original index, model and source configuration, event manifest, inference sources and library versions. NPZ and digest sidecars use temporary files followed by atomic replacement. A missing or inconsistent pair is recomputed. Two matched passes check replacement of all hidden samples against sham reconstruction. No time stretching or joined audio. Compare [raw rows](results/surprise/pilot/scores.csv), [reference hashes](results/surprise/pilot/inventory.csv), [paired results](results/surprise/pilot/paired.csv) and [gate](results/surprise/pilot/gate.csv). The pilot stopped. No held or directional command is part of this replay.

The separate src.geo_recovery inventory check requires the earlier 414 files and private bucket read access. src.voe_inventory indexes the original run names and local scratch files. Neither is necessary for score reproduction. The Git-only release manifest excludes itself. Historical storage receipts are not evidence of a new backup.
