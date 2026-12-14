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
