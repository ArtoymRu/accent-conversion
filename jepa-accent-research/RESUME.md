# Recovering a run

**Current checkpoint.** [TLP-03–06](results/PREDICTIVE_MECHANISM_REPORT.md) completed with numerical verification. The external narrow transfer gate and direct mask-seeding pilot failed. [TLP-07](research/TLP06_NEXT.md) is frozen but NOT RUN. No new model was trained. The earlier five-encoder comparison stays paused.

New private features remain in local cache; the new off-host upload is PARTIAL because automatic approval review rejected its signed S3 transfer host. The prefix and planned manifest are recorded in `results/predictive_backup.txt`; it must not be treated as a complete snapshot. The restore helper refuses incomplete backups. After explicit approval, completion and roundtrip verification, restore with `restore_predictive.py --out cache/recovered-predictive`, using a writable HF_HOME/HF_XET_CACHE and protected HF_TOKEN. Check the pinned manifest and every file. The previous snapshot below is unchanged. `restore_jepa.py --mode predictor` restores compact files plus only JEPA weights/EMA; it omits other encoder weights/caches. Read access and network grants for huggingface.co and its transfer hosts are required.

## Hugging Face storage

The private [Hugging Face Storage Bucket](https://huggingface.co/buckets/ArtemRu/jepa-accent-artifacts) is `ArtemRu/jepa-accent-artifacts`. The snapshot prefix `JEPA-f440cf3/` corresponds to [this research commit](https://github.com/ArtoymRu/accent-conversion/commit/f440cf364a4bb724ef80842c4aab164e9d2748fb).

1. Create one [fine-grained Hugging Face token](https://huggingface.co/settings/tokens) scoped to this bucket where supported. Read access suffices for restoration. For uploading new snapshots, grant the same token write access to this bucket.
2. Bind it as a protected **runtime** secret named `HF_TOKEN` in the reusable Work environment. Save or publish the configuration and select it for future chats. In Colab use Secrets with the same name and grant access only to trusted notebooks. Never paste the value into chat, code, shell commands, logs or Git.
3. From `jepa-accent-research/`, use Python 3.12 with `huggingface_hub==1.33.0`. Start with the smallest [restore](restore_jepa.py) that covers your task.

~~~bash
python restore_jepa.py --mode compact --out cache/JEPA-f440cf3
~~~

The script checks bucket privacy, pins the manifest digest and verifies each downloaded file by SHA-256. If the secret is missing, check the runtime binding without printing the value. Public [recomputation](REPRODUCE.md#clp-02-and-temporal-work) needs no private access.

| Mode | Contents relative to the snapshot root |
|---|---|
| `compact` | `cache/clp01/state6.npz`, `exports/TLP01-gaps.npz`, records and manifests |
| `cache` | Compact files plus `cache/tlp01/jepa/` and `cache/tlp01/hubert/` |
| `all` | All of the above plus `snapshots/` and `pretraining/` including the Speech-JEPA predictor and EMA teacher |

For predictor replay in a fresh checkout, copy the restored inner `cache/` contents into the project's ignored `cache/` directory. Keep existing verified files intact. Use a new prefix for each future snapshot and record its path and checksums. Raw audio is excluded. See [source terms](SOURCES.md).

## Earlier baseline sweep

Use branch `research/jepa-accent-ot` and this directory. Start with [the last verified six-group comparison](results/extended/experiment_report.md), the [journal](results/research_journal.md), [execution ledger](results/logs/execution.csv) and [scale checkpoints](results/scale/). A completed model has a progress report under results/logs/runs/progress-MODEL with exit code 0. Files from other stages are **not** a full-panel comparison.

1. Check for active jobs before restarting. On the original host inspect /tmp/newrun, /tmp/fullout and /tmp/encoder-backup.log. The traced logs under results/logs/runs are authoritative. A recorded nonzero exit can belong to an earlier failed attempt. Check subsequent runs and their artifacts.
2. Follow [environment setup](REPRODUCE.md). Use SNAPSHOTS=/tmp/verified only on the original machine if available. On another host use the pinned Hub revisions or the private offline copy. The local archive is temporary. Git contains the inputs' hashes, analysis code and numerical measurements, but not audio, weights or large feature caches.
3. If you only need missing encoders, set OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=2, OMP_NUM_THREADS=2 and run the following per missing encoder from this directory. Confirm the sources and custom code first. For a fresh checkout with no existing feature caches also regenerate the other model caches before running controls or figures. Running src.corpus recreates the manifest and unpacks audio. Cached inference is resumable at file granularity. The phone estimates on scale refer to the extended prompt panel already saved in Git.

```bash
bash trace.sh corpus
key=wavlm
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m src.record "extract-scale-$key" python -m src.real scale "$key" --trust-jepa
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m src.record "scale-representation-$key" python -m src.representation scale "$key"
python -m src.record "scale-mappings-$key" python -m src.mappings scale "$key"
python -m src.record "progress-$key" python -m src.progress "$key"
```

4. After all five representations are present, aggregate only completed runs. Do not publish as final if an independent check fails.

```bash
python -m src.record scale-summary python -m src.summarize scale
python -m src.record scale-controls python -m src.controls scale
python -m src.record verify-scale python -m src.verify_real scale
python -m src.record index-scale python -m src.index_run scale
python -m src.record journal-scale python -m src.journal
bash trace.sh figures-scale
python -m src.record paper-scale python -m src.paper scale
```

Repeated traced commands get separate timestamped log directories. Compare the current checkout with the remote before publishing. No forced pushes or changes to main are required.
