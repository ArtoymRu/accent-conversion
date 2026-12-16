# Contextual surprise in Speech-JEPA

[Current report](results/SURPRISE_REPORT.md) · [Protocol](research/SURPRISE_PROTOCOL.md) · [Literature review](research/SURPRISE_LITERATURE_REVIEW.md) · [Five figures](results/surprise/figures/) · [Replay](REPRODUCE.md#voe-replay)

**NO-GO.** Speaker swaps increased fixed-target error in a 12-event pilot. The head tied nearest-frame discrimination and missed the acoustic, boundary and reference controls. The experiment stopped before expansion. Earlier research directions remain closed.

---

[VOE inventory](results/surprise/artifact_inventory.csv) · [Original process records](results/surprise/execution.csv) · [Remote check](results/logs/runs/voe-recovery/stdout.txt). Use the research branch and run from jepa-accent-research. Recheck hashes after any move. The VOE cache holds 24 audio copies and 72 tensor packs under cache/voe. These are local only. No new remote transfer was authorized or made. Older missing stages remain missing. Do not infer remote preservation from the Git summaries. The following handoffs are historical.

# Global and local speech information

[Development report](results/GEOMETRY_REPORT.md) · [Protocol](research/GEOMETRY_PROTOCOL.md) · [Literature screen](research/GEOMETRY_LITERATURE_REVIEW.md) · [Four figures](results/geometry/figures/) · [Replay](REPRODUCE.md#geo-replay)

**NO-GO.** Speech-JEPA Base has a large shared offset. Corpus centering recovers the clean cosine score while the allocation of phone and speaker readouts misses the prespecified thresholds. GEO-03 was not triggered. This closes the direction.

---

The [GEO inventory](results/geometry/artifact_inventory.csv) supersedes host availability notes below for this run. All 192 full trajectories and sidecars are local only under ignored cache/geo. The old [private bucket check](results/logs/runs/geo-recovery/stdout.txt) verifies a manifest and partial listing. Historical originals remain unavailable, including all 400 TLP-07 entries. No remote GEO copy was attempted. Preserve local caches. The previous INV and earlier handoffs below are historical.

# Invariance handoff

Start at [the INV report](results/INVARIANCE_REPORT.md), [execution table](results/invariance/execution.csv) and [reproduction instructions](REPRODUCE.md). The active hypothesis failed its development gate. No new training, external confirmation or unsealing. The four-versus-eight gap difference and clean mean-direction diagnostic are exploratory. Keep all previous negative findings.

This Cloud checkout was recovered from eb414d8. Before restoration it contained **no prior ignored research cache**. Earlier descriptions of locally staged complete snapshots apply to another host. Read-only inspection confirmed the older JEPA manifest digest. We restored its encoder/decoder inputs and independently matched 96 partial predictive objects against the prior Git inventory in a separate ignored directory. No conditional prefix appeared. [Availability by file](results/invariance/historical_availability.csv) · [private inventory and hashes](results/invariance/private_files.csv) · [bucket audit](results/invariance/remote.txt).

Do not promote the partial copy to complete. Recover the original immutable stage on its original host if available, compare all hashes against [final inventory](results/tlp07/snapshot_final_files.csv) and use only the previously documented transfer after explicit destination authorization and an applied grant. The needed stage is absent here. Never send private data to another destination, overwrite evidence or rely on local checksums alone for deletion. New INV arrays are local only. Git contains derived summaries, hashes and source. No private uploads were attempted.

---

# Recovering a run

**Earlier checkpoint.** [TLP-07 calibrated conditioning](results/CONDITIONAL_PREDICTION_REPORT.md) is complete and failed its fixed validation gate (12/27 checks). Twelve 200-epoch fits, 144 fit recordings, 36 validation recordings; 48 untouched-recording test clips remain sealed. No TLP-08 readout/intervention or two-source model ran. Do not resume a stopped method branch or tune a new strength on these validation results.

The original research/TLP06_NEXT.md is preserved; the executed amendment and configuration are research/TLP07_AMENDMENT.md and configs/tlp07{,_training}.json. All original arrays, 360 fit/validation gap caches, 12 lightweight head/optimizer checkpoints, 24 validation prediction archives and discarded engineering caches remain under ignored cache/. The machine-readable inventory is results/tlp07/artifact_inventory.csv; dataset/model/config/source dependencies and exact checksums are recorded. The heads have 12,288 trainable parameters each; frozen decoder weights were unchanged.

**Preservation blocker.** The supported explicit-authorization question for private transfer through `s3.us-east-1.amazonaws.com` is pending. No new upload, destination workaround or bucket privacy change was attempted. The new read-only audit found 96 files in the older incomplete PREDICTIVE prefix (64 were observed previously), with no completed checksum manifest; it is not a verified backup. The old JEPA-f440cf3 manifest was freshly downloaded and matched its pinned SHA-256. It remains unchanged.

All prior evidence was verified and copied into an immutable local stage before the new fits. A complete final local stage is described by results/tlp07/snapshot_final.txt when present; otherwise use snapshot_phase0.txt. Do not confuse either local stage with off-host preservation. After explicit approval and an applied network grant, use `python -m src.conditional_preserve transfer /path/to/immutable/plan.json`. It verifies remote inventory, downloads every file into a separate directory, checks SHA-256 and writes COMPLETE last. Only results/tlp07/snapshot_verified.txt permits `python restore_conditional.py --out cache/restored-conditional`.

For a numerical audit use the cached arrays and src.conditional_verify; do not repeat encoder inference. A new session should first inspect Git, running processes and hashes. Training resume is deterministic but is for interrupted matching runs only; all current fits are complete. See REPRODUCE.md for exact commands. No raw audio, large weights, private arrays, heads or credentials belong in Git.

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
