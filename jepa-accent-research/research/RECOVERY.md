# Recovery audit

[Machine and cache inventory](../results/recovery/inventory.json) · [Historical provenance](../results/logs/original/README.md) · [Run records](../results/logs/runs/) · [Rebuild](../REPRODUCE.md)

A fast-forward check found the branch current at 0588ee6. No encoder or training job was active. The inventory checks run records for both streams, timing, exit code, command and available source commit. It reads NPZ member names and checks the compact panel digest against CLP-01. None of the historical files contains complete frame sequences. In src.real the optional frames array samples only annotated phone centers. The first inventory launch was refused before computation by the clean-source guard while formatting was finishing. recovery-02 ran after commit.

**Can every historical number be reproduced from Git alone? No.** The initial synthetic and static MFCC results have recipes and output tables but incomplete execution provenance. The earlier exploratory extraction and benchmark lack exact process timing. No timings have been inferred from file dates. Pilot and extension have independent reductions and later traced analyses. Full scale has separate checks for the completed models and no final five-way result. CLP-01's clean-checkout replay verifies reductions from predictions, not independent inference. Per-direction tables can verify aggregate curves but cannot recover missing individual ranks for unselected settings. The run metadata audit is not a reexecution of every historical table.

The compact copy and original are on the same device. The archived software and data staging area is also local. There is no confirmed recoverable off-host private copy. Third-party pinned sources plus hashes permit reconstruction while available. An independent restore requires a separate storage location and verification there. Do not count a local clone, hard link or second path as such a test.

## Subsequent off-host backup

The local-only finding above describes the original audit. The [private Hugging Face snapshot](../RESUME.md#hugging-face-storage) now preserves the pooled panel, temporal caches and selected weights off-host. The compact restore was checked against SHA-256. Earlier full-panel caches and raw audio remain outside this snapshot.

## Ledger conventions

[Experiment registry](../EXPERIMENT_REGISTRY.csv) records families of hypotheses. The process IDs in each row join to the [ledger](../results/recovery/ledger.csv). The ledger covers completed recorded processes, including auxiliary tasks, failures and interruptions. Recomputing an index is administration and does not itself change the evidence. Unknown legacy execution SHAs remain UNRECORDED. Both early outputs entered Git at 66f2180, which establishes archival provenance only. Each experiment uses the model map at configs/models.json together with any extra revision listed. The original feature hashes are referenced by [CLP-01](../results/conditional/cache_audit.csv).

A proposed design has no scores. An active process has a start record without an exit. An interrupted run retains its nonzero exit. A completed result may subsequently have its reductions verified from stored observations. Independent reproduction would require separate extraction and execution. No row is labelled independently reproduced. Auxiliary failed attempts are listed in their parent family's runs and ledger. Original timing is absent for uninstrumented jobs. Sums refer only to named stages and include startup overhead.
