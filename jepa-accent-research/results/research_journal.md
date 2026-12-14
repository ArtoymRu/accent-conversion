# Research journal · Speech-JEPA and accent transport

**14 December 2026 · Paris time (CET)**

These notes follow the run in order. Times are approximate. Each entry separates what the run showed from what we still had to test. The [protocol](../REPRODUCE.md) contains the commands and the [logs](logs/) contain the terminal measurements. Results from different panels should be read separately.

## 15:50 · What was already there

The original branch had [synthetic results](pilot/synthetic/) and [unpaired acoustic measurements](acoustic/mfcc/). The latter covered 24 speakers but did not identify the prompts. They could tell us something about L1 classification. They could not tell us whether a transformed vector still picked out the same sentence in another voice. We left both experiments intact and decided to compute new MFCC features from exactly the same recordings as the neural encoders.

The machine exposed three logical CPUs with a two-core quota, 8 GiB of usable memory and about 4.4 GiB of free disk. PyTorch had no CUDA. We could reuse all four frozen snapshots after verifying their hashes. We checked the Speech-JEPA Python files and the training description. Its training data and target design are documented, although a standalone paper for these exact weights remains unverified. See the [audit](logs/audit.md) and [environment](environment.json).

## 15:51 · Finding comparable recordings

We found a public CC BY-NC 4.0 [16 kHz derivative of L2-ARCTIC v5](https://huggingface.co/datasets/chikingsley/l2-arctic-manual-v5.0-16k/tree/b7261545bc4e4a02910e9c85c659eb866e00db7a). It includes manual perceived-phone intervals. This made a frame-level probe possible without estimating alignments from any encoder in the comparison.

There were 3,599 scripted rows. Only 99 prompt IDs occurred for every speaker. Reading the texts changed the plan again. Twelve of those IDs had more than one transcription. Some differences were contractions, but one prompt alternated between *quietly* and *quickly*. Accepting these pairs would make some apparent content errors ambiguous. We kept all 87 exact matches, giving 2,088 eligible files. The [manifest](dataset_manifest.csv) is the sampling frame. It lists all eligible rows independently of how many had been processed at any specific milestone.

## 15:54 · First ten real recordings

The [same ten files](logs/benchmark_sample.csv) went through every frontend twice. The maximum absolute repeat difference was zero. Every neural encoder exposed 13 states of width 768, including its transformer input. The slowest neural forward averaged 0.81 seconds and the fastest 0.61 seconds. Peak RSS stayed close to 1 GiB. We committed to sequential, unpadded inference and one atomic cache file per recording and model. Mean vectors use float32. For the first 16 prompts, we also retained float16 frames at annotated phone centers. The [benchmark](runtime_benchmark.csv) separates loading from forward time.

## 15:57 · The first Speech-JEPA result

On Arabic versus Mandarin, [state 6](pilot/jepa_probes.csv) gave balanced accuracy from 46.9% to 96.9% depending on the held-out speakers. A single split could have told either a disappointing or a spectacular story. Reporting all four splits matters more than choosing one convenient number.

## 15:59 · One result changes with the question

At state 6, Speech-JEPA slightly exceeded HuBERT for L1 classification (78.1% versus 76.6%) but retrieved the same prompt from the other L1 less frequently (67.2% versus 80.5%). That contrast motivated checking whether a method that fools the accent probe can also preserve a prompt match. [Pilot layer table](pilot/layerwise_metrics.csv).

## 16:02 · Completed 128-recording pilot

All four encoders and a fresh MFCC baseline processed the same 8 × 16 panel. Each reused its ten smoke-test files, leaving 118 new inferences. At state 6, data2vec retrieved the same cross-L1 prompt on 96.9% of queries. Yet its phone probe reached 53.9%, below Speech-JEPA at 66.0%. A match between two readings of a sentence and classification of individual phones probe different properties.

The strongest warning came from [the transformation results](pilot/transport_comparison.csv). Speech-JEPA at state 6 reached 100% target predictions after both centroid shift and entropic transport at full strength. Recall@1 was 67.2% after the shift and only 29.7% after entropic transport. The latter reduced the paired error, despite losing many nearest-neighbor matches. We cannot infer conversion quality from any one of these measurements.

[Per-fold estimates](pilot/transport_folds.csv) · [Paired effects](pilot/paired_effects.csv) · [Figures](pilot/figures/) · [Run output](logs/inference_pilot.txt)

## 16:03 · Expansion started

We kept the first 16 prompts and expanded from two L1 groups to all six, with all 13 hidden states. This changes both the size of the gallery of speakers and the difficulty of the L1 task. The cross-L1 search still compares one target speaker at a time. The next check is whether the two-group conclusions survive the broader speaker panel.

## 16:05 · Preserving the ability to rerun

The reproducibility question changed the deliverable. A pinned revision helps identify bytes, but cannot keep a third-party host online. We added an [offline export and verification path](../REPRODUCE.md#private-offline-preservation) and staged the pilot privately. We re-read and hashed all 657 files (640 feature files, three corpus partitions and 14 model files). The [pilot checksums](logs/pilot.sha256) are in Git. The inputs remain outside Git. An initial cross-device hard-link error led to a copy fallback. Hard-linked staging is temporary and must be copied to another disk to be a backup.
