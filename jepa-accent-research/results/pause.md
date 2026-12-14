# Paused checkpoint

2026-12-14T15:59:19.891610+00:00

No automatic restart. The incomplete WavLM run was interrupted at the user’s request. A KeyboardInterrupt in its log records the pause. Each cache entry is finalized by atomic rename.

| Model | Cached files | Remaining | Full analysis |
|---|---:|---:|---|
| jepa | 2088 | 0 | PASS |
| hubert | 2088 | 0 | PASS |
| wavlm | 420 | 1668 | NOT RUN |
| data2vec | 384 | 1704 | NOT RUN |
| mfcc | 384 | 1704 | NOT RUN |

[Recorded counts](logs/pause.csv) · [Last verified comparative report](extended/experiment_report.md) · [Resume](../RESUME.md)

The counts describe local cache files at the time of the pause. Only the numerical outputs, checksums, metadata, logs and source are in Git. The full five-way comparison on the larger panel is **NOT RUN**.

## jepa

[Checks](logs/runs/progress-jepa/) · [Fold-level observations](scale/jepa_probes.csv) · [Directed pairs](scale/jepa_pairs.csv.gz)

~~~text
encoder jepa n 2088 state 6 verification PASS
balanced_accuracy    0.522989
unseen_accuracy      0.468750
cross_r1             0.175958
phone_accuracy       0.679682
eer                  0.163953
             target_rate  retrieval    energy
method
Centroid        0.775383   0.165326  1.712390
Entropic OT     0.994923   0.036973  1.875253
Gaussian OT     0.741571   0.154406  2.003243
Identity        0.095402   0.175958  1.812090
~~~

## hubert

[Checks](logs/runs/progress-hubert/) · [Fold-level observations](scale/hubert_probes.csv) · [Directed pairs](scale/hubert_pairs.csv.gz)

~~~text
encoder hubert n 2088 state 6 verification PASS
balanced_accuracy    0.505747
unseen_accuracy      0.480114
cross_r1             0.282184
phone_accuracy       0.684133
eer                  0.188275
             target_rate  retrieval    energy
method
Centroid        0.768870   0.282184  1.210325
Entropic OT     0.996648   0.064368  1.536662
Gaussian OT     0.716762   0.264655  1.480264
Identity        0.098851   0.282184  1.330998
~~~
