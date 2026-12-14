#!/usr/bin/env bash
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
for stage in "$@"; do
  for model in jepa hubert wavlm data2vec mfcc; do
    if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -s "results/$stage/${model}_probes.csv" ]; then python -m src.representation "$stage" "$model"; fi
    if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -s "results/$stage/${model}_pairs.csv.gz" ]; then python -m src.mappings "$stage" "$model"; fi
  done
  python -m src.summarize "$stage"
done
