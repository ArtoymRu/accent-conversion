#!/usr/bin/env bash
set -eu
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
for stage in "$@"; do
 for model in jepa hubert wavlm data2vec mfcc; do
   python -m src.real "$stage" "$model" --trust-jepa
 done
done
