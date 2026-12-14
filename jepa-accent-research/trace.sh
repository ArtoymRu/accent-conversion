#!/usr/bin/env bash
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export RECOMPUTE=1
for phase in "$@"; do
 case "$phase" in
   corpus) python -m src.record prepare python -m src.corpus ;;
   extract-*)
     stage=${phase#extract-}
     for key in jepa hubert wavlm data2vec mfcc;do
       OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m src.record "$phase-$key" python -m src.real "$stage" "$key" --trust-jepa
     done ;;
   environment) python -m src.record environment python -m src.environment ;;
   pilot|extended|scale)
     for key in jepa hubert wavlm data2vec mfcc;do
       for task in representation mappings;do
         python -m src.record "$phase-$task-$key" python -m "src.$task" "$phase" "$key"
       done
     done
     python -m src.record "$phase-summary" python -m src.summarize "$phase"
     python -m src.record "$phase-controls" python -m src.controls "$phase" ;;
   figures-*) python -m src.record "$phase" python -m src.visualize "${phase#figures-}" ;;
   tests) python -m src.record tests python -m unittest -v ;;
   *) echo "Unknown phase $phase" >&2; exit 2 ;;
 esac
done
