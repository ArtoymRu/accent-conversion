#!/usr/bin/env bash
set -euo pipefail
source run.env
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
d="${1:?L2 or SAA}"
python render.py "$d" 2>&1 | tee "logs/${d}_render.log"
python judge.py reference "$d" 2>&1 | tee "logs/${d}_reference.log"
python judge.py score "$d" 2>&1 | tee "logs/${d}_score.log"
