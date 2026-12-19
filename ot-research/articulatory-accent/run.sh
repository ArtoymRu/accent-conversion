#!/usr/bin/env bash
# Start with a prepared, unrendered copy.
set -euo pipefail
source run.env
test ! -e tables/audio.csv
test ! -e tables/scores.csv
test "$(git -C private/sparc rev-parse HEAD)" = d59139be64cdbd5a6cb76c73fda00af0d0e97e59
python provenance.py
score_panel() {
 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python measure.py 2>&1 | tee "logs/$1.log"
}
synthesize_panel() {
 python render.py "$1" 2>&1 | tee "logs/$1.log"
 score_panel "${1}_metrics"
}
score_panel real
synthesize_panel pilot
synthesize_panel rest
if python gates.py A | tee logs/gate_a.log; then
 synthesize_panel B
 if python gates.py B | tee logs/gate_b.log; then
  synthesize_panel C
 else
  test "$?" -eq 3
 fi
else
 test "$?" -eq 2
fi
python interventions.py | tee logs/audit.log
python recode.py 2>&1 | tee logs/recode.log
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python retrieval.py 2>&1 | tee logs/retrieval.log
python summarize.py | tee logs/summary.log
python plots.py
python gallery.py | tee logs/gallery.log
python verify.py | tee logs/verify.log
