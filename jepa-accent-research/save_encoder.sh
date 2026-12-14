#!/usr/bin/env bash
# Optional: publish only completed, validated measurements from this branch.
# Usage: bash save_encoder.sh hubert
set -euo pipefail
key=${1:?Specify an encoder}
case "$key" in jepa|hubert|wavlm|data2vec|mfcc) ;; *) exit 2 ;; esac
branch=research/jepa-accent-ot
test "$(git branch --show-current)" = "$branch"
test "$(git remote get-url --push origin)" = https://github.com/ArtoymRu/accent-conversion.git
for task in extract-scale scale-representation scale-mappings; do
  grep -q '"exit_code": 0' "results/logs/runs/$task-$key/run.json"
done
OPENBLAS_NUM_THREADS=1 python -m src.record "progress-$key" python -m src.progress "$key"
paths=()
for suffix in predictions.csv.gz pairs.csv.gz probes.csv spectrum.csv confusion.csv wasserstein.csv hashes.csv; do
  paths+=("results/scale/${key}_$suffix")
done
for job in extract-scale scale-representation scale-mappings progress; do
  for f in run.json stdout.txt stderr.txt; do
    paths+=("results/logs/runs/$job-$key/$f")
  done
done
git add -- "${paths[@]}"
git commit --only -m "Save independently checked $key full-panel observations and provenance" -- "${paths[@]}"
git push origin "HEAD:refs/heads/$branch"
test "$(git rev-parse HEAD)" = "$(git ls-remote origin "refs/heads/$branch" | cut -f1)"
git log -1 --oneline
