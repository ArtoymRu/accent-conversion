#!/usr/bin/env bash
# Run only in a new replay directory. Leave all published tables intact.
set -euo pipefail
test ! -e private
test ! -e tables/audio.csv
mkdir -p logs tables private/{audio,real,codes}
source run.env
git clone https://github.com/Berkeley-Speech-Group/Speech-Articulatory-Coding.git private/sparc
git -C private/sparc checkout --detach d59139be64cdbd5a6cb76c73fda00af0d0e97e59
python fetch_models.py | tee logs/checkpoints.sha256
# Rebuild just the corpus and evaluator cache from a fresh sibling checkout.
if [[ ! -d ../selective-accentflow/private ]]; then
 (
  cd ../selective-accentflow
  source run.env
  test ! -e published
  mv tables published
  mkdir tables private private/phone
  python ../phoneme-ot/reuse.py
  for f in vocab.json config.json preprocessor_config.json model.safetensors; do
   curl -fsSL --retry 2 "https://huggingface.co/vitouphy/wav2vec2-xls-r-300m-timit-phoneme/resolve/efb7ae9b88f13db0d42eac8cedbba19739e2a278/$f" -o "private/phone/$f"
  done
  sha256sum -c logs/phone.sha256
  python grids.py
  python ../phoneme-ot/panel.py
  cmp tables/alignment.csv published/alignment.csv
  python archive.py
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python force.py
  cmp tables/passages.csv published/passages.csv
 )
fi
for k in asr mos speaker phone accent; do
 ln -s "../../selective-accentflow/private/$k" "private/$k"
done
bash hindi.sh | tee logs/hindi.log
python study.py
python provenance.py | tee logs/provenance.log
