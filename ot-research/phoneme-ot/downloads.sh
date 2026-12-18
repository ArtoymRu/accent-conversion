#!/usr/bin/env bash
set -euo pipefail
mkdir -p private/{phone,torch/hub/checkpoints}
if ! test -d private/knn; then
  git clone https://github.com/bshall/knn-vc.git private/knn
  git -C private/knn checkout c616845c4e309e24d5927f15adbdf277a3d65358
fi
test "$(git -C private/knn rev-parse HEAD)" = c616845c4e309e24d5927f15adbdf277a3d65358
for f in g_02500000.pt WavLM-Large.pt; do
  dest="private/torch/hub/checkpoints/$f"
  test -f "$dest" || curl -fsSL --retry 2 "https://github.com/bshall/knn-vc/releases/download/v0.1/$f" -o "$dest"
done
sha256sum -c logs/channel.sha256
for f in vocab.json config.json preprocessor_config.json model.safetensors; do
  test -f "private/phone/$f" || curl -fsSL --retry 2 "https://huggingface.co/vitouphy/wav2vec2-xls-r-300m-timit-phoneme/resolve/efb7ae9b88f13db0d42eac8cedbba19739e2a278/$f" -o "private/phone/$f"
done
sha256sum -c logs/phone.sha256
