set -eu
export SNAPSHOTS=/tmp/verified HF_HOME=/tmp/hfcache
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for key in jepa hubert wavlm data2vec mfcc;do
 until grep -q "done pilot $key " /tmp/infer; do sleep 3;done
 python -m src.representation pilot "$key"
 python -m src.mappings pilot "$key"
done
python -m src.summarize pilot
bash extract.sh extended >/tmp/extended 2>&1
bash analyze.sh extended &
pid=$!
bash extract.sh scale >/tmp/scale 2>&1
wait "$pid"
bash analyze.sh scale
