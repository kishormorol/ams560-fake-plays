#!/bin/zsh
# Fourth chain: the remaining DistilBERT runs one at a time (four at once exhausted GPU memory),
# then D4 with the title cache alone on the machine.
cd ~/AMS560
PY=.venv/bin/python
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.75
for job in "mixed 2" "llm 0" "llm 1" "llm 2"; do
  set -- ${=job}
  $PY -u -m fakeplays.detector --levels $1 --seeds 1 --seed-start $2 --bert --spread-tracks \
      --csv out/detector_bert_spread_$1_s$2.csv > out/detector_bert_spread_$1_s$2.txt 2>&1
  echo "$1 seed $2 exit $? $(date)"
done
echo "bert runs done $(date)"
unset OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS VECLIB_MAXIMUM_THREADS
zsh out/loadlog.sh > out/loadavg_finish.log 2>&1 &
LOADPID=$!
$PY -u -m fakeplays.live --level mixed --bert --title-cache --backends thread process --loads 0.5 1.5 3 \
    --capacity-seconds 5 --fit-cache out/live_bert_fit.pkl --out out/live_bert_cache > out/live_bert_cache.log 2>&1
echo "C4 live bert cache exit $? $(date)"
kill $LOADPID 2>/dev/null
echo "all done $(date)"
