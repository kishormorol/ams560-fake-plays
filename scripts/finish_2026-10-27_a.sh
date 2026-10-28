#!/bin/zsh
# Finishing runs 2026-10-27: two CPU pipelines in parallel, then D4 alone.
cd ~/AMS560
PY=.venv/bin/python
# Two pipelines share 8 cores: cap native threads at 4 each (the first launch oversubscribed the machine).
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
TSV=data/lastfm-1k/userid-timestamp-artid-artname-traid-traname.tsv
PAIRS="2006-04 2006-10 2007-04 2007-10 2008-04 2009-01"
(
  $PY -u -m fakeplays.review_tune --pairs ${=PAIRS} --level mixed --seeds 3 \
      --min-auto-precision 1.0 --hi-margin 0.1 --out out/review_pairs_strict > out/review_pairs_strict.log 2>&1
  echo "A1 review_tune strict exit $?"
  $PY -u -m fakeplays.detector --levels mixed subtle llm --seeds 3 --bert --spread-tracks \
      --csv out/detector_bert_spread.csv > out/detector_bert_spread.txt 2>&1
  echo "A2 detector bert spread exit $?"
) &
(
  $PY -u -m fakeplays.full --tsv $TSV --parts data/quarters --out out/full_spread --spread-tracks > out/full_spread.log 2>&1
  echo "B1 full spread exit $?"
  $PY -u -m fakeplays.full --tsv $TSV --parts data/quarters --out out/full_llm_takeover --levels llm takeover > out/full_llm_takeover.log 2>&1
  echo "B2 full llm/takeover exit $?"
) &
wait
echo "pipelines done $(date)"
# D4 alone on the machine, load logger alongside; thread caps off (live sets its own per worker)
unset OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS VECLIB_MAXIMUM_THREADS
zsh out/loadlog.sh out/loadavg_finish.log &
LOADPID=$!
$PY -u -m fakeplays.live --level mixed --bert --title-cache --backends thread process --loads 0.5 1.5 3 \
    --capacity-seconds 5 --fit-cache out/live_bert_fit.pkl --out out/live_bert_cache > out/live_bert_cache.log 2>&1
echo "C live bert cache exit $?"
kill $LOADPID 2>/dev/null
echo "all done $(date)"
