#!/usr/bin/env bash
# D3 daily-capacity run: tests, slice (if missing), then the sweep. Run from the repo root.
set -euo pipefail
PY=${PY:-.venv/bin/python}
TSV=data/lastfm-1k/userid-timestamp-artid-artname-traid-traname.tsv

$PY -m pytest -q tests/test_review.py tests/test_review_tune.py tests/test_review_daily.py

if [ ! -f out/real.parquet ]; then
  $PY -m fakeplays.run --tsv "$TSV" --start 2008-09-01 --end 2008-11-01 --levels crude --out out/
fi

$PY -u -m fakeplays.review_daily --real out/real.parquet --level mixed --seeds 3 \
    --per-day 1 2 4 --out out/review_daily | tee out/review_daily.log
echo "done: out/review_daily/daily_summary.csv"
