#!/usr/bin/env bash
# Regenerate the D1 tables from the raw Last.fm-1K file.
#
#   scripts/reproduce_d1.sh [TSV] [OUT]
#
# TSV defaults to data/lastfm-1k/userid-timestamp-artid-artname-traid-traname.tsv and OUT to
# out/reproduce_d1. Environment:
#   PY=.venv/bin/python            interpreter with the package's dependencies
#   START=2008-09-01 END=2008-11-01  the dev slice (the D1 tables in RESULTS.md)
#   VARIANTS="default lighter spread"  which injector variants to run (see BENCHMARK.md)
#   FULL=1                         also run D1 over the whole file, one quarter at a time
#   PARTS=data/quarters            where FULL keeps its per-quarter parquet parts
#   SKIP_MD5=1                     skip the checksum (only for a file you have already checked)
#
# Each variant writes OUT/<variant>/{discriminator,dilution}.csv, injected_<level>.parquet and
# summary.json; OUT/d1_table.csv and the printed table hold mean (min-max) over the 3 user splits.
set -euo pipefail
cd "$(dirname "$0")/.."

TSV=${1:-data/lastfm-1k/userid-timestamp-artid-artname-traid-traname.tsv}
OUT=${2:-out/reproduce_d1}
PY=${PY:-.venv/bin/python}
START=${START:-2008-09-01}
END=${END:-2008-11-01}
VARIANTS=${VARIANTS:-default lighter spread}
MD5=64747b21563e3d2aa95751e0ddc46b68

[ -f "$TSV" ] || { echo "no file at $TSV; see BENCHMARK.md, 'Regenerating'" >&2; exit 1; }
if [ "${SKIP_MD5:-0}" != 1 ]; then
  if command -v md5sum >/dev/null; then sum=$(md5sum "$TSV" | cut -d' ' -f1); else sum=$(md5 -q "$TSV"); fi
  [ "$sum" = "$MD5" ] || { echo "MD5 mismatch: $sum, expected $MD5" >&2; exit 1; }
  echo "MD5 ok ($MD5)"
fi
mkdir -p "$OUT"

# The slice is read from the TSV once, by the first variant; the others reuse its parquet.
real=""
for v in $VARIANTS; do
  case $v in
    default) flags=() ;;
    lighter) flags=(--share-quantile 0.9) ;;
    spread)  flags=(--spread-tracks) ;;
    *) echo "unknown variant $v (default, lighter, spread)" >&2; exit 1 ;;
  esac
  if [ -z "$real" ]; then src=(--tsv "$TSV" --start "$START" --end "$END"); else src=(--real "$real"); fi
  echo "== $v"
  "$PY" -u -m fakeplays.run "${src[@]}" --out "$OUT/$v" --feature-ap log_track_count \
    ${flags[@]+"${flags[@]}"} | tee "$OUT/$v.log"
  [ -n "$real" ] || { real="$OUT/$v/real.parquet"; }
done

"$PY" - "$OUT" $VARIANTS <<'PY'
import sys
from pathlib import Path
import pandas as pd

out, variants = Path(sys.argv[1]), sys.argv[2:]
rows = []
for v in variants:
    d = pd.read_csv(out / v / "discriminator.csv")
    dil = pd.read_csv(out / v / "dilution.csv")
    for level, g in d.groupby("level", sort=False):
        c = dil[dil["level"] == level]
        ap = g["average_precision"]
        rows.append({"variant": v, "level": level,
                     "bots_per_campaign": c["bots"].mean(), "cover_per_campaign": c["cover_streams"].mean(),
                     "dilution_usd": c["dilution_usd"].mean(), "base_rate": g["base_rate"].iat[0],
                     "ap": ap.mean(), "ap_min": ap.min(), "ap_max": ap.max(),
                     "roc_auc": g["roc_auc"].mean(), "recall_at_1pct_fpr": g["recall_at_1pct_fpr"].mean(),
                     "ap_track_count_only": g["ap_only_log_track_count"].mean()})
table = pd.DataFrame(rows)
table.to_csv(out / "d1_table.csv", index=False)
pd.set_option("display.width", 200)
print(table.round(3).to_string(index=False))
PY

if [ "${FULL:-0}" = 1 ]; then
  echo "== full file, by quarter"
  "$PY" -u -m fakeplays.full --tsv "$TSV" --parts "${PARTS:-data/quarters}" --out "$OUT/full" \
    | tee "$OUT/full.log"
fi
