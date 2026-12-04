#!/bin/bash
# Build the matchup library month by month (run_month.sh) for the whole period. Skips months whose stats file exists
# unless FORCE=1. Usage: run_all_months.sh [START YYYYMM] [END YYYYMM] [WORKERS]
S=${1:-202503}; E=${2:-202610}; W=${3:-6}; cd ${RS4_ROOT:-.} || exit 1
y=${S:0:4}; m=$((10#${S:4:2}))
while :; do
  M=$(printf "%04d%02d" $y $m)
  [ "$M" -gt "$E" ] && break
  if [ -f out/stats_${M}_summary.md ] && [ "$FORCE" != "1" ]; then echo "$M done, skip"; else
    bash scripts/run_month.sh $M $W; rc=$?
    if [ "$rc" = "2" ]; then echo "[$(date -u +%FT%TZ)] STOPPED at $M (network problem)"; exit 2; fi
  fi
  m=$((m+1)); if [ $m -gt 12 ]; then m=1; y=$((y+1)); fi
done
echo "[$(date -u +%FT%TZ)] ALL MONTHS DONE"
