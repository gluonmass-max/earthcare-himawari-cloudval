#!/bin/bash
# Build the matchup library month by month as soon as that month's EarthCARE files are complete on disk
# (month_ready.py), so the build overlaps with the running dl_full_B.sh download. Idempotent (run_month.sh skips
# existing frames; months with out/stats_<M>_summary.md are skipped). Usage: build_when_ready.sh [START] [END] [WORKERS]
S=${1:-202503}; E=${2:-202610}; W=${3:-8}; cd ${RS4_ROOT:-.} || exit 1
PY=.venv/bin/python; LOG=logs/run_all_months.log
y=${S:0:4}; m=$((10#${S:4:2}))
while :; do
  M=$(printf "%04d%02d" $y $m)
  [ "$M" -gt "$E" ] && break
  if [ -f out/stats_${M}_summary.md ] && [ "$FORCE" != "1" ]; then echo "$M done, skip" | tee -a $LOG; else
    until $PY scripts/month_ready.py $M > logs/month_ready_$M.txt 2>&1; do sleep 300; done
    cat logs/month_ready_$M.txt | tee -a $LOG
    while :; do
      bash scripts/run_month.sh $M $W 2>&1 | tee -a $LOG; rc=${PIPESTATUS[0]}
      [ "$rc" != "2" ] && break
      echo "[$(date -u +%FT%TZ)] $M stopped (network problem), retry in 10 min" | tee -a $LOG; sleep 600
    done
  fi
  m=$((m+1)); if [ $m -gt 12 ]; then m=1; y=$((y+1)); fi
done
echo "[$(date -u +%FT%TZ)] ALL MONTHS DONE" | tee -a $LOG
