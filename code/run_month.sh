#!/bin/bash
# Build the matchup library for one month: EarthCARE x NOAA AHI (match_ec_ahi) -> P-Tree day slots (download + match)
# -> basic statistics. Idempotent: existing per-frame parquets are kept unless FORCE=1.
# Usage: run_month.sh YYYYMM [WORKERS]
M=$1; W=${2:-6}; cd ${RS4_ROOT:-.} || exit 1
PY=.venv/bin/python; LOG=logs/month_$M; mkdir -p $LOG data/matchup
OW=""; [ "$FORCE" = "1" ] && OW="--overwrite"
echo "[$(date -u +%FT%TZ)] $M: match_ec_ahi ($W workers)"
$PY scripts/match_ec_ahi.py data/matchup --month $M --workers $W $OW > $LOG/match.log 2>&1
echo "  frames ok: $(grep -c 'profiles, matched' $LOG/match.log), errors: $(grep -c ERROR $LOG/match.log), skipped: $(grep -c 'no profiles' $LOG/match.log)"
NOK=$(grep -c 'profiles, matched' $LOG/match.log); NERR=$(grep -c ERROR $LOG/match.log)
if [ "$NERR" -gt 5 ] && [ "$NERR" -gt $((NOK / 5)) ]; then
  echo "  ABORT $M: $NERR read errors vs $NOK ok -> network problem, month left incomplete (rerun later)"; exit 2
fi
ERRF=$(grep ERROR $LOG/match.log | cut -d: -f1 | sort -u | paste -sd,)
if [ -n "$ERRF" ]; then
  echo "  retrying $(echo $ERRF | tr ',' '\n' | wc -l) frames with read errors (2 workers)"
  $PY scripts/match_ec_ahi.py data/matchup --frames "$ERRF" --workers 2 --overwrite > $LOG/match_retry.log 2>&1
  echo "  retry ok: $(grep -c 'profiles, matched' $LOG/match_retry.log), still failing: $(grep -c ERROR $LOG/match_retry.log)"
fi
echo "[$(date -u +%FT%TZ)] $M: P-Tree slots + download"
$PY scripts/ptree_slots.py data/matchup out/ptree_slots_$M.csv --month $M > $LOG/ptree_slots.log 2>&1; cat $LOG/ptree_slots.log
NPT=${PTREE_STREAMS:-6}
for i in $(seq 0 $((NPT-1))); do $PY scripts/dl_ptree.py data/ptree --frames-csv out/ptree_slots_$M.csv --before 0 --after 0 --shard $i/$NPT > $LOG/dl_ptree_$i.log 2>&1 & done; wait
grep -h '^done' $LOG/dl_ptree_*.log | awk '{print}' | tail -$NPT | paste -sd' '
echo "[$(date -u +%FT%TZ)] $M: match_ec_ptree"
$PY scripts/match_ec_ptree.py data/matchup --month $M --day-only > $LOG/ptree_match.log 2>&1
echo "  ptree ok: $(grep -c ': ptree' $LOG/ptree_match.log), missing slots: $(grep -c missing $LOG/ptree_match.log)"
echo "[$(date -u +%FT%TZ)] $M: stats"
$PY scripts/stats_basic.py data/matchup out/stats_$M --month $M > $LOG/stats.log 2>&1
$PY scripts/budget_m1.py data/matchup out/budget_$M --month $M > $LOG/budget.log 2>&1
echo "[$(date -u +%FT%TZ)] $M: DONE"
