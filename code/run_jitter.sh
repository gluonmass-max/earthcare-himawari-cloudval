#!/bin/bash
# Add +-1/+-2-slot AHI jitter columns (match_ec_ahi_jitter.py) to the main-period frames (2025-06-01 .. 2026-06-01)
# after the first-round experiments have finished (nothing else writes the frame parquets then).
# Usage: run_jitter.sh [WAIT_FILE]  (if given, waits until the file contains "EXPERIMENTS DONE")
# Watchdog (2026-10-31): a pass whose log has not grown for STALL_S seconds (python runs with -u: the 01:07 "stall" was only stdout block-buffering) is killed
# and the month is re-run (done frames are skipped by the script), up to MAXPASS passes.
cd ${RS4_ROOT:-.} || exit 1
mkdir -p logs/jitter
if [ -n "$1" ]; then while ! grep -q 'EXPERIMENTS DONE' "$1" 2>/dev/null; do sleep 300; done; fi
STALL_S=${STALL_S:-900}; MAXPASS=${MAXPASS:-6}
echo "[$(date -u +%FT%TZ)] jitter start"
for m in ${JITTER_MONTHS:-202507 202601 202604}; do
  echo "[$(date -u +%FT%TZ)] $m"
  for pass in $(seq 1 $MAXPASS); do
    .venv/bin/python -u scripts/match_ec_ahi_jitter.py data/matchup --month $m --workers ${WORKERS:-12} >> logs/jitter/$m.log 2>&1 &
    pid=$!; stalled=0
    while kill -0 $pid 2>/dev/null; do
      sleep 60
      age=$(( $(date +%s) - $(stat -c %Y logs/jitter/$m.log) ))
      if [ $age -gt $STALL_S ]; then
        echo "  pass $pass STALLED (${age}s without log output) -> killing"; stalled=1
        pkill -P $pid; kill $pid; sleep 5; pkill -9 -f "match_ec_ahi_jitter.py data/matchup --month $m" ; break
      fi
    done
    wait $pid 2>/dev/null; rc=$?
    echo "  pass $pass rc=$rc stalled=$stalled errors so far $(grep -c ': ERROR' logs/jitter/$m.log)"
    [ $stalled -eq 0 ] && { tail -n 300 logs/jitter/$m.log | grep -q ': ERROR' || break; }   # rerun only after a stall or errors
  done
  echo "  ok: $(grep -c 'profiles, slots' logs/jitter/$m.log) skip: $(grep -c 'skip' logs/jitter/$m.log) errors: $(grep -c ': ERROR' logs/jitter/$m.log)"
done
echo "[$(date -u +%FT%TZ)] JITTER DONE"
