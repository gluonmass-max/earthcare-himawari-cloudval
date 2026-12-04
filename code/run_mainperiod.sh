#!/bin/bash
# Main-period (2025-06-01 .. 2026-06-01) re-runs of the stratified experiments, in PARALLEL (user 2026-10-31: parallelise
# whatever can run in parallel). None of these needs the jitter columns, so they run alongside the jitter chain.
cd ${RS4_ROOT:-.} || exit 1
O=out/exp/main; S="--start 2025-06-01 --end 2026-06-01"
run() { n=$1; shift; echo "[$(date -u +%FT%TZ)] start $n"; nice .venv/bin/python scripts/"$@" > logs/exp/main_$n.log 2>&1; echo "[$(date -u +%FT%TZ)] done $n rc=$?"; }
run refdef exp_refdef.py data/matchup $O/refdef $S &
run a2 exp_a2_aerosol.py data/matchup $O/a2 $S &
run a7 exp_a7_subpixel.py data/matchup $O/a7 $S &
run s44 exp_44_multilayer.py data/matchup $O/s44 $S &
run s45 exp_45_phase.py data/matchup $O/s45 $S &
run sens exp_sensitivity.py data/matchup $O/sens $S &
wait
echo "[$(date -u +%FT%TZ)] MAINPERIOD DONE"
