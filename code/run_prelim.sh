#!/bin/bash
# Preliminary first-round analyses on a snapshot of the finished months (data/matchup_snap, 2025-03..2025-12) while the
# library build continues; CPU-only (local files), niced. Outputs out/exp_prelim/, logs logs/exp_prelim/.
cd ${RS4_ROOT:-.} || exit 1
PY="nice -n 10 .venv/bin/python"; S=data/matchup_snap; O=out/exp_prelim
run() { local name=$1; shift; echo "[$(date -u +%FT%TZ)] $name"; $PY scripts/"$@" > logs/exp_prelim/$name.log 2>&1; echo "  rc=$? $(tail -1 logs/exp_prelim/$name.log | cut -c1-120)"; }
run stats_all   stats_full.py $S $O/full_all
run a6_h8h9     exp_a6_h8h9.py $S $O/a6
run a4_reliab   exp_a4_reliability.py $S $O/a4
run a7_subpixel exp_a7_subpixel.py $S $O/a7
run atl_detail  atl_column_detail.py $S
run a2_aerosol  exp_a2_aerosol.py $S $O/a2
echo "[$(date -u +%FT%TZ)] PRELIM DONE"
