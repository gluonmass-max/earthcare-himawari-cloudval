#!/bin/bash
# M1 collocation budget (all months), M2 COT50 and M3 tau* (Yellow-Sea EBD frames) on the read-only library copy.
cd ${RS4_ROOT:-.} || exit 1
PY="nice -n 10 .venv/bin/python"; L=data/matchup_ro; O=out/exp/m123
$PY scripts/cot50.py data/earthcare $L $O/m2 > logs/m123/m2.log 2>&1 & p1=$!
$PY scripts/tau_star.py data/earthcare $L $O/m3_tau_star.csv > logs/m123/m3.log 2>&1 & p2=$!
$PY scripts/budget_m1.py $L $O/m1 > logs/m123/m1.log 2>&1 & p3=$!
wait $p1; echo "M2 rc=$?"; wait $p2; echo "M3 rc=$?"; wait $p3; echo "M1 rc=$?"
echo "[$(date -u +%FT%TZ)] M123 DONE"
