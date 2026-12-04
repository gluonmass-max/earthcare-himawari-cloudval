#!/bin/bash
# Wait for the main-period jitter columns (logs/chain/jitter_main.out: JITTER DONE), then run B1 on the main period
# 2025-06-01 .. 2026-06-01 (12 months, leave-one-month-out, isotonic-recalibrated variants) -> out/exp/b1_main_*.
cd ${RS4_ROOT:-.} || exit 1
while ! grep -q 'JITTER DONE' logs/chain/jitter_main.out 2>/dev/null; do sleep 300; done
echo "[$(date -u +%FT%TZ)] B1 main start"
nice .venv/bin/python scripts/exp_b1_transfer.py data/matchup out/exp/b1_main --start 2025-06-01 --end 2026-06-01 > logs/exp/b1_main.log 2>&1
echo "  rc=$? $(grep 'Gate G6' out/exp/b1_main_summary.md | tr '\n' ' ')"
echo "[$(date -u +%FT%TZ)] B1 MAIN DONE"
