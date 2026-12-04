#!/bin/bash
# After B1 main: B2 conformalized quantile regression on the main period 2025-06-01 .. 2026-06-01 -> out/exp/b2_main_*.
cd ${RS4_ROOT:-.} || exit 1
while ! grep -q 'B1 MAIN DONE' logs/chain/b1_main.out 2>/dev/null; do sleep 300; done
echo "[$(date -u +%FT%TZ)] B2 main start"
nice .venv/bin/python scripts/exp_b2_cqr.py data/matchup out/exp/b2_main --start 2025-06-01 --end 2026-06-01 > logs/exp/b2_main.log 2>&1
echo "  rc=$? $(grep 'Gate G7' out/exp/b2_main_summary.md)"
echo "[$(date -u +%FT%TZ)] B2 MAIN DONE"
