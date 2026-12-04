#!/bin/bash
# Cross-year extrapolation check: B1 and B2 trained on 2025-06..2025-12, tested on 2026-01..2026-05 (after B2 main; GPU).
cd ${RS4_ROOT:-.} || exit 1
while ! grep -q 'B2 MAIN DONE' logs/chain/b2_main.out 2>/dev/null; do sleep 300; done
echo "[$(date -u +%FT%TZ)] cross-year start"
RS4_TEST_FROM=202601 nice .venv/bin/python scripts/exp_b1_transfer.py data/matchup out/exp/b1_xyear --start 2025-06-01 --end 2026-06-01 > logs/exp/b1_xyear.log 2>&1; echo "  b1 rc=$?"
RS4_TEST_FROM=202601 nice .venv/bin/python scripts/exp_b2_cqr.py data/matchup out/exp/b2_xyear --start 2025-06-01 --end 2026-06-01 > logs/exp/b2_xyear.log 2>&1; echo "  b2 rc=$?"
echo "[$(date -u +%FT%TZ)] CROSSYEAR DONE"
