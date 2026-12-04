#!/bin/bash
# A3 error chain on the whole main period once ERA5 pressure-level files exist for all 12 months (4 chunks each).
cd ${RS4_ROOT:-.} || exit 1
need() { for m in 202506 202507 202508 202509 202510 202511 202512 202601 202602 202603 202604 202605; do for c in 00 01 02 03; do [ -s data/era5/era5_pl_${m}_c$c.nc ] || return 1; done; done; return 0; }
while ! need; do sleep 1800; done
echo "[$(date -u +%FT%TZ)] A3 full start"
nice .venv/bin/python scripts/exp_a3_errorchain.py data/matchup out/exp/main/a3 --start 2025-06-01 --end 2026-06-01 --max-per-month 400000 > logs/exp/main_a3.log 2>&1; echo "  rc=$?"
echo "[$(date -u +%FT%TZ)] A3 FULL DONE"
