#!/bin/bash
# After B1 and B2 main have finished (B2 waits for B1): download one slot (+-2 neighbours, 15 NOAA files ~6 GB) and draw the disk-wide Fig. 13.
# Case: 2026-01-15 05:00 UTC (winter, daytime over East Asia, Himawari-9, inside the main period).
cd ${RS4_ROOT:-.} || exit 1
while ! grep -q 'B2 MAIN DONE' logs/chain/b2_main.out 2>/dev/null; do sleep 300; done
echo "[$(date -u +%FT%TZ)] fulldisk download"
.venv/bin/python scripts/dl_ahi.py data/ahi --slots 202601150440,202601150450,202601150500,202601150510,202601150520 --workers 3 > logs/exp/fulldisk_dl.log 2>&1
echo "  dl rc=$? $(tail -n 1 logs/exp/fulldisk_dl.log | cut -c1-100)"
.venv/bin/python scripts/b1_fulldisk.py 20260115 0500 --models out/exp/b1_main --out figures/fig13_fulldisk > logs/exp/fulldisk.log 2>&1
echo "  fig rc=$? $(tail -n 1 logs/exp/fulldisk.log | cut -c1-160)"
echo "[$(date -u +%FT%TZ)] FULLDISK DONE"
