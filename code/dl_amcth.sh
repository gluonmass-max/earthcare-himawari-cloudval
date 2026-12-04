#!/bin/bash
# Download AM__CTH_2B (MSI-only CTH, for A1 three-tier reference) for the Yellow-Sea frames, 3 streams.
# Waits for dl_full_B.sh phase 2 to (re)write out/ys_frames_all.csv.
cd ${RS4_ROOT:-.} || exit 1
PY=.venv/bin/python; CSV=data/earthcare/frames_2025-03-11_2026-10-28.csv; LOG=logs/dl_amcth; mkdir -p $LOG
until grep -q 'phase 3' logs/dl_full/driver.log 2>/dev/null; do sleep 120; done
FR=$(cut -d, -f1 out/ys_frames_all.csv | tail -n +2 | paste -sd,)
NFR=$(echo "$FR" | tr ',' '\n' | grep -c .)
[ "$NFR" -lt 50 ] && { echo "ERROR: only $NFR YS frames"; exit 1; }
echo "[$(date -u +%FT%TZ)] AM__CTH_2B for $NFR Yellow-Sea frames"
for i in $(seq 0 7); do $PY scripts/dl_earthcare.py $CSV data/earthcare --products AM__CTH_2B --frames "$FR" --shard $i/8 > $LOG/amcth_$i.log 2>&1 & done; wait
grep -h '^done' $LOG/*.log
echo "[$(date -u +%FT%TZ)] AMCTH DONE"
