#!/bin/bash
# Option B full-period EarthCARE download (2025-03-11 .. 2026-10-28, East-Asia catalogue):
#  1. ATL_CTH for all frames (small)            -> 2. list frames crossing the Yellow Sea box
#  3. ATL_TC + CPR_CLD + AC__TC for all frames  -> 4. ATL_EBD + MSI_CM only for Yellow-Sea frames -> 5. verify all
cd ${RS4_ROOT:-.} || exit 1
PY=.venv/bin/python
CSV=data/earthcare/frames_2025-03-11_2026-10-28.csv
OUT=data/earthcare
LOG=logs/dl_full; mkdir -p $LOG
echo "[$(date -u +%FT%TZ)] phase 1: ATL_CTH all frames"
for i in $(seq 0 15); do $PY scripts/dl_earthcare.py $CSV $OUT --products ATL_CTH_2A --shard $i/16 > $LOG/cth_$i.log 2>&1 & done; wait
echo "[$(date -u +%FT%TZ)] phase 2: Yellow-Sea frame list"
$PY scripts/ys_frames.py $OUT/ATL_CTH_2A out/ys_frames_all.csv > $LOG/ys_frames.log 2>&1; cat $LOG/ys_frames.log
echo "[$(date -u +%FT%TZ)] phase 3: ATL_TC, CPR_CLD, AC__TC all frames (10 streams)"
for i in $(seq 0 23); do $PY scripts/dl_earthcare.py $CSV $OUT --products ATL_TC__2A,CPR_CLD_2A,AC__TC__2B --shard $i/24 > $LOG/core_$i.log 2>&1 & done; wait
echo "[$(date -u +%FT%TZ)] phase 4: ATL_EBD + MSI_CM for Yellow-Sea frames (6 streams)"
FR=$(cut -d, -f1 out/ys_frames_all.csv 2>/dev/null | tail -n +2 | paste -sd,)
NFR=$(echo "$FR" | tr ',' '\n' | grep -c .)
if [ "$NFR" -lt 50 ]; then
  echo "ERROR: only $NFR Yellow-Sea frames listed; refusing to run phase 4 (would download everything)"; 
else
  echo "$NFR Yellow-Sea frames"
  for i in $(seq 0 15); do $PY scripts/dl_earthcare.py $CSV $OUT --products ATL_EBD_2A,MSI_CM__2A --frames "$FR" --shard $i/16 > $LOG/ebdmsi_$i.log 2>&1 & done; wait
fi
echo "[$(date -u +%FT%TZ)] phase 5: verify"
$PY scripts/verify_earthcare.py $OUT out/verify_earthcare_full.csv > $LOG/verify.log 2>&1; tail -12 $LOG/verify.log
for p in $OUT/*/; do echo "$p $(ls $p | wc -l) files $(du -sh $p | cut -f1)"; done
grep -h '^done' $LOG/*.log | awk '{ok+=substr($2,4); f+=substr($4,6)} END {print "streams ok="ok" fail="f}'
echo "[$(date -u +%FT%TZ)] ALL DONE"
