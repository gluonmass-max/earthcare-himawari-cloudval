#!/bin/bash
# After run_all_months.sh has finished (watchdog log line "ALL MONTHS DONE"): rebuild the months that were first built
# before the Himawari-8 backup-operation fix (2025-10, 2025-11: NOAA products in the noaa-himawari8 bucket, P-Tree NC_H08
# files), then print a per-month coverage summary of the matchup library. Usage: post_build.sh [MONTHS...] (default 202510 202511)
cd ${RS4_ROOT:-.} || exit 1
MONTHS=${*:-"202510 202511"}; [ "$MONTHS" = "none" ] && MONTHS=""
while ! tail -3 logs/run_all_months.log 2>/dev/null | grep -q 'ALL MONTHS DONE'; do sleep 300; done
echo "[$(date -u +%FT%TZ)] build finished -> rebuilding $MONTHS with the H8-aware scripts"
for M in $MONTHS; do
  FORCE=1 bash scripts/run_month.sh $M 8; rc=$?
  echo "[$(date -u +%FT%TZ)] $M rebuilt (rc=$rc)"
done
echo "[$(date -u +%FT%TZ)] library coverage summary"
.venv/bin/python - <<'EOF'
import pandas as pd, pyarrow.parquet as pq, glob, collections
rows = []
for f in sorted(glob.glob("data/matchup/match_*.parquet")):
    try:
        t = pq.read_table(f, columns=[c for c in ["t_utc", "baseline", "CloudMask_p", "jx_cm_p", "ahi_sat"] if c in pq.read_schema(f).names]).to_pandas()
    except Exception as e:
        rows.append({"file": f, "err": str(e)[:60]}); continue
    if t.empty: continue
    rows.append({"month": t["t_utc"].iloc[0].strftime("%Y-%m"), "frame": f.split("_")[-1][:6], "n": len(t),
                 "ahi_ok": int((t["CloudMask_p"] >= 0).sum()) if "CloudMask_p" in t else 0,
                 "jx_ok": int(t["jx_cm_p"].notna().sum()) if "jx_cm_p" in t else 0,
                 "sat": int(t["ahi_sat"].iloc[0]) if "ahi_sat" in t else -1, "baseline": t["baseline"].iloc[0]})
d = pd.DataFrame(rows)
bad = d[d.get("err", pd.Series(dtype=str)).notna()] if "err" in d else d.iloc[0:0]
print("unreadable parquets:", len(bad)); [print("  ", r.file, r.err) for r in bad.itertuples()]
d = d[d["month"].notna()] if "month" in d else d
g = d.groupby("month").agg(frames=("frame", "nunique"), columns=("n", "sum"), ahi_ok=("ahi_ok", "sum"), jx_ok=("jx_ok", "sum"),
                           h8_frames=("sat", lambda s: int((s == 8).sum())), baselines=("baseline", lambda s: ",".join(sorted(set(s)))))
pd.set_option("display.width", 200); print(g.to_string())
g.to_csv("out/library_coverage.csv")
EOF
echo "[$(date -u +%FT%TZ)] POST BUILD DONE"
