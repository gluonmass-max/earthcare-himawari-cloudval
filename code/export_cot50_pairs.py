"""Per-profile table for the paired COT50 analysis: Yellow-Sea frames with ATL_EBD, daytime, both masks valid, de-duplicated.
Same filtering as scripts/cot50.py (tau > 0.005, attenuated columns with tau < 2 excluded, CloudMask_p >= 0, jx_ret_p >= 2, jx_cm_p >= 0, sza < 85)."""
import sys, glob, re, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import cot50 as C
from mlib import dedupe_overlap
ec, mu, out = "data/earthcare", "data/matchup", sys.argv[1]
frs = [re.search(r"_(\d{5}[A-H])\.h5", f).group(1) for f in sorted(glob.glob(f"{ec}/ATL_EBD_2A/*.h5"))]
parts = [m for m in map(C.load_frame, [(ec, mu, f) for f in frs]) if m is not None]
df = dedupe_overlap(pd.concat(parts, ignore_index=True))
df = df[df["tau"].notna() & (df["tau"] > 0.005) & df["CloudMask_p"].ge(0)]
df = df[~((df["attenuated"] == 1) & (df["tau"] < 2))]
day = df[(df["sza"] < 85) & df["jx_ret_p"].ge(2) & df["jx_cm_p"].ge(0)]
t = pd.DataFrame({"frame": day["frame"].values, "profile": day["profile"].values, "tau": day["tau"].values.astype(np.float32),
                  "attenuated": day["attenuated"].values.astype(np.int8), "atl_top_class": day["atl_top_class"].values,
                  "noaa_cloudy": day["CloudMask_p"].ge(2).astype(np.int8).values, "jaxa_cloudy": day["jx_cm_p"].ge(2).astype(np.int8).values})
t.to_csv(out, index=False)
print(len(parts), "frames;", len(df), "cloudy columns all;", len(t), "daytime with both masks;", t.frame.nunique(), "frames")
print("NOAA cloudy frac", t.noaa_cloudy.mean().round(3), "JAXA", t.jaxa_cloudy.mean().round(3))
