#!/usr/bin/env python3
"""Supplement B5: multidimensional COT50 surface — the detection-sensitivity threshold of the NOAA mask (and JAXA, day)
as a function of viewing zenith angle, land/sea, AHI cloud-top temperature class of the ATLID top (ice/liquid), season
and month, each stratified by day/night. Re-uses cot50.py (tau per column from ATL_EBD, logistic fit, frame bootstrap).
Usage: cot50_surface.py EC_DIR MATCHUP_DIR OUT_PREFIX [--nboot 200]
"""
import argparse, glob, os, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot50 as C
from mlib import dedupe_overlap, is_land, md_table

C.COLS = C.COLS + ["lat", "lon", "vza", "t_utc"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ec_dir"); ap.add_argument("matchup_dir"); ap.add_argument("out_prefix")
    ap.add_argument("--thr", type=int, default=2); ap.add_argument("--nboot", type=int, default=200); a = ap.parse_args()
    rng = np.random.default_rng(0)
    frs = [re.search(r"_(\d{5}[A-H])\.h5", f).group(1) for f in sorted(glob.glob(f"{a.ec_dir}/ATL_EBD_2A/*.h5"))]
    parts = [m for m in map(C.load_frame, [(a.ec_dir, a.matchup_dir, f) for f in frs]) if m is not None]   # sequential reads
    df = dedupe_overlap(pd.concat(parts, ignore_index=True))
    df = df[df["tau"].notna() & (df["tau"] > 0.005) & df["CloudMask_p"].ge(0)]
    df = df[~((df["attenuated"] == 1) & (df["tau"] < 2))].copy()
    df["det"] = df["CloudMask_p"].ge(a.thr).astype(int); df["night"] = df["sza"] >= 85
    df["phase"] = np.where(df["atl_top_class"] == 3, "ice", "liquid")
    df["land"] = is_land(df["lat"].values, df["lon"].values)
    df["vza_bin"] = pd.cut(df["vza"], [0, 40, 50, 60, 90], labels=["<40", "40-50", "50-60", ">60"])
    df["season"] = df["t_utc"].dt.month.map({12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"})
    df["month"] = df["t_utc"].dt.strftime("%Y-%m")
    lines = [f"# COT50 surface (NOAA mask >= {a.thr}; {df['frame'].nunique()} frames, {len(df):,} cloudy columns with tau)", ""]
    for dim in ("vza_bin", "land", "season", "month", "phase"):
        rows = []
        for (nt, k), g in df.groupby(["night", dim], observed=True):
            if len(g) < 2000 or g["det"].nunique() < 2: continue
            est, lo, hi, _, _ = C.cot50(g, a.nboot, rng)
            r = dict(daynight="night" if nt else "day", n=len(g), COT50=est, ci_lo=lo, ci_hi=hi); r[dim] = k; rows.append(r)
        if dim != "month":
            dj = df[df["jx_ret_p"].ge(2) & df["jx_cm_p"].ge(0) & ~df["night"]].copy(); dj["det"] = dj["jx_cm_p"].ge(2).astype(int)
            for k, g in dj.groupby(dim, observed=True):
                if len(g) < 2000 or g["det"].nunique() < 2: continue
                est, lo, hi, _, _ = C.cot50(g, a.nboot, rng)
                r = dict(daynight="day (JAXA)", n=len(g), COT50=est, ci_lo=lo, ci_hi=hi); r[dim] = k; rows.append(r)
        t = pd.DataFrame(rows)[[dim, "daynight", "n", "COT50", "ci_lo", "ci_hi"]]
        t.to_csv(f"{a.out_prefix}_by_{dim}.csv", index=False)
        lines += [f"## COT50 by {dim}", "", md_table(t), ""]
    # two-way: vza x phase (NOAA)
    rows = []
    for (nt, v, ph), g in df.groupby(["night", "vza_bin", "phase"], observed=True):
        if len(g) < 2000 or g["det"].nunique() < 2: continue
        est, lo, hi, _, _ = C.cot50(g, a.nboot, rng)
        rows.append(dict(daynight="night" if nt else "day", vza_bin=v, phase=ph, n=len(g), COT50=est, ci_lo=lo, ci_hi=hi))
    t = pd.DataFrame(rows); t.to_csv(f"{a.out_prefix}_vza_x_phase.csv", index=False)
    lines += ["## COT50 by VZA x phase (NOAA)", "", md_table(t), ""]
    open(a.out_prefix + "_summary.md", "w").write("\n".join(lines)); print("\n".join(lines))


if __name__ == "__main__":
    main()
