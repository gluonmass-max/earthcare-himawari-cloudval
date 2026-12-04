#!/usr/bin/env python3
"""A6: Himawari-8 backup-operation natural experiment. Same NOAA / JAXA algorithms, two near-identical AHI instruments.
Windows: before (H9, 2025-09-01..10-11), H8 (2025-10-12..11-25), after (H9, 2025-11-26..2026-01-10), same season next
year (H9, 2026-10-01..10-27). Mask skill and CTH stats with frame-bootstrap CIs, overall, day/night and by cloud class.
Usage: exp_a6_h8h9.py MATCHUP_DIR OUT_PREFIX [--nboot 200]
"""
import argparse, sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlib import load, skill, cth_stats, boot, fmt_ci, md_table, CLASS

WINDOWS = [("before_H9", "2025-09-01", "2025-10-12"), ("H8", "2025-10-12", "2025-11-26"), ("after_H9", "2025-11-26", "2026-01-11"),
           ("nextyear_H9", "2026-10-01", "2026-10-28")]


def metrics(d):
    m = d["CloudMask_p"].ge(0); mk = skill(d.loc[m, "atl_cloud"].eq(1).values, d.loc[m, "CloudMask_p"].ge(2).values)
    c = d["atl_cloud"].eq(1) & d["CldTopHght_p"].notna() & d["ref_cth"].notna(); ct = cth_stats((d.loc[c, "CldTopHght_p"] - d.loc[c, "ref_cth"]) / 1000.0)
    r = dict(n=mk["n"], POD=mk["POD"], FAR=mk["FAR"], HSS=mk["HSS"], cth_n=ct["n"], cth_bias=ct["bias"], cth_rmse=ct["rmse"], cth_median=ct["median"],
             atl_cloud_frac=float(d["atl_cloud"].mean()), ahi_cloud_frac=float(d.loc[m, "CloudMask_p"].ge(2).mean()) if m.any() else np.nan,
             cth_avail=float(d.loc[d["atl_cloud"].eq(1), "CldTopHght_p"].notna().mean()))
    dd = d[d["day"] & d["jx_valid_p"].eq(1)] if "jx_cm_p" in d else d.iloc[0:0]
    if len(dd):
        mj = skill(dd["atl_cloud"].eq(1).values, dd["jx_cm_p"].ge(2).values); cj = dd["atl_cloud"].eq(1) & dd["jx_clth_p"].notna() & dd["ref_cth"].notna()
        cs = cth_stats((dd.loc[cj, "jx_clth_p"] - dd.loc[cj, "ref_cth"]) / 1000.0)
        r.update(jx_n=mj["n"], jx_POD=mj["POD"], jx_FAR=mj["FAR"], jx_HSS=mj["HSS"], jx_cth_bias=cs["bias"], jx_cth_rmse=cs["rmse"])
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("matchup_dir"); ap.add_argument("out_prefix"); ap.add_argument("--nboot", type=int, default=200)
    a = ap.parse_args()
    cols = ["atl_cloud", "ref_cth", "ec_class", "CloudMask_p", "CldTopHght_p", "ahi_sat", "jx_cm_p", "jx_clth_p", "jx_valid_p"]
    df = load(a.matchup_dir, cols, need=("CloudMask_p",), start="2025-09-01")
    df["cls"] = df["ec_class"].map(CLASS).fillna("other")
    lines = ["# A6: Himawari-8 backup period (2025-10-12 .. 11-25) vs Himawari-9 windows", "",
             f"satellite flag counts: {df.groupby('sat').size().to_dict()}", ""]
    rows = []
    for name, s, e in WINDOWS:
        w = df[(df["t_utc"] >= s) & (df["t_utc"] < e)]
        if w.empty: lines.append(f"- {name}: no data"); continue
        sats = w["sat"].value_counts().to_dict()
        for dn, sub in (("all", w), ("day", w[w["day"]]), ("night", w[~w["day"]])):
            if len(sub) < 1000: continue
            b = boot(sub, metrics, n=a.nboot)
            r = dict(window=name, daynight=dn, frames=sub["frame"].nunique(), sats=str(sats)); r.update({k: v[0] for k, v in b.items()})
            r.update({k + "_lo": v[1] for k, v in b.items()}); r.update({k + "_hi": v[2] for k, v in b.items()}); rows.append(r)
            lines.append(f"- **{name} / {dn}** (frames {sub['frame'].nunique()}, n {len(sub)}, sat {sats}): POD {fmt_ci(b['POD'])} FAR {fmt_ci(b['FAR'])} HSS {fmt_ci(b['HSS'])}; "
                         f"CTH bias {fmt_ci(b['cth_bias'], 2)} RMSE {fmt_ci(b['cth_rmse'], 2)} km; ATLID cloud frac {b['atl_cloud_frac'][0]:.3f}, AHI cloud frac {b['ahi_cloud_frac'][0]:.3f}"
                         + (f"; JAXA POD {fmt_ci(b['jx_POD'])} FAR {fmt_ci(b['jx_FAR'])} CTH bias {fmt_ci(b['jx_cth_bias'], 2)}" if "jx_POD" in b else ""))
    t = pd.DataFrame(rows); t.to_csv(a.out_prefix + "_windows.csv", index=False)
    # by class (all hours), per window
    rows = []
    for name, s, e in WINDOWS:
        w = df[(df["t_utc"] >= s) & (df["t_utc"] < e)]
        for k, g in w.groupby("cls"):
            if len(g) < 500: continue
            m = metrics(g); m.update(window=name, cls=k); rows.append(m)
    tc = pd.DataFrame(rows); tc.to_csv(a.out_prefix + "_by_class.csv", index=False)
    if len(tc):
        piv = tc.pivot_table(index="cls", columns="window", values=["cth_bias", "cth_rmse", "POD"]).round(2)
        lines += ["", "## By uppermost cloud class (CTH bias / RMSE km, POD) per window", "", piv.to_string(), ""]
    open(a.out_prefix + "_summary.md", "w").write("\n".join(lines)); print("\n".join(lines))


if __name__ == "__main__":
    main()
