#!/usr/bin/env python3
"""A2: aerosol-induced false cloud detections.
Clear columns = ATLID finds no cloud bin, CPR/AC-TC no hydrometeor, and the ATLID column is well observed (noise bins < 30%
of the above-surface bins, quality-bad fraction < 0.5). Aerosol loading from atl_column_detail.py: number of tropospheric
aerosol bins (classes 10-15), dominant type, top height. False-alarm fraction of NOAA (CloudMask>=2) and JAXA (cm>=2, day)
by loading class, type, day/night, month and surface; CTH / type assigned to the false clouds.
Usage: exp_a2_aerosol.py MATCHUP_DIR OUT_PREFIX [--start --end] [--nboot 200]
"""
import argparse, sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlib import load, boot, fmt_ci, md_table, is_land

AER_NAME = {0: "none", 10: "dust", 11: "sea salt", 12: "cont. pollution", 13: "smoke", 14: "dusty smoke", 15: "dusty mix"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("matchup_dir"); ap.add_argument("out_prefix"); ap.add_argument("--start"); ap.add_argument("--end")
    ap.add_argument("--nboot", type=int, default=200)
    a = ap.parse_args()
    cols = ["atl_cloud", "atl_aerosol", "atl_attenuated", "ac_cloud", "elevation", "CloudMask_p", "CloudProbability_p", "CldTopHght_p", "CloudType_p",
            "jx_cm_p", "jx_valid_p", "jx_cltype_p", "atl_aer_bins", "atl_aer_type", "atl_aer_top_km", "atl_aer_depth_km", "atl_clear_bins", "atl_noise_bins", "atl_q_bad_frac"]
    df = load(a.matchup_dir, cols, need=("CloudMask_p", "atl_aer_bins"), start=a.start, end=a.end)
    nbins = df["atl_clear_bins"] + df["atl_noise_bins"] + df["atl_aer_bins"]
    well = (df["atl_noise_bins"] < 0.3 * nbins.clip(lower=1)) & (df["atl_q_bad_frac"] < 0.5)
    clear = df[df["atl_cloud"].eq(0) & df["CloudMask_p"].ge(0) & well].copy()
    if "ac_cloud" in clear: clear = clear[clear["ac_cloud"].ne(1)]
    clear["land"] = is_land(clear["lat"].values, clear["lon"].values); clear["noaa_fa"] = clear["CloudMask_p"].ge(2)
    clear["load"] = pd.cut(clear["atl_aer_bins"], [-1, 0, 5, 15, 40, 1000], labels=["0", "1-5", "6-15", "16-40", ">40"])
    clear["type"] = clear["atl_aer_type"].map(AER_NAME).fillna("other")
    lines = ["# A2: aerosol-induced false alarms (well-observed ATLID/CPR clear columns)", "",
             f"clear columns {len(clear)} in {clear['frame'].nunique()} frames (of {int((df['atl_cloud'].eq(0)).sum())} ATLID-clear before the observation-quality filter); "
             f"aerosol bins > 0: {clear['atl_aer_bins'].gt(0).mean():.3f}; loading classes {clear['load'].value_counts().sort_index().to_dict()}", ""]
    def fa(d):
        r = dict(noaa_fa=float(d["noaa_fa"].mean()), n=len(d))
        dd = d[d["day"] & d["jx_valid_p"].eq(1)] if "jx_cm_p" in d else d.iloc[0:0]
        if len(dd): r.update(jaxa_fa=float(dd["jx_cm_p"].ge(2).mean()), jaxa_n=len(dd))
        return r
    rows = []
    for dn, sub in (("all", clear), ("day", clear[clear["day"]]), ("night", clear[~clear["day"]])):
        for k, d in sub.groupby("load", observed=True):
            if len(d) < 300: continue
            b = boot(d, fa, n=a.nboot)
            r = dict(daynight=dn, load=str(k), n=len(d), frames=d["frame"].nunique(), noaa_fa=b["noaa_fa"][0], noaa_lo=b["noaa_fa"][1], noaa_hi=b["noaa_fa"][2])
            if "jaxa_fa" in b: r.update(jaxa_fa=b["jaxa_fa"][0], jaxa_lo=b["jaxa_fa"][1], jaxa_hi=b["jaxa_fa"][2], jaxa_n=b["jaxa_n"][0])
            rows.append(r)
            lines.append(f"- {dn}, aerosol bins {k}: n={len(d)}, NOAA false-alarm fraction {fmt_ci(b['noaa_fa'])}" + (f", JAXA {fmt_ci(b['jaxa_fa'])} (n={int(b['jaxa_n'][0])})" if "jaxa_fa" in b else ""))
    pd.DataFrame(rows).to_csv(a.out_prefix + "_fa_by_load.csv", index=False); lines.append("")
    # by type (loaded columns only)
    ld = clear[clear["atl_aer_bins"] > 5]
    t = ld.groupby(["type", "day"]).agg(n=("noaa_fa", "size"), noaa_fa=("noaa_fa", "mean"), aer_top_km=("atl_aer_top_km", "median"), aer_bins=("atl_aer_bins", "median")).reset_index()
    t.to_csv(a.out_prefix + "_by_type.csv", index=False)
    lines += ["## By dominant aerosol type (columns with > 5 aerosol bins)", "", md_table(t), ""]
    # top height of the aerosol layer vs false alarm (elevated layers look like cloud?)
    ld2 = ld.copy(); ld2["topbin"] = pd.cut(ld2["atl_aer_top_km"], [0, 1, 2, 3, 5, 8, 20])
    t = ld2.groupby(["topbin", "day"], observed=True).agg(n=("noaa_fa", "size"), noaa_fa=("noaa_fa", "mean")).reset_index(); t.to_csv(a.out_prefix + "_by_top.csv", index=False)
    lines += ["## By aerosol-layer top height (km)", "", md_table(t), ""]
    # by month and surface
    t = clear.groupby(["month", "load"], observed=True).agg(n=("noaa_fa", "size"), noaa_fa=("noaa_fa", "mean")).reset_index(); t.to_csv(a.out_prefix + "_by_month.csv", index=False)
    lines += ["## By month x loading (NOAA false-alarm fraction)", "", t.pivot_table(index="month", columns="load", values="noaa_fa", observed=True).round(3).to_string(), ""]
    t2 = clear.groupby(["land", "day", "load"], observed=True).agg(n=("noaa_fa", "size"), noaa_fa=("noaa_fa", "mean")).reset_index(); t2.to_csv(a.out_prefix + "_by_surface.csv", index=False)
    lines += ["## By surface (land = Natural Earth 50m land mask) x day x loading", "", md_table(t2), ""]
    f = clear[clear["noaa_fa"]]
    if len(f):
        q = f.groupby("load", observed=True)["CldTopHght_p"].describe(percentiles=[0.1, 0.5, 0.9])[["count", "10%", "50%", "90%"]] / [1, 1000, 1000, 1000]
        lines += ["## CTH (km) assigned to NOAA false clouds, by aerosol loading", "", q.round(2).to_string(), ""]
        ct = f.groupby(["load", "CloudType_p"], observed=True).size().unstack(0).fillna(0).astype(int)
        lines += ["## NOAA CloudType of false clouds (rows: type code; cols: loading)", "", ct.to_string(), ""]
    open(a.out_prefix + "_summary.md", "w").write("\n".join(lines)); print("\n".join(lines))


if __name__ == "__main__":
    main()
