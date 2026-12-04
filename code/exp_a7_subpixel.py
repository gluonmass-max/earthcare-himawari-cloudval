#!/usr/bin/env python3
"""A7: in-pixel cloud fraction vs detection. ATLID profiles (~1 km) falling in the same AHI pixel (nominal row0/col0, same
slot) give an in-pixel cloud fraction f = n_cloudy / n. Detection rate of NOAA (CloudMask_0>=2) and mean CloudProbability
vs f, day/night; the same for JAXA (0.05 deg grid -> use jx columns of variant 0, daytime). Pixels with n>=2 only.
Usage: exp_a7_subpixel.py MATCHUP_DIR OUT_PREFIX [--start --end]
"""
import argparse, sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlib import load, md_table


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("matchup_dir"); ap.add_argument("out_prefix"); ap.add_argument("--start"); ap.add_argument("--end")
    a = ap.parse_args()
    cols = ["atl_cloud", "ref_cth", "row0", "col0", "slot_t", "CloudMask_0", "CloudProbability_0", "CldTopHght_0", "jx_cm_0", "jx_valid_0"]
    df = load(a.matchup_dir, cols, need=("CloudMask_0", "row0"))
    df = df[df["CloudMask_0"].ge(0) & df["row0"].notna()]
    g = df.groupby(["frame", "slot_t", "row0", "col0"])
    px = g.agg(n=("atl_cloud", "size"), ncld=("atl_cloud", "sum"), day=("day", "first"), mask=("CloudMask_0", "first"), prob=("CloudProbability_0", "first"),
               cth_sd=("ref_cth", "std"), jx_cm=("jx_cm_0", "first"), jx_valid=("jx_valid_0", "first")).reset_index()
    px = px[px["n"] >= 2]; px["f"] = px["ncld"] / px["n"]
    px["fbin"] = pd.cut(px["f"], [-0.01, 0.0, 0.34, 0.5, 0.67, 0.99, 1.0], labels=["0", "(0,1/3]", "(1/3,1/2]", "(1/2,2/3]", "(2/3,1)", "1"])
    px["det"] = px["mask"] >= 2
    lines = ["# A7: in-pixel cloud fraction (ATLID profiles per 2-km AHI pixel) vs NOAA detection", "",
             f"pixels {len(px)} (n>=2 profiles; profiles per pixel: {px['n'].value_counts().sort_index().to_dict()})", ""]
    rows = []
    for dn, sub in (("all", px), ("day", px[px["day"]]), ("night", px[~px["day"]])):
        for k, gg in sub.groupby("fbin", observed=True):
            r = dict(daynight=dn, fbin=str(k), pixels=len(gg), det_rate=float(gg["det"].mean()), mean_prob=float(gg["prob"].mean()))
            jj = gg[gg["day"] & gg["jx_valid"].eq(1)]
            if len(jj): r.update(jaxa_det_rate=float(jj["jx_cm"].ge(2).mean()), jaxa_pixels=len(jj))
            rows.append(r)
    t = pd.DataFrame(rows); t.to_csv(a.out_prefix + "_detection.csv", index=False)
    lines += ["## Detection rate vs in-pixel cloud fraction", "", md_table(t), ""]
    # implied threshold: fraction at which detection reaches 50%
    for dn in ("day", "night"):
        tt = t[t.daynight == dn]
        lines.append(f"- {dn}: detection 50% crossing lies between bins " + ", ".join(f"{r.fbin}:{r.det_rate:.2f}" for r in tt.itertuples()))
    open(a.out_prefix + "_summary.md", "w").write("\n".join(lines)); print("\n".join(lines))


if __name__ == "__main__":
    main()
