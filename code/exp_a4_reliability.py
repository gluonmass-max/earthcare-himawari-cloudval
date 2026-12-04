#!/usr/bin/env python3
"""A4: Are the products' self-reported uncertainties honest?
 (1) NOAA CloudProbability reliability diagram vs ATLID cloud occurrence (bins of 0.1), Brier score, calibration error.
 (2) NOAA ZcError (ACHA CTH uncertainty) spread–skill: binned predicted error vs actual RMSE / |bias| of CTH - ATLID CTH.
 (3) NOAA CloudHgtQF and CloudMaskQualFlag classes vs actual error.
 (4) JAXA cloud-mask confidence (QA bits 4-3: 0 clear .. 3 cloudy) vs ATLID cloud occurrence (daytime).
Usage: exp_a4_reliability.py MATCHUP_DIR OUT_PREFIX [--start --end]
"""
import argparse, sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlib import load, cth_stats, md_table


def reliability(p, y, edges):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < edges[-1] else (p >= lo) & (p <= hi)
        if m.sum() == 0: continue
        rows.append(dict(bin_lo=lo, bin_hi=hi, n=int(m.sum()), mean_prob=float(p[m].mean()), obs_freq=float(y[m].mean())))
    t = pd.DataFrame(rows)
    t["gap"] = t["obs_freq"] - t["mean_prob"]
    return t


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("matchup_dir"); ap.add_argument("out_prefix"); ap.add_argument("--start"); ap.add_argument("--end")
    a = ap.parse_args()
    cols = ["atl_cloud", "ref_cth", "ec_class", "CloudMask_p", "CloudProbability_p", "CloudMaskQualFlag_p", "CldTopHght_p", "CloudHgtQF_p", "ZcError_p",
            "jx_cm_p", "jx_ret_p", "jx_valid_p", "jx_clth_p"]
    df = load(a.matchup_dir, cols, need=("CloudProbability_p", "ZcError_p"), start=a.start, end=a.end)
    y = df["atl_cloud"].eq(1).values.astype(float)
    lines = ["# A4: reliability of self-reported uncertainties", "", f"profiles {len(df)}, frames {df['frame'].nunique()}", ""]
    # (1) cloud probability
    edges = np.linspace(0, 1, 11); out = []
    for dn, m in (("all", np.ones(len(df), bool)), ("day", df["day"].values), ("night", ~df["day"].values)):
        p = df["CloudProbability_p"].values.astype(float); ok = m & np.isfinite(p) & (p >= 0) & (p <= 1)
        t = reliability(p[ok], y[ok], edges); t["daynight"] = dn; out.append(t)
        brier = float(((p[ok] - y[ok]) ** 2).mean()); clim = float(y[ok].mean()); bss = 1 - brier / (clim * (1 - clim))
        ece = float((t["n"] * t["gap"].abs()).sum() / t["n"].sum())
        lines += [f"## CloudProbability vs ATLID cloud ({dn}): n={ok.sum()}, Brier {brier:.4f}, BSS {bss:.3f}, expected calibration error {ece:.3f}", "",
                  md_table(t[["bin_lo", "bin_hi", "n", "mean_prob", "obs_freq", "gap"]]), ""]
    pd.concat(out).to_csv(a.out_prefix + "_cloudprob.csv", index=False)
    # (2) ZcError spread-skill
    c = df["atl_cloud"].eq(1) & df["CldTopHght_p"].notna() & df["ref_cth"].notna() & df["ZcError_p"].notna()
    s = df[c].copy(); s["err"] = (s["CldTopHght_p"] - s["ref_cth"]) / 1000.0
    z = s["ZcError_p"].astype(float); z = np.where(z > 100, z / 1000.0, z)   # m -> km if needed
    s["zc_km"] = z
    lines += [f"## ZcError units check: median {np.nanmedian(z):.3f}, p95 {np.nanpercentile(z, 95):.3f} (interpreted as km)", ""]
    s["zbin"] = pd.cut(s["zc_km"], [0, 0.25, 0.5, 1, 1.5, 2, 3, 5, 100], right=False)
    rows = []
    for dn, sub in (("all", s), ("day", s[s["day"]]), ("night", s[~s["day"]])):
        for k, g in sub.groupby("zbin", observed=True):
            st = cth_stats(g["err"]); st.update(daynight=dn, zbin=str(k), zc_mean=float(g["zc_km"].mean()), frac_within_1sigma=float((g["err"].abs() <= g["zc_km"]).mean()))
            rows.append(st)
    t = pd.DataFrame(rows); t.to_csv(a.out_prefix + "_zcerror.csv", index=False)
    lines += ["## ZcError spread-skill (CTH - ATLID CTH, km, ATLID-cloudy with retrieval)", "",
              md_table(t[["daynight", "zbin", "n", "zc_mean", "bias", "rmse", "rsd", "frac_within_1sigma"]]), ""]
    # (3) quality flags
    for col in ("CloudHgtQF_p", "CloudMaskQualFlag_p"):
        if col not in s: continue
        rows = []
        for k, g in s.groupby(col):
            st = cth_stats(g["err"]); st.update(flag=int(k)); rows.append(st)
        t = pd.DataFrame(rows); t.to_csv(f"{a.out_prefix}_{col}.csv", index=False)
        lines += [f"## CTH error by {col}", "", md_table(t[["flag", "n", "bias", "rmse", "rsd"]]), ""]
    # (4) JAXA confidence
    if "jx_cm_p" in df:
        d = df[df["day"] & df["jx_valid_p"].eq(1)]
        rows = []
        for k, g in d.groupby("jx_cm_p"):
            rows.append(dict(jx_conf=int(k), n=len(g), obs_cloud_freq=float(g["atl_cloud"].eq(1).mean())))
        t = pd.DataFrame(rows); t.to_csv(a.out_prefix + "_jaxa_conf.csv", index=False)
        lines += ["## JAXA cloud-mask confidence (0 clear .. 3 cloudy) vs ATLID cloud occurrence (daytime)", "", md_table(t), ""]
    open(a.out_prefix + "_summary.md", "w").write("\n".join(lines)); print("\n".join(lines))


if __name__ == "__main__":
    main()
