#!/usr/bin/env python3
"""Sect. 4.5: cloud-top phase.

Reference: phase of the uppermost ATL_TC cloud bin (atl_top_class: 1 warm liquid, 2 supercooled liquid, 3 ice).
Products: NOAA CloudPhase_p (0 clear, 1 water, 2 supercooled, 3 mixed, 4 ice; 5 unknown) at the parallax pixel;
JAXA QA phase (jx_phase_p: 1 liquid, 2 mixed/uncertain, 3 ice; daytime, successful retrievals).
Analyses (columns cloudy in ATLID and in the product):
  1. confusion matrix (counts and row shares), all / day / night, and the single-layer subset (AC-TC one layer);
  2. ice vs liquid as a binary score (mixed excluded and reported as its own share), frame-bootstrap CI;
  3. supercooled detection among liquid-topped columns (reference 1/2 vs NOAA 1/2);
  4. ice fraction vs AHI cloud-top temperature (5-K bins) for the reference, NOAA and JAXA, and the temperature where
     the ice fraction crosses 0.5 (glaciation temperature). NOTE: binned by the product's own CTT; an ERA5 temperature
     at the ATLID top replaces it once ERA5 is complete.
Usage: exp_45_phase.py MATCHUP_DIR OUT_PREFIX [--start --end]
"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlib import load, skill_ci, md_table

REF = {1: "liquid", 2: "supercooled", 3: "ice"}
NOAA = {1: "water", 2: "supercooled", 3: "mixed", 4: "ice", 5: "unknown"}
JAXA = {1: "liquid", 2: "mixed", 3: "ice"}


def fmt(s, k):
    return f"{s[k]:.3f} [{s[k + '_lo']:.3f}, {s[k + '_hi']:.3f}]"


def crossing(t, f, level=0.5):
    """Temperature where the (decreasing-with-T) ice fraction first drops below `level`, scanning from the cold end
    (the warm end can rise again: thin cirrus over warm low cloud is binned at the low cloud's AHI temperature)."""
    t, f = np.asarray(t, float), np.asarray(f, float); ok = np.isfinite(f); t, f = t[ok], f[ok]
    for i in range(1, len(t)):
        if (f[i] - level) * (f[i - 1] - level) <= 0 and f[i] != f[i - 1]:
            return float(t[i - 1] + (level - f[i - 1]) * (t[i] - t[i - 1]) / (f[i] - f[i - 1]))
    return np.nan


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("matchup_dir"); ap.add_argument("out_prefix")
    ap.add_argument("--start"); ap.add_argument("--end"); a = ap.parse_args()
    cols = ["atl_cloud", "atl_top_class", "ac_nlayers", "CloudMask_p", "CloudPhase_p", "CldTopTemp_p", "jx_phase_p", "jx_ret_p"]
    df = load(a.matchup_dir, cols, need=("CloudPhase_p",), start=a.start, end=a.end)
    df = df[df["atl_cloud"].eq(1) & df["atl_top_class"].isin([1, 2, 3])].copy()
    df["ref"] = df["atl_top_class"].astype(int); df["dn"] = np.where(df["day"], "day", "night")
    noaa = df[df["CloudPhase_p"].isin([1, 2, 3, 4])].copy(); noaa["ph"] = noaa["CloudPhase_p"].astype(int)
    lines = [f"# 4.5 Cloud-top phase ({len(noaa):,} profiles cloudy in ATLID with a NOAA phase, {noaa['frame'].nunique()} frames)", "",
             f"reference shares: {noaa['ref'].map(REF).value_counts(normalize=True).round(3).to_dict()}", ""]

    # 1. confusion matrices
    for name, sub in (("all", noaa), ("day", noaa[noaa["day"]]), ("night", noaa[~noaa["day"]]), ("single layer (AC-TC)", noaa[noaa["ac_nlayers"].eq(1)])):
        ct = pd.crosstab(sub["ref"].map(REF), sub["ph"].map(NOAA))
        sh = ct.div(ct.sum(1), axis=0)
        lines += [f"## 1. Confusion, {name} (rows: ATLID reference; row shares; n = {len(sub):,})", "", sh.round(3).to_string(), ""]
        if name == "all": ct.to_csv(a.out_prefix + "_confusion_all.csv")

    # 2. ice vs liquid
    rows = []
    for name, sub in (("all", noaa), ("day", noaa[noaa["day"]]), ("night", noaa[~noaa["day"]]), ("single layer", noaa[noaa["ac_nlayers"].eq(1)])):
        b = sub[sub["ph"] != 3]
        s = skill_ci(b["ref"].eq(3).values, b["ph"].eq(4).values, b["frame"].values)
        rows.append(dict(product="NOAA", subset=name, n=s["n"], mixed_share=float(sub["ph"].eq(3).mean()), acc=s["acc"],
                         POD_ice=fmt(s, "POD"), FAR_ice=fmt(s, "FAR"), HSS=fmt(s, "HSS")))
    jx = df[df["day"] & df["jx_ret_p"].ge(4) & df["jx_phase_p"].isin([1, 2, 3])]
    if len(jx) > 1000:
        b = jx[jx["jx_phase_p"] != 2]
        s = skill_ci(b["ref"].eq(3).values, b["jx_phase_p"].eq(3).values, b["frame"].values)
        rows.append(dict(product="JAXA", subset="day", n=s["n"], mixed_share=float(jx["jx_phase_p"].eq(2).mean()), acc=s["acc"],
                         POD_ice=fmt(s, "POD"), FAR_ice=fmt(s, "FAR"), HSS=fmt(s, "HSS")))
    t2 = pd.DataFrame(rows); t2.to_csv(a.out_prefix + "_ice_liquid.csv", index=False)
    lines += ["## 2. Ice vs liquid (product 'mixed' excluded; its share listed)", "", md_table(t2), ""]

    # 3. supercooled
    rows = []
    liq = noaa[noaa["ref"].isin([1, 2]) & noaa["ph"].isin([1, 2])]
    for name, sub in (("all", liq), ("day", liq[liq["day"]]), ("night", liq[~liq["day"]])):
        s = skill_ci(sub["ref"].eq(2).values, sub["ph"].eq(2).values, sub["frame"].values)
        rows.append(dict(subset=name, n=s["n"], ref_sc_share=float(sub["ref"].eq(2).mean()), POD=fmt(s, "POD"), FAR=fmt(s, "FAR"), HSS=fmt(s, "HSS")))
    t3 = pd.DataFrame(rows); t3.to_csv(a.out_prefix + "_supercooled.csv", index=False)
    lines += ["## 3. Supercooled liquid among liquid-topped columns (reference and NOAA both liquid)", "", md_table(t3), ""]

    # 4. ice fraction vs CTT
    bins = np.arange(200, 306, 5)
    noaa["tb"] = pd.cut(noaa["CldTopTemp_p"], bins); mid = (bins[:-1] + bins[1:]) / 2
    rows, cross = [], []
    for dn, sub in [("all", noaa)] + list(noaa.groupby("dn")):
        g = sub.groupby("tb", observed=False)
        t = pd.DataFrame({"T_mid": mid, "n": g.size().values, "ref_ice": g["ref"].apply(lambda s: (s == 3).mean()).values,
                          "noaa_ice": g["ph"].apply(lambda s: (s == 4).mean()).values,
                          "noaa_mixed": g["ph"].apply(lambda s: (s == 3).mean()).values,
                          "ref_supercooled": g["ref"].apply(lambda s: (s == 2).mean()).values})
        t = t[t["n"] >= 200]; t["daynight"] = dn; rows.append(t)
        cross.append(dict(daynight=dn, T50_reference=crossing(t["T_mid"], t["ref_ice"]), T50_NOAA=crossing(t["T_mid"], t["noaa_ice"])))
    if len(jx) > 1000:
        j = jx.copy(); j["tb"] = pd.cut(j["CldTopTemp_p"], bins); g = j.groupby("tb", observed=False)
        tj = pd.DataFrame({"T_mid": mid, "n": g.size().values, "jaxa_ice": g["jx_phase_p"].apply(lambda s: (s == 3).mean()).values,
                           "ref_ice": g["ref"].apply(lambda s: (s == 3).mean()).values})
        tj = tj[tj["n"] >= 200]
        cross.append(dict(daynight="day (JAXA columns)", T50_reference=crossing(tj["T_mid"], tj["ref_ice"]), T50_JAXA=crossing(tj["T_mid"], tj["jaxa_ice"])))
    T = pd.concat(rows); T.to_csv(a.out_prefix + "_ice_vs_ctt.csv", index=False)
    lines += ["## 4. Ice fraction vs AHI cloud-top temperature (all; 5-K bins, n >= 200)", "",
              md_table(T[T["daynight"] == "all"].drop(columns="daynight")), "",
              "Glaciation temperature (first 0.5 crossing of the ice fraction from the cold end), K:", "", md_table(pd.DataFrame(cross)), ""]
    open(a.out_prefix + "_summary.md", "w").write("\n".join(lines)); print("\n".join(lines))


if __name__ == "__main__":
    main()
