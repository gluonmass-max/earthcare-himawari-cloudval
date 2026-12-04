#!/usr/bin/env python3
"""A1: three-tier reference ATLID (active) -> MSI (passive, 500 m, same platform, same time) -> AHI (passive, 2 km, GEO).
For profiles that have MSI columns (match_ec_msi.py):
 - detection: POD/FAR/HSS of MSI vs ATLID, AHI vs ATLID, AHI vs MSI; decomposition of AHI misses and false alarms into
   "shared with MSI" (passive-imager inherent) and "AHI only" (GEO geometry / resolution / time).
 - CTH: MSI CTH, AHI CTH vs ATLID CTH and AHI vs MSI, by cloud class and day/night (bias ladder).
 - JAXA included for daytime.
Usage: exp_a1_threetier.py MATCHUP_DIR OUT_PREFIX [--start --end] [--nboot 200]
"""
import argparse, sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlib import load, skill, cth_stats, boot, fmt_ci, md_table, CLASS


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("matchup_dir"); ap.add_argument("out_prefix"); ap.add_argument("--start"); ap.add_argument("--end")
    ap.add_argument("--nboot", type=int, default=200)
    a = ap.parse_args()
    cols = ["atl_cloud", "ref_cth", "ec_class", "CloudMask_p", "CldTopHght_p", "msi_cm", "msi_q", "msi_dist_km", "msi_cth", "msi_cf", "msi_cth_q",
            "jx_cm_p", "jx_clth_p", "jx_valid_p"]
    df = load(a.matchup_dir, cols, need=("msi_cm", "CloudMask_p"), start=a.start, end=a.end)
    df = df[df["msi_cm"].ge(0) & df["CloudMask_p"].ge(0) & df["msi_dist_km"].le(1.0)].copy()
    df["atl"] = df["atl_cloud"].eq(1); df["msi"] = df["msi_cm"].ge(2); df["ahi"] = df["CloudMask_p"].ge(2); df["cls"] = df["ec_class"].map(CLASS).fillna("other")
    lines = ["# A1: three-tier reference (ATLID -> MSI -> AHI)", "", f"profiles {len(df)}, frames {df['frame'].nunique()}, day {int(df['day'].sum())}, night {int((~df['day']).sum())}", ""]

    def det(d):
        r = {}
        for name, obs, fc in (("MSI_vs_ATLID", d["atl"], d["msi"]), ("AHI_vs_ATLID", d["atl"], d["ahi"]), ("AHI_vs_MSI", d["msi"], d["ahi"])):
            s = skill(obs.values, fc.values); r.update({f"{name}_POD": s["POD"], f"{name}_FAR": s["FAR"], f"{name}_HSS": s["HSS"]})
        miss = d["atl"] & ~d["ahi"]; fa = ~d["atl"] & d["ahi"]
        r["miss_rate"] = float(miss.mean()); r["miss_shared_with_MSI"] = float((miss & ~d["msi"]).sum() / max(miss.sum(), 1))
        r["fa_rate"] = float(fa.mean()); r["fa_shared_with_MSI"] = float((fa & d["msi"]).sum() / max(fa.sum(), 1))
        return r
    rows = []
    for dn, sub in (("all", df), ("day", df[df["day"]]), ("night", df[~df["day"]])):
        if len(sub) < 1000: continue
        b = boot(sub, det, n=a.nboot); r = dict(daynight=dn, n=len(sub)); r.update({k: v[0] for k, v in b.items()}); r.update({k + "_lo": v[1] for k, v in b.items()}); r.update({k + "_hi": v[2] for k, v in b.items()}); rows.append(r)
        lines += [f"## Detection, {dn} (n={len(sub)})", "",
                  f"- MSI vs ATLID: POD {fmt_ci(b['MSI_vs_ATLID_POD'])}, FAR {fmt_ci(b['MSI_vs_ATLID_FAR'])}, HSS {fmt_ci(b['MSI_vs_ATLID_HSS'])}",
                  f"- AHI vs ATLID: POD {fmt_ci(b['AHI_vs_ATLID_POD'])}, FAR {fmt_ci(b['AHI_vs_ATLID_FAR'])}, HSS {fmt_ci(b['AHI_vs_ATLID_HSS'])}",
                  f"- AHI vs MSI:   POD {fmt_ci(b['AHI_vs_MSI_POD'])}, FAR {fmt_ci(b['AHI_vs_MSI_FAR'])}, HSS {fmt_ci(b['AHI_vs_MSI_HSS'])}",
                  f"- AHI misses: {b['miss_rate'][0]:.3f} of profiles; of these, MSI also missed {fmt_ci(b['miss_shared_with_MSI'])} (passive-inherent), the rest AHI-only",
                  f"- AHI false alarms: {b['fa_rate'][0]:.3f} of profiles; of these, MSI also cloudy {fmt_ci(b['fa_shared_with_MSI'])}", ""]
    pd.DataFrame(rows).to_csv(a.out_prefix + "_detection.csv", index=False)
    # by class
    rows = []
    for (dn, k), g in df.assign(daynight=np.where(df["day"], "day", "night")).groupby(["daynight", "cls"]):
        if len(g) < 300: continue
        r = det(g); r.update(daynight=dn, cls=k, n=len(g)); rows.append(r)
    t = pd.DataFrame(rows); t.to_csv(a.out_prefix + "_detection_by_class.csv", index=False)
    if len(t):
        lines += ["## Detection by uppermost class", "", md_table(t[["daynight", "cls", "n", "MSI_vs_ATLID_POD", "AHI_vs_ATLID_POD", "AHI_vs_MSI_POD", "miss_shared_with_MSI", "fa_shared_with_MSI"]]), ""]
    # CTH ladder
    if "msi_cth" in df:
        c = df[df["atl"] & df["ref_cth"].notna()].copy()
        c["d_msi"] = (c["msi_cth"] - c["ref_cth"]) / 1000.0; c["d_ahi"] = (c["CldTopHght_p"] - c["ref_cth"]) / 1000.0; c["d_ahi_msi"] = (c["CldTopHght_p"] - c["msi_cth"]) / 1000.0
        rows = []
        for dn, sub in (("all", c), ("day", c[c["day"]]), ("night", c[~c["day"]])):
            both = sub[sub["d_msi"].notna() & sub["d_ahi"].notna()]
            for k, g in [("all", both)] + list(both.groupby("cls")):
                if len(g) < 300: continue
                r = dict(daynight=dn, cls=k, n=len(g)); r.update({"msi_" + kk: v for kk, v in cth_stats(g["d_msi"]).items() if kk in ("bias", "rmse", "median")})
                r.update({"ahi_" + kk: v for kk, v in cth_stats(g["d_ahi"]).items() if kk in ("bias", "rmse", "median")}); r.update({"ahi_vs_msi_" + kk: v for kk, v in cth_stats(g["d_ahi_msi"]).items() if kk in ("bias", "rmse", "median")})
                r["msi_avail"] = float(sub["d_msi"].notna().mean()); r["ahi_avail"] = float(sub["d_ahi"].notna().mean()); rows.append(r)
        t = pd.DataFrame(rows); t.to_csv(a.out_prefix + "_cth.csv", index=False)
        lines += ["## CTH ladder (km): MSI - ATLID, AHI - ATLID, AHI - MSI (same profiles, both retrievals available)", "",
                  md_table(t[["daynight", "cls", "n", "msi_bias", "msi_rmse", "ahi_bias", "ahi_rmse", "ahi_vs_msi_bias", "ahi_vs_msi_rmse"]], 2), ""]
    open(a.out_prefix + "_summary.md", "w").write("\n".join(lines)); print("\n".join(lines))


if __name__ == "__main__":
    main()
