#!/usr/bin/env python3
"""Sect. 4.4: multilayer and overlapping clouds.

Reference multilayer column (ML): AC-TC synergy (ATLID + CPR, so lower layers under an attenuating upper layer are seen)
with >= 2 layers separated by a clear gap >= GAP km (base of the uppermost layer ac_top_base minus top of the lowest
layer ac_lowest_top). ML frequency and the NOAA overlap HSS were checked to be insensitive to the definition
(tops >= 1 km apart / clear gap 0.5, 1, 2 km: ML 27-37%, HSS 0.15-0.16; 2026-10-30). ATL_CTH uppermost class
(thin/thick, thick/thick, thin/thin) is reported alongside (lidar-only view).
Analyses:
  1. ML frequency by day/night and ATL_CTH uppermost class.
  2. Detection of overlap by the products: NOAA CloudType == 7 ("overlapping"; code inferred from the data, see
     OVERLAP below) and JAXA QA multilayer flag (daytime), against ML among columns that both ATLID and AHI call cloudy.
  3. Which layer the AHI CTH sits on in ML columns: 'upper' (>= upper top - TOL), 'lower' (<= lower top + TOL),
     'between'; by upper-layer type (thin vs thick over, from ATL_CTH) and day/night; JAXA alongside.
  4. CTH error vs the reference (ref_cth = ATL_TC uppermost top) in ML vs single-layer columns.
Usage: exp_44_multilayer.py MATCHUP_DIR OUT_PREFIX [--start --end] [--gap 1.0] [--tol 1.0]
"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlib import load, skill_ci, cth_stats, md_table, CLASS

OVERLAP = 7      # NOAA CloudType 7 = "multilayered ice" (thin ice over a lower opaque cloud); 5 = optically thick ice, 6 = thin
                 # ice (cirrus); Pavolonis & Calvert 2020, Enterprise Cloud Type/Phase ATBD v3.0, Table 30 — confirmed
                 # 2026-10-30


def fmt(s, k):
    return f"{s[k]:.3f} [{s[k + '_lo']:.3f}, {s[k + '_hi']:.3f}]"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("matchup_dir"); ap.add_argument("out_prefix")
    ap.add_argument("--start"); ap.add_argument("--end"); ap.add_argument("--gap", type=float, default=1.0)
    ap.add_argument("--tol", type=float, default=1.0); a = ap.parse_args()
    cols = ["atl_cloud", "ref_cth", "ec_class", "ac_cloud", "ac_nlayers", "ac_top", "ac_top_base", "ac_lowest_top", "CloudMask_p",
            "CloudType_p", "CldTopHght_p", "jx_cm_p", "jx_ret_p", "jx_multilayer_p", "jx_clth_p", "atl_top_class"]
    df = load(a.matchup_dir, cols, need=("CloudMask_p", "ac_nlayers"), start=a.start, end=a.end)
    df = df[df["ac_nlayers"].notna()].copy()
    df["ml"] = df["ac_nlayers"].ge(2) & ((df["ac_top_base"] - df["ac_lowest_top"]) / 1000.0 >= a.gap)
    df["cls"] = df["ec_class"].map(CLASS).fillna("other")
    df["dn"] = np.where(df["day"], "day", "night")
    lines = [f"# 4.4 Multilayer / overlap ({len(df):,} profiles with AC-TC, {df['frame'].nunique()} frames)", "",
             f"Reference ML = AC-TC >= 2 layers with a clear gap >= {a.gap} km; CTH layer tolerance {a.tol} km; NOAA overlap code {OVERLAP} (inferred).", ""]

    # 1. frequency
    cl = df[df["ac_cloud"].eq(1)]
    f1 = cl.groupby("dn")["ml"].agg(["mean", "size"]).rename(columns={"mean": "ml_frac", "size": "n_cloudy"})
    f2 = cl.groupby("cls")["ml"].agg(["mean", "size"]).rename(columns={"mean": "ml_frac", "size": "n"})
    lines += ["## 1. ML frequency among AC-TC cloudy columns", "", md_table(f1.reset_index()), "", "by ATL_CTH uppermost class:", "",
              md_table(f2.reset_index()), ""]

    # 2. overlap detection
    both = df[df["atl_cloud"].eq(1) & df["CloudMask_p"].ge(2) & df["CloudType_p"].ge(0)]
    rows = []
    for dn, g in [("all", both)] + list(both.groupby("dn")):
        s = skill_ci(g["ml"].values, g["CloudType_p"].eq(OVERLAP).values, g["frame"].values)
        rows.append(dict(product="NOAA type==overlap", daynight=dn, n=s["n"], ml_frac=float(g["ml"].mean()), POD=fmt(s, "POD"), FAR=fmt(s, "FAR"), HSS=fmt(s, "HSS")))
    for up_kind, kls, ice in (("thin upper (thin/thick, thin/thin)", ["thin/thick", "thin/thin"], False), ("thick upper (thick/thick)", ["thick/thick"], False),
                              ("thin ICE upper (ATLID top class ice; NOAA type-7 definition)", ["thin/thick", "thin/thin"], True)):
        g = both[both["cls"].isin(kls) & (both["atl_top_class"].eq(3) if ice else True)]
        if len(g) > 1000:
            s = skill_ci(g["ml"].values, g["CloudType_p"].eq(OVERLAP).values, g["frame"].values)
            rows.append(dict(product="NOAA type==overlap", daynight=up_kind, n=s["n"], ml_frac=float(g["ml"].mean()), POD=fmt(s, "POD"), FAR=fmt(s, "FAR"), HSS=fmt(s, "HSS")))
    jx = df[df["day"] & df["atl_cloud"].eq(1) & df["jx_ret_p"].ge(4) & df["jx_multilayer_p"].ge(0)]
    if len(jx) > 1000:
        s = skill_ci(jx["ml"].values, jx["jx_multilayer_p"].eq(1).values, jx["frame"].values)
        rows.append(dict(product="JAXA multilayer flag", daynight="day", n=s["n"], ml_frac=float(jx["ml"].mean()), POD=fmt(s, "POD"), FAR=fmt(s, "FAR"), HSS=fmt(s, "HSS")))
    t2 = pd.DataFrame(rows); t2.to_csv(a.out_prefix + "_overlap_detection.csv", index=False)
    lines += ["## 2. Overlap detection (columns cloudy in ATLID and AHI; 95% frame-bootstrap CI)", "", md_table(t2), ""]

    # 3. which layer does the AHI CTH sit on
    def layer_share(g, col):
        z = g[col] / 1000.0; u = g["ac_top"] / 1000.0; l = g["ac_lowest_top"] / 1000.0
        ok = z.notna()
        pos = np.where(z >= u - a.tol, "upper", np.where(z <= l + a.tol, "lower", "between"))
        s = pd.Series(pos[ok.values]).value_counts(normalize=True)
        return dict(n=int(ok.sum()), upper=s.get("upper", 0.0), between=s.get("between", 0.0), lower=s.get("lower", 0.0),
                    med_dz_upper_km=float((z - u)[ok].median()))
    mlc = df[df["ml"] & df["atl_cloud"].eq(1)]
    rows = []
    for key, g in [(("all", "all"), mlc)] + [((dn, c), gg) for (dn, c), gg in mlc.groupby(["dn", "cls"]) if len(gg) > 2000]:
        r = layer_share(g, "CldTopHght_p"); r.update(product="NOAA", daynight=key[0], cls=key[1]); rows.append(r)
    gj = mlc[mlc["day"] & mlc["jx_clth_p"].notna()]
    if len(gj) > 1000:
        r = layer_share(gj, "jx_clth_p"); r.update(product="JAXA", daynight="day", cls="all"); rows.append(r)
    t3 = pd.DataFrame(rows)[["product", "daynight", "cls", "n", "upper", "between", "lower", "med_dz_upper_km"]]
    t3.to_csv(a.out_prefix + "_cth_layer.csv", index=False)
    lines += [f"## 3. Where the AHI CTH lies in ML columns (upper: >= upper top - {a.tol} km; lower: <= lower top + {a.tol} km)", "", md_table(t3), ""]

    # 4. CTH error ML vs single layer
    rows = []
    for dn, g in [("all", df)] + list(df.groupby("dn")):
        for name, m in (("multilayer", g["ml"]), ("single layer", g["ac_nlayers"].eq(1))):
            gg = g[m & g["atl_cloud"].eq(1) & g["CldTopHght_p"].notna() & g["ref_cth"].notna()]
            st = cth_stats((gg["CldTopHght_p"] - gg["ref_cth"]) / 1000.0); st.update(daynight=dn, columns=name); rows.append(st)
    t4 = pd.DataFrame(rows); t4.to_csv(a.out_prefix + "_cth_error.csv", index=False)
    lines += ["## 4. NOAA CTH minus reference (ATL_TC uppermost top), km", "", md_table(t4), ""]
    open(a.out_prefix + "_summary.md", "w").write("\n".join(lines)); print("\n".join(lines))


if __name__ == "__main__":
    main()
