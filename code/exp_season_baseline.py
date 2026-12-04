#!/usr/bin/env python3
"""Separate processing-baseline effects from the seasonal cycle (ATL_CTH baselines BA → BB → BC → BD).

No frame exists in two baselines, so two designs are used:
  A. Switch windows: ±W days around each baseline switch (2025-10-01 BA→BB, 2025-11-18 BB→BC, 2026-08-04 BC→BD),
     same season on both sides; differences = baseline (+ at most W days of seasonal drift).
  B. Same-month pairs across years: Aug/Sep 2025 (BA) vs Aug/Sep 2026 (BD); Oct 2025 (BB, Himawari-8 after 10-12) vs
     Oct 2026 (BD, Himawari-9) — the latter also isolates the satellite swap (restricted to H9 days in Oct 2025 as well).
Scores: NOAA mask POD/FAR/HSS vs ATL_TC, CTH bias/RMSE vs ATL_TC top; reference cloud fraction and ATL_CTH
'no cloud'-but-TC-cloudy share (a baseline-dependent reference property) are reported so that reference changes are
visible separately from product changes. Frame-bootstrap CIs.
Usage: exp_season_baseline.py MATCHUP_DIR OUT_PREFIX [--window 20]
"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlib import load, skill_ci, cth_stats, md_table

SWITCHES = [("BA→BB", "2025-10-01"), ("BB→BC", "2025-11-18"), ("BC→BD", "2026-08-04")]
PAIRS = [("Aug", "2025-08-01", "2025-09-01", "2026-08-01", "2026-09-01"), ("Sep", "2025-09-01", "2025-10-01", "2026-09-01", "2026-10-01"),
         ("Oct", "2025-10-01", "2025-11-01", "2026-10-01", "2026-11-01")]


def fmt(s, k):
    return f"{s[k]:.3f} [{s[k + '_lo']:.3f}, {s[k + '_hi']:.3f}]"


def block(g, label):
    m = g["CloudMask_p"].ge(0)
    s = skill_ci(g.loc[m, "atl_cloud"].eq(1).values, g.loc[m, "CloudMask_p"].ge(2).values, g.loc[m, "frame"].values)
    c = g["atl_cloud"].eq(1) & g["CldTopHght_p"].notna() & g["ref_cth"].notna()
    ct = cth_stats((g.loc[c, "CldTopHght_p"] - g.loc[c, "ref_cth"]) / 1000.0)
    return dict(window=label, baselines=",".join(sorted(g["baseline"].unique())), sat=",".join(str(int(x)) for x in sorted(g["sat"].unique())),
                frames=g["frame"].nunique(), n=int(m.sum()), ref_cloud_frac=float(g["atl_cloud"].mean()),
                cth_nocloud_but_tc=float((g["atl_cloud"].eq(1) & g["ec_class"].eq(0)).mean()),
                POD=fmt(s, "POD"), FAR=fmt(s, "FAR"), HSS=fmt(s, "HSS"), cth_bias=ct["bias"], cth_rmse=ct["rmse"], cth_n=ct["n"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("matchup_dir"); ap.add_argument("out_prefix"); ap.add_argument("--window", type=int, default=20)
    a = ap.parse_args()
    df = load(a.matchup_dir, ["atl_cloud", "ref_cth", "ec_class", "CloudMask_p", "CldTopHght_p", "ahi_sat"], need=("CloudMask_p",))
    df["date"] = df["t_utc"].dt.normalize()
    lines = [f"# Baseline vs season ({len(df):,} profiles)", "", "Scores: NOAA mask vs ATL_TC; CTH vs ATL_TC uppermost top; 95% frame-bootstrap CI.", ""]
    rows = []
    for name, d in SWITCHES:
        d = pd.Timestamp(d); W = pd.Timedelta(days=a.window)
        rows.append(block(df[(df["date"] >= d - W) & (df["date"] < d)], f"{name} before ({a.window} d)"))
        rows.append(block(df[(df["date"] >= d) & (df["date"] < d + W)], f"{name} after ({a.window} d)"))
    t = pd.DataFrame(rows); t.to_csv(a.out_prefix + "_switch_windows.csv", index=False)
    lines += [f"## A. ±{a.window}-day windows around each baseline switch", "", md_table(t), ""]
    rows = []
    for mon, s0, e0, s1, e1 in PAIRS:
        g0 = df[(df["t_utc"] >= s0) & (df["t_utc"] < e0)]; g1 = df[(df["t_utc"] >= s1) & (df["t_utc"] < e1)]
        rows.append(block(g0, f"{mon} 2025")); rows.append(block(g1, f"{mon} 2026"))
        if mon == "Oct":
            rows.append(block(g0[g0["sat"].eq(9)], "Oct 2025, H9 days only")); rows.append(block(g0[g0["sat"].eq(8)], "Oct 2025, H8 days only"))
    t = pd.DataFrame(rows); t.to_csv(a.out_prefix + "_same_month_pairs.csv", index=False)
    lines += ["## B. Same calendar month, different year / baseline", "", md_table(t), ""]
    # monthly series with baseline and satellite labels (for the stability figure)
    rows = [block(g, m) for m, g in df.groupby("month")]
    t = pd.DataFrame(rows).rename(columns={"window": "month"}); t.to_csv(a.out_prefix + "_monthly.csv", index=False)
    lines += ["## C. Monthly series (baseline / satellite labelled)", "", md_table(t), ""]
    open(a.out_prefix + "_summary.md", "w").write("\n".join(lines)); print("\n".join(lines))


if __name__ == "__main__":
    main()
