#!/usr/bin/env python3
"""Full-period stratified statistics of the matchup library (NOAA enterprise + JAXA P-Tree vs EarthCARE ATLID).

Strata: month, baseline, satellite (H8/H9), day/night, season, uppermost cloud class, VZA bin.
Metrics: cloud-mask POD/FAR/HSS (AHI cloudy = CloudMask>=2 vs ATLID cloud); CTH bias/median/RMSE (AHI - ATLID, km).
Headline numbers get frame-bootstrap 95% CIs. Variant p (parallax-corrected pixel) throughout.
Usage: stats_full.py MATCHUP_DIR OUT_PREFIX [--start 2025-06-01 --end 2026-06-01] [--maxdt 300] [--nboot 200]
"""
import argparse, sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlib import load, skill, cth_stats, boot, fmt_ci, md_table, CLASS

SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def mask_metrics(d, col="CloudMask_p"):
    m = d[col].ge(0); return skill(d.loc[m, "atl_cloud"].eq(1).values, d.loc[m, col].ge(2).values)


def cth_metrics(d, col="CldTopHght_p"):
    m = d["atl_cloud"].eq(1) & d[col].notna() & d["ref_cth"].notna()
    return cth_stats((d.loc[m, col] - d.loc[m, "ref_cth"]) / 1000.0)


def by_strata(df, strat, prefix_jx=False):
    rows = []
    for key, g in df.groupby(strat, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        r = {s: k for s, k in zip(strat, key)}; r["n_profiles"] = len(g); r["frames"] = g["frame"].nunique()
        mk = mask_metrics(g); ct = cth_metrics(g)
        r.update({f"mask_{k}": v for k, v in mk.items() if k in ("n", "POD", "FAR", "HSS")}); r.update({f"cth_{k}": v for k, v in ct.items()})
        if prefix_jx and "jx_cm_p" in g:
            gd = g[g["day"] & g["jx_valid_p"].eq(1)]
            if len(gd):
                mj = skill(gd["atl_cloud"].eq(1).values, gd["jx_cm_p"].ge(2).values)
                mm = gd["atl_cloud"].eq(1) & gd["jx_clth_p"].notna() & gd["ref_cth"].notna()
                cj = cth_stats((gd.loc[mm, "jx_clth_p"] - gd.loc[mm, "ref_cth"]) / 1000.0)
                r.update({f"jx_mask_{k}": v for k, v in mj.items() if k in ("n", "POD", "FAR", "HSS")}); r.update({f"jx_cth_{k}": v for k, v in cj.items()})
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("matchup_dir"); ap.add_argument("out_prefix")
    ap.add_argument("--start"); ap.add_argument("--end"); ap.add_argument("--maxdt", type=float, default=300.0); ap.add_argument("--nboot", type=int, default=200)
    a = ap.parse_args()
    cols = ["atl_cloud", "ref_cth", "ec_class", "CloudMask_p", "CldTopHght_p", "CloudMask_0", "CldTopHght_0", "ahi_sat",
            "jx_cm_p", "jx_clth_p", "jx_valid_p"]
    df = load(a.matchup_dir, cols, need=("CloudMask_p",), maxdt=a.maxdt, start=a.start, end=a.end)
    df["season"] = df["t_utc"].dt.month.map(SEASON); df["daynight"] = np.where(df["day"], "day", "night")
    df["cls"] = df["ec_class"].map(CLASS).fillna("other"); df["vza_bin"] = pd.cut(df["vza"], [0, 30, 40, 50, 60, 70, 90], right=False)
    df["sat"] = df["ahi_sat"].fillna(9).astype(int)
    lines = [f"# Full-period statistics ({a.start or 'all'} → {a.end or 'all'}, |dt| <= {a.maxdt:.0f} s, variant p)", "",
             f"frames {df['frame'].nunique()}, profiles {len(df)}, day {int(df['day'].sum())}, night {int((~df['day']).sum())}",
             f"months: {df['month'].nunique()} ({df['month'].min()}..{df['month'].max()}); baselines {df.groupby('baseline').size().to_dict()}; "
             f"satellite {df.groupby('sat').size().to_dict()}", ""]
    # headline with CIs
    def head(d):
        r = {}; mk = mask_metrics(d); ct = cth_metrics(d)
        r.update(POD=mk["POD"], FAR=mk["FAR"], HSS=mk["HSS"], cth_bias=ct["bias"], cth_rmse=ct["rmse"], cth_median=ct["median"]); return r
    lines += ["## Headline (frame-bootstrap 95% CI)", ""]
    for dn, sub in (("all", df), ("day", df[df["day"]]), ("night", df[~df["day"]])):
        b = boot(sub, head, n=a.nboot)
        lines.append(f"- **{dn}** (n={len(sub)}): POD {fmt_ci(b['POD'])}, FAR {fmt_ci(b['FAR'])}, HSS {fmt_ci(b['HSS'])}; "
                     f"CTH bias {fmt_ci(b['cth_bias'], 2)} km, RMSE {fmt_ci(b['cth_rmse'], 2)} km, median {fmt_ci(b['cth_median'], 2)} km")
    lines.append("")
    tables = {}
    for name, strat in (("month", ["month"]), ("baseline", ["baseline"]), ("sat", ["sat"]), ("daynight", ["daynight"]), ("season", ["season", "daynight"]),
                        ("class", ["cls", "daynight"]), ("vza", ["vza_bin", "daynight"]), ("month_sat", ["month", "sat"])):
        t = by_strata(df, strat, prefix_jx=True); t.to_csv(f"{a.out_prefix}_by_{name}.csv", index=False); tables[name] = t
        show = [c for c in t.columns if c in strat or c in ("n_profiles", "frames", "mask_POD", "mask_FAR", "mask_HSS", "cth_n", "cth_bias", "cth_rmse", "jx_mask_POD", "jx_mask_FAR", "jx_mask_HSS", "jx_cth_bias", "jx_cth_rmse")]
        lines += [f"## By {name}", "", md_table(t[show]), ""]
    # class x sat x daynight compact table (continuity check across the H8 period)
    open(a.out_prefix + "_summary.md", "w").write("\n".join(lines)); print("\n".join(lines))


if __name__ == "__main__":
    main()
