#!/usr/bin/env python3
"""Basic statistics over per-frame matchup parquets (match_ec_ahi.py [+ match_ec_ptree.py]).
Writes a markdown summary and CSV tables: sample sizes, cloud-mask contingency and skill (POD/FAR/HSS) per pixel variant,
day/night, and CTH bias/RMSE per variant and per uppermost-cloud class; |dt| distribution; baseline counts.
Usage: stats_basic.py MATCHUP_DIR OUT_PREFIX [--month YYYYMM] [--maxdt 300] [--qc]
"""
import argparse, glob, os, re
import numpy as np, pandas as pd
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlib import dedupe_overlap, add_ref_cth

CLASS = {0: "no cloud", 1: "thick", 2: "thin", 3: "thin/thick", 4: "thick/thick", 5: "thin/thin", 6: "cloud-influenced"}


def skill(obs, fc):
    """obs, fc boolean arrays -> dict POD, FAR, HSS, n, hits..."""
    a = int((obs & fc).sum()); b = int((~obs & fc).sum()); c = int((obs & ~fc).sum()); d = int((~obs & ~fc).sum()); n = a + b + c + d
    pod = a / (a + c) if a + c else np.nan; far = b / (a + b) if a + b else np.nan
    exp = ((a + c) * (a + b) + (d + c) * (d + b)) / n if n else np.nan
    hss = (a + d - exp) / (n - exp) if n and n != exp else np.nan
    return dict(n=n, hits=a, false=b, miss=c, corrneg=d, POD=pod, FAR=far, HSS=hss, acc=(a + d) / n if n else np.nan)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("matchup_dir"); ap.add_argument("out_prefix")
    ap.add_argument("--month", default=""); ap.add_argument("--maxdt", type=float, default=300.0); ap.add_argument("--qc", action="store_true")
    a = ap.parse_args()
    dfs = []
    for f in sorted(glob.glob(os.path.join(a.matchup_dir, "match_*.parquet"))):
        d = pd.read_parquet(f)
        if a.month and f"{d['t_utc'].iloc[0]:%Y%m}" != a.month: continue
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    df = dedupe_overlap(df)                                # consecutive frames overlap by ~200 profiles
    df = add_ref_cth(df)                                   # reference CTH (ATL_TC uppermost top unless RS4_CTH_REF=cth)
    n_all = len(df)
    df = df[df["dt_s"].abs() <= a.maxdt]
    df["day"] = df["sza"] < 85
    df["ref_cloud"] = df["ac_cloud"].eq(1) if "ac_cloud" in df else df["atl_cloud"].eq(1)
    lines = [f"# Basic matchup statistics ({a.month or 'all'})", "",
             f"frames {df['frame'].nunique()}, profiles {len(df)} (of {n_all} before |dt|<={a.maxdt:.0f}s), day {int(df['day'].sum())}, night {int((~df['day']).sum())}",
             f"baselines: {df.groupby('baseline').size().to_dict()}",
             f"|dt| quantiles 50/90/max: {df['dt_s'].abs().quantile(0.5):.0f}/{df['dt_s'].abs().quantile(0.9):.0f}/{df['dt_s'].abs().max():.0f} s",
             f"ATLID cloud fraction {df['atl_cloud'].mean():.3f}; AC-TC hydrometeor fraction {df['ac_cloud'].mean():.3f}" if "ac_cloud" in df else "",
             f"uppermost class shares: " + ", ".join(f"{CLASS.get(k,k)} {v:.3f}" for k, v in df['ec_class'].value_counts(normalize=True).sort_index().items()), ""]
    # mask skill
    rows = []
    for tag in ("0", "p", "q"):
        col = f"CloudMask_{tag}"
        if col not in df: continue
        for dn, sub in (("all", df), ("day", df[df["day"]]), ("night", df[~df["day"]])):
            m = sub[col].ge(0)
            if a.qc: m &= sub[f"CloudMaskQualFlag_{tag}"].ge(0)
            s = sub[m]
            # AC-TC is missing for some frames (not in the ESA catalogue): score it only where it exists, never as "clear"
            s_ac = s[s["ac_cloud"].notna()] if "ac_cloud" in s else s
            for refname, ss, ref in (("ATLID", s, s["atl_cloud"].eq(1)), ("AC-TC", s_ac, s_ac["ref_cloud"])):
                for thr, fc in (("cloudy+probcloudy", ss[col].ge(2)), ("cloudy only", ss[col].eq(3))):
                    r = skill(ref.values, fc.values); r.update(variant=tag, daynight=dn, reference=refname, ahi_cloud=thr); rows.append(r)
    sk = pd.DataFrame(rows); sk.to_csv(a.out_prefix + "_mask_skill.csv", index=False)
    lines += ["## Cloud-mask skill (AHI cloudy = CloudMask>=2 unless noted)", "",
              sk[(sk.ahi_cloud == "cloudy+probcloudy")].pivot_table(index=["reference", "daynight"], columns="variant", values=["POD", "FAR", "HSS", "n"]).round(3).to_string(), ""]
    # CTH
    rows = []
    for tag in ("0", "p", "q"):
        col = f"CldTopHght_{tag}"
        if col not in df: continue
        m = df["atl_cloud"].eq(1) & df[col].notna() & df["ref_cth"].notna()
        if a.qc: m &= df[f"CloudHgtQF_{tag}"].le(1)
        s = df[m]; d = (s[col] - s["ref_cth"]) / 1000.0
        for dn, sel in (("all", np.ones(len(s), bool)), ("day", s["day"].values), ("night", ~s["day"].values)):
            dd = d[sel]
            rows.append(dict(variant=tag, daynight=dn, cls="all", n=int(sel.sum()), bias=dd.mean(), median=dd.median(), mae=dd.abs().mean(), rmse=np.sqrt((dd ** 2).mean()),
                             rsd=1.4826 * (dd - dd.median()).abs().median(), r=np.corrcoef(s.loc[sel, col], s.loc[sel, "ref_cth"])[0, 1] if sel.sum() > 2 else np.nan))
        for k, g in s.groupby("ec_class"):
            dd = (g[col] - g["ref_cth"]) / 1000.0
            rows.append(dict(variant=tag, daynight="all", cls=CLASS.get(int(k), k), n=len(g), bias=dd.mean(), median=dd.median(), mae=dd.abs().mean(), rmse=np.sqrt((dd ** 2).mean()),
                             rsd=1.4826 * (dd - dd.median()).abs().median(), r=np.nan))
    ct = pd.DataFrame(rows); ct.to_csv(a.out_prefix + "_cth.csv", index=False)
    lines += ["## CTH: AHI CldTopHght minus ATLID CTH (km), ATLID-cloudy profiles with AHI retrieval", "",
              ct[ct.cls == "all"].set_index(["variant", "daynight"]).round(2).to_string(), "",
              "### by uppermost cloud class (variant p)", "", ct[(ct.variant == "p") & (ct.cls != "all")].set_index("cls")[["n", "bias", "median", "mae", "rmse", "rsd"]].round(2).to_string(), ""]
    # AHI retrieval availability for ATLID-cloudy profiles
    m = df["atl_cloud"].eq(1)
    lines += ["## AHI retrieval availability among ATLID-cloudy profiles",
              f"CTH available (variant p): {df.loc[m, 'CldTopHght_p'].notna().mean():.3f}; AHI cloudy (>=2): {df.loc[m, 'CloudMask_p'].ge(2).mean():.3f}", ""]
    # P-Tree if present
    if "jx_cm_p" in df:
        s = df[df["day"] & df["jx_valid_p"].eq(1)]
        r1 = skill(s["atl_cloud"].eq(1).values, s["jx_cm_p"].ge(2).values); r2 = skill(s["atl_cloud"].eq(1).values, s["CloudMask_p"].ge(2).values)
        mm = s["atl_cloud"].eq(1) & s["jx_clth_p"].notna() & s["ref_cth"].notna()
        dj = (s.loc[mm, "jx_clth_p"] - s.loc[mm, "ref_cth"]) / 1000.0
        mn = s["atl_cloud"].eq(1) & s["CldTopHght_p"].notna() & s["ref_cth"].notna()
        dn_ = (s.loc[mn, "CldTopHght_p"] - s.loc[mn, "ref_cth"]) / 1000.0
        lines += ["## Daytime, same profiles: NOAA enterprise vs JAXA P-Tree (variant p)", "",
                  f"n={r1['n']}  JAXA mask POD {r1['POD']:.3f} FAR {r1['FAR']:.3f} HSS {r1['HSS']:.3f} | NOAA mask POD {r2['POD']:.3f} FAR {r2['FAR']:.3f} HSS {r2['HSS']:.3f}",
                  f"CTH: JAXA n={mm.sum()} bias {dj.mean():+.2f} RMSE {np.sqrt((dj**2).mean()):.2f} km | NOAA n={mn.sum()} bias {dn_.mean():+.2f} RMSE {np.sqrt((dn_**2).mean()):.2f} km", ""]
    open(a.out_prefix + "_summary.md", "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
