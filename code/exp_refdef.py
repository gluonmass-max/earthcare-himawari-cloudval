#!/usr/bin/env python3
"""Compare reference "cloudy column" definitions from EarthCARE and their effect on the AHI mask scores.

Definitions (per JSG column):
  TC      ATL_TC: any liquid/supercooled/ice bin (atl_cloud = 1)                         [current main reference]
  CTH     ATL_CTH: valid ATLID cloud-top height (ec_cth finite)
  CLS     ATL_CTH: simplified uppermost class 1-5 cloudy, 0 clear, 6 "cloud-influenced" excluded
  AC      AC-TC synergy hydrometeor (ac_cloud = 1; frames without AC-TC excluded)
  TC|CPR  ATLID or CPR cloud (radar adds clouds below the lidar attenuation)
  STRICT  consensus: cloudy if TC & CLS cloudy; clear if TC, CLS and (where present) AC all clear; else excluded
Outputs: <out>_summary.md (+ csv): cloud fractions, pairwise agreement, the TC-cloudy/CLS-clear disagreement profile,
and NOAA (all/day/night) and JAXA (day) POD/FAR/HSS against each definition.
Usage: exp_refdef.py MATCHUP_DIR OUT_PREFIX [--start YYYY-MM-DD --end YYYY-MM-DD]
"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlib import load, skill, fmt_ci, md_table


def refs(df):
    """Dict name -> float array (1 cloudy, 0 clear, NaN = not usable)."""
    nan = np.full(len(df), np.nan)
    tc = df["atl_cloud"].to_numpy(float)
    cth = np.where(np.isfinite(df["ec_cth"].to_numpy(float)), 1.0, 0.0)
    c = df["ec_class"].to_numpy(float)
    cls = np.where((c >= 1) & (c <= 5), 1.0, np.where(c == 0, 0.0, np.nan))
    ac = df["ac_cloud"].to_numpy(float) if "ac_cloud" in df else nan
    cpr = df["cpr_cloud"].to_numpy(float) if "cpr_cloud" in df else nan
    tccpr = np.where(np.isnan(cpr), tc, np.maximum(tc, np.nan_to_num(cpr)))
    acok = ~np.isnan(ac)
    strict = np.where((tc == 1) & (cls == 1), 1.0,
                      np.where((tc == 0) & (cls == 0) & (~acok | (ac == 0)), 0.0, np.nan))
    return {"TC": tc, "CTH": cth, "CLS": cls, "AC": ac, "TC|CPR": tccpr, "STRICT": strict}


def hss_counts(a, b, c, d):
    n = a + b + c + d; exp = ((a + c) * (a + b) + (d + c) * (d + b)) / n
    return (a + d - exp) / (n - exp)


def scores(obs, fc, frames, nboot=500, seed=0):
    """Scores plus a frame-bootstrap CI of HSS computed from per-frame 2x2 counts (equivalent to resampling frames)."""
    ok = ~np.isnan(obs) & ~np.isnan(fc)
    o, f, fr = obs[ok] == 1, fc[ok] >= 2, frames[ok]
    s = skill(o, f)
    _, inv = np.unique(fr, return_inverse=True); G = inv.max() + 1
    cnt = np.stack([np.bincount(inv, (o & f), G), np.bincount(inv, (~o & f), G), np.bincount(inv, (o & ~f), G),
                    np.bincount(inv, (~o & ~f), G)], 1)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(G, np.full(G, 1.0 / G), size=nboot)        # bootstrap frame multiplicities
    tot = w @ cnt
    hb = hss_counts(*tot.T)
    lo, hi = np.percentile(hb, [2.5, 97.5])
    return dict(n=int(ok.sum()), cloud_frac=float(o.mean()), POD=s["POD"], FAR=s["FAR"], HSS=s["HSS"],
                HSS_ci=fmt_ci((s["HSS"], lo, hi)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("matchup_dir"); ap.add_argument("out_prefix")
    ap.add_argument("--start"); ap.add_argument("--end"); a = ap.parse_args()
    cols = ["atl_cloud", "atl_top", "atl_nlayers", "atl_attenuated", "atl_top_class", "ec_cth", "ec_class", "ec_cth_q",
            "ac_cloud", "cpr_cloud", "cpr_top", "elevation", "CloudMask_p", "jx_cm_p", "jx_valid_p"]
    df = load(a.matchup_dir, cols, need=("CloudMask_p",), start=a.start, end=a.end)
    df = df[df["CloudMask_p"].ge(0)].reset_index(drop=True)
    R = refs(df); names = list(R)
    lines = [f"# Reference cloud definitions ({len(df):,} profiles, {df['frame'].nunique()} frames)", ""]

    # 1. availability and cloud fraction
    t = pd.DataFrame([dict(ref=k, usable=float(np.mean(~np.isnan(v))), cloud_frac=float(np.nanmean(v))) for k, v in R.items()])
    lines += ["## Availability and cloud fraction", "", md_table(t), ""]

    # 2. pairwise agreement (where both defined)
    M = pd.DataFrame(index=names, columns=names, dtype=float)
    for i in names:
        for j in names:
            ok = ~np.isnan(R[i]) & ~np.isnan(R[j]); M.loc[i, j] = float(np.mean(R[i][ok] == R[j][ok])) if ok.any() else np.nan
    lines += ["## Pairwise agreement (fraction of columns with the same cloudy/clear label)", "", M.round(3).to_string(), ""]

    # 3. who are the TC-cloudy but CLS-clear columns?
    d = df[(R["TC"] == 1) & (R["CLS"] == 0)]
    top = d["atl_top"] / 1000.0
    lines += ["## Columns cloudy in ATL_TC but 'no cloud' in ATL_CTH", "",
              f"n = {len(d):,} ({100 * len(d) / len(df):.1f}% of all, {100 * len(d) / max((R['CLS'] == 0).sum(), 1):.1f}% of CLS-clear)",
              f"- ATL_TC cloud-top height (km) quantiles 10/50/90: {top.quantile(0.1):.2f} / {top.quantile(0.5):.2f} / {top.quantile(0.9):.2f}",
              f"- cloud top below 1 km: {100 * (top < 1).mean():.1f}%; above 8 km: {100 * (top > 8).mean():.1f}%",
              f"- single layer: {100 * (d['atl_nlayers'] == 1).mean():.1f}%; uppermost phase (1 warm liq, 2 supercooled, 3 ice): {d['atl_top_class'].value_counts(normalize=True).round(3).to_dict()}",
              f"- ATL_CTH valid CTH present: {100 * d['ec_cth'].notna().mean():.1f}%; AC-TC cloudy: {100 * d['ac_cloud'].eq(1).mean():.1f}% (of {d['ac_cloud'].notna().sum():,} with AC); CPR cloudy: {100 * d['cpr_cloud'].eq(1).mean():.1f}%",
              f"- day share: {100 * d['day'].mean():.1f}% (all columns: {100 * df['day'].mean():.1f}%)",
              f"- NOAA says cloudy (mask>=2): {100 * d['CloudMask_p'].ge(2).mean():.1f}%", ""]
    hb = pd.cut(top, [0, 0.5, 1, 2, 4, 8, 12, 20]).value_counts(normalize=True).sort_index()
    lines += ["ATL_TC top-height distribution of these columns:", "", hb.round(3).to_string(), ""]

    # 4. AHI scores per definition
    rows = []
    fr = df["frame"].to_numpy()
    for dn, m in (("all", np.ones(len(df), bool)), ("day", df["day"].to_numpy()), ("night", ~df["day"].to_numpy())):
        for k, v in R.items():
            r = scores(v[m], df["CloudMask_p"].to_numpy(float)[m], fr[m]); r.update(product="NOAA", daynight=dn, ref=k); rows.append(r)
    jm = df["day"].to_numpy() & df["jx_valid_p"].eq(1).to_numpy() & df["jx_cm_p"].ge(0).to_numpy()
    for k, v in R.items():
        r = scores(v[jm], df["jx_cm_p"].to_numpy(float)[jm], fr[jm]); r.update(product="JAXA", daynight="day", ref=k); rows.append(r)
    S = pd.DataFrame(rows)[["product", "daynight", "ref", "n", "cloud_frac", "POD", "FAR", "HSS", "HSS_ci"]]
    S.to_csv(a.out_prefix + "_scores.csv", index=False)
    lines += ["## AHI mask scores against each reference (cloudy = mask >= 2; HSS 95% frame-bootstrap CI)", "", md_table(S), ""]
    os.makedirs(os.path.dirname(a.out_prefix) or ".", exist_ok=True)
    open(a.out_prefix + "_summary.md", "w").write("\n".join(lines))
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
