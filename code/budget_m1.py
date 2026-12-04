#!/usr/bin/env python3
"""M1 collocation error budget (first version) from the per-frame matchup parquets.

CTH: D = AHI CldTopHght(variant) - A-CTH (km) for ATLID-cloudy columns with a valid AHI retrieval.
  Var(D) = s2_prod + s2_ref + s2_time + s2_geo + s2_sub
  s2_time : slope of the mean-squared difference (bias removed) against |dt| (bins of 50 s), times the mean |dt|
            (extrapolation to dt = 0 removes cloud evolution during the time offset)
  s2_sub  : mean within-pixel variance of A-CTH among JSG columns assigned to the same pixel (representativeness of a column)
  s2_geo  : part removed by the parallax assignment, Var(D_nominal) - Var(D_parallax) (lower bound of the geometric term)
  s2_ref  : reference random error, fixed 0.2 km (A-CTH resolution + airborne validation scatter) -> sensitivity 0.1/0.3
  floor   = s2_ref + s2_time + s2_geo + s2_sub ; product RMSE = sqrt(Var(D) - floor) ; gate G1: (s2_time + s2_sub)/Var(D) >= 0.3
Mask: disagreement rate (AHI CloudMask>=2 vs ATLID cloud) against |dt| bins, and the share of columns in mixed (sub-pixel) pixels.
Usage: budget_m1.py MATCHUP_DIR OUT_PREFIX [--month YYYYMM] [--variant p] [--stratify ec_class]
"""
import argparse, glob, os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from mlib import dedupe_overlap, add_ref_cth

CLASS = {0: "no cloud", 1: "thick", 2: "thin", 3: "thin/thick", 4: "thick/thick", 5: "thin/thin", 6: "cloud-influenced"}


def time_term(adt, d, nb=6, width=50.0):
    """Fit E[(d-mean)^2] = a + b*|dt| over bins; return b, a, table."""
    d = d - d.mean(); rows = []
    for k in range(nb):
        m = (adt >= k * width) & (adt < (k + 1) * width)
        if m.sum() > 50:
            rows.append((k * width + width / 2, float((d[m] ** 2).mean()), int(m.sum())))
    t = np.array(rows)
    if len(t) < 3:
        return np.nan, np.nan, t
    w = t[:, 2]; b, a = np.polyfit(t[:, 0], t[:, 1], 1, w=np.sqrt(w))
    return b, a, t


def budget(df, variant, s2_ref=0.04):
    col = f"CldTopHght_{variant}"
    m = df["atl_cloud"].eq(1) & df[col].notna() & df["ref_cth"].notna() & df["CldTopHght_0"].notna()
    s = df[m].copy(); d = (s[col] - s["ref_cth"]) / 1000.0; d0 = (s["CldTopHght_0"] - s["ref_cth"]) / 1000.0
    var_d = float(d.var()); var_d0 = float(d0.var())
    b, a, tab = time_term(s["dt_s"].abs().values, d.values)
    s2_time = max(b, 0.0) * float(s["dt_s"].abs().mean()) if np.isfinite(b) else np.nan
    g = s.groupby(["frame", "slot_t", f"row{variant}", f"col{variant}"])["ref_cth"]
    within = g.var(ddof=1); n_in = g.size()
    s2_sub = float(within[n_in >= 2].mean()) / 1e6 if (n_in >= 2).any() else np.nan
    s2_geo = max(var_d0 - var_d, 0.0)
    floor = s2_ref + (s2_time if np.isfinite(s2_time) else 0) + s2_geo + (s2_sub if np.isfinite(s2_sub) else 0)
    prod = np.sqrt(max(var_d - floor, 0.0))
    return dict(n=int(m.sum()), bias=float(d.mean()), var_D=var_d, rmse_D=float(np.sqrt((d ** 2).mean())), var_D_nominal=var_d0,
                s2_ref=s2_ref, s2_time=s2_time, time_slope_km2_per_s=b, time_intercept=a, mean_abs_dt=float(s["dt_s"].abs().mean()),
                s2_sub=s2_sub, cols_per_pixel=float(n_in.mean()), s2_geo=s2_geo, floor=floor, prod_sd=prod,
                G1_ratio=((s2_time if np.isfinite(s2_time) else 0) + (s2_sub if np.isfinite(s2_sub) else 0)) / var_d), tab


def mask_budget(df, variant):
    col = f"CloudMask_{variant}"
    s = df[df[col].ge(0)].copy()
    ref = s["atl_cloud"].eq(1).values; fc = s[col].ge(2).values; dis = (ref != fc).astype(float)
    adt = s["dt_s"].abs().values; rows = []
    for k in range(6):
        m = (adt >= k * 50) & (adt < (k + 1) * 50)
        if m.sum() > 100: rows.append((k * 50 + 25, float(dis[m].mean()), int(m.sum())))
    t = np.array(rows); b, a = np.polyfit(t[:, 0], t[:, 1], 1, w=np.sqrt(t[:, 2])) if len(t) >= 3 else (np.nan, np.nan)
    g = s.groupby(["frame", "slot_t", f"row{variant}", f"col{variant}"])["atl_cloud"]
    frac = g.mean(); n_in = g.size(); mixed = (frac > 0) & (frac < 1) & (n_in >= 2)
    share_mixed_cols = float((n_in[mixed]).sum() / n_in.sum())
    dis_mixed = float(dis[s.set_index(["frame", "slot_t", f"row{variant}", f"col{variant}"]).index.isin(mixed[mixed].index)].mean())
    dis_pure = float(dis[~s.set_index(["frame", "slot_t", f"row{variant}", f"col{variant}"]).index.isin(mixed[mixed].index)].mean())
    return dict(n=len(s), disagreement=float(dis.mean()), slope_per_s=b, intercept=a, p_time=max(b, 0) * float(adt.mean()) if np.isfinite(b) else np.nan,
                share_columns_in_mixed_pixels=share_mixed_cols, disagreement_mixed=dis_mixed, disagreement_pure=dis_pure), t


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("matchup_dir"); ap.add_argument("out_prefix")
    ap.add_argument("--month", default=""); ap.add_argument("--variant", default="p"); ap.add_argument("--stratify", default="ec_class")
    a = ap.parse_args()
    dfs = []
    for f in sorted(glob.glob(os.path.join(a.matchup_dir, "match_*.parquet"))):
        d = pd.read_parquet(f)
        if a.month and f"{d['t_utc'].iloc[0]:%Y%m}" != a.month: continue
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True); df = dedupe_overlap(df); df = add_ref_cth(df); df = df[df["dt_s"].abs() <= 300]
    lines = [f"# M1 collocation error budget ({a.month or 'all'}, variant {a.variant})", ""]
    res, tab = budget(df, a.variant)
    lines += ["## CTH (km^2 unless noted)", "", pd.Series(res).round(4).to_string(), "",
              "|dt| bin centre (s), mean squared centred difference (km^2), n:", "", "\n".join(f"{r[0]:6.0f}  {r[1]:7.3f}  {int(r[2]):8d}" for r in tab), ""]
    rows = []
    for k, g in df.groupby(a.stratify):
        if len(g) < 2000 or k < 0: continue
        r, _ = budget(g, a.variant); r[a.stratify] = CLASS.get(int(k), k) if a.stratify == "ec_class" else k; rows.append(r)
    st = pd.DataFrame(rows).set_index(a.stratify)[["n", "bias", "var_D", "s2_time", "s2_sub", "s2_geo", "floor", "prod_sd", "G1_ratio"]].round(3)
    lines += [f"## CTH budget by {a.stratify}", "", st.to_string(), ""]
    st.to_csv(a.out_prefix + "_cth_by_class.csv")
    mres, mt = mask_budget(df, a.variant)
    lines += ["## Cloud mask (AHI>=2 vs ATLID)", "", pd.Series(mres).round(4).to_string(), "",
              "|dt| bin centre (s), disagreement rate, n:", "", "\n".join(f"{r[0]:6.0f}  {r[1]:7.4f}  {int(r[2]):8d}" for r in mt), ""]
    open(a.out_prefix + "_summary.md", "w").write("\n".join(lines)); print("\n".join(lines))


if __name__ == "__main__":
    main()
