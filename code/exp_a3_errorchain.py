#!/usr/bin/env python3
"""A3: error-chain decomposition of the AHI cloud-top height with ERA5 temperature profiles.

For each ATLID-cloudy column with an AHI retrieval (parallax pixel) and an ERA5 profile (nearest 0.25-deg grid point,
nearest analysis hour 05/06/17/18 UTC):
    z_ref      = ATL_TC uppermost cloud top (ref_cth)
    T_ahi      = AHI CldTopTemp (product), z_ahi = AHI CldTopHght (product)
    T_era(z_ref) = ERA5 temperature interpolated to the reference top           -> the temperature a perfect retrieval would see
    z_era(T)   = height where the ERA5 profile first reaches T, searching DOWN from the tropopause (ACHA-like convention)
Decomposition of e = z_ahi - z_ref:
    e_T  = z_era(T_ahi) - z_era(T_era(z_ref))   temperature-retrieval error mapped to height (T_ahi vs the true top temperature)
    e_P  = z_ahi - z_era(T_ahi)                 height assignment error given T_ahi (profile / inversion / NWP handling)
    e_R  = z_era(T_era(z_ref)) - z_ref          residual of the mapping itself (non-monotonic profile; ideally 0)
    e = e_T + e_P + e_R   (exact by construction)
Also: T_ahi - T_era(z_ref) in K (the pure temperature error) and the ice fraction vs T_era(z_ref) (for Sect. 4.5).
ERA5 files: data/era5/era5_pl_YYYYMM[_cNN].nc (t, z on pressure levels). Months without ERA5 are skipped.
Usage: exp_a3_errorchain.py MATCHUP_DIR OUT_PREFIX [--era5 data/era5] [--start --end]
"""
import argparse, glob, os, sys
import numpy as np, pandas as pd, xarray as xr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlib import load, cth_stats, md_table, CLASS

G0 = 9.80665


def era5_month(era5_dir, month):
    fs = sorted(glob.glob(f"{era5_dir}/era5_pl_{month}*.nc"))
    if not fs: return None
    parts = [xr.open_dataset(f)[["t", "z"]].drop_vars(["number", "expver"], errors="ignore").load() for f in fs]   # sequential reads; drop CDS-only scalar coords (NCAR-mirror files lack them)
    ds = xr.concat(parts, dim="valid_time").sortby("valid_time")
    return ds.sortby("pressure_level", ascending=False)       # 1000 hPa first (bottom -> top)


def z_of_T(T_prof, z_prof, T, z_trop):
    """Height where the profile (bottom->top arrays) first reaches T when searching down from the tropopause level."""
    n = len(T_prof); k_top = int(np.searchsorted(z_prof, z_trop)) if np.isfinite(z_trop) else n - 1
    k_top = min(max(k_top, 1), n - 1)
    for k in range(k_top, 0, -1):            # layer between k-1 (lower) and k (upper)
        a, b = T_prof[k - 1], T_prof[k]
        if (a - T) * (b - T) <= 0 and a != b:
            return z_prof[k - 1] + (T - a) * (z_prof[k] - z_prof[k - 1]) / (b - a)
    return z_prof[0] if T >= T_prof[0] else np.nan


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("matchup_dir"); ap.add_argument("out_prefix"); ap.add_argument("--era5", default="data/era5")
    ap.add_argument("--start"); ap.add_argument("--end"); ap.add_argument("--max-per-month", type=int, default=150000); a = ap.parse_args()
    months = sorted({os.path.basename(f)[8:14] for f in glob.glob(f"{a.era5}/era5_pl_*.nc")})
    df = load(a.matchup_dir, ["atl_cloud", "ref_cth", "ec_class", "atl_top_class", "CldTopHght_p", "CldTopTemp_p", "CloudPhase_p"],
              need=("CldTopTemp_p",), months=months, start=a.start, end=a.end)
    df = df[df["atl_cloud"].eq(1) & df["CldTopHght_p"].notna() & df["CldTopTemp_p"].notna() & df["ref_cth"].notna()].copy()
    out = []
    for m, g in df.groupby("month"):
        ds = era5_month(a.era5, m)
        if ds is None: continue
        if len(g) > a.max_per_month: g = g.sample(a.max_per_month, random_state=0)
        t_hr = g["t_utc"].dt.round("h")
        tv = ds["valid_time"].values
        it = np.clip(np.searchsorted(tv, t_hr.values.astype("datetime64[ns]")), 0, len(tv) - 1)
        it = np.where((it > 0) & (np.abs(tv[np.maximum(it - 1, 0)] - t_hr.values) < np.abs(tv[it] - t_hr.values)), it - 1, it)
        ila = np.clip(np.rint((50.0 - g["lat"].values) / 0.25).astype(int), 0, ds.sizes["latitude"] - 1)
        ilo = np.clip(np.rint((g["lon"].values - 100.0) / 0.25).astype(int), 0, ds.sizes["longitude"] - 1)
        T = ds["t"].values; Z = ds["z"].values / G0                      # (time, level, lat, lon), loaded month-wise
        rows = []
        for i, (k, r) in enumerate(g.iterrows()):
            Tp = T[it[i], :, ila[i], ilo[i]]; Zp = Z[it[i], :, ila[i], ilo[i]]
            ok = np.isfinite(Tp) & np.isfinite(Zp)
            Tp, Zp = Tp[ok], Zp[ok]
            if len(Tp) < 5: continue
            z_ref = r["ref_cth"]; z_ahi = r["CldTopHght_p"]; T_ahi = r["CldTopTemp_p"]
            T_ref = float(np.interp(z_ref, Zp, Tp))
            z_trop = Zp[np.argmin(Tp)]                                   # cold point as the search ceiling
            zT_ahi = z_of_T(Tp, Zp, T_ahi, z_trop); zT_ref = z_of_T(Tp, Zp, T_ref, z_trop)
            rows.append((k, T_ref, zT_ahi, zT_ref, z_trop))
        if rows:
            idx, T_ref, zT_ahi, zT_ref, z_trop = map(np.array, zip(*rows))
            gg = g.loc[idx].copy(); gg["T_ref"] = T_ref; gg["zT_ahi"] = zT_ahi; gg["zT_ref"] = zT_ref; gg["z_cold"] = z_trop; out.append(gg)
        print(m, len(rows), "columns", flush=True)
    d = pd.concat(out); d = d[np.isfinite(d["zT_ahi"]) & np.isfinite(d["zT_ref"])].copy()
    km = 1000.0
    d["e"] = (d["CldTopHght_p"] - d["ref_cth"]) / km; d["e_T"] = (d["zT_ahi"] - d["zT_ref"]) / km
    d["e_P"] = (d["CldTopHght_p"] - d["zT_ahi"]) / km; d["e_R"] = (d["zT_ref"] - d["ref_cth"]) / km
    d["dT"] = d["CldTopTemp_p"] - d["T_ref"]; d["cls"] = d["ec_class"].map(CLASS).fillna("other")
    d["dn"] = np.where(d["day"], "day", "night")
    d[["frame", "profile", "month", "dn", "cls", "atl_top_class", "CloudPhase_p", "ref_cth", "CldTopHght_p", "CldTopTemp_p", "T_ref", "zT_ahi", "zT_ref", "e", "e_T", "e_P", "e_R", "dT"]].to_parquet(a.out_prefix + "_columns.parquet", index=False)
    lines = [f"# A3 error chain ({len(d):,} columns, months {', '.join(sorted(d['month'].unique()))})", "",
             "e = z_ahi − z_ref = e_T (temperature error → height) + e_P (height assignment given T_ahi) + e_R (mapping residual); km", ""]
    rows = []
    for key, g in [("all", d)] + list(d.groupby("dn")) + list(d.groupby("cls")):
        r = dict(subset=key, n=len(g), dT_K_mean=g["dT"].mean(), dT_K_median=g["dT"].median())
        for c in ("e", "e_T", "e_P", "e_R"):
            r[c + "_mean"] = g[c].mean(); r[c + "_rmse"] = np.sqrt((g[c] ** 2).mean())
        r["share_var_T"] = g["e_T"].var() / g["e"].var(); r["share_var_P"] = g["e_P"].var() / g["e"].var(); r["corr_T_P"] = g["e_T"].corr(g["e_P"])
        rows.append(r)
    t = pd.DataFrame(rows); t.to_csv(a.out_prefix + "_summary.csv", index=False)
    lines += ["## Decomposition by subset", "", md_table(t), ""]
    # ice fraction vs ERA5 temperature at the reference top
    bins = np.arange(200, 306, 5); d["tb"] = pd.cut(d["T_ref"], bins); gb = d.groupby("tb", observed=False)
    f = pd.DataFrame({"T_mid": (bins[:-1] + bins[1:]) / 2, "n": gb.size().values, "ref_ice": gb["atl_top_class"].apply(lambda s: (s == 3).mean()).values,
                      "noaa_ice": gb["CloudPhase_p"].apply(lambda s: (s == 4).mean()).values})
    f = f[f["n"] >= 200]; f.to_csv(a.out_prefix + "_ice_vs_Tref.csv", index=False)
    lines += ["## Ice fraction vs ERA5 temperature at the ATLID top (5-K bins)", "", md_table(f), ""]
    open(a.out_prefix + "_summary.md", "w").write("\n".join(lines)); print("\n".join(lines))


if __name__ == "__main__":
    main()
