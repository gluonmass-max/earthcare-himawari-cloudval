#!/usr/bin/env python3
"""M3 prototype: equivalent optical depth tau* of the geostationary cloud-top height.
For each matched JSG column with an ATLID cloud top (A-CTH, z_top) and an AHI retrieval (z_ahi, parallax variant),
tau* = integral of the ATLID 355-nm particle extinction over the A-TC cloud bins between z_ahi and z_top
(0 if z_ahi >= z_top). If the lidar is fully attenuated above z_ahi the value is a lower bound (censored = 1).
Usage: tau_star.py EC_DIR MATCHUP_DIR OUT_CSV [--frames F,...] [--ahi-col CldTopHght_p]
"""
import argparse, glob, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, h5py
from mlib import add_ref_cth

CLASS = {0: "no cloud", 1: "thick", 2: "thin", 3: "thin/thick", 4: "thick/thick", 5: "thin/thin", 6: "cloud-influenced"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ec_dir"); ap.add_argument("matchup_dir"); ap.add_argument("out_csv")
    ap.add_argument("--frames", default=""); ap.add_argument("--ahi-col", default="CldTopHght_p"); a = ap.parse_args()
    rows = []
    for fe in sorted(glob.glob(f"{a.ec_dir}/ATL_EBD_2A/*.h5")):
        fr = re.search(r"_(\d{5}[A-H])\.h5", fe).group(1)
        if a.frames and fr not in a.frames.split(","): continue
        ft = sorted(glob.glob(f"{a.ec_dir}/ATL_TC__2A/*_{fr}.h5")); fm = os.path.join(a.matchup_dir, f"match_{fr}.parquet")
        if not ft or not os.path.exists(fm): print(fr, "missing TC or matchup", file=sys.stderr); continue
        m = add_ref_cth(pd.read_parquet(fm))
        if a.ahi_col not in m.columns:
            print(fr, f"no column {a.ahi_col} (night frame?)", flush=True); continue
        with h5py.File(fe) as h:
            sd = h["ScienceData"]; te = sd["time"][...]; ext = sd["particle_extinction_coefficient_355nm"][...]; he = sd["height"][...]
        with h5py.File(ft[-1]) as h:
            sd = h["ScienceData"]; tt = sd["time"][...]; cls = sd["classification"][...]; simp = sd["simple_classification"][...]
        # EBD row for each TC row (align by time)
        j = np.clip(np.searchsorted(te, tt), 0, len(te) - 1); j2 = np.clip(j - 1, 0, len(te) - 1)
        j = np.where(np.abs(te[j2] - tt) < np.abs(te[j] - tt), j2, j); okt = np.abs(te[j] - tt) < 0.5
        ext = np.where(ext > 1e30, np.nan, ext)
        dz = np.abs(np.gradient(he, axis=1))
        cloud = np.isin(cls, (1, 2, 3))
        sel = m[m["atl_cloud"].eq(1) & m["ref_cth"].notna() & m[a.ahi_col].notna()]
        for _, r in sel.iterrows():
            i = int(r["profile"]); k = j[i]
            if not okt[i]: continue
            z_top = float(r["ref_cth"]); z_ahi = float(r[a.ahi_col]); hcol = he[k]; e = ext[k]; c = cloud[i]
            band = c & (hcol <= z_top + 50) & (hcol >= z_ahi) & np.isfinite(e)
            tau = float(np.nansum(e[band] * dz[k][band])) if z_ahi < z_top else 0.0
            above = c & (hcol >= z_ahi) & np.isfinite(e)
            tau_above = float(np.nansum(e[above] * dz[k][above]))
            att = (simp[i] == -1)
            lowest_valid = float(np.nanmin(hcol[np.isfinite(e) & c])) if (np.isfinite(e) & c).any() else np.nan
            censored = int(att.any() and np.isfinite(lowest_valid) and lowest_valid > z_ahi and z_ahi < z_top)
            rows.append(dict(frame=fr, profile=i, night=int(fr[-1] in "AB"), ec_class=int(r["ec_class"]), atl_top_class=int(r["atl_top_class"]),
                             z_top=z_top, z_ahi=z_ahi, dz_km=(z_ahi - z_top) / 1000.0, tau_star=tau, tau_above=tau_above, censored=censored,
                             tau_cloud_total=float(np.nansum(e[c & np.isfinite(e)] * dz[k][c & np.isfinite(e)]))))
        print(fr, len(sel), "columns", flush=True)
    df = pd.DataFrame(rows); df.to_csv(a.out_csv, index=False)
    print(f"\n{len(df)} columns; z_ahi >= z_top in {(df.dz_km >= 0).mean():.3f}; censored {df.censored.mean():.3f}")
    g = df[df.dz_km < 0]
    out = g.groupby("ec_class").agg(n=("tau_star", "size"), med_tau_star=("tau_star", "median"), q25=("tau_star", lambda x: x.quantile(.25)),
                                    q75=("tau_star", lambda x: x.quantile(.75)), med_dz_km=("dz_km", "median"), censored=("censored", "mean"))
    out.index = [CLASS.get(k, k) for k in out.index]; print("\nAHI below ATLID top: tau* by uppermost class\n", out.round(2).to_string())
    for nt, gg in g.groupby("night"):
        print(f"{'night' if nt else 'day'}: n={len(gg)} median tau* {gg.tau_star.median():.2f} (IQR {gg.tau_star.quantile(.25):.2f}-{gg.tau_star.quantile(.75):.2f}), censored {gg.censored.mean():.2f}")
    print("\nfraction of tau* < 0.5 / 0.5-1 / 1-2 / 2-4 / >4:", np.histogram(g.tau_star, [0, .5, 1, 2, 4, 1e9])[0] / len(g))


if __name__ == "__main__":
    main()
