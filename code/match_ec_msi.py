#!/usr/bin/env python3
"""Add EarthCARE MSI (same-platform passive imager) columns to the per-frame matchup parquets (three-tier reference A1).

From MSI_CM__2A (native MSI grid, 12081 x 384, ~500 m): nearest MSI pixel to each ATLID profile ->
  msi_cm (0 conf. clear, 1 prob. clear, 2 prob. cloudy, 3 conf. cloudy, -127 n/a), msi_type (0 clear, 1 Cu, 2 Ac, 3 Ci, 4 Sc,
  5 As, 6 Cs, 7 St, 8 Ns, 9 DC), msi_phase (1 water, 2 ice, 3 supercooled, 4 overlap), msi_surf (bitfield), msi_q (0 valid,
  1 snow/ice/glint, 2 twilight/night, 3 invalid), msi_dist_km, msi_across (across-track index).
From AM__CTH_2B (joint standard grid, same along-track index as ATL_CTH, 207 across): the JSG column under the ATLID track ->
  msi_cth (m, MSI-only cloud top height), msi_cf (cloud fraction in the JSG pixel), msi_cth_q, msi_jsg_col.
Usage: match_ec_msi.py MATCHUP_DIR [--ec ./data/earthcare] [--frames F1,F2] [--month YYYYMM] [--overwrite]
Frames without MSI files are skipped; existing msi_* columns are kept unless --overwrite.
"""
import argparse, glob, os, re, sys
import numpy as np, pandas as pd, h5py
from scipy.spatial import cKDTree

R = 6371.0


def xyz(lat, lon):
    la = np.deg2rad(lat); lo = np.deg2rad(lon)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)] * R


def msi_cm_columns(path, lat, lon):
    with h5py.File(path, "r") as h:
        sd = h["ScienceData"]; mla = sd["latitude"][...]; mlo = sd["longitude"][...]
        # restrict to the along-track rows covering the profiles (with margin) for speed
        rows = np.where((mla.max(1) >= lat.min() - 0.1) & (mla.min(1) <= lat.max() + 0.1))[0]
        if rows.size == 0:
            return None
        r0, r1 = rows.min(), rows.max() + 1
        sub = {k: sd[k][r0:r1] for k in ("cloud_mask", "cloud_type", "cloud_phase", "surface_classification", "quality_status")}
        mla = mla[r0:r1]; mlo = mlo[r0:r1]
    ok = np.isfinite(mla) & np.isfinite(mlo) & (np.abs(mla) <= 90)
    ri, ci = np.nonzero(ok)
    tree = cKDTree(xyz(mla[ok], mlo[ok]))
    dist, j = tree.query(xyz(lat, lon))
    out = {"msi_cm": sub["cloud_mask"][ri[j], ci[j]].astype(np.int8), "msi_type": sub["cloud_type"][ri[j], ci[j]].astype(np.int8),
           "msi_phase": sub["cloud_phase"][ri[j], ci[j]].astype(np.int8), "msi_surf": sub["surface_classification"][ri[j], ci[j]].astype(np.int16),
           "msi_q": sub["quality_status"][ri[j], ci[j]].astype(np.int8), "msi_dist_km": dist.astype(np.float32), "msi_across": ci[j].astype(np.int16)}
    far = dist > 1.0                                              # no MSI pixel within 1 km -> not determined
    for k in ("msi_cm", "msi_type", "msi_phase", "msi_q"): out[k] = np.where(far, -127, out[k]).astype(np.int8)
    return out


def am_cth_columns(path, profile, lat, lon):
    with h5py.File(path, "r") as h:
        sd = h["ScienceData"]; jla = sd["latitude"][...]; jlo = sd["longitude"][...]
        n_along = jla.shape[0]
        if profile.max() >= n_along:
            return None, "jsg length mismatch"
        # column under the ATLID track: minimise mean distance to the profiles
        d = np.sqrt(((jla[profile] - lat[:, None]) * 111.2) ** 2 + ((jlo[profile] - lon[:, None]) * 111.2 * np.cos(np.deg2rad(lat[:, None]))) ** 2)
        col = int(np.nanargmin(np.nanmean(d, axis=0))); dmean = float(np.nanmean(d[:, col]))
        if dmean > 1.5:
            return None, f"track column {col} is {dmean:.1f} km from the profiles"
        cth = sd["cloud_top_height_MSI"][:, col][profile].astype(np.float32); cf = sd["cloud_fraction"][:, col][profile].astype(np.float32)
        q = sd["quality_status"][:, col][profile].astype(np.int8)
    cth = np.where(cth > 1e30, np.nan, cth); cf = np.where(cf > 1e30, np.nan, cf)
    return {"msi_cth": cth, "msi_cf": cf, "msi_cth_q": q, "msi_jsg_col": np.int16(col)}, f"col {col} ({dmean:.2f} km)"


def process(f, ec_dir, overwrite):
    fr = re.search(r"match_(\d{5}[A-H])", f).group(1)
    df = pd.read_parquet(f)
    if "msi_cm" in df and not overwrite:
        return f"{fr}: has msi columns, skip"
    cm = sorted(glob.glob(f"{ec_dir}/MSI_CM__2A/*_{fr}.h5")); am = sorted(glob.glob(f"{ec_dir}/AM__CTH_2B/*_{fr}.h5"))
    if not cm and not am:
        return f"{fr}: no MSI files"
    lat = df["lat"].values.astype(float); lon = df["lon"].values.astype(float); prof = df["profile"].values.astype(int)
    msg = []
    if cm:
        out = msi_cm_columns(cm[-1], lat, lon)
        if out is None:
            msg.append("CM: no overlap")
        else:
            for k, v in out.items(): df[k] = v
            msg.append(f"CM ok (median dist {np.median(out['msi_dist_km']):.2f} km, cloudy {np.mean(out['msi_cm'] >= 2):.3f})")
    if am:
        out, note = am_cth_columns(am[-1], prof, lat, lon)
        if out is None:
            msg.append(f"AM-CTH skipped: {note}")
        else:
            for k, v in out.items(): df[k] = v
            msg.append(f"AM-CTH ok {note}, valid {np.isfinite(out['msi_cth']).mean():.3f}")
    df.to_parquet(f, index=False)
    return f"{fr}: " + "; ".join(msg)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("matchup_dir"); ap.add_argument("--ec", default="./data/earthcare")
    ap.add_argument("--frames", default=""); ap.add_argument("--month", default=""); ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    have = set(re.search(r"_(\d{5}[A-H])\.h5$", x).group(1) for x in glob.glob(f"{a.ec}/MSI_CM__2A/*.h5") + glob.glob(f"{a.ec}/AM__CTH_2B/*.h5"))
    for f in sorted(glob.glob(os.path.join(a.matchup_dir, "match_*.parquet"))):
        fr = re.search(r"match_(\d{5}[A-H])", f).group(1)
        if fr not in have: continue
        if a.frames and fr not in a.frames.split(","): continue
        if a.month and f"{pd.read_parquet(f, columns=['t_utc']).iloc[0, 0]:%Y%m}" != a.month: continue
        try:
            print(process(f, a.ec, a.overwrite), flush=True)
        except Exception as e:
            print(f"{fr}: ERROR {e}", flush=True)


if __name__ == "__main__":
    main()
