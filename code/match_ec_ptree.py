#!/usr/bin/env python3
"""Add JAXA P-Tree Himawari-9 CLP (0.05 deg lat/lon grid, daytime) columns to the per-frame EarthCARE matchup parquets
produced by match_ec_ahi.py. The P-Tree slot is the same 10-min AHI slot already chosen (same scan, same timing).

Two pixel variants: nominal (profile lat/lon) and parallax (apparent ground position of the cloud top seen by AHI,
i.e. rowcol_to_latlon(rowp, colp)). Columns: jx_<var>_<0|p> for CLOT, CLTT, CLTH (km->m), CLER, CLTYPE, QA-derived
flags: jx_ret (retrieval flag bits 2-0), jx_cm (cloud-mask confidence 0 clear..3 cloudy), jx_phase (0 clear,1 liq,2 mixed,3 ice),
jx_multilayer, jx_inversion, jx_sunglint, jx_landwater, jx_lowsun (SOZ>80 or SAZ>70), jx_hour (per-pixel obs time, s after slot).
Usage: match_ec_ptree.py MATCHUP_DIR [--ptree DIR] [--frames F,...] [--month YYYYMM] [--day-only]
"""
import argparse, os, sys, glob, re, datetime as dt
import numpy as np, pandas as pd, netCDF4
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ahi_geo import rowcol_to_latlon

LAT0, LON0, STEP, N = 60.0, 80.0, 0.05, 2401


def find_file(ptree_dir, slot):
    """Local CLP file for a 10-min slot. Himawari-8 files (NC_H08_*) exist for the periods when Himawari-8 served as
    backup for Himawari-9 (e.g. 2025-10-11/12 onwards); either satellite is accepted, H09 preferred."""
    for d in (f"{ptree_dir}/{slot:%Y%m}", ptree_dir):
        hits = sorted(glob.glob(f"{d}/NC_H0[89]_{slot:%Y%m%d}_{slot:%H%M}_L2CLP010_FLDK.02401_02401.nc"), reverse=True)
        if hits: return hits[0]
    return None


def grid_index(lat, lon):
    i = np.rint((LAT0 - lat) / STEP).astype(int); j = np.rint((lon - LON0) / STEP).astype(int)
    ok = (i >= 0) & (i < N) & (j >= 0) & (j < N) & np.isfinite(lat) & np.isfinite(lon)
    return np.where(ok, i, 0), np.where(ok, j, 0), ok


def extract(ds, i, j, ok, slot):
    """Read only the bounding window of the needed cells."""
    i0, i1 = int(i[ok].min()), int(i[ok].max()) + 1; j0, j1 = int(j[ok].min()), int(j[ok].max()) + 1
    out = {}
    def win(name):
        v = ds[name][i0:i1, j0:j1]
        return np.ma.filled(v.astype(float), np.nan)
    ii, jj = i - i0, j - j0
    for name, key, scale in (("CLOT", "clot", 1.0), ("CLTT", "cltt", 1.0), ("CLTH", "clth", 1000.0), ("CLER_23", "cler", 1.0)):
        a = win(name); out[key] = np.where(ok, a[ii, jj] * scale, np.nan).astype(np.float32)
    ct = win("CLTYPE"); out["cltype"] = np.where(ok, np.nan_to_num(ct[ii, jj], nan=255), 255).astype(np.int16)
    qa = ds["QA"][i0:i1, j0:j1]; qa = np.ma.filled(qa, 0).astype(np.int64)
    q = np.where(ok, qa[ii, jj], 0)
    out["ret"] = (q & 7).astype(np.int8); out["cm"] = ((q >> 3) & 3).astype(np.int8); out["phase"] = ((q >> 5) & 3).astype(np.int8)
    out["sunglint"] = (((q >> 8) & 1) == 0).astype(np.int8); out["snowice"] = (((q >> 9) & 1) == 0).astype(np.int8)
    out["landwater"] = ((q >> 10) & 3).astype(np.int8); out["lowsun"] = (((q >> 12) & 1) == 0).astype(np.int8)
    out["subpix"] = (((q >> 13) & 1) == 0).astype(np.int8); out["multilayer"] = (((q >> 14) & 1) == 0).astype(np.int8)
    out["inversion"] = (((q >> 15) & 1) == 0).astype(np.int8)
    out["valid"] = (out["ret"] >= 2).astype(np.int8)            # clear, failed, low or high confidence (not outside scan / no mask)
    hr = win("Hour"); h = hr[ii, jj]
    out["hour_s"] = np.where(ok & np.isfinite(h), (h - slot.hour) * 3600.0 - slot.minute * 60.0, np.nan).astype(np.float32)
    return out


def process(path, ptree_dir, day_only):
    df = pd.read_parquet(path)
    if day_only and (df["sza"] < 85).mean() < 0.2:
        return f"{os.path.basename(path)}: night frame, skipped"
    lat_p, lon_p = rowcol_to_latlon(df["rowp"].to_numpy(dtype=float, na_value=np.nan), df["colp"].to_numpy(dtype=float, na_value=np.nan))
    cols = {}
    n_ok = 0; used = []
    for slot, g in df.groupby("slot_t"):
        slot = slot.to_pydatetime(); f = find_file(ptree_dir, slot)
        if f is None:
            used.append(f"{slot:%H%M}:missing"); continue
        ds = netCDF4.Dataset(f); ds.set_auto_mask(True)
        idx = g.index.values
        for tag, la, lo in (("0", df.loc[idx, "lat"].values, df.loc[idx, "lon"].values), ("p", lat_p[idx], lon_p[idx])):
            i, j, ok = grid_index(la, lo)
            if ok.sum() == 0: continue
            ex = extract(ds, i, j, ok, slot)
            for k, v in ex.items():
                cols.setdefault(f"jx_{k}_{tag}", pd.Series(np.nan if v.dtype.kind == "f" else -1, index=df.index, dtype=float if v.dtype.kind == "f" else "int16"))
                cols[f"jx_{k}_{tag}"].loc[idx] = v
        ds.close(); used.append(f"{slot:%H%M}:ok"); n_ok += len(g)
    for k, s in cols.items():
        df[k] = s.values
    df.to_parquet(path, index=False)
    return f"{os.path.basename(path)}: ptree {n_ok}/{len(df)} profiles, slots {' '.join(used)}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("matchup_dir"); ap.add_argument("--ptree", default="./data/ptree")
    ap.add_argument("--frames", default=""); ap.add_argument("--month", default=""); ap.add_argument("--day-only", action="store_true")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.matchup_dir, "match_*.parquet")))
    for f in files:
        fr = re.search(r"match_(\d{5}[A-H])", f).group(1)
        if a.frames and fr not in a.frames.split(","): continue
        if a.month:
            d = pd.read_parquet(f, columns=["t_utc"]).iloc[0, 0]
            if f"{d:%Y%m}" != a.month: continue
        try:
            print(process(f, a.ptree, a.day_only), flush=True)
        except Exception as e:
            print(f"{os.path.basename(f)}: ERROR {e}", flush=True)


if __name__ == "__main__":
    main()
