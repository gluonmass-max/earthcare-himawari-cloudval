#!/usr/bin/env python3
"""Add per-column ATLID target-classification details to the matchup parquets (for the aerosol / clear-sky analyses).
From ATL_TC classification (A-TC codes: -1 noise, 0 clear, 1-3 cloud, 10-15 tropospheric aerosol, 20-27 stratospheric):
  atl_aer_bins   number of tropospheric-aerosol bins (10-15) in the column
  atl_aer_type   dominant tropospheric aerosol class (10 dust, 11 sea salt, 12 continental pollution, 13 smoke, 14 dusty smoke,
                 15 dusty mix; 0 none)
  atl_aer_top_km height (km) of the highest tropospheric-aerosol bin (NaN if none)
  atl_aer_depth_km  summed vertical extent (km) of aerosol bins
  atl_clear_bins number of 'clear' bins, atl_noise_bins number of noise bins (-1), atl_strat_bins stratospheric (20-27)
  atl_q_bad_frac fraction of bins with quality_status >= 2 among bins above the surface
Usage: atl_column_detail.py MATCHUP_DIR [--ec DIR] [--frames F1,F2] [--month YYYYMM] [--overwrite]
"""
import argparse, glob, os, re
import numpy as np, pandas as pd, h5py

AER = (10, 11, 12, 13, 14, 15)


def process(f, ec_dir, overwrite):
    fr = re.search(r"match_(\d{5}[A-H])", f).group(1)
    df = pd.read_parquet(f)
    if "atl_aer_bins" in df and not overwrite:
        return f"{fr}: has columns, skip"
    ft = sorted(glob.glob(f"{ec_dir}/ATL_TC__2A/*_{fr}.h5"))
    if not ft:
        return f"{fr}: no ATL_TC file"
    prof = df["profile"].values.astype(int); i0, i1 = prof.min(), prof.max() + 1
    with h5py.File(ft[-1], "r") as h:
        sd = h["ScienceData"]; cls = sd["classification"][i0:i1]; hgt = sd["height"][i0:i1]; q = sd["quality_status"][i0:i1]
    cls = cls[prof - i0]; hgt = hgt[prof - i0]; q = q[prof - i0]
    # vertical bin thickness from the height grid (per column), in km
    dz = np.abs(np.diff(hgt, axis=1)); dz = np.concatenate([dz, dz[:, -1:]], axis=1) / 1000.0
    aer = np.isin(cls, AER); above = cls != -2
    df["atl_aer_bins"] = aer.sum(1).astype(np.int16)
    df["atl_aer_depth_km"] = (aer * dz).sum(1).astype(np.float32)
    top = np.where(aer.any(1), np.where(aer, hgt, -np.inf).max(1) / 1000.0, np.nan)
    df["atl_aer_top_km"] = top.astype(np.float32)
    dom = np.zeros(len(df), np.int8)
    counts = np.stack([(cls == c).sum(1) for c in AER], axis=1)
    has = counts.sum(1) > 0; dom[has] = np.array(AER, np.int8)[counts[has].argmax(1)]
    df["atl_aer_type"] = dom
    df["atl_clear_bins"] = (cls == 0).sum(1).astype(np.int16); df["atl_noise_bins"] = (cls == -1).sum(1).astype(np.int16)
    df["atl_strat_bins"] = np.isin(cls, (20, 21, 22, 25, 26, 27)).sum(1).astype(np.int16)
    df["atl_q_bad_frac"] = np.where(above.sum(1) > 0, ((q >= 2) & above).sum(1) / np.maximum(above.sum(1), 1), np.nan).astype(np.float32)
    df.to_parquet(f, index=False)
    return f"{fr}: ok, aerosol columns {aer.any(1).mean():.3f}, median aer bins {np.median(aer.sum(1)):.0f}, noise-dominated {(df['atl_noise_bins'] > 0.5 * above.sum(1)).mean():.3f}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("matchup_dir"); ap.add_argument("--ec", default="./data/earthcare")
    ap.add_argument("--frames", default=""); ap.add_argument("--month", default=""); ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    for f in sorted(glob.glob(os.path.join(a.matchup_dir, "match_*.parquet"))):
        fr = re.search(r"match_(\d{5}[A-H])", f).group(1)
        if a.frames and fr not in a.frames.split(","): continue
        if a.month and f"{pd.read_parquet(f, columns=['t_utc']).iloc[0, 0]:%Y%m}" != a.month: continue
        try:
            print(process(f, a.ec, a.overwrite), flush=True)
        except Exception as e:
            print(f"{fr}: ERROR {e}", flush=True)


if __name__ == "__main__":
    main()
