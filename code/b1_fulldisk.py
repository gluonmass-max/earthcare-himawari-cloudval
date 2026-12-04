#!/usr/bin/env python3
"""Fig. 13 (draft): disk-wide application of the B1 uncertainty models to one Himawari slot.

Inputs: NOAA CMSK/CHGT/CPHS full-disk files for the slot and its ±1, ±2 neighbours under AHI_DIR/YYYY/MM/DD/HHMM/
(download with dl_ahi.py --slots ...), the B1 models <models>_det_full.joblib and <models>_cth_full.joblib
(exp_b1_transfer.py, with the saved isotonic map). Features are built exactly as in exp_b1_transfer.features()
(JAXA columns absent -> NaN, as for night-time training rows). Output: <out>.npz (maps), <out>.png (4 panels:
NOAA CloudProbability, product-own error proxy, B1 P(mask error), B1 P(CTH error > 2 km)) and a short summary.
Usage: b1_fulldisk.py YYYYMMDD HHMM --models out/exp/b1_main --out figures/fig13_fulldisk [--ahi data/ahi] [--step 2]
"""
import argparse, glob, os, sys, datetime as dt
import numpy as np, pandas as pd, h5py, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ahi_geo import rowcol_to_latlon, viewing_zenith, LineTimes
from match_ec_ahi import solar_zenith, AHI_VARS, EXTRACT, FILL, sat_tag
import exp_b1_transfer as B
import mlib

GLOBAL_LANDMASK = "./out/landmask_global_0p05.npz"   # the training-box mask (95-155E, 15-55N) clips outside the box


def is_land_global(lat, lon):
    if not os.path.exists(GLOBAL_LANDMASK):
        mlib.build_landmask(GLOBAL_LANDMASK, res=0.05, box=(-180.0, 180.0, -90.0, 90.0))
    return mlib.is_land(lat, lon, path=GLOBAL_LANDMASK)


B.is_land = is_land_global   # features() looks up the name in exp_b1_transfer's namespace

TAGS = {"m2": -2, "m1": -1, "p1": 1, "p2": 2}


def read_slot(ahi_dir, t, step):
    """dict var -> decimated 2-D array (NaN / -128 fill) for one slot, or None if any product file is missing."""
    d = f"{ahi_dir}/{t:%Y/%m/%d/%H%M}"; out = {}; sat = 9
    for prod, vars_ in AHI_VARS.items():
        fs = glob.glob(f"{d}/AHI-{prod}_*.nc")
        if not fs: return None, None
        sat = 8 if sat_tag(fs[0]) == "h08" else 9
        with h5py.File(fs[0]) as h:
            for v in vars_:
                a = h[v][::step, ::step]
                out[v] = np.where(a <= FILL, np.nan, a).astype(np.float32) if a.dtype.kind == "f" else a
    return out, sat


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("date"); ap.add_argument("slot"); ap.add_argument("--models", default="out/exp/b1_main"); ap.add_argument("--variant", default="full")
    ap.add_argument("--out", default="figures/fig13_fulldisk"); ap.add_argument("--ahi", default="data/ahi"); ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--timing", default="./out/ahi_timing/line_times_20250615_0600.json")
    ap.add_argument("--b2", default="out/exp/b2_main_full.joblib", help="B2 CQR model (q50 correction + 90%% interval); '' = skip"); a = ap.parse_args()
    t0 = dt.datetime.strptime(a.date + a.slot, "%Y%m%d%H%M")
    main_, sat = read_slot(a.ahi, t0, a.step)
    if main_ is None: sys.exit("main slot files missing")
    n = main_["CloudMask"].shape[0]; rows, cols = np.meshgrid(np.arange(0, 5500, a.step)[:n], np.arange(0, 5500, a.step)[:n], indexing="ij")
    lat, lon = rowcol_to_latlon(rows.astype(float), cols.astype(float))
    ondisk = np.isfinite(lat) & (main_["CloudMask"] >= 0)
    r, c = rows[ondisk], cols[ondisk]
    df = pd.DataFrame({"lat": lat[ondisk].astype(np.float32), "lon": lon[ondisk].astype(np.float32)})
    for v in EXTRACT:
        df[f"{v}_p"] = main_[v][ondisk]
    for tag, off in TAGS.items():
        s, _ = read_slot(a.ahi, t0 + dt.timedelta(minutes=10 * off), a.step)
        for v in ("CloudMask", "CloudProbability", "CldTopHght", "CloudType"):
            df[f"{v}_{tag}"] = s[v][ondisk] if s is not None else (np.nan if v in ("CloudProbability", "CldTopHght") else np.int8(-128))
    for cjx in B.JX: df[cjx] = np.nan
    lt = LineTimes(a.timing); tsec = np.datetime64(t0) + (lt(r.astype(float)) * 1e9).astype("timedelta64[ns]")
    df["sza"] = solar_zenith(tsec, df["lat"].values, df["lon"].values).astype(np.float32)
    df["vza"] = viewing_zenith(df["lat"].values, df["lon"].values).astype(np.float32)
    df["ahi_sat"] = np.int8(sat); df["day"] = df["sza"] < 85
    X = B.features(df)
    maps = {}
    for tname in ("det", "cth"):
        mdl = joblib.load(f"{a.models}_{tname}_{a.variant}.joblib")
        p = mdl["model"].predict_proba(X[mdl["features"]].astype(np.float32))[:, 1]
        if mdl.get("isotonic") is not None: p = mdl["isotonic"].predict(p)
        m = np.full(rows.shape, np.nan, np.float32); m[ondisk] = p; maps[tname] = m
    if a.b2 and os.path.exists(a.b2):
        b2 = joblib.load(a.b2); q = b2["model"].predict(X[b2["features"]].astype(np.float32)); Q = b2["Q"]
        for k, v in (("q50", q[:, 1]), ("width", (q[:, 2] - q[:, 0]) + 2 * Q)):
            m = np.full(rows.shape, np.nan, np.float32); m[ondisk] = v / 1000.0; maps[k] = m
    cp = np.full(rows.shape, np.nan, np.float32); cp[ondisk] = df["CloudProbability_p"].values
    own = np.full(rows.shape, np.nan, np.float32)
    own[ondisk] = np.where(df["CloudMask_p"].values >= 2, 1 - df["CloudProbability_p"].values, df["CloudProbability_p"].values)
    cthmask = np.full(rows.shape, np.nan, np.float32); cthmask[ondisk] = np.where(df["CldTopHght_p"].notna(), 1.0, np.nan)
    for k in ("cth", "q50", "width"):
        if k in maps: maps[k] = maps[k] * cthmask
    np.savez_compressed(a.out + ".npz", p_det=maps["det"], p_cth=maps["cth"], cloudprob=cp, own_proxy=own, lat=lat.astype(np.float32), lon=lon.astype(np.float32),
                        **({"b2_q50_km": maps["q50"], "b2_width_km": maps["width"]} if "q50" in maps else {}))

    import cartopy.crs as ccrs, cartopy
    cartopy.config["data_dir"] = "./.cache/cartopy"
    proj = ccrs.Geostationary(central_longitude=140.7, satellite_height=35785831.0); ext = (-5500e3, 5500e3, -5500e3, 5500e3)
    panels = [(cp, "(a) NOAA CloudProbability", "Blues", 0, 1), (own, "(b) product-own error proxy (p if clear, 1−p if cloudy)", "magma_r", 0, 0.5),
              (maps["det"], "(c) B1: P(cloud-mask error)", "magma_r", 0, 0.5), (maps["cth"], "(d) B1: P(|CTH error| > 2 km), cloudy pixels", "magma_r", 0, 1)]
    if "q50" in maps:
        panels += [(maps["q50"], "(e) B2: median CTH error q50 (km), cloudy pixels", "RdBu_r", -6, 6), (maps["width"], "(f) B2: width of the 90% CQR interval (km)", "magma_r", 0, 12)]
    nr = len(panels) // 2
    fig, axes = plt.subplots(nr, 2, figsize=(7.2, 3.8 * nr), subplot_kw={"projection": proj}); axes = axes.ravel()
    for ax, (m, title, cmap, v0, v1) in zip(axes, panels):
        im = ax.imshow(m, origin="upper", extent=ext, transform=proj, cmap=cmap, vmin=v0, vmax=v1, interpolation="nearest")
        ax.coastlines("110m", lw=0.4, color="#52514e"); ax.set_global(); ax.set_title(title, loc="left", fontsize=8)
        fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02).ax.tick_params(labelsize=7)
    fig.suptitle(f"Himawari-{sat} {t0:%Y-%m-%d %H:%M} UTC (every {a.step}nd pixel)", fontsize=9, y=0.995)
    for ext_ in ("png", "pdf"): fig.savefig(f"{a.out}.{ext_}", dpi=250, bbox_inches="tight", facecolor="white")
    ok = ondisk.sum()
    print(f"pixels {ok:,}; mean P(mask error) {np.nanmean(maps['det']):.3f} (own proxy {np.nanmean(own):.3f}); "
          f"mean P(CTH err>2km) {np.nanmean(maps['cth']):.3f}; day share {df['day'].mean():.2f}"
          + (f"; B2 mean q50 {np.nanmean(maps['q50']):.2f} km, mean width {np.nanmean(maps['width']):.2f} km" if "q50" in maps else ""))


if __name__ == "__main__":
    main()
