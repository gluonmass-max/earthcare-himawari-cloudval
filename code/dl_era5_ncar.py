#!/usr/bin/env python
"""Build CDS-equivalent ERA5 files from the NSF NCAR public mirror on AWS (bucket nsf-ncar-era5, anonymous HTTP,
no queue). Output structure/filenames match scripts/dl_era5.py exactly:
  OUTDIR/era5_pl_YYYYMM_cNN.nc  (t, z, q; 29 levels 1000..50 hPa; valid_time x pressure_level x latitude x longitude)
  OUTDIR/era5_sfc_YYYYMM.nc     (t2m, sst, skt, sp, blh, tcc, u10, v10)
Only the needed hours (05,06,17,18 UTC) and the East-Asia box (50N-20N, 100E-150E) are read via HTTP range
requests (one HDF5 chunk = one hour, global), so each hour costs ~50-100 MB of transfer instead of the whole file.
Existing non-empty output files are skipped; files are written as .part then renamed.
Reads are parallel across *remote* files only (network-bound); nothing local is read in parallel.
"""
import argparse, os, sys, time, calendar, datetime as dt
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, fsspec, h5py, xarray as xr

BASE = "https://nsf-ncar-era5.s3.amazonaws.com"
LEVELS = [1000, 975, 950, 925, 900, 875, 850, 825, 800, 775, 750, 700, 650, 600, 550, 500,
          450, 400, 350, 300, 250, 225, 200, 175, 150, 125, 100, 70, 50]          # same order as dl_era5.py
PL_VARS = {"t": ("128_130_t", "T"), "z": ("128_129_z", "Z"), "q": ("128_133_q", "Q")}
SFC_VARS = {"t2m": ("128_167_2t", "VAR_2T"), "sst": ("128_034_sstk", "SSTK"), "skt": ("128_235_skt", "SKT"),
            "sp": ("128_134_sp", "SP"), "blh": ("128_159_blh", "BLH"), "tcc": ("128_164_tcc", "TCC"),
            "u10": ("128_165_10u", "VAR_10U"), "v10": ("128_166_10v", "VAR_10V")}
HOURS = [5, 6, 17, 18]
LAT0, LAT1, LON0, LON1 = 50.0, 20.0, 100.0, 150.0


def box(lat, lon):
    i0 = int(np.argmin(np.abs(lat - LAT0))); i1 = int(np.argmin(np.abs(lat - LAT1)))
    j0 = int(np.argmin(np.abs(lon - LON0))); j1 = int(np.argmin(np.abs(lon - LON1)))
    return slice(i0, i1 + 1), slice(j0, j1 + 1)


def h5open(url, retries=6):
    for k in range(retries):
        try:
            f = fsspec.open(url, mode="rb", block_size=16 * 2**20).open()
            return h5py.File(f, "r")
        except Exception as e:
            if k == retries - 1: raise
            time.sleep(10 * (k + 1))


def read_pl_hour(url, var, hour, lv_idx, lat_s, lon_s, retries=4):
    """One (file, hour) -> (29, nlat, nlon) float32. Separate h5py handle per task (thread safety)."""
    for k in range(retries):
        try:
            h = h5open(url)
            x = h[var][hour, :, lat_s, lon_s][lv_idx]                      # one HDF5 chunk read, then level pick
            h.close()
            return x.astype(np.float32)
        except Exception as e:
            if k == retries - 1: raise
            time.sleep(15 * (k + 1))


def build_pl(outdir, y, m, chunk_id, days, workers):
    out = os.path.join(outdir, f"era5_pl_{y}{m:02d}_c{chunk_id:02d}.nc")
    if os.path.exists(out) and os.path.getsize(out) > 10_000:
        print("skip", os.path.basename(out)); return
    # grid/levels from the first file
    d0 = days[0]; url0 = f"{BASE}/e5.oper.an.pl/{y}{m:02d}/e5.oper.an.pl.128_130_t.ll025sc.{y}{m:02d}{d0:02d}00_{y}{m:02d}{d0:02d}23.nc"
    h = h5open(url0); lat = h["latitude"][:]; lon = h["longitude"][:]; lev = h["level"][:]; h.close()
    lv_idx = [int(np.where(lev == L)[0][0]) for L in LEVELS]
    lat_s, lon_s = box(lat, lon)
    times = [dt.datetime(y, m, d, hr) for d in days for hr in HOURS]
    data = {v: np.full((len(times), len(LEVELS), lat_s.stop - lat_s.start, lon_s.stop - lon_s.start), np.nan, np.float32) for v in PL_VARS}
    tasks = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for ti, (d, hr) in enumerate([(d, hr) for d in days for hr in HOURS]):
            for v, (code, name) in PL_VARS.items():
                url = f"{BASE}/e5.oper.an.pl/{y}{m:02d}/e5.oper.an.pl.{code}.ll025sc.{y}{m:02d}{d:02d}00_{y}{m:02d}{d:02d}23.nc"
                tasks.append((ex.submit(read_pl_hour, url, name, hr, lv_idx, lat_s, lon_s), v, ti))
        t0 = time.time(); n = 0
        for fut, v, ti in tasks:
            data[v][ti] = fut.result(); n += 1
            if n % 24 == 0: print(f"  {os.path.basename(out)}: {n}/{len(tasks)} reads, {time.time()-t0:.0f}s", flush=True)
    ds = xr.Dataset({v: (("valid_time", "pressure_level", "latitude", "longitude"), data[v]) for v in PL_VARS},
                    coords={"valid_time": np.array(times, dtype="datetime64[ns]"),
                            "pressure_level": np.array(LEVELS, dtype=np.float64),
                            "latitude": lat[lat_s].astype(np.float64), "longitude": lon[lon_s].astype(np.float64)})
    for v, (code, name) in PL_VARS.items():
        ds[v].attrs = {"units": {"t": "K", "z": "m**2 s**-2", "q": "kg kg**-1"}[v], "long_name": {"t": "Temperature", "z": "Geopotential", "q": "Specific humidity"}[v]}
    ds["pressure_level"].attrs = {"units": "hPa", "long_name": "pressure"}
    ds["latitude"].attrs = {"units": "degrees_north"}; ds["longitude"].attrs = {"units": "degrees_east"}
    ds.attrs = {"source": "ERA5 via NSF NCAR AWS mirror (nsf-ncar-era5), subset by scripts/dl_era5_ncar.py",
                "history": f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M} built from e5.oper.an.pl"}
    enc = {v: {"zlib": True, "complevel": 3} for v in PL_VARS}
    ds.to_netcdf(out + ".part", encoding=enc)
    if os.path.exists(out) and os.path.getsize(out) > 10_000:          # CDS delivered meanwhile: keep its (superset) file
        os.remove(out + ".part"); print("CDS file appeared, kept it:", os.path.basename(out), flush=True); return
    os.replace(out + ".part", out)
    print("OK", os.path.basename(out), f"{os.path.getsize(out)/1e6:.1f} MB", flush=True)


def read_sfc_hours(url, var, t_idx, lat_s, lon_s, retries=4):
    for k in range(retries):
        try:
            h = h5open(url)
            x = np.stack([h[var][t, lat_s, lon_s] for t in t_idx])
            h.close(); return x.astype(np.float32)
        except Exception:
            if k == retries - 1: raise
            time.sleep(15 * (k + 1))


def build_sfc(outdir, y, m, days, workers):
    out = os.path.join(outdir, f"era5_sfc_{y}{m:02d}.nc")
    if os.path.exists(out) and os.path.getsize(out) > 10_000:
        print("skip", os.path.basename(out)); return
    nd = calendar.monthrange(y, m)[1]
    urls = {v: f"{BASE}/e5.oper.an.sfc/{y}{m:02d}/e5.oper.an.sfc.{code}.ll025sc.{y}{m:02d}0100_{y}{m:02d}{nd:02d}23.nc" for v, (code, name) in SFC_VARS.items()}
    h = h5open(urls["t2m"]); lat = h["latitude"][:]; lon = h["longitude"][:]; nt = h["VAR_2T"].shape[0]; h.close()
    lat_s, lon_s = box(lat, lon)
    times = [dt.datetime(y, m, d, hr) for d in days for hr in HOURS]
    t_idx = [(d - 1) * 24 + hr for d in days for hr in HOURS]
    assert max(t_idx) < nt
    # split the hour list into per-day groups so several HTTP streams run per variable
    groups = [t_idx[i:i + 4 * 4] for i in range(0, len(t_idx), 16)]
    data = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {(v, gi): ex.submit(read_sfc_hours, urls[v], name, g, lat_s, lon_s) for v, (code, name) in SFC_VARS.items() for gi, g in enumerate(groups)}
        t0 = time.time(); n = 0
        for v in SFC_VARS:
            parts = []
            for gi in range(len(groups)):
                parts.append(futs[(v, gi)].result()); n += 1
            data[v] = np.concatenate(parts)
            print(f"  {os.path.basename(out)}: {v} done, {time.time()-t0:.0f}s", flush=True)
    ds = xr.Dataset({v: (("valid_time", "latitude", "longitude"), data[v]) for v in SFC_VARS},
                    coords={"valid_time": np.array(times, dtype="datetime64[ns]"),
                            "latitude": lat[lat_s].astype(np.float64), "longitude": lon[lon_s].astype(np.float64)})
    ds.attrs = {"source": "ERA5 via NSF NCAR AWS mirror (nsf-ncar-era5), subset by scripts/dl_era5_ncar.py"}
    ds.to_netcdf(out + ".part", encoding={v: {"zlib": True, "complevel": 3} for v in SFC_VARS}); os.replace(out + ".part", out)
    print("OK", os.path.basename(out), f"{os.path.getsize(out)/1e6:.1f} MB", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("outdir"); ap.add_argument("--month", required=True, help="YYYYMM")
    ap.add_argument("--chunks", default="", help="comma list of pl chunk ids (00..03); empty = all")
    ap.add_argument("--sfc", action="store_true"); ap.add_argument("--no-pl", action="store_true")
    ap.add_argument("--chunk-days", type=int, default=8); ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--vars", default="t,z,q", help="pl variables to fetch (A3 needs only t,z)"); ap.add_argument("--days", default="", help="test: comma list of days for a single pl chunk id given by --chunks")
    a = ap.parse_args()
    for v in list(PL_VARS):
        if v not in a.vars.split(","): PL_VARS.pop(v)
    y, m = int(a.month[:4]), int(a.month[4:6]); os.makedirs(a.outdir, exist_ok=True)
    nd = calendar.monthrange(y, m)[1]; alldays = list(range(1, nd + 1))
    chunks = [alldays[i:i + a.chunk_days] for i in range(0, nd, a.chunk_days)]
    if not a.no_pl:
        ids = [int(c) for c in a.chunks.split(",")] if a.chunks else list(range(len(chunks)))
        for cid in ids:
            days = [int(d) for d in a.days.split(",")] if a.days else chunks[cid]
            build_pl(a.outdir, y, m, cid, days, a.workers)
    if a.sfc:
        build_sfc(a.outdir, y, m, alldays, a.workers)


if __name__ == "__main__":
    main()
