#!/usr/bin/env python3
"""Download ERA5 pressure-level fields (T, Z, Q) and a few single-level fields over the East-Asia box for the
EarthCARE overpass hours, one NetCDF per month. Key read from ./.secrets/cds_key (never printed).
Usage: dl_era5.py OUTDIR --start 2025-06 --end 2025-06 [--hours 05,06,17,18] [--area 50/100/20/150] [--levels ...]
Files: OUTDIR/era5_pl_YYYYMM.nc, OUTDIR/era5_sfc_YYYYMM.nc ; existing non-empty files are skipped.
"""
import argparse, os, sys, time, calendar, datetime as dt
os.environ.setdefault("CDSAPI_URL", "https://cds.climate.copernicus.eu/api")
if "CDSAPI_KEY" not in os.environ:
    os.environ["CDSAPI_KEY"] = open("./.secrets/cds_key").read().strip()
import cdsapi

LEVELS = ["1000", "975", "950", "925", "900", "875", "850", "825", "800", "775", "750", "700", "650", "600", "550", "500",
          "450", "400", "350", "300", "250", "225", "200", "175", "150", "125", "100", "70", "50"]


def months(start, end):
    y, m = [int(v) for v in start.split("-")]; y1, m1 = [int(v) for v in end.split("-")]
    while (y, m) <= (y1, m1):
        yield y, m
        m += 1
        if m > 12: y += 1; m = 1


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("outdir"); ap.add_argument("--start", required=True); ap.add_argument("--end", required=True)
    ap.add_argument("--hours", default="05,06,17,18"); ap.add_argument("--area", default="50/100/20/150")
    ap.add_argument("--days", default="", help="optional comma list of days (test)"); ap.add_argument("--no-sfc", action="store_true"); ap.add_argument("--no-pl", action="store_true")
    ap.add_argument("--chunk-days", type=int, default=8, help="days per pressure-level request (CDS cost limit)")
    a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)
    c = cdsapi.Client(quiet=True)
    hours = [f"{int(h):02d}:00" for h in a.hours.split(",")]; area = [float(v) for v in a.area.split("/")]
    for y, m in months(a.start, a.end):
        days = a.days.split(",") if a.days else [f"{d:02d}" for d in range(1, calendar.monthrange(y, m)[1] + 1)]
        jobs = [("pl", f"era5_pl_{y}{m:02d}.nc", "reanalysis-era5-pressure-levels",
                 {"product_type": ["reanalysis"], "variable": ["temperature", "geopotential", "specific_humidity"],
                  "pressure_level": LEVELS, "year": [str(y)], "month": [f"{m:02d}"], "day": days, "time": hours,
                  "area": area, "data_format": "netcdf", "download_format": "unarchived"})]
        if not a.no_sfc:
            jobs.append(("sfc", f"era5_sfc_{y}{m:02d}.nc", "reanalysis-era5-single-levels",
                         {"product_type": ["reanalysis"], "variable": ["2m_temperature", "sea_surface_temperature", "skin_temperature",
                          "surface_pressure", "boundary_layer_height", "total_cloud_cover", "10m_u_component_of_wind", "10m_v_component_of_wind"],
                          "year": [str(y)], "month": [f"{m:02d}"], "day": days, "time": hours, "area": area,
                          "data_format": "netcdf", "download_format": "unarchived"}))
        if a.no_pl:
            jobs = [j for j in jobs if j[0] != "pl"]
        for kind, fn, ds, req in jobs:
            chunk = a.chunk_days if kind == "pl" else 31
            fetch(c, ds, req, days, chunk, os.path.join(a.outdir, fn))


def fetch(c, ds, req, days, chunk, out):
    """Request `days` in chunks of `chunk` days (one file per chunk, suffix _cNN when more than one chunk); on the CDS
    'request is too large' 403 the chunk is halved and retried."""
    chunks = [days[i:i + chunk] for i in range(0, len(days), chunk)]
    for k, dd in enumerate(chunks):
        fn = out if len(chunks) == 1 else out.replace(".nc", f"_c{k:02d}.nc")
        if os.path.exists(fn) and os.path.getsize(fn) > 10000:
            print("skip", os.path.basename(fn), flush=True); continue
        r = dict(req); r["day"] = dd
        t0 = time.time(); print(f"request {os.path.basename(fn)} (days {dd[0]}..{dd[-1]}) ...", flush=True)
        try:
            c.retrieve(ds, r, fn + ".part"); os.replace(fn + ".part", fn)
            print(f"OK {os.path.basename(fn)} {os.path.getsize(fn)/1e6:.1f} MB in {time.time()-t0:.0f}s", flush=True)
        except Exception as e:
            msg = str(e)
            if "too large" in msg and len(dd) > 1:
                half = max(len(dd) // 2, 1); print(f"  too large -> splitting into {half}-day chunks", flush=True)
                fetch(c, ds, req, dd, half, fn.replace(".nc", "s.nc"))
            else:
                print(f"FAIL {os.path.basename(fn)}: {msg[:300]}", flush=True)


if __name__ == "__main__":
    main()
