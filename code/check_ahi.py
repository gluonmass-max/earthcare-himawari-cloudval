#!/usr/bin/env python3
"""Sanity-check downloaded Himawari-9 NOAA L2 cloud files: open with h5py, list key variables, print class
fractions over the full disk and over a Yellow Sea window. Usage: check_ahi.py FILE [FILE ...]"""
import sys, time, numpy as np, h5py

KEYS = {"CMSK": ["CloudMask", "CloudMaskBinary", "CloudProbability", "CloudMaskQualFlag", "Latitude", "Longitude"],
        "CHGT": ["CldTopHght", "CldTopTemp", "CldTopPres", "CldTopHghtLow", "CldOptDpth", "Latitude", "Longitude", "Latitude_Pc", "Longitude_Pc", "DQF"],
        "CPHS": ["CloudPhase", "CloudType", "Latitude", "Longitude"]}


def summarize(name, a):
    a = np.asarray(a)
    if a.dtype.kind in "iu" and a.max() - a.min() < 20:
        v, c = np.unique(a, return_counts=True)
        print(f"   {name:18s} {a.dtype} {a.shape} classes: " + ", ".join(f"{int(x)}:{n/a.size*100:.1f}%" for x, n in zip(v, c)))
    else:
        f = a.astype("f8"); ok = np.isfinite(f) & (np.abs(f) < 1e30)
        print(f"   {name:18s} {a.dtype} {a.shape} valid {ok.mean()*100:.1f}%  min/med/max {f[ok].min():.2f}/{np.median(f[ok]):.2f}/{f[ok].max():.2f}" if ok.any() else f"   {name}: no valid")


for path in sys.argv[1:]:
    t = time.time(); kind = path.split("/")[-1][4:8]
    with h5py.File(path, "r") as h:
        print(f"== {path.split('/')[-1]}  ({len(h.keys())} vars, open {time.time()-t:.1f}s)")
        print("   attrs:", {k: str(h.attrs[k])[:50] for k in list(h.attrs)[:6]})
        for k in KEYS.get(kind, []):
            if k not in h:
                print(f"   {k}: MISSING"); continue
            d = h[k]; fill = d.attrs.get("_FillValue", None)
            a = d[...]
            if fill is not None and a.dtype.kind in "iu":
                a = a[a != fill] if k not in ("Latitude", "Longitude") else a
            summarize(k, a)
        # Yellow Sea window via lat/lon
        if "Latitude" in h and "Longitude" in h:
            lat = h["Latitude"][...]; lon = h["Longitude"][...]
            m = (lat > 32) & (lat < 41) & (lon > 117) & (lon < 127) & (np.abs(lat) < 90)
            rows, cols = np.where(m); print(f"   Yellow Sea box: {m.sum()} px, rows {rows.min()}-{rows.max()}, cols {cols.min()}-{cols.max()}")
            for k in ("CloudMask", "CldTopHght", "CloudPhase"):
                if k in h:
                    a = h[k][rows.min():rows.max()+1, cols.min():cols.max()+1]; summarize(k + "@YS", a)
    print(f"   total {time.time()-t:.1f}s")
