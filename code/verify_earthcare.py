#!/usr/bin/env python3
"""Integrity check of downloaded EarthCARE L2 frames: open each HDF5, read the key dataset, check lat/lon/time
and record per-frame summary. Usage: verify_earthcare.py DATADIR OUT_CSV
Writes OUT_CSV (one row per file) and prints a summary + list of bad files."""
import sys, os, glob, time, csv, datetime as dt
import numpy as np, h5py

EPOCH = dt.datetime(2000, 1, 1)
KEY = {"ATL_TC__2A": "ScienceData/classification", "ATL_CTH_2A": "ScienceData/ATLID_cloud_top_height",
       "CPR_CLD_2A": "ScienceData/hydrometeor_classification", "AC__TC__2B": "ScienceData/synergetic_target_classification",
       "ATL_EBD_2A": "ScienceData/particle_extinction_coefficient_355nm", "MSI_CM__2A": "ScienceData/cloud_mask"}


def check(path):
    prod = path.split("/")[-2]
    r = {"product": prod, "file": os.path.basename(path), "size_mb": round(os.path.getsize(path) / 1e6, 2), "status": "ok", "err": ""}
    try:
        with h5py.File(path, "r") as h:
            sd = h["ScienceData"]
            la = sd["latitude"][...]; lo = sd["longitude"][...]; tt = sd["time"][...]
            m = (la > 32) & (la < 41) & (lo > 117) & (lo < 127); r["n_ys"] = int(m.sum())
            if la.ndim == 2:                                 # MSI swath (along x across): use the central column for the track
                c = la.shape[1] // 2; la = la[:, c]; lo = lo[:, c]
            k = KEY.get(prod)
            if k and k in h:
                d = h[k]; r["key_shape"] = "x".join(map(str, d.shape))
                a = d[...]                                   # full read -> catches truncated chunks
                if a.dtype.kind == "f":
                    ok = np.isfinite(a); r["key_valid_pct"] = round(float(ok.mean()) * 100, 1)
                else:
                    r["key_valid_pct"] = round(float((a >= 0).mean()) * 100, 1)
            else:
                r["status"] = "nokey"; r["err"] = f"missing {k}"
            r["n"] = int(la.size)
            r["lat0"], r["lat1"] = round(float(la[0]), 2), round(float(la[-1]), 2)
            r["lon0"], r["lon1"] = round(float(lo[0]), 2), round(float(lo[-1]), 2)
            r["t0"] = (EPOCH + dt.timedelta(seconds=float(tt[0]))).strftime("%Y-%m-%dT%H:%M:%S")
            r["t1"] = (EPOCH + dt.timedelta(seconds=float(tt[-1]))).strftime("%Y-%m-%dT%H:%M:%S")
            if la.size < 100 or not np.isfinite(la).all() or np.abs(la).max() > 90 or np.abs(lo).max() > 180:
                r["status"] = "badgeo"
            if not (np.diff(tt) > 0).all():
                r["status"] = "badtime"
    except Exception as e:
        r["status"] = "error"; r["err"] = str(e)[:120]
    return r


def main():
    root, out = sys.argv[1], sys.argv[2]
    prods = sys.argv[3].split(",") if len(sys.argv) > 3 else ["*"]          # optional: comma-separated product dirs
    files = sorted(f for p in prods for f in glob.glob(os.path.join(root, p, "*.h5")))
    t0 = time.time(); rows = []
    for i, f in enumerate(files):
        rows.append(check(f))
        if (i + 1) % 100 == 0: print(f"{i+1}/{len(files)} {time.time()-t0:.0f}s", flush=True)
    cols = ["product", "file", "size_mb", "status", "key_shape", "key_valid_pct", "n", "n_ys", "t0", "t1", "lat0", "lat1", "lon0", "lon1", "err"]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    print(f"\n{len(files)} files checked in {time.time()-t0:.0f}s")
    for p in sorted(set(r["product"] for r in rows)):
        rr = [r for r in rows if r["product"] == p]; ok = [r for r in rr if r["status"] == "ok"]
        ys = [r for r in ok if r.get("n_ys", 0) > 0]
        ns = [r["n"] for r in ok if "n" in r] or [0]
        kv = [r["key_valid_pct"] for r in ok if "key_valid_pct" in r] or [float("nan")]
        print(f"{p}: {len(ok)}/{len(rr)} ok, {len(ys)} touch Yellow Sea box, profiles/frame {min(ns)}..{max(ns)}, "
              f"size {min(r['size_mb'] for r in rr):.1f}..{max(r['size_mb'] for r in rr):.1f} MB, "
              f"key valid {np.median(kv):.1f}% (median)")
    bad = [r for r in rows if r["status"] != "ok"]
    print(f"BAD: {len(bad)}")
    for r in bad: print("  ", r["status"], r["product"], r["file"], r["err"])


if __name__ == "__main__":
    main()
