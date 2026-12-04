#!/usr/bin/env python3
"""Inspect EarthCARE L2 HDF5 frames: group tree, dataset shapes, lat/lon/time range, and the UTC times at
which the track crosses the Yellow Sea box (32-41N, 117-127E). Usage: check_earthcare.py FILE [FILE ...]"""
import sys, time, numpy as np, h5py, datetime as dt

EPOCH = dt.datetime(2000, 1, 1)   # EarthCARE 'time' is seconds since 2000-01-01 00:00:00 UTC


def walk(h, depth=0, maxdepth=2, out=None):
    for k, v in h.items():
        if isinstance(v, h5py.Group):
            out.append(f"{'  '*depth}{k}/")
            if depth < maxdepth: walk(v, depth + 1, maxdepth, out)
        else:
            out.append(f"{'  '*depth}{k} {v.dtype} {v.shape}")


def find(h, name):
    hit = []
    h.visititems(lambda n, o: hit.append(n) if isinstance(o, h5py.Dataset) and n.split("/")[-1] == name else None)
    return hit


for path in sys.argv[1:]:
    t0 = time.time()
    with h5py.File(path, "r") as h:
        print(f"== {path.split('/')[-1]}")
        out = []; walk(h, out=out); print("   " + "\n   ".join(out[:60]) + ("\n   ..." if len(out) > 60 else ""))
        lat = find(h, "latitude"); lon = find(h, "longitude"); tim = find(h, "time")
        if lat and lon:
            la = h[lat[0]][...]; lo = h[lon[0]][...]
            print(f"   lat {la.min():.2f}..{la.max():.2f} lon {lo.min():.2f}..{lo.max():.2f} n={la.size} ({lat[0]})")
            if tim:
                tt = h[tim[0]][...]
                if tt.size == la.size:
                    m = (la > 32) & (la < 41) & (lo > 117) & (lo < 127)
                    if m.any():
                        i0, i1 = np.where(m)[0][[0, -1]]
                        print(f"   Yellow Sea box: {m.sum()} profiles, {EPOCH + dt.timedelta(seconds=float(tt[i0])):%H:%M:%S} -> {EPOCH + dt.timedelta(seconds=float(tt[i1])):%H:%M:%S} UTC, lat {la[i0]:.1f}->{la[i1]:.1f}")
                    else:
                        print("   Yellow Sea box: no profiles")
                    print(f"   frame time {EPOCH + dt.timedelta(seconds=float(tt[0])):%Y-%m-%d %H:%M:%S} -> {EPOCH + dt.timedelta(seconds=float(tt[-1])):%H:%M:%S}, along-track spacing {np.median(np.diff(tt))*1e3:.0f} ms")
        for name in ("cloud_top_height", "classification", "synergetic_target_classification", "target_classification", "featuremask",
                     "cloud_mask", "height", "sample_altitude", "particle_extinction_coefficient_355nm", "layer_top_altitude"):
            for p in find(h, name)[:2]:
                d = h[p]; a = d[...]
                f = a.astype("f8") if a.dtype.kind in "fiu" else None
                if f is not None:
                    ok = np.isfinite(f) & (np.abs(f) < 1e30)
                    extra = f"valid {ok.mean()*100:.1f}% min/med/max {f[ok].min():.3g}/{np.median(f[ok]):.3g}/{f[ok].max():.3g}" if ok.any() else "no valid"
                    if a.dtype.kind in "iu" and f[ok].max() - f[ok].min() < 40:
                        v, c = np.unique(a[ok], return_counts=True); extra += " classes " + ",".join(f"{int(x)}:{n/ok.sum()*100:.1f}%" for x, n in zip(v, c))
                    print(f"   {p} {a.dtype} {a.shape} {extra}")
                    attrs = {k: str(d.attrs[k])[:140] for k in d.attrs if k in ("long_name", "units", "flag_values", "flag_meanings", "definition")}
                    if attrs: print(f"      {attrs}")
    print(f"   ({time.time()-t0:.1f}s)")
