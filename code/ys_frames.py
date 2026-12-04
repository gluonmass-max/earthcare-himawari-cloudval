#!/usr/bin/env python3
"""List EarthCARE frames whose track actually crosses a lat/lon box, from ATL_CTH files (small, one per frame).
Usage: ys_frames.py ATL_CTH_DIR OUT_CSV [--box 117,127,32,41] [--min-profiles 100]
Columns: frame, daynight, baseline, ys_in (UTC), ys_out, n_profiles, lat_in, lat_out, lon_mean, ahi_slot (HHMM of 10-min slot
containing ys_in), file. 'daynight' = day for descending frames (letters C-F?), here: D/E -> day, A/B -> night (East Asia)."""
import sys, os, glob, re, csv, argparse, datetime as dt
import numpy as np, h5py

EPOCH = dt.datetime(2000, 1, 1)
PAT = re.compile(r"ECA_(\w{4})_ATL_CTH_2A_(\d{8}T\d{6}Z)_(\d{8}T\d{6}Z)_(\d{5}[A-H])")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cth_dir"); ap.add_argument("out_csv")
    ap.add_argument("--box", default="117,127,32,41"); ap.add_argument("--min-profiles", type=int, default=100)
    a = ap.parse_args(); x0, x1, y0, y1 = [float(v) for v in a.box.split(",")]
    rows = []; nbad = 0
    for f in sorted(glob.glob(os.path.join(a.cth_dir, "*.h5"))):
        m = PAT.search(os.path.basename(f))
        if not m: continue
        bl, _, _, fr = m.groups()
        try:
            with h5py.File(f, "r") as h:
                sd = h["ScienceData"]; la = sd["latitude"][...]; lo = sd["longitude"][...]; t = sd["time"][...]
        except Exception as e:
            nbad += 1; print("BAD", f, e, file=sys.stderr); continue
        k = (la > y0) & (la < y1) & (lo > x0) & (lo < x1)
        if k.sum() < a.min_profiles: continue
        t0 = EPOCH + dt.timedelta(seconds=float(t[k].min())); t1 = EPOCH + dt.timedelta(seconds=float(t[k].max()))
        rows.append(dict(frame=fr, daynight="day" if fr[-1] in "CDEF" else "night", baseline=bl[2:],
                         ys_in=t0.strftime("%Y-%m-%d %H:%M:%S"), ys_out=t1.strftime("%Y-%m-%d %H:%M:%S"), n_profiles=int(k.sum()),
                         lat_in=round(float(la[k][0]), 2), lat_out=round(float(la[k][-1]), 2), lon_mean=round(float(lo[k].mean()), 2),
                         ahi_slot=t0.strftime("%H%M")[:3] + "0", file=os.path.basename(f)))
    rows.sort(key=lambda r: r["ys_in"])
    with open(a.out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    months = {}
    for r in rows: months[r["ys_in"][:7]] = months.get(r["ys_in"][:7], 0) + 1
    print(f"{len(rows)} frames cross box {a.box} ({sum(r['daynight']=='day' for r in rows)} day), {nbad} bad files; per month:",
          " ".join(f"{k}:{v}" for k, v in sorted(months.items())))


if __name__ == "__main__":
    main()
