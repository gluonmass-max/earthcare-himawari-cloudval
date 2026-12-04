#!/usr/bin/env python3
"""Number of JSG profiles per EarthCARE frame (from ATL_CTH) -> out/frame_lengths.csv (frame,n_profiles).
Consecutive frames overlap by ~200 profiles (~27 s); mlib.dedupe_overlap() keeps, for each duplicated profile, the copy
farthest from its frame edge, which needs the frame length. Usage: frame_lengths.py [EC_DIR] [OUT_CSV]"""
import glob, os, re, sys, csv, h5py
from concurrent.futures import ProcessPoolExecutor

def one(f):
    with h5py.File(f) as h:
        return re.search(r"_(\d{5}[A-H])\.h5$", f).group(1), h["ScienceData"]["latitude"].shape[0]

if __name__ == "__main__":
    ec = sys.argv[1] if len(sys.argv) > 1 else "./data/earthcare"
    out = sys.argv[2] if len(sys.argv) > 2 else "./out/frame_lengths.csv"
    rows = dict(map(one, sorted(glob.glob(f"{ec}/ATL_CTH_2A/*.h5"))))   # sequential reads
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["frame", "n_profiles"]); w.writerows(sorted(rows.items()))
    print(len(rows), "frames ->", out)
