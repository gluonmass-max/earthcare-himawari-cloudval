#!/usr/bin/env python3
"""List the 10-min AHI slots used by the matchup parquets of a month (day frames only by default), in the CSV format
accepted by dl_ptree.py --frames-csv (columns frame,daynight,ys_in) so the P-Tree CLP files can be fetched.
Usage: ptree_slots.py MATCHUP_DIR OUT_CSV --month YYYYMM [--all]"""
import argparse, glob, os
import pandas as pd


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("matchup_dir"); ap.add_argument("out_csv"); ap.add_argument("--month", required=True)
    ap.add_argument("--all", action="store_true", help="include night slots too")
    a = ap.parse_args()
    slots = set()
    for f in glob.glob(os.path.join(a.matchup_dir, "match_*.parquet")):
        df = pd.read_parquet(f, columns=["slot_t", "sza", "t_utc"])
        if f"{df['t_utc'].iloc[0]:%Y%m}" != a.month: continue
        for s, g in df.groupby("slot_t"):
            if a.all or (g["sza"] < 85).mean() > 0.2:
                slots.add(s)
    with open(a.out_csv, "w") as fh:
        fh.write("frame,daynight,ys_in\n")
        for s in sorted(slots): fh.write(f"x,day,{s:%Y-%m-%d %H:%M:%S}\n")
    print(f"{len(slots)} slots -> {a.out_csv}")


if __name__ == "__main__":
    main()
