#!/usr/bin/env python3
"""Per-month coverage of the matchup library (frame overlaps removed via mlib.load): frames, profiles, day share,
AHI-matched profiles, Himawari-8 share, JAXA-matched (daytime), processing baselines -> out/library_coverage.csv + print.
Usage: library_coverage.py [MATCHUP_DIR] [OUT_CSV]"""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlib import load

mdir = sys.argv[1] if len(sys.argv) > 1 else "data/matchup"
out = sys.argv[2] if len(sys.argv) > 2 else "out/library_coverage.csv"
df = load(mdir, ["CloudMask_p", "jx_cm_p", "ahi_sat"], maxdt=1e9)
df["ahi_ok"] = df["CloudMask_p"].ge(0)
df["h8"] = df["ahi_ok"] & df["ahi_sat"].eq(8)
df["jx_ok"] = df["jx_cm_p"].ge(0)
g = df.groupby("month").agg(frames=("frame", "nunique"), profiles=("frame", "size"), day_share=("day", "mean"),
                            ahi_matched=("ahi_ok", "sum"), h8_profiles=("h8", "sum"), jaxa_matched=("jx_ok", "sum"),
                            baselines=("baseline", lambda s: ",".join(sorted(set(s)))))
g["ahi_frac"] = g["ahi_matched"] / g["profiles"]
tot = g[["frames", "profiles", "ahi_matched", "h8_profiles", "jaxa_matched"]].sum()
g.loc["total"] = list(tot[["frames", "profiles"]]) + [df["day"].mean()] + list(tot[["ahi_matched", "h8_profiles", "jaxa_matched"]]) + \
                 [",".join(sorted(set(df["baseline"])))] + [tot["ahi_matched"] / tot["profiles"]]
g.to_csv(out)
pd.set_option("display.width", 200); print(g.round(3).to_string())
