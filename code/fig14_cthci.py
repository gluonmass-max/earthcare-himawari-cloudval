#!/usr/bin/env python3
"""Frame-bootstrap 95% CI of the monthly NOAA CTH bias (km) for Fig. 14 (same filter as exp_season_baseline.block:
|dt|<=300 s, ATLID-cloudy (ATL_TC), NOAA CTH and reference CTH present). One sequential reader (mlib.load).
Usage: fig14_cthci.py MATCHUP_DIR [--out out/exp/season/sb_monthly_cthci.csv] [--nboot 1000]"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlib import load


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("matchup_dir"); ap.add_argument("--out", default="out/exp/season/sb_monthly_cthci.csv")
    ap.add_argument("--nboot", type=int, default=1000); a = ap.parse_args()
    df = load(a.matchup_dir, ["atl_cloud", "ref_cth", "CloudMask_p", "CldTopHght_p"], need=("CloudMask_p",))
    c = df["atl_cloud"].eq(1) & df["CldTopHght_p"].notna() & df["ref_cth"].notna()
    df = df.loc[c, ["month", "frame", "CldTopHght_p", "ref_cth"]].copy()
    df["e"] = (df["CldTopHght_p"] - df["ref_cth"]) / 1000.0
    rng = np.random.default_rng(0); rows = []
    for m, g in df.groupby("month"):
        fr = g.groupby("frame")["e"].agg(["sum", "count"]); s, n = fr["sum"].values, fr["count"].values; F = len(fr)
        boots = np.empty(a.nboot)
        for b in range(a.nboot):
            idx = rng.integers(0, F, F); boots[b] = s[idx].sum() / n[idx].sum()
        rows.append(dict(month=m, cth_bias=float(g["e"].mean()), lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)),
                         rmse=float(np.sqrt((g["e"] ** 2).mean())), n=int(len(g)), frames=int(F)))
        print(rows[-1], flush=True)
    t = pd.DataFrame(rows); os.makedirs(os.path.dirname(a.out), exist_ok=True); t.to_csv(a.out, index=False); print("saved", a.out)


if __name__ == "__main__":
    main()
