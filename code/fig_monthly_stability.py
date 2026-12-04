#!/usr/bin/env python3
"""Fig. 14 (draft): month-by-month stability of the NOAA scores (HSS, FAR, CTH bias) with 95% frame-bootstrap CIs,
baseline periods and the Himawari-8 backup period marked. Input: <prefix>_monthly.csv from exp_season_baseline.py.
Usage: fig_monthly_stability.py MONTHLY_CSV [--out figures/fig14_monthly_stability]"""
import argparse, os, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, BLUE, ORANGE, AQUA = "#0b0b0b", "#52514e", "#d9d8d4", "#2a78d6", "#eb6834", "#1baf7a"


def ci(s):
    m = re.match(r"([-\d.]+) \[([-\d.]+), ([-\d.]+)\]", str(s)); return [float(x) for x in m.groups()]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("--out", default="figures/fig14_monthly_stability"); ap.add_argument("--cthci", default="out/exp/season/sb_monthly_cthci.csv"); a = ap.parse_args()
    t = pd.read_csv(a.csv, dtype={"month": str}).sort_values("month")
    x = np.arange(len(t)); lab = [f"{m[:4]}-{m[4:]}" for m in t["month"]]
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": INK2})
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.2), sharex=True, gridspec_kw={"hspace": 0.12})
    for ax, (col, ylab, color) in zip(axes, (("HSS", "HSS", BLUE), ("FAR", "FAR", ORANGE), ("cth_bias", "CTH bias (km)", AQUA))):
        if col == "cth_bias":
            v = t[col].values; lo = hi = v
            if os.path.exists(a.cthci):
                c = pd.read_csv(a.cthci, dtype={"month": str}).set_index("month").reindex(t["month"])
                v, lo, hi = c["cth_bias"].values, c["lo"].values, c["hi"].values
        else:
            arr = np.array([ci(s) for s in t[col]]); v, lo, hi = arr.T
        ax.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0)
        ax.plot(x, v, color=color, lw=1.5, marker="o", ms=3.5)
        ax.set_ylabel(ylab); ax.grid(axis="y", color=GRID, lw=0.5); ax.spines[["top", "right"]].set_visible(False)
        for i in np.flatnonzero(t["sat"].astype(str).str.contains("8")):
            ax.axvspan(i - 0.5, i + 0.5, color=ORANGE, alpha=0.10, lw=0)
    ax = axes[0]; ymax = ax.get_ylim()[1]
    bl = t["baselines"].str.split(",").str[0]
    for b in bl.unique():
        idx = np.flatnonzero(bl == b); ax.text(idx.mean(), ymax, b, ha="center", va="bottom", fontsize=7, color=INK2)
        ax.plot([idx[0] - 0.4, idx[-1] + 0.4], [ymax, ymax], color=INK2, lw=0.8, clip_on=False)
    axes[0].text(np.flatnonzero(t["sat"].astype(str).str.contains("8")).mean(), axes[0].get_ylim()[0], "Himawari-8", ha="center", va="bottom", fontsize=6.5, color=ORANGE)
    axes[-1].set_xticks(x); axes[-1].set_xticklabels(lab, rotation=90, fontsize=7)
    axes[0].set_title("Monthly NOAA scores vs ATLID (bands: 95% frame-bootstrap CI); ATL_CTH baselines on top, Himawari-8 months shaded", loc="left", fontsize=8.5)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for ext in ("png", "pdf"): fig.savefig(f"{a.out}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print("saved", a.out)


if __name__ == "__main__":
    main()
