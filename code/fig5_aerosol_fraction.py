#!/usr/bin/env python3
"""Fig. 5: (a) false-alarm fraction in ATLID/CPR-clear columns vs aerosol loading (A2); (b) detection rate vs in-pixel ATLID cloud fraction (A7).
Inputs: out/exp/main/a2_fa_by_load.csv, out/exp/main/a7_detection.csv. Output: figures/fig5_aerosol_fraction.{png,pdf}"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, BLUE, ORANGE, AQUA = "#0b0b0b", "#52514e", "#d9d8d4", "#2a78d6", "#eb6834", "#1baf7a"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="out/exp/main"); ap.add_argument("--out", default="figures/fig5_aerosol_fraction"); a = ap.parse_args()
    a2 = pd.read_csv(f"{a.dir}/a2_fa_by_load.csv"); a7 = pd.read_csv(f"{a.dir}/a7_detection.csv")
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": INK2})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"wspace": 0.28})
    # (a)
    loads = ["0", "1-5", "6-15", "16-40", ">40"]; x = np.arange(len(loads))
    for dn, col, lo, hi, color, lab, off in (("day", "noaa_fa", "noaa_lo", "noaa_hi", BLUE, "NOAA day", -0.18), ("night", "noaa_fa", "noaa_lo", "noaa_hi", ORANGE, "NOAA night", 0.0), ("day", "jaxa_fa", "jaxa_lo", "jaxa_hi", AQUA, "JAXA day", 0.18)):
        d = a2[a2["daynight"] == dn].set_index("load").reindex(loads)
        ax1.errorbar(x + off, d[col], yerr=[d[col] - d[lo], d[hi] - d[col]], fmt="o", ms=4, color=color, ecolor=color, elinewidth=0.9, capsize=2, label=lab)
    ax1.set_xticks(x); ax1.set_xticklabels(["0", "1–5", "6–15", "16–40", ">40"]); ax1.set_xlabel("aerosol loading (ATLID aerosol bins per column)")
    ax1.set_ylabel("false-alarm fraction (cloud flagged in clear column)"); ax1.set_ylim(0, 0.4)
    ax1.legend(frameon=False, fontsize=7, loc="center right")
    # (b)
    fb = ["0", "(0,1/3]", "(1/3,1/2]", "(1/2,2/3]", "(2/3,1)", "1"]; x = np.arange(len(fb))
    for dn, color in (("day", BLUE), ("night", ORANGE)):
        d = a7[a7["daynight"] == dn].set_index("fbin").reindex(fb)
        ax2.plot(x, d["det_rate"], color=color, marker="o", ms=4, lw=1.5, label=f"NOAA mask, {dn}")
        ax2.plot(x, d["mean_prob"], color=color, ls="--", lw=1.0, marker="none", label=f"NOAA CloudProbability, {dn}")
    d = a7[a7["daynight"] == "day"].set_index("fbin").reindex(fb)
    ax2.plot(x, d["jaxa_det_rate"], color=AQUA, marker="s", ms=4, lw=1.5, label="JAXA mask, day")
    ax2.axhline(0.5, color=INK2, lw=0.6, ls=":")
    ax2.set_xticks(x); ax2.set_xticklabels(["0", "(0, ⅓]", "(⅓, ½]", "(½, ⅔]", "(⅔, 1)", "1"]); ax2.set_xlabel("in-pixel ATLID cloud fraction (2–5 columns per 2-km pixel)")
    ax2.set_ylabel("fraction of pixels flagged cloudy"); ax2.set_ylim(0, 1.0)
    ax2.legend(frameon=False, fontsize=6.5, loc="upper left")
    for ax, lab in zip((ax1, ax2), "ab"):
        ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
        ax.text(-0.13, 1.02, f"({lab})", transform=ax.transAxes, fontweight="bold")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for ext in ("png", "pdf"): fig.savefig(f"{a.out}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print("saved", a.out)


if __name__ == "__main__":
    main()
