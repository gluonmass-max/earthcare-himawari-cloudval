#!/usr/bin/env python3
"""Fig. 3 (new numbering): detection sensitivity. Merges former Fig. 4 (COT50 surface, M2) and Fig. 5 (aerosol false alarms A2, sub-pixel fraction A7).
(a) COT50 vs VZA x phase (NOAA day/night); (b) COT50 by surface, NOAA day/night + JAXA day; (c) false-alarm fraction vs aerosol load; (d) detection vs in-pixel ATLID cloud fraction.
Inputs: out/exp/m123/m2surf_{vza_x_phase,by_land}.csv, out/exp/main/a2_fa_by_load.csv, out/exp/main/a7_detection.csv.
Output: figures/fig03_detection.{png,pdf}"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, BLUE, ORANGE, AQUA = "#0b0b0b", "#52514e", "#d9d8d4", "#2a78d6", "#eb6834", "#1baf7a"
SER = {"day": ("NOAA day", BLUE), "night": ("NOAA night", ORANGE), "day (JAXA)": ("JAXA day", AQUA)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m2", default="out/exp/m123"); ap.add_argument("--main", default="out/exp/main")
    ap.add_argument("--out", default="figures/fig03_detection"); a = ap.parse_args()
    vp = pd.read_csv(f"{a.m2}/m2surf_vza_x_phase.csv"); land = pd.read_csv(f"{a.m2}/m2surf_by_land.csv")
    a2 = pd.read_csv(f"{a.main}/a2_fa_by_load.csv"); a7 = pd.read_csv(f"{a.main}/a7_detection.csv")
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": INK2})
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6), gridspec_kw={"wspace": 0.30, "hspace": 0.42, "width_ratios": [1.15, 1]})
    axa, axb, axc, axd = axes.ravel()
    # (a) COT50 vs VZA x phase
    bins = ["<40", "40-50", "50-60", ">60"]; x = np.arange(len(bins))
    for dn, ph, color, ls, mk in (("day", "ice", BLUE, "-", "o"), ("night", "ice", ORANGE, "-", "o"), ("day", "liquid", BLUE, "--", "s"), ("night", "liquid", ORANGE, "--", "s")):
        d = vp[(vp["daynight"] == dn) & (vp["phase"] == ph)].set_index("vza_bin").reindex(bins)
        ok = d["COT50"].notna().values
        axa.fill_between(x[ok], d["ci_lo"][ok], d["ci_hi"][ok], color=color, alpha=0.15, lw=0)
        axa.plot(x[ok], d["COT50"][ok], color=color, ls=ls, marker=mk, ms=3.5, lw=1.4, label=f"{dn}, {ph}")
    axa.set_xticks(x); axa.set_xticklabels(["<40°", "40–50°", "50–60°", ">60°"]); axa.set_xlabel("AHI viewing zenith angle")
    axa.set_yscale("log"); axa.set_ylim(0.03, 4.0); axa.set_yticks([0.05, 0.1, 0.2, 0.5, 1.0]); axa.set_yticklabels(["0.05", "0.1", "0.2", "0.5", "1"])
    axa.set_ylabel("COT$_{50}$ (ATLID optical depth)")
    axa.legend(frameon=False, fontsize=6.5, loc="upper left", ncol=2, title="NOAA mask", title_fontsize=6.5)
    # (b) COT50 by surface
    t = land.assign(land=land["land"].astype(str)); cats = ["False", "True"]
    series = [s for s in SER if s in set(t["daynight"])]; w = 0.8 / len(series); xb = np.arange(len(cats))
    for j, s in enumerate(series):
        d = t[t["daynight"] == s].set_index("land").reindex(cats); xx = xb - 0.4 + w * (j + 0.5)
        axb.bar(xx, d["COT50"], w * 0.92, color=SER[s][1], lw=0, label=SER[s][0])
        axb.errorbar(xx, d["COT50"], yerr=[d["COT50"] - d["ci_lo"], d["ci_hi"] - d["COT50"]], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5)
        for xi, v in zip(xx, d["COT50"]):
            axb.text(xi, v * 1.25 if np.isfinite(v) else 0, f"{v:.2f}", ha="center", va="bottom", fontsize=6, color=INK2)
    axb.set_xticks(xb); axb.set_xticklabels(["ocean", "land"]); axb.set_xlabel("surface")
    axb.set_yscale("log"); axb.set_ylim(0.02, 1.0); axb.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5, 1.0]); axb.set_yticklabels(["0.02", "0.05", "0.1", "0.2", "0.5", "1"])
    axb.set_ylabel("COT$_{50}$ (ATLID optical depth)"); axb.legend(frameon=False, fontsize=6.5, loc="upper left")
    # (c) false alarms vs aerosol load
    loads = ["0", "1-5", "6-15", "16-40", ">40"]; xc = np.arange(len(loads))
    for dn, col, lo, hi, color, lab, off in (("day", "noaa_fa", "noaa_lo", "noaa_hi", BLUE, "NOAA day", -0.18), ("night", "noaa_fa", "noaa_lo", "noaa_hi", ORANGE, "NOAA night", 0.0), ("day", "jaxa_fa", "jaxa_lo", "jaxa_hi", AQUA, "JAXA day", 0.18)):
        d = a2[a2["daynight"] == dn].set_index("load").reindex(loads)
        axc.errorbar(xc + off, d[col], yerr=[d[col] - d[lo], d[hi] - d[col]], fmt="o", ms=4, color=color, ecolor=color, elinewidth=0.9, capsize=2, label=lab)
    axc.set_xticks(xc); axc.set_xticklabels(["0", "1–5", "6–15", "16–40", ">40"]); axc.set_xlabel("aerosol loading (ATLID aerosol bins per column)")
    axc.set_ylabel("false-alarm fraction\n(ATLID/CPR-clear columns)"); axc.set_ylim(0, 0.4); axc.legend(frameon=False, fontsize=6.5, loc="center right")
    # (d) detection vs in-pixel fraction
    fb = ["0", "(0,1/3]", "(1/3,1/2]", "(1/2,2/3]", "(2/3,1)", "1"]; xd = np.arange(len(fb))
    for dn, color in (("day", BLUE), ("night", ORANGE)):
        d = a7[a7["daynight"] == dn].set_index("fbin").reindex(fb)
        axd.plot(xd, d["det_rate"], color=color, marker="o", ms=4, lw=1.5, label=f"NOAA mask, {dn}")
        axd.plot(xd, d["mean_prob"], color=color, ls="--", lw=1.0, label=f"NOAA CloudProb., {dn}")
    d = a7[a7["daynight"] == "day"].set_index("fbin").reindex(fb)
    axd.plot(xd, d["jaxa_det_rate"], color=AQUA, marker="s", ms=4, lw=1.5, label="JAXA mask, day")
    axd.axhline(0.5, color=INK2, lw=0.6, ls=":")
    axd.set_xticks(xd); axd.set_xticklabels(["0", "(0, ⅓]", "(⅓, ½]", "(½, ⅔]", "(⅔, 1)", "1"], fontsize=7); axd.set_xlabel("in-pixel ATLID cloud fraction")
    axd.set_ylabel("fraction of pixels flagged cloudy"); axd.set_ylim(0, 1.32); axd.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); axd.legend(frameon=False, fontsize=6.3, loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.8)
    for ax, lab in zip((axa, axb, axc, axd), "abcd"):
        ax.grid(axis="y", color=GRID, lw=0.5, which="major"); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
        ax.text(-0.19 if lab in "cd" else -0.16, 1.02, f"({lab})", transform=ax.transAxes, fontweight="bold")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for ext in ("png", "pdf"): fig.savefig(f"{a.out}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print("saved", a.out)


if __name__ == "__main__":
    main()
