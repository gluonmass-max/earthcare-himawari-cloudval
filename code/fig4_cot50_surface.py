#!/usr/bin/env python3
"""Fig. 4: COT50 detection-threshold surface (optical depth at which 50 % of ATLID cloudy columns are flagged cloudy).
Inputs: out/exp/m123/m2surf_{vza_x_phase,by_land,by_season}.csv. Output: figures/fig4_cot50_surface.{png,pdf}"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, BLUE, ORANGE, AQUA = "#0b0b0b", "#52514e", "#d9d8d4", "#2a78d6", "#eb6834", "#1baf7a"
SER = {"day": ("NOAA day", BLUE), "night": ("NOAA night", ORANGE), "day (JAXA)": ("JAXA day", AQUA)}


def grouped(ax, t, cat_col, cats, cat_labels):
    series = [s for s in SER if s in set(t["daynight"])]
    w = 0.8 / len(series); x = np.arange(len(cats))
    for j, s in enumerate(series):
        d = t[t["daynight"] == s].set_index(cat_col).reindex(cats)
        xx = x - 0.4 + w * (j + 0.5)
        ax.bar(xx, d["COT50"], w * 0.92, color=SER[s][1], lw=0, label=SER[s][0])
        ax.errorbar(xx, d["COT50"], yerr=[d["COT50"] - d["ci_lo"], d["ci_hi"] - d["COT50"]], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5)
    ax.set_xticks(x); ax.set_xticklabels(cat_labels)
    ax.set_yscale("log"); ax.set_ylim(0.02, 1.0); ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5, 1.0]); ax.set_yticklabels(["0.02", "0.05", "0.1", "0.2", "0.5", "1"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="out/exp/m123"); ap.add_argument("--out", default="figures/fig4_cot50_surface"); a = ap.parse_args()
    vp = pd.read_csv(f"{a.dir}/m2surf_vza_x_phase.csv"); land = pd.read_csv(f"{a.dir}/m2surf_by_land.csv"); sea = pd.read_csv(f"{a.dir}/m2surf_by_season.csv")
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": INK2})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.32, "width_ratios": [1.3, 1, 1.15]})
    # (a) VZA x phase, NOAA day/night
    ax = axes[0]; bins = ["<40", "40-50", "50-60", ">60"]; x = np.arange(len(bins))
    for dn, ph, color, ls, mk in (("day", "ice", BLUE, "-", "o"), ("night", "ice", ORANGE, "-", "o"), ("day", "liquid", BLUE, "--", "s"), ("night", "liquid", ORANGE, "--", "s")):
        d = vp[(vp["daynight"] == dn) & (vp["phase"] == ph)].set_index("vza_bin").reindex(bins)
        ok = d["COT50"].notna().values
        ax.fill_between(x[ok], d["ci_lo"][ok], d["ci_hi"][ok], color=color, alpha=0.15, lw=0)
        ax.plot(x[ok], d["COT50"][ok], color=color, ls=ls, marker=mk, ms=3.5, lw=1.4, label=f"{dn}, {ph}")
    ax.set_xticks(x); ax.set_xticklabels(["<40°", "40–50°", "50–60°", ">60°"]); ax.set_xlabel("AHI viewing zenith angle")
    ax.set_yscale("log"); ax.set_ylim(0.03, 4.0); ax.set_yticks([0.05, 0.1, 0.2, 0.5, 1.0]); ax.set_yticklabels(["0.05", "0.1", "0.2", "0.5", "1"])
    ax.set_ylabel("COT$_{50}$ (ATLID optical depth)"); ax.legend(frameon=False, fontsize=6.5, loc="upper left", ncol=2, title="NOAA mask", title_fontsize=6.5)
    # (b) surface
    grouped(axes[1], land.assign(land=land["land"].astype(str)), "land", ["False", "True"], ["ocean", "land"]); axes[1].set_xlabel("surface")
    # (c) season
    grouped(axes[2], sea, "season", ["MAM", "JJA", "SON", "DJF"], ["MAM", "JJA", "SON", "DJF"]); axes[2].set_xlabel("season")
    axes[2].legend(frameon=False, fontsize=6.5, loc="upper left")
    for ax, lab in zip(axes, "abc"):
        ax.grid(axis="y", color=GRID, lw=0.5, which="major"); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
        ax.text(-0.14 if lab == "a" else -0.1, 1.02, f"({lab})", transform=ax.transAxes, fontweight="bold")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for ext in ("png", "pdf"): fig.savefig(f"{a.out}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print("saved", a.out)


if __name__ == "__main__":
    main()
