#!/usr/bin/env python3
"""Fig. 9: cloud-top phase. (a) ice-vs-liquid and supercooled-water detection scores (POD, FAR, HSS, 95% frame-bootstrap CI);
(b) glaciation curves: ATLID (reference) and NOAA ice fraction versus temperature, binned by AHI cloud-top temperature (dashed)
and by ERA5 temperature at the ATLID cloud top (solid).
Usage: fig9_phase.py [--s45 out/exp/main] [--a3 out/exp/a3/a3_ice_vs_Tref.csv] [--out figures/fig9_phase]
Re-run with --a3 out/exp/main/a3_ice_vs_Tref.csv once the full main-period A3 run exists."""
import argparse, os, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, BLUE, ORANGE, AQUA = "#0b0b0b", "#52514e", "#d9d8d4", "#2a78d6", "#eb6834", "#1baf7a"


def ci(s):
    m = re.match(r"([-\d.]+) \[([-\d.]+), ([-\d.]+)\]", str(s)); return [float(x) for x in m.groups()]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--s45", default="out/exp/main"); ap.add_argument("--a3", default="out/exp/a3/a3_ice_vs_Tref.csv")
    ap.add_argument("--out", default="figures/fig9_phase"); a = ap.parse_args()
    il = pd.read_csv(f"{a.s45}/s45_ice_liquid.csv"); sc = pd.read_csv(f"{a.s45}/s45_supercooled.csv")
    IL = lambda prod, sub: il[(il["product"] == prod) & (il.subset == sub)].iloc[0]
    rows = [("all", IL("NOAA", "all"), ("POD_ice", "FAR_ice", "HSS")), ("day", IL("NOAA", "day"), ("POD_ice", "FAR_ice", "HSS")),
            ("night", IL("NOAA", "night"), ("POD_ice", "FAR_ice", "HSS")), ("single\nlayer", IL("NOAA", "single layer"), ("POD_ice", "FAR_ice", "HSS")),
            ("day", IL("JAXA", "day"), ("POD_ice", "FAR_ice", "HSS")),
            ("all", sc[sc.subset == "all"].iloc[0], ("POD", "FAR", "HSS")), ("day", sc[sc.subset == "day"].iloc[0], ("POD", "FAR", "HSS")),
            ("night", sc[sc.subset == "night"].iloc[0], ("POD", "FAR", "HSS"))]
    groups = [(0, 3, "NOAA ice vs liquid"), (4, 4, "JAXA"), (5, 7, "NOAA supercooled")]
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": INK2})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"wspace": 0.28, "width_ratios": [1.3, 1]})
    x = np.arange(len(rows)); w = 0.26
    for k, (lab, c) in enumerate((("POD", BLUE), ("FAR", ORANGE), ("HSS", AQUA))):
        v = np.array([ci(r[cols[k]]) for _, r, cols in rows])
        ax1.bar(x + (k - 1) * w, v[:, 0], w, color=c, lw=0, label=lab)
        ax1.errorbar(x + (k - 1) * w, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5)
    for v in (3.5, 4.5): ax1.axvline(v, color=GRID, lw=0.8)
    for i0, i1, lab in groups: ax1.text((i0 + i1) / 2, 1.0, lab, ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax1.set_xticks(x); ax1.set_xticklabels([f"{r[0]}\n{int(r[1].n)/1e3:.0f}k" for r in rows], fontsize=6)
    ax1.set_ylim(0, 1); ax1.set_ylabel("Score"); ax1.grid(axis="y", color=GRID, lw=0.5); ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(fontsize=7, frameon=False, loc="upper right", ncol=3, columnspacing=1.0, bbox_to_anchor=(1.0, 0.99))
    ax1.text(-0.02, 1.08, "(a)", transform=ax1.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")
    # (b) glaciation curves
    ctt = pd.read_csv(f"{a.s45}/s45_ice_vs_ctt.csv"); ctt = ctt[ctt.daynight == "all"]
    era = pd.read_csv(a.a3)
    nmin = 2000
    c1, c2 = ctt[ctt.n >= nmin], era[era.n >= nmin]
    ax2.plot(c2.T_mid, c2.ref_ice, color=INK, lw=1.6, label="ATLID, ERA5 T at top")
    ax2.plot(c2.T_mid, c2.noaa_ice, color=ORANGE, lw=1.6, label="NOAA ice, ERA5 T at top")
    ax2.plot(c1.T_mid, c1.ref_ice, color=INK, lw=1.2, ls="--", label="ATLID, AHI CTT")
    ax2.plot(c1.T_mid, c1.noaa_ice, color=ORANGE, lw=1.2, ls="--", label="NOAA ice, AHI CTT")
    ax2.plot(c1.T_mid, c1.ref_supercooled, color=AQUA, lw=1.0, ls="--", label="ATLID supercooled, AHI CTT")
    for T, lab in ((233.15, "233 K"), (273.15, "273 K")):
        ax2.axvline(T, color=GRID, lw=0.8); ax2.text(T + 0.5, 0.5, lab, fontsize=6.5, color=INK2, rotation=90, va="center")
    ax2.set_xlim(200, 295); ax2.set_ylim(0, 1.02); ax2.set_xlabel("Temperature (K)"); ax2.set_ylabel("Ice fraction")
    ax2.grid(axis="y", color=GRID, lw=0.5); ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(fontsize=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, handlelength=1.8, columnspacing=1.2)
    ax2.text(-0.02, 1.08, "(b)", transform=ax2.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for ext in ("png", "pdf"): fig.savefig(f"{a.out}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print("saved", a.out)
    # 50 % glaciation temperatures (linear interpolation on the binned curves)
    def t50(t, f):
        t, f = np.asarray(t), np.asarray(f); i = np.flatnonzero((f[:-1] >= 0.5) & (f[1:] < 0.5))
        if len(i) == 0: return np.nan
        i = i[0]; return t[i] + (0.5 - f[i]) * (t[i + 1] - t[i]) / (f[i + 1] - f[i])
    print(f"T50 ATLID|ERA5 {t50(c2.T_mid, c2.ref_ice):.1f} K, NOAA|ERA5 {t50(c2.T_mid, c2.noaa_ice):.1f} K, ATLID|CTT {t50(c1.T_mid, c1.ref_ice):.1f} K, NOAA|CTT {t50(c1.T_mid, c1.noaa_ice):.1f} K")


if __name__ == "__main__":
    main()
