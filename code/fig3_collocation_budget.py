#!/usr/bin/env python3
"""Fig. 3: M1 collocation error budget for the CTH comparison, by ATLID class.
Input: out/exp/m123/m1_cth_by_class.csv (exp_m1_*). Output: figures/fig3_collocation_budget.{png,pdf}"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, BLUE, ORANGE, AQUA = "#0b0b0b", "#52514e", "#d9d8d4", "#2a78d6", "#eb6834", "#1baf7a"
ORDER = ["thick", "thin", "thick/thick", "thin/thick", "thin/thin", "cloud-influenced", "no cloud"]
LABEL = {"thick": "thick", "thin": "thin", "thick/thick": "thick/\nthick", "thin/thick": "thin/\nthick", "thin/thin": "thin/\nthin",
         "cloud-influenced": "cloud-\ninfl.", "no cloud": "no\ncloud"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("csv", nargs="?", default="out/exp/m123/m1_cth_by_class.csv")
    ap.add_argument("--out", default="figures/fig3_collocation_budget"); a = ap.parse_args()
    t = pd.read_csv(a.csv).set_index("ec_class").loc[ORDER]
    x = np.arange(len(t)); w = 0.38
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": INK2})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"wspace": 0.28, "width_ratios": [1.25, 1]})
    # (a) total variance vs collocation components (stacked)
    ax1.bar(x - w / 2, t["var_D"], w, color=GRID, edgecolor=INK2, lw=0.6, label="total variance of (AHI − ATLID) CTH")
    b_sub = ax1.bar(x + w / 2, t["s2_sub"], w, color=BLUE, lw=0, label="sub-pixel (column-to-column) term")
    ax1.bar(x + w / 2, t["s2_geo"], w, bottom=t["s2_sub"], color=ORANGE, lw=0, label="geolocation / parallax term")
    ax1.bar(x + w / 2, t["s2_time"], w, bottom=t["s2_sub"] + t["s2_geo"], color=AQUA, lw=0, label="time-offset term (≈0)")
    for i, (_, r) in enumerate(t.iterrows()):
        ax1.text(x[i] - w / 2, r["var_D"] + 0.15, f"{r['var_D']:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK2)
        ax1.text(x[i] + w / 2, r["s2_sub"] + r["s2_geo"] + r["s2_time"] + 0.15, f"{100*r['G1_ratio']:.1f}%", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax1.set_ylabel("variance (km$^2$)"); ax1.set_ylim(0, 16.5)
    ax1.set_xticks(x); ax1.set_xticklabels([LABEL[c] for c in t.index], fontsize=7)
    ax1.legend(frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(0.0, 1.0))
    ax1.text(-0.08, 1.02, "(a)", transform=ax1.transAxes, fontweight="bold")
    # (b) collocation floor vs product-reported SD (km)
    ax2.bar(x - w / 2, t["floor"], w, color=BLUE, lw=0, label="collocation floor √(Σ terms)")
    ax2.bar(x + w / 2, t["prod_sd"], w, color=INK2, lw=0, label="product-reported SD (ZcError)")
    ax2.bar(x + w / 2, np.sqrt(t["var_D"]), w, fill=False, edgecolor=INK, lw=0.7, ls="--", label="observed SD √var")
    ax2.set_ylabel("km"); ax2.set_ylim(0, 4.6)
    ax2.set_xticks(x); ax2.set_xticklabels([LABEL[c] for c in t.index], fontsize=7)
    ax2.legend(frameon=False, fontsize=6.5, loc="upper left")
    ax2.text(-0.1, 1.02, "(b)", transform=ax2.transAxes, fontweight="bold")
    for ax in (ax1, ax2):
        ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for ext in ("png", "pdf"): fig.savefig(f"{a.out}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print("saved", a.out)


if __name__ == "__main__":
    main()
