#!/usr/bin/env python3
"""Fig. 11: three-tier reference ladder ATLID -> MSI -> AHI (A1, Yellow-Sea 608-frame subset, full period).
(a) POD/FAR/HSS of the three pairings (daytime, 95% frame-bootstrap CI); (b) share of AHI misses / false alarms that MSI
shares, by uppermost ATLID class (daytime); (c) CTH bias vs ATLID of MSI and AHI, and AHI vs MSI, by class.
Usage: fig11_msi_overlap.py [--dir out/exp] [--out figures/fig11_msi_overlap]"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, BLUE, ORANGE, AQUA = "#0b0b0b", "#52514e", "#d9d8d4", "#2a78d6", "#eb6834", "#1baf7a"
PAIRS = [("MSI_vs_ATLID", "MSI vs ATLID", BLUE), ("AHI_vs_ATLID", "AHI vs ATLID", ORANGE), ("AHI_vs_MSI", "AHI vs MSI", AQUA)]
CLS = ["thick", "thick/thick", "thin", "thin/thick", "thin/thin", "cloud-influenced", "other", "no cloud"]


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="out/exp"); ap.add_argument("--out", default="figures/fig11_msi_overlap"); a = ap.parse_args()
    det = pd.read_csv(f"{a.dir}/a1_detection.csv").set_index("daynight")
    byc = pd.read_csv(f"{a.dir}/a1_detection_by_class.csv"); cth = pd.read_csv(f"{a.dir}/a1_cth.csv")
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": INK2})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), gridspec_kw={"wspace": 0.75, "width_ratios": [1, 1.2, 1.1]})

    # (a) scores, daytime
    ax = axes[0]; d = det.loc["day"]; w = 0.26; x = np.arange(3)
    for i, (k, lab, col) in enumerate(PAIRS):
        v = [d[f"{k}_{s}"] for s in ("POD", "FAR", "HSS")]
        lo = [d[f"{k}_{s}_lo"] for s in ("POD", "FAR", "HSS")]; hi = [d[f"{k}_{s}_hi"] for s in ("POD", "FAR", "HSS")]
        err = np.array([np.array(v) - np.array(lo), np.array(hi) - np.array(v)])
        ax.bar(x + (i - 1) * w, v, w * 0.92, color=col, label=lab, yerr=err, error_kw=dict(lw=0.7, capsize=1.5, ecolor=INK))
    ax.set_xticks(x); ax.set_xticklabels(["POD", "FAR", "HSS"]); ax.set_ylim(0, 1); ax.set_ylabel("score")
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1); style(ax)
    ax.set_title(f"(a) Day scores, n = {int(d['n'])/1e3:.0f}k", loc="left", fontsize=8)

    # (b) shared misses / false alarms by class, daytime
    ax = axes[1]; b = byc[byc["daynight"] == "day"].set_index("cls").reindex(CLS); y = np.arange(len(CLS)); h = 0.38
    ax.barh(y + h / 2, b["miss_shared_with_MSI"], h * 0.92, color=BLUE, label="AHI misses also missed by MSI")
    ax.barh(y - h / 2, b["fa_shared_with_MSI"], h * 0.92, color=ORANGE, label="AHI false alarms also cloudy in MSI")
    ax.set_yticks(y); ax.set_yticklabels([f"{c} ({n/1e3:.0f}k)" for c, n in zip(CLS, b["n"])], fontsize=7); ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel("shared fraction")
    ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)
    ax.set_title("(b) AHI errors shared with MSI (day)", loc="left", fontsize=8)

    # (c) CTH ladder by class (both retrievals available; daytime if present)
    ax = axes[2]; dn = "day" if (cth["daynight"] == "day").any() else "all"
    c = cth[cth["daynight"] == dn].set_index("cls").reindex(CLS); y = np.arange(len(CLS)); h = 0.27
    ax.barh(y - h, c["msi_bias"], h * 0.92, color=BLUE, label="MSI − ATLID")
    ax.barh(y, c["ahi_bias"], h * 0.92, color=ORANGE, label="AHI − ATLID")
    ax.barh(y + h, c["ahi_vs_msi_bias"], h * 0.92, color=AQUA, label="AHI − MSI")
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels([]); ax.invert_yaxis(); ax.set_xlabel("CTH bias (km)")
    ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)
    ax.set_title(f"(c) CTH bias by class ({dn})", loc="left", fontsize=8)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for ext in ("png", "pdf"): fig.savefig(f"{a.out}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print("saved", a.out, "| cth daynight used:", dn)
    print(c[["n", "msi_bias", "ahi_bias", "ahi_vs_msi_bias"]].round(2).to_string())


if __name__ == "__main__":
    main()
