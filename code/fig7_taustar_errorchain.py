#!/usr/bin/env python3
"""Fig. 7: (a) distribution of the equivalent optical depth tau* at which the AHI cloud-top height sits below the ATLID top
(M3, Yellow-Sea prototype frames), day vs night; (b) A3 error-chain decomposition of the CTH error e = e_T + e_P + e_R by subset.
Usage: fig7_taustar_errorchain.py [--m3 out/exp/m123/m3_tau_star_dedup.csv] [--a3 out/exp/a3/a3_summary.csv]
       [--out figures/fig7_taustar_errorchain]
Re-run with --a3 out/exp/main/a3_summary.csv once the full main-period A3 run exists."""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, BLUE, ORANGE, AQUA = "#0b0b0b", "#52514e", "#d9d8d4", "#2a78d6", "#eb6834", "#1baf7a"
SUBSETS = ["all", "day", "night", "thick", "thin", "thin/thick", "thick/thick", "thin/thin", "cloud-influenced", "no cloud", "other"]
SLAB = {"cloud-influenced": "cloud-infl.", "no cloud": "no cloud"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--m3", default="out/exp/m123/m3_tau_star_dedup.csv")
    ap.add_argument("--a3", default="out/exp/a3/a3_summary.csv"); ap.add_argument("--out", default="figures/fig7_taustar_errorchain"); a = ap.parse_args()
    m = pd.read_csv(a.m3, usecols=["night", "ec_class", "dz_km", "tau_star", "censored"])
    below = m[m.dz_km < 0]                                    # AHI height below the ATLID top
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": INK2})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"wspace": 0.3, "width_ratios": [1, 1.35]})
    # (a) CDF of tau* (uncensored) day / night
    grid = np.logspace(-2, 2, 300); txt = []
    for night, c, lab in ((0, ORANGE, "day"), (1, BLUE, "night")):
        d = below[below.night == night]; u = d[d.censored == 0].tau_star.values
        u = np.clip(u, 1e-2, None); cdf = np.searchsorted(np.sort(u), grid, side="right") / len(u)
        ax1.plot(grid, cdf, color=c, lw=1.6, label=f"{lab} (n={len(u)/1e3:.0f}k)")
        med = np.median(u); ax1.plot([med, med], [0, 0.5], color=c, lw=0.8, ls=":")
        txt.append(f"{lab}: median {med:.2f}\n  P(τ*<1) {np.mean(u < 1):.2f}, censored {d.censored.mean():.2f}")
    ax1.axvline(1.0, color=INK2, lw=0.8, ls="--"); ax1.text(1.1, 0.60, "τ* = 1", fontsize=7, color=INK2)
    ax1.set_xscale("log"); ax1.set_xlim(1e-2, 1e2); ax1.set_ylim(0, 1)
    ax1.set_xlabel("τ* (optical depth from ATLID top down to AHI CTH)"); ax1.set_ylabel("Cumulative fraction of columns")
    ax1.grid(axis="y", color=GRID, lw=0.5); ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(fontsize=7, frameon=False, loc="upper left")
    ax1.text(0.98, 0.32, "\n".join(txt), transform=ax1.transAxes, fontsize=5.8, color=INK2, va="top", ha="right")
    ax1.text(-0.02, 1.02, "(a)", transform=ax1.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")
    # (b) error-chain decomposition
    t = pd.read_csv(a.a3).set_index("subset").reindex(SUBSETS)
    x = np.arange(len(SUBSETS)); w = 0.2
    for k, (col, c, lab) in enumerate((("e_mean", INK, "e (total)"), ("e_T_mean", BLUE, "e_T (temperature)"), ("e_P_mean", AQUA, "e_P (assignment)"), ("e_R_mean", ORANGE, "e_R (residual)"))):
        ax2.bar(x + (k - 1.5) * w, t[col], w, color=c, lw=0, label=lab)
    ax2.axhline(0, color=INK2, lw=0.6)
    ytop = max(1.3, t.e_R_mean.max() * 1.9)
    for i, s in enumerate(SUBSETS):
        ax2.text(i, ytop * 0.93, f"{t.dT_K_mean[s]:+.0f}", ha="center", va="top", fontsize=6, color=INK2)
    ax2.set_xticks(x); ax2.set_xticklabels([SLAB.get(s, s) for s in SUBSETS], rotation=40, ha="right", fontsize=6.5)
    ax2.set_ylabel("Mean CTH error component (km)"); ax2.grid(axis="y", color=GRID, lw=0.5); ax2.spines[["top", "right"]].set_visible(False)
    ax2.set_ylim(t.e_T_mean.min() * 1.5, ytop)
    ax2.legend(fontsize=6.5, frameon=False, loc="lower left", ncol=2, columnspacing=1.0)
    ax2.text(-0.02, 1.02, "(b)", transform=ax2.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")
    ax2.set_title(f"A3 error chain (n = {int(t.n['all'])/1e6:.2f} M columns); top row: mean ΔT = T_AHI − T_ref (K)", loc="left", fontsize=7.5)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for ext in ("png", "pdf"): fig.savefig(f"{a.out}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print("saved", a.out); print("\n".join(txt)); print(t[["n", "dT_K_mean", "e_mean", "e_T_mean", "e_P_mean", "e_R_mean"]].round(2).to_string())


if __name__ == "__main__":
    main()
