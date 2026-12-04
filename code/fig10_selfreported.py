#!/usr/bin/env python3
"""Fig. 10: reliability of the products' self-reported uncertainties (main period, A4).
(a) NOAA CloudProbability reliability diagram vs ATLID cloud occurrence; (b) NOAA ZcError spread-skill: fraction of columns
with |CTH error| <= ZcError and RMSE/ZcError ratio per ZcError bin; (c) JAXA cloud-mask confidence vs ATLID cloud occurrence,
with NOAA CloudHgtQF CTH statistics as text.
Usage: fig10_selfreported.py [--prefix out/exp/a4_main] [--out figures/fig10_selfreported]"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, BLUE, ORANGE, AQUA = "#0b0b0b", "#52514e", "#d9d8d4", "#2a78d6", "#eb6834", "#1baf7a"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--prefix", default="out/exp/a4_main"); ap.add_argument("--out", default="figures/fig10_selfreported"); a = ap.parse_args()
    cp = pd.read_csv(f"{a.prefix}_cloudprob.csv"); zc = pd.read_csv(f"{a.prefix}_zcerror.csv"); jx = pd.read_csv(f"{a.prefix}_jaxa_conf.csv"); qf = pd.read_csv(f"{a.prefix}_CloudHgtQF_p.csv")
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": INK2})
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.42, "width_ratios": [1.1, 1.1, 0.8]})
    # (a) reliability diagram
    ax1.plot([0, 1], [0, 1], color=GRID, lw=1.0)
    for dn, c, lab in (("all", INK, "all"), ("day", ORANGE, "day"), ("night", BLUE, "night")):
        d = cp[cp.daynight == dn]; ax1.plot(d.mean_prob, d.obs_freq, "-o", color=c, lw=1.3 if dn == "all" else 0.9, ms=3, mew=0, label=lab)
    d = cp[cp.daynight == "all"]; frac = d.n / d.n.sum()
    ax1.bar((d.bin_lo + d.bin_hi) / 2, frac * 0.35, width=0.09, bottom=0, color=GRID, lw=0, zorder=0)
    ax1.text(0.97, 0.26, "grey bars: pixel share\nper bin (× 0.35)", fontsize=5.8, color=INK2, ha="right")
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1); ax1.set_xlabel("NOAA CloudProbability"); ax1.set_ylabel("ATLID cloud frequency")
    ax1.grid(axis="y", color=GRID, lw=0.5); ax1.spines[["top", "right"]].set_visible(False); ax1.legend(fontsize=6.5, frameon=False, loc="upper left")
    ax1.text(-0.02, 1.02, "(a)", transform=ax1.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")
    # (b) ZcError spread-skill
    for dn, c, lab in (("all", INK, "all"), ("day", ORANGE, "day"), ("night", BLUE, "night")):
        d = zc[zc.daynight == dn].sort_values("zc_mean")
        ax2.plot(d.zc_mean, d.frac_within_1sigma, "-o", color=c, lw=1.3 if dn == "all" else 0.9, ms=3, mew=0, label=f"{lab}: P(|e| ≤ ZcError)")
    d = zc[zc.daynight == "all"].sort_values("zc_mean")
    ax2.plot(d.zc_mean, d.rmse / d.zc_mean / 10, "--s", color=AQUA, lw=1.0, ms=3, mew=0, label="RMSE / ZcError (÷10), all")
    ax2.axhline(0.683, color=GRID, lw=1.0); ax2.text(0.65, 0.70, "nominal 0.68 (1σ)", fontsize=6.2, color=INK2)
    ax2.set_xscale("log"); ax2.set_xlim(0.6, 12); ax2.set_ylim(0, 1); ax2.set_xlabel("ZcError (km, bin mean)"); ax2.set_ylabel("Fraction / ratio")
    ax2.set_xticks([1, 2, 5, 10]); ax2.set_xticklabels(["1", "2", "5", "10"])
    ax2.grid(axis="y", color=GRID, lw=0.5); ax2.spines[["top", "right"]].set_visible(False); ax2.legend(fontsize=5.8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, columnspacing=1.0)
    ax2.text(-0.02, 1.02, "(b)", transform=ax2.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")
    # (c) JAXA confidence
    ax3.bar(jx.jx_conf, jx.obs_cloud_freq, 0.6, color=ORANGE, lw=0)
    for _, r in jx.iterrows(): ax3.text(r.jx_conf, 0.02, f"{int(r.n)/1e3:.0f}k", ha="center", va="bottom", fontsize=5.5, color="white", rotation=90)
    ax3.set_xticks(jx.jx_conf); ax3.set_xticklabels(["0\nclear", "1", "2", "3\ncloudy"], fontsize=7)
    ax3.set_ylim(0, 1.3); ax3.set_xlabel("JAXA cloud-mask confidence"); ax3.set_ylabel("ATLID cloud frequency (day)")
    ax3.grid(axis="y", color=GRID, lw=0.5); ax3.spines[["top", "right"]].set_visible(False)
    q = {int(r.flag): r for _, r in qf.iterrows()}
    ax3.text(0.02, 0.98, "NOAA CloudHgtQF (CTH bias / RMSE, km)\n" + "\n".join(f"QF {k}: {q[k].bias:+.1f} / {q[k].rmse:.1f}  (n {int(q[k].n)/1e3:.0f}k)" for k in sorted(q)),
             transform=ax3.transAxes, fontsize=5.6, color=INK2, va="top")
    ax3.text(-0.02, 1.02, "(c)", transform=ax3.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for ext in ("png", "pdf"): fig.savefig(f"{a.out}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print("saved", a.out)


if __name__ == "__main__":
    main()
