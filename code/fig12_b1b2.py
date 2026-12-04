#!/usr/bin/env python3
"""Fig. 12: reference-free uncertainty models (B1 classifiers, B2 CQR intervals), leave-one-month-out, main period.
(a) B1 reliability (det, cth); (b) B1 permutation importance det; (c) same for cth; (d) B2 90% interval coverage per
held-out month (CQR, raw quantiles, product ZcError); (e) B2 interval width per month; (f) B2 gain-share importance.
Usage: fig12_b1b2.py [--dir out/exp] [--prefix1 b1_main] [--prefix2 b2_main] [--out figures/fig12_b1b2]"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, BLUE, ORANGE, AQUA = "#0b0b0b", "#52514e", "#d9d8d4", "#2a78d6", "#eb6834", "#1baf7a"
NICE = {"jit_prob_range": "jit. prob range", "jit_prob_mean": "jit. prob mean", "jit_cth_dev": "jit. CTH dev.",
        "jit_cth_std": "jit. CTH std", "jit_type_n_diff": "jit. type changes", "jx_dcth": "JAXA−NOAA CTH",
        "CldTopTemp": "CldTopTemp", "CldTopPres": "CldTopPres", "CldTopHght": "CldTopHght", "CldTopEmss": "CldTopEmss",
        "CloudProbability": "CloudProbability", "CldOptDpth": "CldOptDpth", "InverFlag": "InverFlag", "sza": "SZA", "vza": "VZA"}


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)


def hbar(ax, imp, col, title, xlab, k=10):
    t = imp.head(k).iloc[::-1]; y = np.arange(len(t))
    ax.barh(y, t.iloc[:, 1], 0.7, color=col, xerr=t["std"] if "std" in t else None, error_kw=dict(lw=0.6, ecolor=INK))
    ax.set_yticks(y); ax.set_yticklabels([NICE.get(f, f) for f in t["feature"]], fontsize=6.5)
    ax.set_xlabel(xlab); ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, loc="left", fontsize=8)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="out/exp"); ap.add_argument("--prefix1", default="b1_main")
    ap.add_argument("--prefix2", default="b2_main"); ap.add_argument("--out", default="figures/fig12_b1b2"); a = ap.parse_args()
    rel = pd.read_csv(f"{a.dir}/{a.prefix1}_reliability.csv"); lomo1 = pd.read_csv(f"{a.dir}/{a.prefix1}_lomo.csv")
    imp_det = pd.read_csv(f"{a.dir}/{a.prefix1}_det_importance.csv"); imp_cth = pd.read_csv(f"{a.dir}/{a.prefix1}_cth_importance.csv")
    lomo2 = pd.read_csv(f"{a.dir}/{a.prefix2}_lomo.csv", dtype={"month": str}); imp2 = pd.read_csv(f"{a.dir}/{a.prefix2}_importance.csv")
    pooled = lomo1[lomo1["month"].astype(str).isin(["all", "pooled"])].set_index(["target", "variant"])
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": INK2})
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0), gridspec_kw={"wspace": 0.7, "hspace": 0.5}); axes = axes.ravel()

    # (a) reliability
    ax = axes[0]; ax.plot([0, 1], [0, 1], color=INK2, lw=0.6, ls="--")
    for tg, col, lab in (("det", BLUE, "P(mask error)"), ("cth", ORANGE, "P(|CTH err| > 2 km)")):
        r = rel[(rel["target"] == tg) & (rel["variant"] == "full")].sort_values("pred")
        e = pooled.loc[(tg, "full"), "ece"]; a0 = pooled.loc[(tg, "full"), "auc"]; eb = pooled.loc[(tg, "baseline_product"), "ece"]; ab = pooled.loc[(tg, "baseline_product"), "auc"]
        ax.plot(r["pred"], r["obs"], color=col, lw=1.3, marker="o", ms=np.nan, label=f"{lab}\nAUC {a0:.2f}, ECE {e:.3f}")
        ax.scatter(r["pred"], r["obs"], s=3 + 40 * r["n"] / r["n"].max(), color=col, zorder=3, lw=0)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_xlabel("predicted probability"); ax.set_ylabel("observed frequency")
    ax.legend(frameon=False, fontsize=6, loc="lower right", handlelength=1.2); style(ax)
    ax.set_title("(a) B1 reliability (hold-out months)", loc="left", fontsize=8)

    hbar(axes[1], imp_det, BLUE, "(b) B1 det. importance", "AUC drop (permutation)")
    hbar(axes[2], imp_cth, ORANGE, "(c) B1 CTH importance", "AUC drop (permutation)")

    # (d)/(e) B2 monthly coverage and width
    m = lomo2[(lomo2["variant"] == "full") & (lomo2["month"] != "pooled")].sort_values("month"); x = np.arange(len(m))
    lab = [f"{s[:4]}-{s[4:]}" for s in m["month"]]; pooled2 = lomo2[(lomo2["variant"] == "full") & (lomo2["month"] == "pooled")].iloc[0]
    ax = axes[3]
    ax.axhline(0.9, color=INK2, lw=0.7, ls="--")
    ax.plot(x, m["cov_cqr"], color=BLUE, lw=1.4, marker="o", ms=3, label=f"CQR (pooled {pooled2['cov_cqr']:.3f})")
    ax.plot(x, m["cov_raw"], color=AQUA, lw=1.0, marker="s", ms=2.5, label=f"raw quantiles ({pooled2['cov_raw']:.3f})")
    ax.plot(x, m["cov_prod"], color=ORANGE, lw=1.0, marker="^", ms=2.5, label=f"product ±1.645·ZcError ({pooled2['cov_prod']:.3f})")
    ax.set_ylim(0.6, 1.0); ax.set_ylabel("coverage of 90% interval"); ax.set_xticks(x); ax.set_xticklabels(lab, rotation=90, fontsize=6)
    ax.legend(frameon=False, fontsize=5.6, loc="lower left"); style(ax); ax.set_title("(d) B2 coverage per held-out month", loc="left", fontsize=8)
    ax = axes[4]
    ax.plot(x, m["width_cqr"], color=BLUE, lw=1.4, marker="o", ms=3, label=f"CQR (pooled {pooled2['width_cqr']:.1f} km)")
    ax.plot(x, m["width_prod"], color=ORANGE, lw=1.0, marker="^", ms=2.5, label=f"product ({pooled2['width_prod']:.1f} km)")
    ax.set_ylim(0, 12); ax.set_ylabel("mean interval width (km)"); ax.set_xticks(x); ax.set_xticklabels(lab, rotation=90, fontsize=6)
    ax.legend(frameon=False, fontsize=5.6, loc="lower left"); style(ax); ax.set_title("(e) B2 interval width", loc="left", fontsize=8)
    hbar(axes[5], imp2, AQUA, "(f) B2 importance", "share of total gain")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for ext in ("png", "pdf"): fig.savefig(f"{a.out}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print("saved", a.out)
    print(pooled[["auc", "ece", "n"]].round(3).to_string()); print(pooled2[["cov_cqr", "cov_raw", "cov_prod", "width_cqr", "width_prod", "rmse_gain"]].round(3).to_string())


if __name__ == "__main__":
    main()
