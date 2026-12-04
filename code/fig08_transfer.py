#!/usr/bin/env python3
"""New main-text Fig. 8: reference-free error prediction (B1/B2, no_geo variants) and full-disk transfer.
(a) B1 reliability (det, cth) on held-out months; (b) B1 permutation importance (det, cth; same no_geo variant, scripts/b1_importance_nogeo.py);
(c) full-disk B1 P(|CTH err| > 2 km); (d) full-disk B2 90% CQR interval width.  Merges former Fig. 12 and Fig. 13.
Usage: fig08_transfer.py [--dir out/exp] [--prefix1 b1_nogeo] [--npz figures/fig13_fulldisk_nogeo.npz] [--out figures/fig08_transfer]"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gs

INK, INK2, GRID, BLUE, ORANGE = "#0b0b0b", "#52514e", "#d9d8d4", "#2a78d6", "#eb6834"
NICE = {"jit_prob_range": "jit. prob range", "jit_prob_mean": "jit. prob mean", "jit_cth_dev": "jit. CTH dev.", "jit_cth_std": "jit. CTH std",
        "jit_type_n_diff": "jit. type changes", "jx_dcth": "JAXA−NOAA CTH", "sza": "SZA", "vza": "VZA", "land": "land flag"}
DOM = (100.0, 150.0, 20.0, 50.0)


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)


def hbar(ax, imp, col, title, k=8):
    t = imp[~imp["feature"].isin(["lat", "lon"])].head(k).iloc[::-1]; y = np.arange(len(t))
    ax.barh(y, t["auc_drop"], 0.7, color=col, xerr=t["std"], error_kw=dict(lw=0.6, ecolor=INK))
    ax.set_yticks(y); ax.set_yticklabels([NICE.get(f, f) for f in t["feature"]], fontsize=6.5)
    ax.set_xlabel("AUC drop (permutation)", fontsize=7); ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False); ax.set_title(title, loc="left", fontsize=8); ax.tick_params(axis="x", labelsize=6.5)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="out/exp"); ap.add_argument("--prefix1", default="b1_nogeo")
    ap.add_argument("--prefix2", default="b2_nogeo"); ap.add_argument("--variant", default="no_geo")
    ap.add_argument("--npz", default="figures/fig13_fulldisk_nogeo.npz"); ap.add_argument("--title", default="Himawari-9 2026-01-15 05:00 UTC")
    ap.add_argument("--out", default="figures/fig08_transfer"); a = ap.parse_args()
    rel = pd.read_csv(f"{a.dir}/{a.prefix1}_reliability.csv"); lomo1 = pd.read_csv(f"{a.dir}/{a.prefix1}_lomo.csv")
    imp_det = pd.read_csv(f"{a.dir}/{a.prefix1}_det_importance.csv"); imp_cth = pd.read_csv(f"{a.dir}/{a.prefix1}_cth_importance.csv")
    lomo2 = pd.read_csv(f"{a.dir}/{a.prefix2}_lomo.csv", dtype={"month": str})
    pooled = lomo1[lomo1["month"].astype(str).isin(["all", "pooled"])].set_index(["target", "variant"])
    p2 = lomo2[(lomo2["variant"] == a.variant) & (lomo2["month"] == "pooled")].iloc[0]
    z = np.load(a.npz); lat, lon = z["lat"], z["lon"]
    inside = (lon >= DOM[0]) & (lon <= DOM[1]) & (lat >= DOM[2]) & (lat <= DOM[3])
    import cartopy.crs as ccrs, cartopy
    cartopy.config["data_dir"] = "./.cache/cartopy"
    proj = ccrs.Geostationary(central_longitude=140.7, satellite_height=35785831.0); ext = (-5500e3, 5500e3, -5500e3, 5500e3)

    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": INK2})
    fig = plt.figure(figsize=(7.2, 6.6))
    g = gs.GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.25], hspace=0.30, wspace=0.42, left=0.07, right=0.98, top=0.96, bottom=0.03)
    # (a) reliability
    ax = fig.add_subplot(g[0, 0]); ax.plot([0, 1], [0, 1], color=INK2, lw=0.6, ls="--")
    prox = []
    for tg, col, lab in (("det", BLUE, "P(mask error)"), ("cth", ORANGE, "P(|CTH err| > 2 km)")):
        r = rel[(rel["target"] == tg) & (rel["variant"] == a.variant)].sort_values("pred")
        e, a0 = pooled.loc[(tg, a.variant), "ece"], pooled.loc[(tg, a.variant), "auc"]
        eb, ab = pooled.loc[(tg, "baseline_product"), "ece"], pooled.loc[(tg, "baseline_product"), "auc"]
        ax.plot(r["pred"], r["obs"], color=col, lw=1.3, label=f"{lab}: AUC {a0:.2f}, ECE {e:.3f}"); prox.append(f"{ab:.2f}/{eb:.2f}")
        ax.scatter(r["pred"], r["obs"], s=3 + 40 * r["n"] / r["n"].max(), color=col, zorder=3, lw=0)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_xlabel("predicted probability"); ax.set_ylabel("observed frequency")
    ax.legend(frameon=False, fontsize=5.8, loc="lower right", handlelength=1.2); style(ax)
    ax.set_title("(a) B1 reliability, held-out months", loc="left", fontsize=8)
    ax.text(0.03, 0.97, f"product proxies (AUC/ECE): {prox[0]}, {prox[1]}\nB2 CQR: 90% coverage {p2['cov_cqr']:.3f}, width {p2['width_cqr']:.1f} km\n"
            f"product ±1.645·ZcError: {p2['cov_prod']:.3f}, {p2['width_prod']:.1f} km\nRMSE gain of B2 median {100*p2['rmse_gain']:.0f}%",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.8, color=INK2)
    # (b) importance, two sub-panels
    sg = g[0, 1].subgridspec(1, 2, wspace=1.05)
    hbar(fig.add_subplot(sg[0]), imp_det, BLUE, "(b) B1 importance: mask error")
    hbar(fig.add_subplot(sg[1]), imp_cth, ORANGE, "      CTH error")
    # (c)/(d) full-disk maps
    panels = [("p_cth", "(c) B1: P(|CTH error| > 2 km), cloudy pixels", "magma_r", 0, 1), ("b2_width_km", "(d) B2: 90% CQR interval width (km)", "magma_r", 0, 12)]
    stats = {}
    for j, (key, title, cmap, v0, v1) in enumerate(panels):
        ax = fig.add_subplot(g[1, j], projection=proj)
        m = z[key].astype(np.float32); stats[key] = (float(np.nanmean(m)), float(np.nanmean(m[inside])))
        cm = plt.get_cmap(cmap).copy(); cm.set_bad((0, 0, 0, 0))
        im = ax.imshow(m, origin="upper", extent=ext, transform=proj, cmap=cm, vmin=v0, vmax=v1, interpolation="nearest")
        ov = np.zeros(m.shape + (4,), np.float32); ov[..., :3] = 1.0; ov[..., 3] = np.where(np.isfinite(m) & ~inside, 0.62, 0.0)
        ax.imshow(ov, origin="upper", extent=ext, transform=proj, interpolation="nearest")
        ax.coastlines("110m", lw=0.35, color=INK2); ax.set_global()
        ax.plot([DOM[0], DOM[1], DOM[1], DOM[0], DOM[0]], [DOM[2], DOM[2], DOM[3], DOM[3], DOM[2]], transform=ccrs.PlateCarree(), color=INK, lw=0.7, ls="--")
        ax.set_title(title, loc="left", fontsize=7.5, pad=2); ax.spines["geo"].set_linewidth(0.3); ax._is_map = True
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.7, pad=0.03, aspect=35); cb.ax.tick_params(labelsize=6.5)
        cb.set_label(f"disk mean {stats[key][0]:.2f}, inside box {stats[key][1]:.2f}", fontsize=6.5, color=INK2)
    yt = max(ax_.get_position().y1 for ax_ in fig.axes if getattr(ax_, "_is_map", False)) + 0.035
    fig.text(0.5, yt, a.title + " — dashed box: training domain; muted outside = extrapolation", ha="center", fontsize=6.5, color=INK2)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for ext_ in ("png", "pdf"): fig.savefig(f"{a.out}.{ext_}", dpi=300, bbox_inches="tight", facecolor="white")
    print("saved", a.out); print(pooled[["auc", "ece", "n"]].round(3).to_string())
    print(p2[["cov_cqr", "width_cqr", "cov_prod", "width_prod", "rmse_gain"]].round(3).to_string()); print(stats)


if __name__ == "__main__":
    main()
