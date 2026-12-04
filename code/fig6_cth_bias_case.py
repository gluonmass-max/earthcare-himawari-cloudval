#!/usr/bin/env python3
"""Fig. 6: (a) NOAA/JAXA CTH bias and (b) RMSE by ATLID cloud class (main period), (c) case ATLID classification curtain
with NOAA and JAXA cloud-top heights overlaid.
Usage: fig6_cth_bias_case.py [--frame 11239D] [--cls-csv out/exp/full_main_by_class.csv] [--out figures/fig6_cth_bias_case]"""
import argparse, glob, os, sys
import numpy as np, pandas as pd, h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
sys.path.insert(0, os.path.dirname(__file__))

INK, INK2, GRID, BLUE, ORANGE, AQUA = "#0b0b0b", "#52514e", "#d9d8d4", "#2a78d6", "#eb6834", "#1baf7a"
ORDER = ["thick", "thin", "thin/thick", "thick/thick", "thin/thin", "cloud-influenced", "no cloud", "other"]
LABEL = {"cloud-influenced": "cloud-infl.", "no cloud": "no cloud"}


def panel_bars(ax, t, col, jcol, ylab, letter):
    x = np.arange(len(ORDER)); w = 0.27
    for k, (dn, c, off) in enumerate((("day", BLUE, -w), ("night", "#8fb8ea", 0.0))):
        v = [t.loc[(t.cls == o) & (t.daynight == dn), col].squeeze() for o in ORDER]
        ax.bar(x + off, v, w, color=c, lw=0, label=f"NOAA {dn}")
    v = [t.loc[(t.cls == o) & (t.daynight == "day"), jcol].squeeze() for o in ORDER]
    ax.bar(x + w, v, w, color=ORANGE, lw=0, label="JAXA day")
    ax.axhline(0, color=INK2, lw=0.6); ax.set_xticks(x); ax.set_xticklabels([LABEL.get(o, o) for o in ORDER], fontsize=6.5, rotation=35, ha="right")
    ax.set_ylabel(ylab); ax.grid(axis="y", color=GRID, lw=0.5); ax.spines[["top", "right"]].set_visible(False)
    ax.text(-0.02, 1.02, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")


def curtain(ax, frame, ec_dir="data/earthcare/ATL_TC__2A", mdir="data/matchup", letter="(c)"):
    df = pd.read_parquet(f"{mdir}/match_{frame}.parquet")
    df = df[df["dt_s"].abs() <= 300].sort_values("profile")
    f = glob.glob(f"{ec_dir}/*_{frame}.h5")[0]
    i0, i1 = int(df.profile.min()), int(df.profile.max()) + 1
    with h5py.File(f) as h:
        sd = h["ScienceData"]; cls = sd["classification"][i0:i1].astype(int); hgt = sd["height"][i0:i1] / 1000.0
        lat = sd["latitude"][i0:i1]
    # categories: 0 clear, 1 liquid, 2 supercooled, 3 ice, 4 aerosol, 5 noise/attenuated, 6 surface/missing
    cat = np.full(cls.shape, 0, int)
    cat[cls == 1] = 1; cat[cls == 2] = 2; cat[cls == 3] = 3; cat[(cls >= 10) & (cls <= 15)] = 4; cat[cls >= 20] = 4
    cat[cls == -1] = 5; cat[cls <= -2] = 6; cat[cls >= 100] = 0
    cmap = ListedColormap(["#ffffff", "#2a78d6", "#1baf7a", "#b7c9e8", "#d9b382", "#bdbdbd", "#4a4a4a"])
    norm = BoundaryNorm(np.arange(-0.5, 7.5), cmap.N)
    hcol = np.nanmean(hgt, axis=0)                      # heights vary little along track: use the mean grid for pcolormesh
    X = np.r_[lat[0] - (lat[1] - lat[0]) / 2, (lat[1:] + lat[:-1]) / 2, lat[-1] + (lat[-1] - lat[-2]) / 2]
    Y = np.r_[hcol[0] + (hcol[0] - hcol[1]) / 2, (hcol[1:] + hcol[:-1]) / 2, hcol[-1] - (hcol[-2] - hcol[-1]) / 2]
    ax.pcolormesh(X, Y, cat.T, cmap=cmap, norm=norm, shading="flat", rasterized=True)
    pl = df.profile.values - i0; latp = lat[pl]
    mn = df.CloudMask_p.ge(2) & df.CldTopHght_p.notna()
    ax.plot(latp[mn], df.CldTopHght_p.values[mn] / 1000.0, ".", color=ORANGE, ms=2.2, mew=0, label="NOAA CTH")
    if "jx_clth_p" in df:
        mj = df.jx_cm_p.ge(2) & df.jx_clth_p.notna()
        ax.plot(latp[mj], df.jx_clth_p.values[mj] / 1000.0, ".", color=INK, ms=1.6, mew=0, label="JAXA CTH")
    ax.set_ylim(0, 18); ax.set_xlim(min(lat[0], lat[-1]), max(lat[0], lat[-1]))
    ax.set_xlabel("Latitude (°N)"); ax.set_ylabel("Height (km)")
    ax.spines[["top", "right"]].set_visible(False)
    hand = [Patch(color=c, label=l) for c, l in (("#2a78d6", "liquid"), ("#1baf7a", "supercooled"), ("#b7c9e8", "ice"), ("#d9b382", "aerosol"), ("#bdbdbd", "attenuated/noise"))]
    hand += [plt.Line2D([], [], ls="", marker=".", color=ORANGE, ms=6, label="NOAA CTH"), plt.Line2D([], [], ls="", marker=".", color=INK, ms=5, label="JAXA CTH")]
    ax.legend(handles=hand, ncol=4, fontsize=6.5, loc="upper left", frameon=True, framealpha=0.9, edgecolor="none", handlelength=1.2, columnspacing=1.0)
    ax.text(-0.02, 1.02, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")
    ax.set_title(f"Frame {frame}, {pd.Timestamp(df.t_utc.iloc[0]):%Y-%m-%d %H:%M} UTC (ATLID target classification)", loc="left", fontsize=8)
    return len(df), int(mn.sum())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--frame", default="11239D"); ap.add_argument("--cls-csv", default="out/exp/full_main_by_class.csv")
    ap.add_argument("--out", default="figures/fig6_cth_bias_case"); a = ap.parse_args()
    t = pd.read_csv(a.cls_csv)
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": INK2})
    fig = plt.figure(figsize=(7.2, 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.35], hspace=0.42, wspace=0.28)
    ax1 = fig.add_subplot(gs[0, 0]); ax2 = fig.add_subplot(gs[0, 1]); ax3 = fig.add_subplot(gs[1, :])
    panel_bars(ax1, t, "cth_bias", "jx_cth_bias", "CTH bias (km)", "(a)")
    panel_bars(ax2, t, "cth_rmse", "jx_cth_rmse", "CTH RMSE (km)", "(b)")
    ax1.legend(fontsize=6.5, frameon=False, loc="lower left")
    for o, xx in zip(ORDER, range(len(ORDER))):
        n = int(t.loc[(t.cls == o), "cth_n"].sum()); ax2.text(xx, ax2.get_ylim()[1] * 0.98, f"{n/1e3:.0f}k", ha="center", va="top", fontsize=5.5, color=INK2)
    n, ncld = curtain(ax3, a.frame)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for ext in ("png", "pdf"): fig.savefig(f"{a.out}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print("saved", a.out, "profiles", n, "noaa cloudy", ncld)


if __name__ == "__main__":
    main()
