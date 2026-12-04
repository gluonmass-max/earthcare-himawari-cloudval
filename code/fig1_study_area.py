#!/usr/bin/env python3
"""Fig. 1 (draft): study area and sampling.
(a) map of the East-Asia box with the EarthCARE ground tracks of one month (June 2025), Himawari viewing zenith angle
    contours, the Yellow-Sea box (EBD/MSI/AM-CTH subset) and the Himawari sub-satellite longitude;
(b) EarthCARE frames per month crossing the box (ATL_CTH), split by descending (day) / ascending (night) passes, with
    the ATL_CTH processing-baseline periods and the Himawari-8 backup period (NOAA products) marked.
Profile totals count frame overlaps (~200 profiles between consecutive frames) once.
Usage: fig1_study_area.py [--ec data/earthcare] [--out figures/fig1_study_area]
"""
import argparse, glob, os, sys, re
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy; cartopy.config["data_dir"] = "./.cache/cartopy"
import cartopy.crs as ccrs, cartopy.feature as cfeature
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ahi_geo import viewing_zenith

BOX = (100, 150, 20, 50); YS = (117, 127, 32, 41)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
BLUE, BLUE_LT, ORANGE, AQUA = "#2a78d6", "#7aaee9", "#eb6834", "#1baf7a"   # reference palette slots 1-3 (+ light blue step)
NAME = re.compile(r"ECA_EX(\w{2})_ATL_CTH_2A_(\d{8})T\d{6}Z_\d{8}T\d{6}Z_(\d{5})([A-H])\.h5")


def frame_info(path):
    """In-box profiles of one frame: thinned (lat, lon) for plotting, time keys for de-duplication, count."""
    x0, x1, y0, y1 = BOX
    with h5py.File(path) as h:
        sd = h["ScienceData"]; lat = sd["latitude"][...]; lon = sd["longitude"][...]; t = sd["time"][...]
    k = (lat > y0) & (lat < y1) & (lon > x0) & (lon < x1)
    return lat[k][::10], lon[k][::10], np.rint(t[k] * 10).astype(np.int64)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ec", default="data/earthcare")
    ap.add_argument("--out", default="figures/fig1_study_area"); a = ap.parse_args()
    files = sorted(glob.glob(f"{a.ec}/ATL_CTH_2A/*.h5"))
    res = [frame_info(f) for f in files]          # sequential reads (storage prefers sequential I/O)
    nraw = sum(r[2].size for r in res)
    nprof = np.unique(np.concatenate([r[2] for r in res])).size
    meta = []
    for f, r in zip(files, res):
        m = NAME.search(os.path.basename(f))
        if m and r[2].size >= 50:
            meta.append(dict(baseline=m.group(1), date=pd.Timestamp(m.group(2)), half=m.group(4), lat=r[0], lon=r[1]))
    meta = pd.DataFrame(meta)
    meta["day"] = meta["half"].isin(list("DE"))
    meta["pass"] = np.where(meta["day"], "Descending (day)", "Ascending (night)")
    meta["month"] = meta["date"].dt.to_period("M")
    pm = meta.groupby(["month", "pass"]).size().unstack(fill_value=0)[["Descending (day)", "Ascending (night)"]]

    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig = plt.figure(figsize=(7.2, 7.9))

    # (a) map
    ax = fig.add_axes([0.07, 0.39, 0.88, 0.56], projection=ccrs.PlateCarree())
    ax.set_extent([BOX[0] - 1, BOX[1] + 1, BOX[2] - 1.5, BOX[3] + 1], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f1f0ec", edgecolor="none", zorder=0)
    for _, r in meta[meta["month"] == pd.Period("2025-06")].iterrows():
        ax.plot(r["lon"], r["lat"], color=BLUE if r["day"] else BLUE_LT, lw=0.6, transform=ccrs.PlateCarree(), zorder=1)
    ax.coastlines("50m", linewidth=0.5, color=INK2, zorder=2)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.3, edgecolor=INK2, zorder=2)
    gl, gt = np.meshgrid(np.linspace(BOX[0] - 1, BOX[1] + 1, 300), np.linspace(BOX[2] - 1.5, BOX[3] + 1, 200))
    cs = ax.contour(gl, gt, viewing_zenith(gt, gl), levels=[30, 40, 50, 60, 70], colors=ORANGE, linewidths=0.9,
                    transform=ccrs.PlateCarree(), zorder=3)
    ax.clabel(cs, fmt="%d°", fontsize=7, inline=True)
    for (x0, x1, y0, y1), col, ls in ((BOX, INK, "-"), (YS, AQUA, "--")):
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=col, lw=1.4, ls=ls, transform=ccrs.PlateCarree(), zorder=4)
    ax.text(YS[0] + 0.3, YS[3] + 0.4, "Yellow-Sea box (EBD, MSI, AM-CTH)", color=INK, fontsize=7, zorder=5,
            transform=ccrs.PlateCarree(), bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
    ax.plot(140.7, BOX[2] - 1.0, marker="^", color=INK, ms=6, transform=ccrs.PlateCarree(), zorder=6)
    ax.text(140.0, BOX[2] - 1.2, "Himawari sub-satellite point 140.7°E", fontsize=7, color=INK, ha="right", transform=ccrs.PlateCarree(), zorder=6)
    ax.plot([], [], color=BLUE, lw=1.2, label="EarthCARE descending (day, ~05–07 UTC)")
    ax.plot([], [], color=BLUE_LT, lw=1.2, label="EarthCARE ascending (night, ~16–18 UTC)")
    ax.plot([], [], color=ORANGE, lw=0.9, label="Himawari viewing zenith angle")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.03), fontsize=7, frameon=True, framealpha=0.92, edgecolor="none")
    g = ax.gridlines(draw_labels=True, linewidth=0.3, color=GRID, xlocs=range(100, 151, 10), ylocs=range(20, 51, 10))
    g.top_labels = g.right_labels = False
    ax.set_title(f"(a) Study area (100–150°E, 20–50°N) and EarthCARE tracks of June 2025", loc="left", fontsize=8.5, color=INK)

    # (b) frames per month
    ax2 = fig.add_axes([0.09, 0.09, 0.86, 0.21])
    x = np.arange(len(pm)); w = 0.4
    for i, (col, c) in enumerate((("Descending (day)", BLUE), ("Ascending (night)", BLUE_LT))):
        ax2.bar(x + (i - 0.5) * w, pm[col].values, width=w - 0.04, color=c, label=col, zorder=3)
    ax2.set_xticks(x); ax2.set_xticklabels([p.strftime("%Y-%m") for p in pm.index.to_timestamp()], rotation=90, fontsize=7)
    ax2.set_ylabel("frames"); ax2.grid(axis="y", color=GRID, lw=0.5, zorder=0); ax2.spines[["top", "right"]].set_visible(False)
    months = [p.to_timestamp() for p in pm.index]

    def xpos(ts):                                    # fractional bar-axis position of a timestamp
        i = max(k for k, m in enumerate(months) if m <= ts)
        return i - 0.5 + (ts - months[i]) / pd.Timedelta(days=months[i].days_in_month)
    top = pm.values.max(); ymax = top * 1.6; ax2.set_ylim(0, ymax); ax2.set_yticks([0, 50, 100, 150])
    h8 = (xpos(pd.Timestamp("2025-10-12 17:10")), xpos(pd.Timestamp("2025-11-26")))
    ax2.axvspan(*h8, color=ORANGE, alpha=0.18, lw=0, zorder=1)
    ax2.text(h8[1] + 0.1, top * 1.08, "Himawari-8 backup (NOAA products)", ha="left", va="bottom", fontsize=6.5, color=INK)
    bl = meta.groupby("baseline")["date"].agg(["min", "max"]).sort_values("min")
    for b, r in bl.iterrows():
        x0, x1 = xpos(r["min"]), xpos(r["max"] + pd.Timedelta(days=1))
        ax2.plot([x0 + 0.03, x1 - 0.03], [top * 1.42] * 2, color=INK2, lw=0.8, solid_capstyle="butt")
        for xx in (x0 + 0.03, x1 - 0.03): ax2.plot([xx, xx], [top * 1.38, top * 1.46], color=INK2, lw=0.8)
        ax2.text((x0 + x1) / 2, top * 1.47, b, ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.0, 0.86), frameon=False, fontsize=7, ncol=2)
    ax2.set_title(f"(b) Frames crossing the box per month and ATL_CTH baselines ({nprof:,} JSG profiles in total)",
                  loc="left", fontsize=8.5, color=INK)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{a.out}.{ext}", dpi=300, facecolor="white")
    pm.to_csv(a.out + "_frames_per_month.csv"); bl.to_csv(a.out + "_baselines.csv")
    print(f"profiles {nprof} (raw incl. frame overlaps {nraw}), frames {len(meta)}"); print(bl)


if __name__ == "__main__":
    main()
