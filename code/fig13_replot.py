#!/usr/bin/env python3
"""Fig. 13 re-plot from the saved full-disk npz (no inference): six panels, training domain (20-50N, 100-150E) outlined,
model panels (c)-(f) desaturated outside the domain (extrapolation), tight layout.
Usage: fig13_replot.py [--npz figures/fig13_fulldisk.npz] [--out figures/fig13_fulldisk]
       [--title "Himawari-9 2026-01-15 05:00 UTC"]"""
import argparse, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba

DOM = (100.0, 150.0, 20.0, 50.0)   # lon0, lon1, lat0, lat1


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--npz", default="figures/fig13_fulldisk.npz")
    ap.add_argument("--out", default="figures/fig13_fulldisk"); ap.add_argument("--title", default="Himawari-9 2026-01-15 05:00 UTC")
    a = ap.parse_args()
    z = np.load(a.npz); lat, lon = z["lat"], z["lon"]
    inside = (lon >= DOM[0]) & (lon <= DOM[1]) & (lat >= DOM[2]) & (lat <= DOM[3])
    import cartopy.crs as ccrs, cartopy
    cartopy.config["data_dir"] = "./.cache/cartopy"
    proj = ccrs.Geostationary(central_longitude=140.7, satellite_height=35785831.0); ext = (-5500e3, 5500e3, -5500e3, 5500e3)
    panels = [("cloudprob", "(a) NOAA CloudProbability", "Blues", 0, 1, False), ("own_proxy", "(b) product-own error proxy (p if clear, 1−p if cloudy)", "magma_r", 0, 0.5, False),
              ("p_det", "(c) B1: P(cloud-mask error)", "magma_r", 0, 0.5, True), ("p_cth", "(d) B1: P(|CTH error| > 2 km), cloudy", "magma_r", 0, 1, True),
              ("b2_q50_km", "(e) B2: median CTH error q50 (km), cloudy", "RdBu_r", -6, 6, True), ("b2_width_km", "(f) B2: 90% CQR interval width (km)", "magma_r", 0, 12, True)]
    panels = [p for p in panels if p[0] in z.files]; nr = (len(panels) + 1) // 2
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(nr, 2, figsize=(7.2, 3.1 * nr), subplot_kw={"projection": proj}, gridspec_kw={"wspace": 0.02, "hspace": 0.12}); axes = axes.ravel()
    stats = {}
    for ax, (key, title, cmap, v0, v1, model) in zip(axes, panels):
        m = z[key].astype(np.float32); stats[key] = (np.nanmean(m), np.nanmean(m[inside]))
        cm = plt.get_cmap(cmap).copy(); cm.set_bad((0, 0, 0, 0))
        im = ax.imshow(m, origin="upper", extent=ext, transform=proj, cmap=cm, vmin=v0, vmax=v1, interpolation="nearest")
        if model:   # desaturate outside the training domain: white overlay with alpha, keeps the pattern visible but muted
            ov = np.zeros(m.shape + (4,), np.float32); ov[..., :3] = 1.0; ov[..., 3] = np.where(np.isfinite(m) & ~inside, 0.62, 0.0)
            ax.imshow(ov, origin="upper", extent=ext, transform=proj, interpolation="nearest")
        ax.coastlines("110m", lw=0.35, color="#52514e"); ax.set_global()
        ax.plot([DOM[0], DOM[1], DOM[1], DOM[0], DOM[0]], [DOM[2], DOM[2], DOM[3], DOM[3], DOM[2]], transform=ccrs.PlateCarree(), color="#0b0b0b", lw=0.7, ls="--")
        ax.set_title(title, loc="left", fontsize=7.5, pad=2)
        cb = fig.colorbar(im, ax=ax, shrink=0.72, pad=0.015, aspect=28); cb.ax.tick_params(labelsize=6.5)
        ax.spines["geo"].set_linewidth(0.3)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for ext_ in ("png", "pdf"): fig.savefig(f"{a.out}.{ext_}", dpi=250, bbox_inches="tight", facecolor="white")
    print("saved", a.out); print({k: (round(float(v[0]), 3), round(float(v[1]), 3)) for k, v in stats.items()}, "(disk mean, in-domain mean)")


if __name__ == "__main__":
    main()
