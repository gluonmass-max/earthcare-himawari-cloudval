#!/usr/bin/env python3
"""Fig. 8: multilayer (overlap) clouds. (a) where the AHI CTH falls relative to the ATLID layers; (b) CTH error multilayer vs single layer;
(c) overlap-type detection scores. Inputs: out/exp/main/s44_{cth_layer,cth_error,overlap_detection}.csv. Output: figures/fig8_multilayer.{png,pdf}"""
import argparse, os, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, BLUE, ORANGE, AQUA = "#0b0b0b", "#52514e", "#d9d8d4", "#2a78d6", "#eb6834", "#1baf7a"
CLS = ["thick", "thin", "thick/thick", "thin/thick", "thin/thin", "cloud-influenced", "no cloud", "other"]


def ci(s):
    m = re.match(r"([-\d.]+) \[([-\d.]+), ([-\d.]+)\]", str(s)); return [float(v) for v in m.groups()]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="out/exp/main"); ap.add_argument("--out", default="figures/fig8_multilayer"); a = ap.parse_args()
    lay = pd.read_csv(f"{a.dir}/s44_cth_layer.csv"); err = pd.read_csv(f"{a.dir}/s44_cth_error.csv"); ovl = pd.read_csv(f"{a.dir}/s44_overlap_detection.csv")
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": INK2})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), gridspec_kw={"wspace": 0.75, "width_ratios": [1.35, 0.75, 1.0]})
    # (a) stacked horizontal bars; NOAA per class = day+night pooled (weighted by n)
    rows = [("NOAA, all columns", lay[(lay["product"] == "NOAA") & (lay["cls"] == "all")].iloc[0])]
    nn = lay[(lay["product"] == "NOAA") & (lay["cls"] != "all")]
    for c in CLS:
        d = nn[nn["cls"] == c]; w = d["n"] / d["n"].sum()
        rows.append((f"   {c}", pd.Series({"n": d["n"].sum(), "upper": (d["upper"] * w).sum(), "between": (d["between"] * w).sum(), "lower": (d["lower"] * w).sum()})))
    rows.append(("JAXA, all (day)", lay[lay["product"] == "JAXA"].iloc[0]))
    ax = axes[0]; y = np.arange(len(rows))[::-1]
    for key, color, lab in (("upper", BLUE, "at upper layer (≥ top − 1 km)"), ("between", GRID, "between layers"), ("lower", ORANGE, "at/below lower layer")):
        left = np.zeros(len(rows)) if key == "upper" else (np.array([r["upper"] for _, r in rows]) if key == "between" else np.array([r["upper"] + r["between"] for _, r in rows]))
        ax.barh(y, [r[key] for _, r in rows], left=left, color=color, height=0.72, lw=0, label=lab)
    for yi, (name, r) in zip(y, rows):
        ax.text(1.01, yi, f"{int(r['n'])/1000:.0f}k", va="center", fontsize=6, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels([n for n, _ in rows], fontsize=7); ax.set_xlim(0, 1); ax.set_xlabel("fraction of multilayer columns")
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=1)
    # (b) bias & RMSE, ML vs SL
    ax = axes[1]; dns = ["all", "day", "night"]; x = np.arange(len(dns)); w = 0.36
    for j, (cols, color, lab) in enumerate((("multilayer", ORANGE, "multilayer"), ("single layer", BLUE, "single layer"))):
        d = err[err["columns"] == cols].set_index("daynight").reindex(dns)
        ax.bar(x - w / 2 + j * w, d["bias"], w * 0.92, color=color, lw=0, label=f"bias, {lab}")
        ax.bar(x - w / 2 + j * w, d["rmse"], w * 0.92, fill=False, edgecolor=color, lw=1.0, label=f"RMSE, {lab}")
    ax.axhline(0, color=INK2, lw=0.6); ax.set_xticks(x); ax.set_xticklabels(dns); ax.set_ylabel("NOAA CTH − ATLID top (km)"); ax.set_ylim(-5, 10)
    ax.legend(frameon=False, fontsize=6, loc="upper left", ncol=1)
    # (c) overlap detection
    ax = axes[2]
    names = {"all": "NOAA all", "day": "NOAA day", "night": "NOAA night", "thin upper (thin/thick, thin/thin)": "thin upper", "thick upper (thick/thick)": "thick upper",
             "thin ICE upper (ATLID top class ice; NOAA type-7 definition)": "thin ice upper"}
    labs, vals = [], []
    for _, r in ovl.iterrows():
        labs.append("JAXA ML, day" if r["product"].startswith("JAXA") else names[r["daynight"]]); vals.append([ci(r[k]) for k in ("POD", "FAR", "HSS")])
    vals = np.array(vals); y = np.arange(len(labs))[::-1]
    for k, (color, lab, off) in enumerate(((BLUE, "POD", 0.25), (ORANGE, "FAR", 0.0), (INK, "HSS", -0.25))):
        v = vals[:, k, :]
        ax.errorbar(v[:, 0], y + off, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", ms=3.5, color=color, ecolor=color, elinewidth=0.8, capsize=1.5, label=lab)
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=7); ax.set_xlim(0, 0.5); ax.set_xlabel("score (overlap detection)")
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    for ax, lab in zip(axes, "abc"):
        ax.grid(axis="x" if lab != "b" else "y", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
        ax.text(-0.02 if lab == "a" else -0.12, 1.03, f"({lab})", transform=ax.transAxes, fontweight="bold", ha="right")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for ext in ("png", "pdf"): fig.savefig(f"{a.out}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print("saved", a.out)


if __name__ == "__main__":
    main()
