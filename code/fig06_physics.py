#!/usr/bin/env python3
"""New main-text Fig. 6 (physical sources of AHI cloud-product error): merger of the former Fig. 8 (multilayer) and Fig. 9 (phase).
(a) where the AHI CTH falls in multilayer columns (upper / between / lower layer);
(b) detection of multilayer columns by the NOAA overlap type and the JAXA multilayer flag (POD, FAR, HSS, 95 % frame-bootstrap CI);
(c) cloud-top phase scores (NOAA ice vs liquid, JAXA ice vs liquid, NOAA supercooled);
(d) glaciation curves: ATLID and NOAA ice fraction vs ERA5 temperature at the ATLID top (solid, A3) and vs AHI CTT (dashed).
Inputs: out/exp/main/s44_{cth_layer,overlap_detection}.csv, s45_{ice_liquid,supercooled,ice_vs_ctt}.csv, and the A3 ice-vs-T_ref table.
Usage: fig06_physics.py [--dir out/exp/main] [--a3 out/exp/a3/a3_ice_vs_Tref.csv] [--out figures/fig06_physics]
Re-run with --a3 out/exp/main/a3_ice_vs_Tref.csv once the full main-period A3 run exists."""
import argparse, os, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, BLUE, ORANGE, AQUA = "#0b0b0b", "#52514e", "#d9d8d4", "#2a78d6", "#eb6834", "#1baf7a"
CLS = ["thick", "thin", "thick/thick", "thin/thick", "thin/thin", "cloud-influenced", "no cloud", "other"]


def ci(s):
    m = re.match(r"([-\d.]+) \[([-\d.]+), ([-\d.]+)\]", str(s)); return [float(v) for v in m.groups()]


def t50(t, f):
    t, f = np.asarray(t), np.asarray(f); i = np.flatnonzero((f[:-1] >= 0.5) & (f[1:] < 0.5))
    if len(i) == 0: return np.nan
    i = i[0]; return t[i] + (0.5 - f[i]) * (t[i + 1] - t[i]) / (f[i + 1] - f[i])


def panel_a(ax, lay):
    rows = [("NOAA, all columns", lay[(lay["product"] == "NOAA") & (lay["cls"] == "all")].iloc[0])]
    nn = lay[(lay["product"] == "NOAA") & (lay["cls"] != "all")]
    for c in CLS:
        d = nn[nn["cls"] == c]; w = d["n"] / d["n"].sum()
        rows.append((f"   {c}", pd.Series({"n": d["n"].sum(), "upper": (d["upper"] * w).sum(), "between": (d["between"] * w).sum(), "lower": (d["lower"] * w).sum()})))
    rows.append(("JAXA, all (day)", lay[lay["product"] == "JAXA"].iloc[0]))
    y = np.arange(len(rows))[::-1]
    up = np.array([r["upper"] for _, r in rows]); be = np.array([r["between"] for _, r in rows])
    for key, color, lab, left in (("upper", BLUE, "at upper layer (≥ top − 1 km)", np.zeros(len(rows))), ("between", GRID, "between layers", up), ("lower", ORANGE, "at/below lower layer", up + be)):
        ax.barh(y, [r[key] for _, r in rows], left=left, color=color, height=0.72, lw=0, label=lab)
    for yi, (name, r) in zip(y, rows):
        ax.text(1.01, yi, f"{int(r['n'])/1000:.0f}k", va="center", fontsize=6, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels([n for n, _ in rows], fontsize=7); ax.set_xlim(0, 1); ax.set_xlabel("Fraction of multilayer columns")
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=1, handlelength=1.2)
    ax.grid(axis="x", color=GRID, lw=0.5)


def panel_b(ax, ovl):
    names = {"all": "NOAA all", "day": "NOAA day", "night": "NOAA night", "thin upper (thin/thick, thin/thin)": "NOAA, thin upper", "thick upper (thick/thick)": "NOAA, thick upper",
             "thin ICE upper (ATLID top class ice; NOAA type-7 definition)": "NOAA, thin ice upper"}
    labs, vals = [], []
    for _, r in ovl.iterrows():
        labs.append("JAXA ML flag, day" if r["product"].startswith("JAXA") else names[r["daynight"]]); vals.append([ci(r[k]) for k in ("POD", "FAR", "HSS")])
    vals = np.array(vals); y = np.arange(len(labs))[::-1]
    for k, (color, lab, off) in enumerate(((BLUE, "POD", 0.25), (ORANGE, "FAR", 0.0), (INK, "HSS", -0.25))):
        v = vals[:, k, :]
        ax.errorbar(v[:, 0], y + off, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", ms=3.5, color=color, ecolor=color, elinewidth=0.8, capsize=1.5, label=lab)
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=7); ax.set_xlim(0, 0.5); ax.set_xlabel("Multilayer detection score")
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    ax.grid(axis="x", color=GRID, lw=0.5)


def panel_c(ax, il, sc):
    IL = lambda prod, sub: il[(il["product"] == prod) & (il.subset == sub)].iloc[0]
    K = ("POD_ice", "FAR_ice", "HSS"); K2 = ("POD", "FAR", "HSS")
    rows = [("all", IL("NOAA", "all"), K), ("day", IL("NOAA", "day"), K), ("night", IL("NOAA", "night"), K), ("single\nlayer", IL("NOAA", "single layer"), K),
            ("day", IL("JAXA", "day"), K), ("all", sc[sc.subset == "all"].iloc[0], K2), ("day", sc[sc.subset == "day"].iloc[0], K2), ("night", sc[sc.subset == "night"].iloc[0], K2)]
    groups = [(0, 3, "NOAA ice vs liquid"), (4, 4, "JAXA"), (5, 7, "NOAA\nsupercooled")]
    x = np.arange(len(rows)); w = 0.26
    for k, (lab, c) in enumerate((("POD", BLUE), ("FAR", ORANGE), ("HSS", AQUA))):
        v = np.array([ci(r[cols[k]]) for _, r, cols in rows])
        ax.bar(x + (k - 1) * w, v[:, 0], w, color=c, lw=0, label=lab)
        ax.errorbar(x + (k - 1) * w, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5)
    for v in (3.5, 4.5): ax.axvline(v, color=GRID, lw=0.8)
    for i0, i1, lab in groups: ax.text((i0 + i1) / 2, 1.01, lab, ha="center", va="bottom", fontsize=6.5, color=INK2, linespacing=1.0)
    ax.set_xticks(x); ax.set_xticklabels([f"{r[0]}\n{int(r[1].n)/1e3:.0f}k" for r in rows], fontsize=5.5)
    ax.set_ylim(0, 1.0); ax.set_ylabel("Phase score"); ax.grid(axis="y", color=GRID, lw=0.5)
    ax.legend(fontsize=6.5, frameon=False, loc="upper center", ncol=3, columnspacing=1.5, bbox_to_anchor=(0.5, -0.22))


def panel_d(ax, ctt, era, nmin=2000):
    c1, c2 = ctt[ctt.n >= nmin], era[era.n >= nmin]
    ax.plot(c2.T_mid, c2.ref_ice, color=INK, lw=1.6, label="ATLID, ERA5 T at top")
    ax.plot(c2.T_mid, c2.noaa_ice, color=ORANGE, lw=1.6, label="NOAA ice, ERA5 T at top")
    ax.plot(c1.T_mid, c1.ref_ice, color=INK, lw=1.2, ls="--", label="ATLID, AHI CTT")
    ax.plot(c1.T_mid, c1.noaa_ice, color=ORANGE, lw=1.2, ls="--", label="NOAA ice, AHI CTT")
    ax.plot(c1.T_mid, c1.ref_supercooled, color=AQUA, lw=1.0, ls="--", label="ATLID supercooled, AHI CTT")
    for T, lab in ((233.15, "233 K"), (273.15, "273 K")):
        ax.axvline(T, color=GRID, lw=0.8); ax.text(T + 0.5, 0.5, lab, fontsize=6.5, color=INK2, rotation=90, va="center")
    ax.set_xlim(200, 295); ax.set_ylim(0, 1.02); ax.set_xlabel("Temperature (K)"); ax.set_ylabel("Ice fraction")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.legend(fontsize=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2, handlelength=1.8, columnspacing=1.2)
    return (t50(c2.T_mid, c2.ref_ice), t50(c2.T_mid, c2.noaa_ice), t50(c1.T_mid, c1.ref_ice), t50(c1.T_mid, c1.noaa_ice))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="out/exp/main"); ap.add_argument("--a3", default="out/exp/a3/a3_ice_vs_Tref.csv")
    ap.add_argument("--out", default="figures/fig06_physics"); a = ap.parse_args()
    lay = pd.read_csv(f"{a.dir}/s44_cth_layer.csv"); ovl = pd.read_csv(f"{a.dir}/s44_overlap_detection.csv")
    il = pd.read_csv(f"{a.dir}/s45_ice_liquid.csv"); sc = pd.read_csv(f"{a.dir}/s45_supercooled.csv")
    ctt = pd.read_csv(f"{a.dir}/s45_ice_vs_ctt.csv"); ctt = ctt[ctt.daynight == "all"]; era = pd.read_csv(a.a3)
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": INK2})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.4), gridspec_kw={"wspace": 0.85, "hspace": 0.8, "width_ratios": [1.15, 1]})
    panel_a(axes[0, 0], lay); panel_b(axes[0, 1], ovl); panel_c(axes[1, 0], il, sc); T = panel_d(axes[1, 1], ctt, era)
    for ax, lab in zip(axes.ravel(), "abcd"):
        ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
        ax.text(-0.02 if lab in "ab" else -0.12, 1.05, f"({lab})", transform=ax.transAxes, fontweight="bold", ha="right", fontsize=9)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for ext in ("png", "pdf"): fig.savefig(f"{a.out}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print("saved", a.out)
    print("T50 ATLID|ERA5 %.1f K, NOAA|ERA5 %.1f K, ATLID|CTT %.1f K, NOAA|CTT %.1f K" % T)


if __name__ == "__main__":
    main()
