#!/usr/bin/env python3
"""Fig. 2 (draft): workflow from inputs through collocation and the matchup library to the validation and uncertainty
analyses (paper sections in brackets). Usage: fig2_workflow.py [--out figures/fig2_workflow]"""
import argparse, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK, INK2 = "#0b0b0b", "#52514e"
FILL = {"ref": "#e3eefb", "prod": "#fde8df", "aux": "#eeeeec", "proc": "#ffffff", "lib": "#dff3ea", "val": "#e3eefb", "unc": "#fde8df"}
EDGE = {"ref": "#2a78d6", "prod": "#eb6834", "aux": "#8a8984", "proc": INK2, "lib": "#1baf7a", "val": "#2a78d6", "unc": "#eb6834"}


def box(ax, x, y, w, h, kind, title, body="", fs=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", fc=FILL[kind], ec=EDGE[kind], lw=1.0))
    ax.text(x + 0.012, y + h - 0.012, title, ha="left", va="top", fontsize=fs + 0.6, fontweight="bold", color=INK)
    if body:
        ax.text(x + 0.012, y + h - 0.042, body, ha="left", va="top", fontsize=fs, color=INK, linespacing=1.35)


def arrow(ax, p, q, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=0.9, color=INK2, connectionstyle=f"arc3,rad={rad}"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="figures/fig2_workflow"); a = ap.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(7.2, 6.4)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # column 1: inputs
    ax.text(0.02, 0.975, "Inputs (Sect. 2)", fontsize=8.5, fontweight="bold", color=INK)
    box(ax, 0.02, 0.73, 0.29, 0.23, "ref", "EarthCARE (reference)",
        "ATL_CTH  cloud top, uppermost class\nATL_TC   target classification (cloud,\n              aerosol, attenuation)\nAC__TC   ATLID+CPR synergy\nCPR_CLD  radar cloud\nATL_EBD  extinction, optical depth*\nMSI_CM, AM__CTH  MSI imager*")
    box(ax, 0.02, 0.47, 0.29, 0.23, "prod", "Himawari AHI (evaluated)",
        "NOAA enterprise L2, 2 km, 10 min\n  CMSK  mask + CloudProbability\n  CHGT  CTH + ZcError (ACHA)\n  CPHS  phase, type\nJAXA P-Tree CLP v010, 0.05°,\n  daytime: mask conf., CTH, type\nH9; H8 during backup (Oct–Nov 2025)")
    box(ax, 0.02, 0.37, 0.29, 0.07, "aux", "ERA5 (auxiliary)", "T, Z, q profiles; T2m, SST (A3)")
    ax.text(0.02, 0.345, "* Yellow-Sea frames only (613)", fontsize=6.5, color=INK2)

    # column 2: collocation
    ax.text(0.345, 0.975, "Collocation (Sect. 3.1)", fontsize=8.5, fontweight="bold", color=INK)
    box(ax, 0.345, 0.58, 0.29, 0.38, "proc", "Per JSG profile (~1 km)",
        "1  profile time, lat, lon in the box\n2  AHI scan-line time of the row\n    (HSD block 9; ±0.5 s)\n3  10-min slot minimising |Δt|\n    (|Δt| ≤ 300 s, median ~150 s)\n4  three pixel assignments:\n    nominal  (h = 0)\n    parallax (h = ATLID CTH)  ← main\n    Pc-nearest (NOAA Latitude_Pc)\n5  window range-reads from AWS\n    (H9 bucket, H8 fallback)\n6  JAXA grid cell, same slot\n7  MSI nearest pixel, AM-CTH col.\n8  frame-overlap de-duplication")

    # column 3: library
    box(ax, 0.68, 0.74, 0.30, 0.22, "lib", "Matchup library",
        "one row per profile, 20 months\n~8.4 M profiles, 5,447 frames\nreference: cloud flag, top, layers,\n   class, aerosol, attenuation\nAHI: mask, prob., CTH, ZcError,\n   phase, type (3 variants)\nJAXA (day), MSI, ±2-slot jitter")
    arrow(ax, (0.31, 0.845), (0.345, 0.845)); arrow(ax, (0.31, 0.62), (0.345, 0.62)); arrow(ax, (0.635, 0.845), (0.68, 0.845))

    # analyses
    ax.text(0.345, 0.385, "Analyses (Sects. 4–5)", fontsize=8.5, fontweight="bold", color=INK)
    box(ax, 0.345, 0.06, 0.30, 0.31, "val", "Validation",
        "4.1  collocation error budget (M1)\n4.2  detection: POD/FAR/HSS,\n        COT50 surface (M2),\n        aerosol false alarms, in-pixel\n        cloud fraction\n4.3  CTH bias/RMSE by class,\n        τ* (M3), error chain (ERA5)\n4.4  multilayer / overlap\n4.5  phase\n4.6  NOAA vs JAXA; H8 vs H9")
    box(ax, 0.68, 0.06, 0.30, 0.31, "unc", "Uncertainty framework",
        "4.7  reliability of self-reported\n        uncertainty (CloudProbability,\n        ZcError, JAXA confidence)\n4.8  same-platform passive imager:\n        AHI vs MSI vs ATLID (day)\n4.9  reference-free transfer:\n        P(error) = f(NOAA–JAXA\n        disagreement, slot jitter,\n        type, VZA, day/night)\n        → held-out months → full disk")
    arrow(ax, (0.74, 0.74), (0.55, 0.37), rad=0.0); arrow(ax, (0.85, 0.74), (0.83, 0.37))
    arrow(ax, (0.645, 0.215), (0.68, 0.215))
    ax.text(0.02, 0.29, "Stratification throughout:\nday/night, cloud class,\nVZA, processing baseline\n(BA–BE), satellite (H8/H9)\n\nConfidence intervals:\nframe-level bootstrap", fontsize=7, color=INK2, linespacing=1.4, va="top")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{a.out}.{ext}", dpi=300, facecolor="white")


if __name__ == "__main__":
    main()
