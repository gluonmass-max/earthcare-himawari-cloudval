#!/usr/bin/env python3
"""Manuscript tables (LaTeX + Markdown) from the main-period experiment outputs (2025-06-01 -> 2026-05-31).

  Table 2   sample sizes per month (frames, columns, day/night, cloudy columns with NOAA CTH, JAXA daytime columns)
  Table 3   NOAA vs JAXA detection and CTH scores by ATLID uppermost class x day/night
  Table S1  sensitivity settings (out/exp/main/sens.csv)        [already in S1 of the plan]
  Table S4  full metric table by VZA bin, season, baseline, satellite (NOAA; JAXA where daytime)
  Table S5  class / code mapping (static)
  Table S6  B1 and B2 leave-one-month-out results per month
Usage: make_tables.py [--out tables]
"""
import argparse, os, re
import numpy as np, pandas as pd

E = "out/exp"


def ci_str(s):
    m = re.match(r"([-\d.]+) \[([-\d.]+), ([-\d.]+)\]", str(s))
    return f"{float(m[1]):.3f} [{float(m[2]):.3f}, {float(m[3]):.3f}]" if m else str(s)


def f(x, d=2, blank="--"):
    return blank if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:,.{d}f}" if d else f"{int(round(x)):,}"


def latex(df, caption, label, align=None, notes=""):
    cols = list(df.columns); align = align or "l" + "r" * (len(cols) - 1)
    L = ["\\begin{table}[H]", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\begin{adjustwidth}{-\\extralength}{0cm}" if len(cols) > 8 else "",
         "\\begin{tabularx}{\\textwidth}{" + align.replace("l", "l", 1) + "}" if False else f"\\begin{{tabular}}{{{align}}}", "\\toprule",
         " & ".join(f"\\textbf{{{c}}}" for c in cols) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        L.append(" & ".join(str(v) for v in r.values) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{adjustwidth}" if len(cols) > 8 else "", (f"\\noindent\\footnotesize{{{notes}}}" if notes else ""), "\\end{table}", ""]
    return "\n".join(x for x in L if x != "")


def md(df):
    return "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n" + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in df.values) + "\n"


def table2():
    m = pd.read_csv(f"{E}/full_main_by_month.csv", dtype={"month": str})
    dn = pd.read_csv(f"{E}/full_main_by_month_sat.csv", dtype={"month": str}) if os.path.exists(f"{E}/full_main_by_month_sat.csv") else None
    rows = []
    for _, r in m.iterrows():
        rows.append({"Month": f"{r.month[:4]}-{r.month[4:]}", "Frames": f(r.frames, 0), "Columns": f(r.n_profiles, 0),
                     "Cloudy (ATLID)": f(r.cth_n, 0), "JAXA columns (day)": f(r.jx_cth_n, 0) if "jx_cth_n" in r else "--",
                     "Satellite": ""})
    if dn is not None:
        sat = dn.groupby("month")["sat"].apply(lambda s: "/".join(f"H{int(x)}" for x in sorted(s.unique())))
        for row in rows:
            row["Satellite"] = sat.get(row["Month"].replace("-", ""), "")
    tot = {"Month": "Total", "Frames": f(m.frames.sum(), 0), "Columns": f(m.n_profiles.sum(), 0), "Cloudy (ATLID)": f(m.cth_n.sum(), 0),
           "JAXA columns (day)": f(m.jx_cth_n.sum(), 0), "Satellite": ""}
    t = pd.DataFrame(rows + [tot])
    cap = ("Collocation sample per month in the main period (1 June 2025 -- 31 May 2026): EarthCARE frames, ATLID columns within "
           "$|\\Delta t| \\le 300$ s of an AHI scan, ATLID-cloudy columns with a valid NOAA cloud-top height, and daytime columns with a "
           "JAXA retrieval. Himawari-8 served as backup in the months marked H8.")
    return t, cap, "tab:sample"


def table3():
    c = pd.read_csv(f"{E}/full_main_by_class.csv")
    order = ["thick", "thin", "thin/thick", "thick/thick", "thin/thin", "cloud-influenced", "no cloud", "other"]
    c["o"] = c.cls.map({k: i for i, k in enumerate(order)}); c = c.sort_values(["o", "daynight"])
    rows = []
    for _, r in c.iterrows():
        rows.append({"ATLID class": ("ATL\\_CTH missing" if r.cls == "other" else r.cls), "Day/night": r.daynight, "n": f(r.n_profiles, 0),
                     "NOAA POD": f(r.mask_POD, 3), "NOAA FAR": f(r.mask_FAR, 3), "NOAA HSS": f(r.mask_HSS, 3),
                     "NOAA CTH bias / RMSE (km)": (f"{r.cth_bias:.2f} / {r.cth_rmse:.2f}" if r.cth_n > 0 else "--"),
                     "JAXA POD": f(r.jx_mask_POD, 3), "JAXA FAR": f(r.jx_mask_FAR, 3), "JAXA HSS": f(r.jx_mask_HSS, 3),
                     "JAXA CTH bias / RMSE (km)": (f"{r.jx_cth_bias:.2f} / {r.jx_cth_rmse:.2f}" if pd.notna(r.jx_cth_bias) else "--")})
    t = pd.DataFrame(rows)
    cap = ("NOAA Enterprise and JAXA P-Tree cloud-mask scores (POD, FAR, HSS against ATL\\_TC) and cloud-top-height error "
           "(bias and RMSE against the uppermost ATL\\_TC cloud top) by ATLID uppermost cloud class and day/night, main period. "
           "Classes are the simplified uppermost class of ATL\\_CTH, whereas the cloudy/clear reference is ATL\\_TC, so the "
           "`no cloud' and `ATL\\_CTH missing' rows contain ATL\\_TC-cloudy columns for which ATL\\_CTH reports no cloud or no value "
           "(Sect.~3.3); POD/FAR/HSS of a row are computed over all columns of that row. JAXA products are daytime only.")
    return t, cap, "tab:noaa_jaxa"


def tableS4():
    parts = []
    for name, key in (("VZA bin", "vza"), ("Season", "season"), ("Baseline", "baseline"), ("Satellite", "sat")):
        d = pd.read_csv(f"{E}/full_main_by_{key}.csv")
        k = d.columns[0]
        for _, r in d.iterrows():
            parts.append({"Stratum": f"{name}: {r[k]}" + (f" ({r.daynight})" if "daynight" in d and pd.notna(r.get('daynight')) else ""),
                          "n": f(r.n_profiles, 0), "Frames": f(r.frames, 0), "POD": f(r.mask_POD, 3), "FAR": f(r.mask_FAR, 3), "HSS": f(r.mask_HSS, 3),
                          "CTH bias": f(r.cth_bias, 2), "CTH median": f(r.cth_median, 2), "CTH RMSE": f(r.cth_rmse, 2),
                          "JAXA HSS": f(r.jx_mask_HSS, 3), "JAXA CTH bias": f(r.jx_cth_bias, 2), "JAXA CTH RMSE": f(r.jx_cth_rmse, 2)})
    t = pd.DataFrame(parts)
    cap = ("Full NOAA (and daytime JAXA) metrics by viewing-zenith-angle bin, season, EarthCARE processing baseline and Himawari "
           "satellite, main period. CTH statistics in km against the uppermost ATL\\_TC cloud top.")
    return t, cap, "tab:S4"


def tableS5():
    rows = [
        ("ATLID (ATL\\_TC simplified uppermost class)", "0", "no cloud", "clear column (reference clear)"),
        ("", "1", "thick", "single opaque layer"),
        ("", "2", "thin", "single thin (lidar-transparent) layer"),
        ("", "3", "thin/thick", "thin layer over an opaque layer"),
        ("", "4", "thick/thick", "two opaque layers separated by a gap"),
        ("", "5", "thin/thin", "two thin layers"),
        ("", "6", "cloud-influenced", "aerosol/cloud-influenced, treated as cloudy by ATL\\_TC"),
        ("ATLID top-bin phase (atl\\_top\\_class)", "1 / 2 / 3", "warm liquid / supercooled / ice", "phase of the uppermost ATL\\_TC cloud bin"),
        ("NOAA CloudMask", "0--3", "clear, prob. clear, prob. cloudy, cloudy", "cloudy = $\\ge 2$ (main), $=3$ (sensitivity)"),
        ("NOAA CloudType (ATBD v3.0, Table 30)", "0", "clear", ""),
        ("", "2", "liquid water", "opaque-cloud temperature $> 273$ K"),
        ("", "3", "supercooled liquid", "opaque-cloud temperature $< 273$ K"),
        ("", "4", "mixed phase", ""),
        ("", "5", "optically thick ice", "IR optical depth $> 2$"),
        ("", "6", "optically thin ice", "cirrus, IR optical depth $\\lesssim 2$"),
        ("", "7", "multilayered ice", "thin ice over a lower opaque layer; used as `overlap' in Sect.~4.4"),
        ("NOAA CloudPhase (Table 31)", "0--5", "clear, liquid, supercooled, mixed, ice, unknown", "ice = types 5--7"),
        ("JAXA QA retrieval flag (bits 0--2)", "0--7", "", "$\\ge 2$ = valid mask; $\\ge 4$ = successful retrieval"),
        ("JAXA QA cloud-mask confidence (bits 3--4)", "0--3", "clear, prob. clear, prob. cloudy, cloudy", "cloudy = $\\ge 2$"),
        ("JAXA QA phase (bits 5--6)", "0--3", "clear, liquid, mixed/uncertain, ice", ""),
    ]
    t = pd.DataFrame(rows, columns=["Product field", "Code", "Meaning", "Use in this study"])
    cap = "Category codes of the reference and product fields and how they are mapped in this study."
    return t, cap, "tab:S5"


def tableS6():
    b1 = pd.read_csv(f"{E}/b1_main_lomo.csv", dtype={"month": str})
    b2 = pd.read_csv(f"{E}/b2_main_lomo.csv", dtype={"month": str})
    rows = []
    for mth in sorted(b2.month.unique()):
        d1 = b1[(b1.variant == "full") & (b1.month == mth) & (b1.target == "det")]
        c1 = b1[(b1.variant == "full") & (b1.month == mth) & (b1.target == "cth")]
        r2 = b2[(b2.variant == "full") & (b2.month == mth)].iloc[0]
        rows.append({"Month": ("pooled" if mth == "pooled" else f"{mth[:4]}-{mth[4:]}"), "n": f(r2.n, 0),
                     "B1 det AUC": f(d1.auc.iloc[0], 3), "B1 det ECE": f(d1.ece.iloc[0], 3),
                     "B1 CTH AUC": f(c1.auc.iloc[0], 3), "B1 CTH ECE": f(c1.ece.iloc[0], 3),
                     "RMSE raw": f(r2.rmse_raw, 2), "RMSE q50": f(r2.rmse_q50, 2), "Gain": f"{100 * r2.rmse_gain:.1f}\\%",
                     "CQR cov.": f(r2.cov_cqr, 3), "CQR width": f(r2.width_cqr, 2), "ZcError cov.": f(r2.cov_prod, 3), "ZcError width": f(r2.width_prod, 2)})
    t = pd.DataFrame(rows)
    cap = ("Leave-one-month-out results of the uncertainty models per held-out month (main period). B1: AUC and expected calibration "
           "error (ECE) of the mask-error and CTH-error ($>2$ km) probabilities. B2: RMSE of the NOAA CTH (km) before and after the "
           "median correction, relative gain, and empirical coverage / mean width (km) of the 90\\% conformalized quantile-regression "
           "interval versus the product $\\pm 1.645\\,$ZcError interval. The pooled row concatenates all held-out months.")
    return t, cap, "tab:S6"


def tableS1():
    s = pd.read_csv(f"{E}/main/sens.csv")
    t = pd.DataFrame({"Setting": s.setting, "n": s.n.map(lambda x: f(x, 0)), "POD": s.POD.map(ci_str), "FAR": s.FAR.map(ci_str), "HSS": s.HSS.map(ci_str),
                      "CTH bias (km)": s.cth_bias.map(lambda x: f(x, 2)), "CTH RMSE (km)": s.cth_rmse.map(lambda x: f(x, 2))})
    cap = "Sensitivity of the NOAA scores to the collocation and reference settings (main period; 95\\% frame-bootstrap CIs)."
    return t, cap, "tab:S1"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="tables"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name, fn in (("table2_sample", table2), ("table3_noaa_jaxa", table3), ("tableS1_sensitivity", tableS1), ("tableS4_full_metrics", tableS4),
                     ("tableS5_class_mapping", tableS5), ("tableS6_b1b2_monthly", tableS6)):
        t, cap, lab = fn()
        with open(f"{a.out}/{name}.tex", "w") as fh: fh.write(latex(t, cap, lab))
        with open(f"{a.out}/{name}.md", "w") as fh: fh.write(f"**{cap}**\n\n" + md(t))
        print(name, t.shape)


if __name__ == "__main__":
    main()
