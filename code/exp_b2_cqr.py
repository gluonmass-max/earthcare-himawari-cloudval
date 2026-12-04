#!/usr/bin/env python3
"""B2: reference-free CTH error model with calibrated prediction intervals (conformalized quantile regression, CQR).

Same reference-free features as B1 (exp_b1_transfer.features: product internals, temporal jitter, JAXA cross-product, geometry).
Target: e = CldTopHght_p - ref_cth (m) for ATLID-cloudy columns with a NOAA CTH.
Model: GPU XGBoost multi-quantile regression (q05, q50, q95) -> point correction  z_corr = z_ahi - q50(x)
       and raw interval [z_ahi - q95(x), z_ahi - q05(x)] for the true top.
CQR (Romano et al. 2019): on a calibration set of FRAMES held out of the fit, s_i = max(q05(x_i) - e_i, e_i - q95(x_i));
       Q = the ceil((n+1)(1-alpha))/n empirical quantile of s; interval widened by Q on both sides -> marginal coverage
       >= 1-alpha for exchangeable data (we treat frames as the exchangeable units: calibration frames are sampled, and
       the hold-out is a whole month, so the guarantee is marginal over frames of unseen months only approximately).
Validation: leave-one-month-out. For each held-out month: bias/RMSE of raw CTH, of a constant-bias correction (training
       mean), and of the q50 correction (G7: RMSE reduction >= 15%); coverage and mean width of the raw quantile interval,
       the CQR interval, and the product's own interval (z_ahi +- 1.645 ZcError); coverage by EarthCARE class and day/night.
Variants: full / product_only (no jitter, no JAXA). Final models (fit on all months, Q from 20% calibration frames) saved.
Usage: exp_b2_cqr.py MATCHUP_DIR OUT_PREFIX [--start --end] [--alpha 0.1] [--max-train 1500000] [--variants full,product_only]
"""
import argparse, os, sys, time
TEST_FROM = os.environ.get("RS4_TEST_FROM", "")   # e.g. 202601: single split, train months < TEST_FROM, test months >= (cross-year check)
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlib import load, md_table, CLASS
import exp_b1_transfer as B

QS = np.array([0.05, 0.5, 0.95])


def fit_q(X, y, max_train, seed=0, alpha=0.1):
    import xgboost as xgb
    qs = np.array([alpha / 2, 0.5, 1 - alpha / 2])
    if len(X) > max_train:
        idx = np.random.default_rng(seed).choice(len(X), max_train, replace=False); X, y = X.iloc[idx], y[idx]
    m = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=qs, n_estimators=400, learning_rate=0.06, max_leaves=63,
                         grow_policy="lossguide", max_depth=0, min_child_weight=200, reg_lambda=1.0, tree_method="hist",
                         device="cuda", random_state=seed, n_jobs=8)
    return m.fit(X.astype(np.float32), y.astype(np.float32))


def predict_q(m, X):
    return m.predict(X.astype(np.float32))          # (n, 3): q_lo, q50, q_hi of the error e


def conformal_Q(q, y, alpha):
    s = np.maximum(q[:, 0] - y, y - q[:, 2]); n = len(s)
    k = min(int(np.ceil((n + 1) * (1 - alpha))), n)
    return float(np.sort(s)[k - 1])


def interval_stats(lo, hi, y):
    ok = np.isfinite(lo) & np.isfinite(hi)
    if ok.sum() == 0: return np.nan, np.nan
    cov = ((y[ok] >= lo[ok]) & (y[ok] <= hi[ok])).mean(); w = (hi[ok] - lo[ok]).mean()
    return cov, w


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("matchup_dir"); ap.add_argument("out_prefix"); ap.add_argument("--start"); ap.add_argument("--end")
    ap.add_argument("--alpha", type=float, default=0.1); ap.add_argument("--max-train", type=int, default=1_500_000)
    ap.add_argument("--variants", default="full,product_only"); ap.add_argument("--min-month", type=int, default=5000)
    a = ap.parse_args(); t0 = time.time(); km = 1000.0
    df = load(a.matchup_dir, B.REF + B.PROD + B.JIT + B.JX + B.GEO + ["ec_class"], need=("CloudMask_p", "CloudMask_m1"), start=a.start, end=a.end)
    df = df[df["atl_cloud"].eq(1) & df["CldTopHght_p"].notna() & df["ref_cth"].notna()].reset_index(drop=True)
    X = B.features(df); y = (df["CldTopHght_p"] - df["ref_cth"]).values.astype(np.float32)
    months = sorted(df["month"].unique()); ms = df["month"].values; fr = df["frame"].values
    cls = df["ec_class"].map(CLASS).fillna("other").values; dn = np.where(df["day"].values, "day", "night")
    ze = np.clip(df["ZcError_p"].values.astype(np.float32), 50, None); zq = 1.645 * ze       # product's own 90% interval (Gaussian)
    lines = [f"# B2: CTH error model with conformalized quantile-regression intervals (leave-one-month-out, alpha={a.alpha})", "",
             f"cloudy columns with CTH {len(df):,} in {df['frame'].nunique()} frames, months {', '.join(months)}; raw bias {y.mean()/km:.2f} km, RMSE {np.sqrt((y**2).mean())/km:.2f} km", ""]
    rows, cond_rows, preds = [], [], {}
    for vname in a.variants.split(","):
        cols = B.VARIANTS[vname](list(X.columns))
        Qraw = np.full((len(df), 3), np.nan, np.float32); Qc = np.full(len(df), np.nan, np.float32); Cb = np.full(len(df), np.nan, np.float32)
        splits = [(m, ms == m) for m in months] if not TEST_FROM else [(f'>={TEST_FROM}', ms >= TEST_FROM)]
        for m, te in splits:
            if te.sum() < a.min_month or (~te).sum() < a.min_month: continue
            trf = np.unique(fr[~te]); cal_fr = np.random.default_rng(7).choice(trf, max(1, len(trf) // 5), replace=False)
            cal = ~te & np.isin(fr, cal_fr); fit_ = ~te & ~cal
            mdl = fit_q(X.loc[fit_, cols], y[fit_], a.max_train, alpha=a.alpha)
            Qc[te] = conformal_Q(predict_q(mdl, X.loc[cal, cols]), y[cal], a.alpha)
            Qraw[te] = predict_q(mdl, X.loc[te, cols])
            Cb[te] = y[fit_].mean()
            r = month_row(y, Qraw, Qc, zq, te, vname, m, km, Cb); rows.append(r)
            print(f"[{time.time()-t0:.0f}s] {vname} hold-out {m}: RMSE raw {r['rmse_raw']:.2f} -> q50 {r['rmse_q50']:.2f} km ({r['rmse_gain']:.0%}); "
                  f"coverage raw {r['cov_raw']:.3f} CQR {r['cov_cqr']:.3f} (width {r['width_cqr']:.2f} km) product {r['cov_prod']:.3f} (Q={Qc[te][0]/km:.2f} km)", flush=True)
        ok = np.isfinite(Qc); preds[vname] = (Qraw, Qc)
        if ok.sum():
            r = month_row(y, Qraw, Qc, zq, ok, vname, "pooled", km, Cb); rows.append(r)
            e_lo = Qraw[:, 0] - Qc; e_hi = Qraw[:, 2] + Qc; inside = (y >= e_lo) & (y <= e_hi)
            for key, grp in (("class", cls), ("daynight", dn)):
                for k in np.unique(grp[ok]):
                    s = ok & (grp == k)
                    if s.sum() < 2000: continue
                    cond_rows.append(dict(variant=vname, by=key, group=k, n=int(s.sum()), cov_cqr=inside[s].mean(), width_cqr=(e_hi[s] - e_lo[s]).mean() / km,
                                          cov_prod=np.nanmean(np.where(np.isfinite(zq[s]), np.abs(y[s]) <= zq[s], np.nan)), width_prod=2 * np.nanmean(zq[s]) / km,
                                          bias_raw=y[s].mean() / km, bias_q50=(y[s] - Qraw[s, 1]).mean() / km,
                                          rmse_raw=np.sqrt((y[s] ** 2).mean()) / km, rmse_q50=np.sqrt(((y[s] - Qraw[s, 1]) ** 2).mean()) / km))
            # sharpness: coverage within width quintiles (adaptivity of the interval)
            wq = pd.qcut((e_hi - e_lo)[ok], 5, labels=False, duplicates="drop")
            for q in np.unique(wq):
                s = np.flatnonzero(ok)[wq == q]
                cond_rows.append(dict(variant=vname, by="width_quintile", group=int(q), n=len(s), cov_cqr=inside[s].mean(), width_cqr=(e_hi[s] - e_lo[s]).mean() / km,
                                      cov_prod=np.nanmean(np.where(np.isfinite(zq[s]), np.abs(y[s]) <= zq[s], np.nan)), width_prod=2 * np.nanmean(zq[s]) / km, bias_raw=y[s].mean() / km,
                                      bias_q50=(y[s] - Qraw[s, 1]).mean() / km, rmse_raw=np.sqrt((y[s] ** 2).mean()) / km, rmse_q50=np.sqrt(((y[s] - Qraw[s, 1]) ** 2).mean()) / km))
        # final model on all months + conformal Q from 20% calibration frames (for the disk-wide application)
        allf = np.unique(fr); cal_fr = np.random.default_rng(11).choice(allf, max(1, len(allf) // 5), replace=False); cal = np.isin(fr, cal_fr)
        mdl = fit_q(X.loc[~cal, cols], y[~cal], a.max_train, alpha=a.alpha); Qf = conformal_Q(predict_q(mdl, X.loc[cal, cols]), y[cal], a.alpha)
        import joblib
        joblib.dump({"model": mdl, "Q": Qf, "alpha": a.alpha, "features": cols, "variant": vname, "months": months, "quantiles": [a.alpha / 2, 0.5, 1 - a.alpha / 2]},
                    f"{a.out_prefix}_{vname}.joblib")
        if vname == "full":
            sc = mdl.get_booster().get_score(importance_type="total_gain")
            imp = pd.DataFrame({"feature": cols, "gain": [sc.get(c, 0.0) for c in cols]}).sort_values("gain", ascending=False)
            imp["gain"] /= imp["gain"].sum(); imp.to_csv(f"{a.out_prefix}_importance.csv", index=False)
            lines += ["## Feature importance, full model (share of total gain)", "", md_table(imp.head(15), 3), ""]
    res = pd.DataFrame(rows); res.to_csv(a.out_prefix + "_lomo.csv", index=False)
    cond = pd.DataFrame(cond_rows); cond.to_csv(a.out_prefix + "_conditional.csv", index=False)
    v0 = a.variants.split(",")[0]   # primary variant for the hold-out parquet / conditional / gate (normally "full")
    Qraw, Qc = preds[v0]; ok = np.isfinite(Qc)
    pd.DataFrame({"frame": fr[ok], "month": ms[ok], "cls": cls[ok], "dn": dn[ok], "e": y[ok], "q05": Qraw[ok, 0], "q50": Qraw[ok, 1], "q95": Qraw[ok, 2], "Q": Qc[ok], "zq_prod": zq[ok]}).to_parquet(a.out_prefix + "_holdout.parquet", index=False)
    summ = res[res["month"] == "pooled"][["variant", "n", "bias_raw", "rmse_raw", "rmse_const", "rmse_q50", "rmse_gain", "cov_raw", "cov_cqr", "width_cqr", "cov_prod", "width_prod"]]
    lines += ["## Pooled hold-out (km; coverage at nominal " + f"{1-a.alpha:.0%})", "", md_table(summ, 3), ""]
    bym = res[res["month"] != "pooled"].pivot_table(index="month", columns="variant", values=["rmse_gain", "cov_cqr"])
    lines += ["## By held-out month", "", bym.round(3).to_string(), ""]
    for key in ("class", "daynight", "width_quintile"):
        lines += [f"## Conditional (full model) by {key}", "", md_table(cond[(cond["variant"] == v0) & (cond["by"] == key)].drop(columns=["variant", "by"]), 3), ""]
    g = res[(res["month"] == "pooled") & (res["variant"] == v0)].iloc[0]
    lines += [f"Gate G7 ({v0}, q50 correction): RMSE {g['rmse_raw']:.2f} -> {g['rmse_q50']:.2f} km, gain {g['rmse_gain']:.1%} (>= 15%: {'PASS' if g['rmse_gain'] >= 0.15 else 'FAIL'}); "
              f"CQR coverage {g['cov_cqr']:.3f} at nominal {1-a.alpha:.2f} (product-own interval {g['cov_prod']:.3f})", ""]
    open(a.out_prefix + "_summary.md", "w").write("\n".join(lines)); print("\n".join(lines))


def month_row(y, Qraw, Qc, zq, s, vname, m, km, const_bias):
    e = y[s]; q = Qraw[s]; Q = Qc[s]
    r = dict(variant=vname, month=m, n=int(s.sum()), bias_raw=e.mean() / km, rmse_raw=np.sqrt((e ** 2).mean()) / km,
             bias_q50=(e - q[:, 1]).mean() / km, rmse_q50=np.sqrt(((e - q[:, 1]) ** 2).mean()) / km)
    r["rmse_const"] = np.sqrt(((e - const_bias[s]) ** 2).mean()) / km
    r["rmse_gain"] = 1 - r["rmse_q50"] / r["rmse_raw"]
    r["cov_raw"], r["width_raw"] = interval_stats(q[:, 0], q[:, 2], e); r["width_raw"] /= km
    r["cov_cqr"], r["width_cqr"] = interval_stats(q[:, 0] - Q, q[:, 2] + Q, e); r["width_cqr"] /= km
    r["cov_prod"], r["width_prod"] = interval_stats(-zq[s], zq[s], e); r["width_prod"] /= km
    r["Q_km"] = float(Q[0]) / km if len(Q) else np.nan
    return r


if __name__ == "__main__":
    main()
