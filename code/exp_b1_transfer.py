#!/usr/bin/env python3
"""B1: reference-free uncertainty transfer. Learn, on the EarthCARE track, the probability that a NOAA AHI product value
is wrong as a function of quantities that exist for every full-disk pixel (no reference needed):
  product internals  CloudMask, CloudProbability, CloudMaskQualFlag, CldTopHght/Temp/Pres, CloudHgtQF, ZcError, COT, emissivity,
                     InverFlag, CloudPhase, CloudType
  temporal jitter    agreement of the mask / spread of CTH and probability over the +-1 / +-2 neighbouring 10-min slots
                     (match_ec_ahi_jitter.py columns *_m2, *_m1, *_p1, *_p2)
  cross-product      NOAA vs JAXA (P-Tree) mask disagreement and CTH difference (daytime only; NaN otherwise)
  geometry           VZA, SZA, lat, lon, land/sea, satellite (8/9)
Targets: detection error  (CloudMask>=2) != ATLID cloud, and CTH error |CldTopHght - ATLID CTH| > --cth-thresh m (cloudy, both valid).
Validation: leave-one-month-out (fit on the other months, predict the held-out month) -> AUC, Brier skill score, reliability
(ECE), per variant: full / no_jitter / product_only (no jitter, no JAXA: usable day and night without a second product).
Baselines: NOAA's own CloudProbability (p_err = prob if clear else 1 - prob) and ZcError (Gaussian p(|err| > thresh)).
Final models fit on all months are saved (joblib) with their feature lists for the disk-wide application.
Gate G6: hold-out AUC >= 0.70 and ECE < 0.05 for the full detection model.
Usage: exp_b1_transfer.py MATCHUP_DIR OUT_PREFIX [--start --end] [--cth-thresh 2000] [--max-train 1500000] [--variants full,no_jitter,product_only]
"""
import argparse, os, sys, time
TEST_FROM = os.environ.get("RS4_TEST_FROM", "")   # e.g. 202601: single split, train months < TEST_FROM, test months >= (cross-year check)
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlib import load, md_table, is_land

TAGS = ("m2", "m1", "p1", "p2")
PROD = ["CloudMask_p", "CloudProbability_p", "CloudMaskQualFlag_p", "CldTopHght_p", "CldTopPres_p", "CldTopTemp_p", "CloudHgtQF_p",
        "ZcError_p", "CldOptDpth_p", "CldTopEmss_p", "InverFlag_p", "CloudPhase_p", "CloudType_p"]
JIT = [f"{v}_{t}" for t in TAGS for v in ("CloudMask", "CloudProbability", "CldTopHght", "CloudType")]
JX = ["jx_cm_p", "jx_clth_p", "jx_valid_p", "jx_cltype_p"]
GEO = ["sza", "vza", "lat", "lon", "ahi_sat"]     # elevation dropped (ellipsoidal height, not terrain; land flag from the land mask)
REF = ["atl_cloud", "ref_cth"]


def features(df):
    """Feature frame (NaN = not available) from a loaded matchup frame."""
    X = pd.DataFrame(index=df.index)
    for c in PROD:
        v = df[c].astype("float32")
        X[c[:-2]] = v.where(v > -100) if df[c].dtype.kind == "i" else v          # int fill -128 -> NaN
    X["cth_valid"] = df["CldTopHght_p"].notna().astype(np.int8)
    # temporal jitter
    main_cloud = df["CloudMask_p"].ge(2).values
    masks = np.stack([df[f"CloudMask_{t}"].values for t in TAGS], 1)
    valid = masks >= 0; cloud = masks >= 2
    X["jit_n_valid"] = valid.sum(1).astype(np.int8)
    X["jit_n_disagree"] = (valid & (cloud != main_cloud[:, None])).sum(1).astype(np.int8)
    X["jit_frac_disagree"] = np.where(valid.sum(1) > 0, X["jit_n_disagree"] / np.maximum(valid.sum(1), 1), np.nan).astype(np.float32)
    X["jit_disagree_m1p1"] = (valid[:, 1:3] & (cloud[:, 1:3] != main_cloud[:, None])).sum(1).astype(np.int8)
    probs = np.stack([df[f"CloudProbability_{t}"].values for t in TAGS] + [df["CloudProbability_p"].values], 1).astype(np.float32)
    with np.errstate(all="ignore"):
        X["jit_prob_range"] = (np.nanmax(probs, 1) - np.nanmin(probs, 1)).astype(np.float32)
        X["jit_prob_mean"] = np.nanmean(probs, 1).astype(np.float32)
        cths = np.stack([df[f"CldTopHght_{t}"].values for t in TAGS] + [df["CldTopHght_p"].values], 1).astype(np.float32)
        X["jit_cth_n"] = np.isfinite(cths).sum(1).astype(np.int8)
        X["jit_cth_range"] = (np.nanmax(cths, 1) - np.nanmin(cths, 1)).astype(np.float32)
        X["jit_cth_std"] = np.nanstd(cths, 1).astype(np.float32)
        X["jit_cth_dev"] = (df["CldTopHght_p"].values - np.nanmedian(cths, 1)).astype(np.float32)
    types = np.stack([df[f"CloudType_{t}"].values for t in TAGS], 1)
    X["jit_type_n_diff"] = ((types >= 0) & (types != df["CloudType_p"].values[:, None])).sum(1).astype(np.int8)
    # cross-product (JAXA, day only)
    jx_ok = df["day"].values & df["jx_valid_p"].eq(1).values & df["jx_cm_p"].ge(0).values
    X["jx_disagree"] = np.where(jx_ok, (df["jx_cm_p"].ge(2).values != main_cloud).astype(np.float32), np.nan)
    X["jx_dcth"] = np.where(jx_ok, df["CldTopHght_p"].values - df["jx_clth_p"].values, np.nan).astype(np.float32)
    X["jx_type"] = np.where(jx_ok, df["jx_cltype_p"].values, np.nan).astype(np.float32)
    # geometry
    for c in GEO: X[c] = df[c].astype("float32")
    X["land"] = is_land(df["lat"].values, df["lon"].values).astype(np.int8); X["day"] = df["day"].astype(np.int8)
    return X


VARIANTS = {"full": lambda cols: cols,
            "no_jitter": lambda cols: [c for c in cols if not c.startswith("jit_")],
            "product_only": lambda cols: [c for c in cols if not c.startswith(("jit_", "jx_"))],
            "no_geo": lambda cols: [c for c in cols if c not in ("lat", "lon")],   # robustness: no position features (full-disk use)
            "no_geo_no_jx": lambda cols: [c for c in cols if c not in ("lat", "lon") and not c.startswith("jx_")]}  # full-disk deployment: no position, no JAXA (keeps jitter)


def reliability(p, y, nb=10):
    b = np.clip((p * nb).astype(int), 0, nb - 1)
    rows = [(k, (b == k).sum(), p[b == k].mean(), y[b == k].mean()) for k in range(nb) if (b == k).sum() > 0]
    t = pd.DataFrame(rows, columns=["bin", "n", "pred", "obs"])
    ece = float((t["n"] * (t["obs"] - t["pred"]).abs()).sum() / t["n"].sum())
    return t, ece


def scores(p, y):
    from sklearn.metrics import roc_auc_score, brier_score_loss
    base = y.mean(); bs = brier_score_loss(y, p); bss = 1 - bs / (base * (1 - base)) if 0 < base < 1 else np.nan
    auc = roc_auc_score(y, p) if 0 < base < 1 else np.nan
    _, ece = reliability(p, y)
    return dict(auc=auc, brier=bs, bss=bss, ece=ece, base_rate=base, n=len(y))


MODEL = os.environ.get("RS4_MODEL", "xgb")   # "xgb" = XGBoost on the GPU (RTX 5070 Ti; ~6x faster, same settings), "hgb" = sklearn CPU


def fit(X, y, max_train, seed=0):
    if len(X) > max_train:
        idx = np.random.default_rng(seed).choice(len(X), max_train, replace=False); X, y = X.iloc[idx], y[idx]
    if MODEL == "xgb":
        import xgboost as xgb
        m = xgb.XGBClassifier(n_estimators=300, learning_rate=0.08, max_leaves=63, grow_policy="lossguide", max_depth=0,
                              min_child_weight=200, reg_lambda=1.0, tree_method="hist", device="cuda", random_state=seed, n_jobs=8)
        return m.fit(X.astype(np.float32), y)
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=200, l2_regularization=1.0,
                                       early_stopping=False, random_state=seed)
    return m.fit(X, y)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("matchup_dir"); ap.add_argument("out_prefix"); ap.add_argument("--start"); ap.add_argument("--end")
    ap.add_argument("--cth-thresh", type=float, default=2000.0); ap.add_argument("--max-train", type=int, default=1_500_000)
    ap.add_argument("--variants", default="full,no_jitter,product_only"); ap.add_argument("--min-month", type=int, default=5000)
    ap.add_argument("--no-iso", action="store_true", help="skip the isotonic-recalibrated variants (<variant>_iso)")
    a = ap.parse_args(); t0 = time.time()
    df = load(a.matchup_dir, REF + PROD + JIT + JX + GEO, need=("CloudMask_p", "CloudMask_m1"), start=a.start, end=a.end)
    df = df[df["CloudMask_p"].ge(0) & df["atl_cloud"].isin([0, 1])].reset_index(drop=True)
    X = features(df); months = sorted(df["month"].unique())
    targets = {"det": (np.ones(len(df), bool), (df["CloudMask_p"].ge(2) != df["atl_cloud"].eq(1)).values),
               "cth": ((df["atl_cloud"].eq(1) & df["CldTopHght_p"].notna() & df["ref_cth"].notna()).values,
                       ((df["CldTopHght_p"] - df["ref_cth"]).abs() > a.cth_thresh).values)}
    lines = [f"# B1: reference-free uncertainty transfer (leave-one-month-out)", "",
             f"profiles {len(df)} in {df['frame'].nunique()} frames, months {', '.join(months)}; detection-error base rate {targets['det'][1].mean():.3f}; "
             f"CTH-error (> {a.cth_thresh:.0f} m) base rate {targets['cth'][1][targets['cth'][0]].mean():.3f} over {int(targets['cth'][0].sum())} cloudy profiles with CTH", ""]
    rows, rel_rows, pooled = [], [], {}
    for tname, (sel, y_all) in targets.items():
        Xs, ys, ms = X[sel], y_all[sel], df.loc[sel, "month"].values
        fr = df.loc[sel, "frame"].values
        # baselines from the product's own uncertainty fields
        if tname == "det":
            pb = np.where(Xs["CloudMask"].values >= 2, 1 - Xs["CloudProbability"].values, Xs["CloudProbability"].values)
        else:
            from scipy.stats import norm
            ze = np.clip(Xs["ZcError"].values, 50, None); pb = 2 * (1 - norm.cdf(a.cth_thresh / ze))
        ok = np.isfinite(pb)
        if ok.sum() > 100:
            s = scores(np.clip(pb[ok], 0, 1), ys[ok]); s.update(target=tname, variant="baseline_product", month="all"); rows.append(s)
        for vname in a.variants.split(","):
            cols = VARIANTS[vname](list(Xs.columns)); P = np.full(len(Xs), np.nan); Pi = np.full(len(Xs), np.nan)
            splits = [(m, ms == m) for m in months] if not TEST_FROM else [(f'>={TEST_FROM}', ms >= TEST_FROM)]
            for m, te in splits:
                if te.sum() < a.min_month or (~te).sum() < a.min_month: continue
                if a.no_iso:
                    mdl = fit(Xs.loc[~te, cols], ys[~te], a.max_train)
                else:
                    # isotonic recalibration: hold 20% of the training FRAMES out of the fit, map their raw scores to
                    # observed error frequency, apply the map to the held-out month (no information from month m)
                    from sklearn.isotonic import IsotonicRegression
                    trf = np.unique(fr[~te]); cal_fr = np.random.default_rng(7).choice(trf, max(1, len(trf) // 5), replace=False)
                    cal = ~te & np.isin(fr, cal_fr); fit_ = ~te & ~cal
                    mdl = fit(Xs.loc[fit_, cols], ys[fit_], a.max_train)
                    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(mdl.predict_proba(Xs.loc[cal, cols].astype(np.float32))[:, 1], ys[cal])
                P[te] = mdl.predict_proba(Xs.loc[te, cols].astype(np.float32))[:, 1]
                s = scores(P[te], ys[te]); s.update(target=tname, variant=vname, month=m); rows.append(s)
                print(f"[{time.time()-t0:.0f}s] {tname} {vname} hold-out {m}: AUC {s['auc']:.3f} BSS {s['bss']:.3f} ECE {s['ece']:.3f} (n={s['n']})", flush=True)
                if not a.no_iso:
                    Pi[te] = iso.predict(P[te])
                    s = scores(Pi[te], ys[te]); s.update(target=tname, variant=vname + "_iso", month=m); rows.append(s)
            for vn, PP in ((vname, P), (vname + "_iso", Pi)):
                ok = np.isfinite(PP)
                if ok.sum():
                    s = scores(PP[ok], ys[ok]); s.update(target=tname, variant=vn, month="pooled"); rows.append(s)
                    t, _ = reliability(PP[ok], ys[ok]); t["target"] = tname; t["variant"] = vn; rel_rows.append(t)
                    pooled[(tname, vn)] = s
            # final model on all months (for the disk-wide application): fit on 80% of the frames, isotonic map on the
            # other 20% (same recipe as the hold-out runs), both saved; + permutation importance on a hold-out sample
            iso_final = None
            if a.no_iso:
                mdl = fit(Xs[cols], ys, a.max_train)
            else:
                from sklearn.isotonic import IsotonicRegression
                allf = np.unique(fr); cal_fr = np.random.default_rng(11).choice(allf, max(1, len(allf) // 5), replace=False)
                cal = np.isin(fr, cal_fr)
                mdl = fit(Xs.loc[~cal, cols], ys[~cal], a.max_train)
                iso_final = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(mdl.predict_proba(Xs.loc[cal, cols].astype(np.float32))[:, 1], ys[cal])
            try:
                import joblib
                joblib.dump({"model": mdl, "isotonic": iso_final, "features": cols, "target": tname, "variant": vname,
                             "cth_thresh": a.cth_thresh, "months": months}, f"{a.out_prefix}_{tname}_{vname}.joblib")
            except Exception as e:
                print("joblib save failed:", e)
            if vname == "full" and len(months) > 1:
                from sklearn.inspection import permutation_importance
                m = months[-1]; te = ms == m
                if te.sum() >= a.min_month:
                    mdl_h = fit(Xs.loc[~te, cols], ys[~te], a.max_train)
                    sub = np.random.default_rng(1).choice(np.flatnonzero(te), min(100_000, int(te.sum())), replace=False)
                    pi = permutation_importance(mdl_h, Xs.iloc[sub][cols], ys[sub], scoring="roc_auc", n_repeats=3, random_state=1, n_jobs=4)
                    imp = pd.DataFrame({"feature": cols, "auc_drop": pi.importances_mean, "std": pi.importances_std}).sort_values("auc_drop", ascending=False)
                    imp.to_csv(f"{a.out_prefix}_{tname}_importance.csv", index=False)
                    lines += [f"## Permutation importance, {tname} full model (hold-out {m}, AUC drop)", "", md_table(imp.head(15), 4), ""]
    res = pd.DataFrame(rows); res.to_csv(a.out_prefix + "_lomo.csv", index=False)
    if rel_rows: pd.concat(rel_rows).to_csv(a.out_prefix + "_reliability.csv", index=False)
    summ = res[res["month"].isin(["pooled", "all"])][["target", "variant", "n", "base_rate", "auc", "bss", "ece"]]
    lines += ["## Pooled hold-out skill", "", md_table(summ, 3), ""]
    bym = res[~res["month"].isin(["pooled", "all"])].pivot_table(index="month", columns=["target", "variant"], values="auc")
    lines += ["## Hold-out AUC by month", "", bym.round(3).to_string(), ""]
    for key in (("det", "full"), ("det", "full_iso"), ("cth", "full_iso")):
        g = pooled.get(key)
        if g is None: continue
        lines += [f"Gate G6 ({key[0]} {key[1]}): AUC {g['auc']:.3f} (>= 0.70: {'PASS' if g['auc'] >= 0.70 else 'FAIL'}), ECE {g['ece']:.3f} (< 0.05: {'PASS' if g['ece'] < 0.05 else 'FAIL'})"]
    lines += [""]
    open(a.out_prefix + "_summary.md", "w").write("\n".join(lines)); print("\n".join(lines))


if __name__ == "__main__":
    main()
