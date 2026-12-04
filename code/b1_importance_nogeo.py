"""Permutation importance (AUC drop) for the no_geo B1 variant, same recipe as exp_b1_transfer.py:
fit on all months but the last, permute on a 100k sample of the last month. Writes <prefix>_{det,cth}_importance.csv."""
import argparse, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_b1_transfer as B
from mlib import load
from sklearn.inspection import permutation_importance

ap = argparse.ArgumentParser(); ap.add_argument("matchup_dir"); ap.add_argument("out_prefix"); ap.add_argument("--start"); ap.add_argument("--end")
ap.add_argument("--variant", default="no_geo"); ap.add_argument("--cth-thresh", type=float, default=2000.0); ap.add_argument("--max-train", type=int, default=1_500_000)
a = ap.parse_args(); t0 = time.time()
df = load(a.matchup_dir, B.REF + B.PROD + B.JIT + B.JX + B.GEO, need=("CloudMask_p", "CloudMask_m1"), start=a.start, end=a.end)
df = df[df["CloudMask_p"].ge(0) & df["atl_cloud"].isin([0, 1])].reset_index(drop=True)
X = B.features(df); months = sorted(df["month"].unique()); m = months[-1]
targets = {"det": (np.ones(len(df), bool), (df["CloudMask_p"].ge(2) != df["atl_cloud"].eq(1)).values),
           "cth": ((df["atl_cloud"].eq(1) & df["CldTopHght_p"].notna() & df["ref_cth"].notna()).values,
                   ((df["CldTopHght_p"] - df["ref_cth"]).abs() > a.cth_thresh).values)}
for tname, (sel, y_all) in targets.items():
    Xs, ys, ms = X[sel], y_all[sel], df.loc[sel, "month"].values
    cols = B.VARIANTS[a.variant](list(Xs.columns)); te = ms == m
    mdl_h = B.fit(Xs.loc[~te, cols], ys[~te], a.max_train)
    sub = np.random.default_rng(1).choice(np.flatnonzero(te), min(100_000, int(te.sum())), replace=False)
    pi = permutation_importance(mdl_h, Xs.iloc[sub][cols], ys[sub], scoring="roc_auc", n_repeats=3, random_state=1, n_jobs=4)
    imp = pd.DataFrame({"feature": cols, "auc_drop": pi.importances_mean, "std": pi.importances_std}).sort_values("auc_drop", ascending=False)
    imp.to_csv(f"{a.out_prefix}_{tname}_importance.csv", index=False)
    print(tname, "hold-out", m, f"{time.time()-t0:.0f}s"); print(imp.head(10).to_string(index=False))
print("DONE")
