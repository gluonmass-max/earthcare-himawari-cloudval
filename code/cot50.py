#!/usr/bin/env python3
"""M2 prototype: conditional detection sensitivity COT50 of a geostationary cloud mask.
For every matched JSG column of frames that have ATL_EBD: cloud optical depth tau (355 nm, A-TC cloud bins) and the
AHI detection flag (CloudMask >= thr at the parallax pixel; JAXA: jx_cm_p >= 2). Logistic model
    logit P(detect | tau) = a + b * log10(tau),   COT50 = 10^(-a/b)
fitted per condition (day/night x phase of the uppermost ATLID cloud bin), frame-bootstrap CI (resampling frames).
Columns fully attenuated with integrated tau < 2 are excluded (tau is only a lower bound there); tau >= 2 kept.
Usage: cot50.py EC_DIR MATCHUP_DIR OUT_PREFIX [--frames F,...] [--thr 2] [--nboot 200]
"""
import argparse, glob, os, re, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, h5py
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlib import dedupe_overlap

COLS = ["frame", "profile", "t_ec", "sza", "CloudMask_p", "atl_top_class", "jx_cm_p", "jx_ret_p"]
WORKERS = int(os.environ.get("RS4_WORKERS", "24"))

BINS = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 1000]


def tau_for_frame(ec_dir, fr):
    fe = sorted(glob.glob(f"{ec_dir}/ATL_EBD_2A/*_{fr}.h5")); ft = sorted(glob.glob(f"{ec_dir}/ATL_TC__2A/*_{fr}.h5"))
    if not fe or not ft: return None
    with h5py.File(fe[-1]) as h:
        sd = h["ScienceData"]; te = sd["time"][...]; ext = sd["particle_extinction_coefficient_355nm"][...]; he = sd["height"][...]
    with h5py.File(ft[-1]) as h:
        sd = h["ScienceData"]; tt = sd["time"][...]; cls = sd["classification"][...]; simp = sd["simple_classification"][...]
    j = np.clip(np.searchsorted(te, tt), 0, len(te) - 1); j2 = np.clip(j - 1, 0, len(te) - 1)
    j = np.where(np.abs(te[j2] - tt) < np.abs(te[j] - tt), j2, j); okt = np.abs(te[j] - tt) < 0.5
    ext = np.where(ext > 1e30, np.nan, ext)[j]; he = he[j]
    dz = np.abs(np.gradient(he, axis=1)); cloud = np.isin(cls, (1, 2, 3))
    tau = np.where(cloud & np.isfinite(ext), ext * dz, 0.0).sum(1); ncb = cloud.sum(1)
    tau = np.where(ncb > 0, tau, np.nan); tau[~okt] = np.nan
    att = (simp == -1).any(1)
    return pd.DataFrame({"profile": np.arange(len(tt)), "tau": tau, "attenuated": att.astype(int), "n_cloud_bins": ncb})


def fit_logistic(x, y, w=None):
    """x = log10 tau, y in {0,1}, optional row weights; returns (a, b) maximising the Bernoulli likelihood (weak ridge)."""
    w = np.ones_like(x) if w is None else w
    def nll(p):
        z = p[0] + p[1] * x; z = np.clip(z, -30, 30)
        return -(w * (y * z - np.log1p(np.exp(z)))).sum() + 1e-3 * (p ** 2).sum()
    def grad(p):
        z = np.clip(p[0] + p[1] * x, -30, 30); r = w * (y - 1 / (1 + np.exp(-z)))
        return -np.array([r.sum(), (r * x).sum()]) + 2e-3 * p
    return minimize(nll, np.array([0.0, 1.0]), jac=grad, method="L-BFGS-B").x


def _boot(args):
    """One frame-bootstrap replicate as a weighted fit: weight = how often the row's frame was drawn."""
    x, y, inv, G, seed = args
    cnt = np.random.default_rng(seed).multinomial(G, np.full(G, 1.0 / G))
    aa, bb = fit_logistic(x, y, cnt[inv].astype(float))
    return 10 ** (-aa / bb) if bb > 0 else np.nan


def cot50(df, nboot, rng):
    x = np.log10(df["tau"].values); y = df["det"].values.astype(float)
    a, b = fit_logistic(x, y)
    est = 10 ** (-a / b) if b > 0 else np.nan
    _, inv = np.unique(df["frame"].values, return_inverse=True); G = inv.max() + 1
    seeds = rng.integers(0, 2**31, nboot)
    with ProcessPoolExecutor(min(WORKERS, nboot)) as ex:
        boots = list(ex.map(_boot, [(x, y, inv, G, int(s)) for s in seeds], chunksize=max(1, nboot // WORKERS)))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5]) if len(boots) else (np.nan, np.nan)
    return est, lo, hi, a, b


def load_frame(args):
    ec_dir, matchup_dir, fr = args
    fm = os.path.join(matchup_dir, f"match_{fr}.parquet")
    if not os.path.exists(fm): return None
    t = tau_for_frame(ec_dir, fr)
    if t is None: return None
    import pyarrow.parquet as pq
    names = pq.read_schema(fm).names
    return pd.read_parquet(fm, columns=[c for c in COLS if c in names]).merge(t, on="profile", how="left")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ec_dir"); ap.add_argument("matchup_dir"); ap.add_argument("out_prefix")
    ap.add_argument("--frames", default=""); ap.add_argument("--thr", type=int, default=2); ap.add_argument("--nboot", type=int, default=200)
    a = ap.parse_args(); rng = np.random.default_rng(0)
    frs = [re.search(r"_(\d{5}[A-H])\.h5", fe).group(1) for fe in sorted(glob.glob(f"{a.ec_dir}/ATL_EBD_2A/*.h5"))]
    frs = [f for f in frs if not a.frames or f in a.frames.split(",")]
    # file reads stay sequential (one reader, sorted order: storage prefers sequential I/O); only the CPU-bound
    # bootstrap below runs in parallel
    parts = [m for m in map(load_frame, [(a.ec_dir, a.matchup_dir, f) for f in frs]) if m is not None]
    print(f"{len(parts)} frames loaded", flush=True)
    df = dedupe_overlap(pd.concat(parts, ignore_index=True))     # consecutive frames overlap by ~200 profiles
    df = df[df["tau"].notna() & (df["tau"] > 0.005) & df[f"CloudMask_p"].ge(0)]
    df = df[~((df["attenuated"] == 1) & (df["tau"] < 2))]
    df["det"] = df["CloudMask_p"].ge(a.thr).astype(int)
    df["night"] = df["sza"] >= 85
    df["phase"] = np.where(df["atl_top_class"] == 3, "ice", "liquid")
    lines = [f"# COT50 prototype (thr CloudMask>={a.thr}, {df['frame'].nunique()} frames, {len(df)} cloudy columns)", ""]
    # detection probability by tau bin
    df["tbin"] = pd.cut(df["tau"], BINS)
    tab = df.groupby(["night", "tbin"], observed=True)["det"].agg(["mean", "size"]).round(3)
    lines += ["## P(AHI cloudy | tau) by bin", "", tab.to_string(), ""]
    rows = []
    for (nt, ph), g in df.groupby(["night", "phase"]):
        if len(g) < 300 or g["det"].nunique() < 2: continue
        est, lo, hi, aa, bb = cot50(g, a.nboot, rng)
        rows.append(dict(daynight="night" if nt else "day", phase=ph, n=len(g), n_tau_lt_0p5=int((g.tau < 0.5).sum()), COT50=est, ci_lo=lo, ci_hi=hi, a=aa, b=bb))
    for nt, g in df.groupby("night"):
        est, lo, hi, aa, bb = cot50(g, a.nboot, rng)
        rows.append(dict(daynight="night" if nt else "day", phase="all", n=len(g), n_tau_lt_0p5=int((g.tau < 0.5).sum()), COT50=est, ci_lo=lo, ci_hi=hi, a=aa, b=bb))
    res = pd.DataFrame(rows); res.to_csv(a.out_prefix + "_cot50.csv", index=False)
    lines += ["## COT50 (NOAA ECM, parallax pixel), frame-bootstrap 95% CI", "", res.round(3).to_string(index=False), ""]
    if "jx_cm_p" in df:
        dj = df[df["jx_ret_p"].ge(2) & df["jx_cm_p"].ge(0) & ~df["night"]].copy(); dj["det"] = dj["jx_cm_p"].ge(2).astype(int)
        rows = []
        for ph, g in dj.groupby("phase"):
            if len(g) < 300: continue
            est, lo, hi, aa, bb = cot50(g, a.nboot, rng); rows.append(dict(phase=ph, n=len(g), COT50=est, ci_lo=lo, ci_hi=hi))
        est, lo, hi, aa, bb = cot50(dj, a.nboot, rng); rows.append(dict(phase="all", n=len(dj), COT50=est, ci_lo=lo, ci_hi=hi))
        lines += ["## COT50 JAXA P-Tree (day, cm>=2)", "", pd.DataFrame(rows).round(3).to_string(index=False), ""]
    open(a.out_prefix + "_summary.md", "w").write("\n".join(lines)); print("\n".join(lines))


if __name__ == "__main__":
    main()
