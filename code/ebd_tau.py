#!/usr/bin/env python3
"""Cloud optical depth per JSG column from ATL_EBD particle extinction (355 nm), integrated over the bins that the
A-TC classification labels as cloud, and feasibility counts for the COT50 analysis (gate G2).
Alignment: EBD and TC frames are on the same JSG but may differ by one column at the frame edge -> aligned by time.
Output CSV per frame: frame, profile time, lat, lon, tau_cloud (NaN if no cloud bins), tau_total_prod (EBD cumulative
particle optical depth at the lowest valid bin), attenuated (A-TC simple_classification == -1 anywhere), n_cloud_bins,
night (SZA>95 by frame letter), quality.
Usage: ebd_tau.py EC_DIR OUT_CSV [--frames F,...] [--box 100,150,20,50]
"""
import argparse, glob, os, re, sys
import numpy as np, pandas as pd, h5py

EPOCH = np.datetime64("2000-01-01T00:00:00")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ec_dir"); ap.add_argument("out_csv"); ap.add_argument("--frames", default="")
    ap.add_argument("--box", default="100,150,20,50"); a = ap.parse_args()
    x0, x1, y0, y1 = [float(v) for v in a.box.split(",")]
    rows = []
    for fe in sorted(glob.glob(f"{a.ec_dir}/ATL_EBD_2A/*.h5")):
        fr = re.search(r"_(\d{5}[A-H])\.h5", fe).group(1)
        if a.frames and fr not in a.frames.split(","): continue
        ft = sorted(glob.glob(f"{a.ec_dir}/ATL_TC__2A/*_{fr}.h5"))
        if not ft: print(fr, "no ATL_TC", file=sys.stderr); continue
        with h5py.File(fe) as h:
            sd = h["ScienceData"]; te = sd["time"][...]; lae = sd["latitude"][...]; loe = sd["longitude"][...]
            ext = sd["particle_extinction_coefficient_355nm"][...]; he = sd["height"][...] if "height" in sd else None
            qs = sd["quality_status"][...] if "quality_status" in sd else None
            pod = sd["particle_optical_depth_355nm"][...] if "particle_optical_depth_355nm" in sd else None
        with h5py.File(ft[-1]) as h:
            sd = h["ScienceData"]; tt = sd["time"][...]; cls = sd["classification"][...]; ht = sd["height"][...]; simp = sd["simple_classification"][...]
        # align TC rows to EBD rows by time (same JSG -> exact or off-by-one)
        j = np.searchsorted(tt, te); j = np.clip(j, 0, len(tt) - 1)
        j2 = np.clip(j - 1, 0, len(tt) - 1); j = np.where(np.abs(tt[j2] - te) < np.abs(tt[j] - te), j2, j)
        ok_t = np.abs(tt[j] - te) < 0.5
        cls = cls[j]; ht = ht[j]; simp = simp[j]
        if he is None: he = ht
        k = (lae > y0) & (lae < y1) & (loe > x0) & (loe < x1) & ok_t
        if k.sum() == 0: continue
        ext = np.where(ext > 1e30, np.nan, ext)
        cloud = np.isin(cls, (1, 2, 3))
        # bin thickness from the height grid (positive)
        dz = np.abs(np.gradient(he, axis=1))
        tau_bins = np.where(cloud & np.isfinite(ext), ext * dz, 0.0)
        tau = tau_bins.sum(1); ncb = cloud.sum(1)
        tau = np.where(ncb > 0, tau, np.nan)
        atten = (simp == -1).any(1)
        tp = np.full(len(te), np.nan)
        if pod is not None:
            pod = np.where(pod > 1e30, np.nan, pod)
            valid = np.isfinite(pod)
            last = np.where(valid.any(1), pod.shape[1] - 1 - valid[:, ::-1].argmax(1), 0)
            tp = np.where(valid.any(1), pod[np.arange(len(te)), last], np.nan)
        night = fr[-1] in "AB"
        for i in np.where(k)[0]:
            rows.append(dict(frame=fr, t=str(EPOCH + np.timedelta64(int(te[i] * 1e3), "ms")), lat=round(float(lae[i]), 4), lon=round(float(loe[i]), 4),
                             tau_cloud=float(tau[i]) if np.isfinite(tau[i]) else np.nan, tau_total_prod=float(tp[i]) if np.isfinite(tp[i]) else np.nan,
                             n_cloud_bins=int(ncb[i]), attenuated=int(atten[i]), night=int(night), ext_valid_frac=float(np.isfinite(ext[i]).mean())))
        print(fr, "columns", int(k.sum()), "cloudy", int((ncb[k] > 0).sum()), "tau<0.5:", int(((tau[k] < 0.5) & (ncb[k] > 0)).sum()),
              "tau<1:", int(((tau[k] < 1) & (ncb[k] > 0)).sum()), "attenuated", int(atten[k].sum()), "night" if night else "day", flush=True)
    df = pd.DataFrame(rows); df.to_csv(a.out_csv, index=False)
    c = df[df.tau_cloud.notna()]
    print(f"\n{len(df)} columns, {len(c)} cloudy; tau quantiles 5/25/50/75/95: {np.nanpercentile(c.tau_cloud, [5,25,50,75,95]).round(2)}")
    for nt, g in c.groupby("night"):
        print(f"{'night' if nt else 'day'}: {len(g)} cloudy columns, tau<0.5: {(g.tau_cloud<0.5).sum()}, 0.5-1: {((g.tau_cloud>=0.5)&(g.tau_cloud<1)).sum()}, 1-3: {((g.tau_cloud>=1)&(g.tau_cloud<3)).sum()}, >=3: {(g.tau_cloud>=3).sum()}, attenuated {g.attenuated.mean():.2f}")


if __name__ == "__main__":
    main()
