#!/usr/bin/env python3
"""Temporal-jitter columns: AHI products from the neighbouring 10-min slots, added to existing matchup parquets.
For each frame parquet written by match_ec_ahi.py and each offset k in --offsets (units of 600 s relative to the
profile's assigned slot `slot_t`), the CMSK / CHGT / CPHS windows of slot_t + 600 k are read (local dir else AWS) and a
reduced variable set is extracted at the parallax-corrected pixel (rowp, colp):
    CloudMask, CloudProbability, CldTopHght, CldTopTemp, CloudHgtQF, CloudPhase, CloudType
-> columns <var>_m2, <var>_m1, <var>_p1, <var>_p2 (int8 -128 / NaN when the slot is absent or the pixel outside the
window) and ahi_sat_<tag> (8/9, 0 = slot missing). Used for the reference-free uncertainty transfer (NOAA product
jitter across +-1/+-2 slots as a predictor of error) and the time-offset sensitivity analysis.
Frames that already have all requested columns are skipped unless --overwrite. Parquets are rewritten in place, so
do not run concurrently with other scripts that write the same frames (run_month.sh, atl_column_detail.py, match_ec_msi.py).
Usage: match_ec_ahi_jitter.py MATCHUP_DIR [--offsets -2,-1,1,2] [--month YYYYMM | --start YYYY-MM-DD --end YYYY-MM-DD]
       [--frames F1,F2] [--workers 8] [--overwrite] [--ahi-local DIR] [--max N]
"""
import argparse, functools, glob, os, re, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import match_ec_ahi as M

JIT_VARS = {"CMSK": ["CloudMask", "CloudProbability"], "CHGT": ["CldTopHght", "CldTopTemp", "CloudHgtQF"], "CPHS": ["CloudPhase", "CloudType"]}
ALL_VARS = [v for vs in JIT_VARS.values() for v in vs]
INT_VARS = {"CloudMask", "CloudHgtQF", "CloudPhase", "CloudType"}
M.s3_list = functools.lru_cache(maxsize=4096)(M.s3_list)      # one listing per (day, slot) per worker instead of one per product
M.BLOCK = 512 << 10                                             # small range-read blocks: the jitter windows are a few pixels wide


def tag_of(k):
    return ("m" if k < 0 else "p") + str(abs(int(k)))


def read_slot(r, c, slot, local_dir):
    """Values of JIT_VARS at integer pixel (r, c) arrays for a slot. Returns (dict var -> array, src dict); dict empty if the slot is absent."""
    day = slot.strftime("%Y%m%d"); hhmm = slot.strftime("%H%M")
    fin = np.isfinite(r) & np.isfinite(c)
    if not fin.any():
        return {}, {}
    pad = 2
    R0, R1 = max(int(np.nanmin(r)) - pad, 0), min(int(np.nanmax(r)) + pad + 1, 5500)
    C0, C1 = max(int(np.nanmin(c)) - pad, 0), min(int(np.nanmax(c)) + pad + 1, 5500)
    win, src = {}, {}
    for prod, vars_ in JIT_VARS.items():
        last_err = None
        for attempt in range(3):
            h = None; last_err = None
            try:
                h, how = M.open_ahi(day, hhmm, prod, local_dir); src[prod] = how
                if h is None:
                    break
                for v in vars_:
                    win[v] = M.read_window(h, v, R0, R1, C0, C1)
                break
            except Exception as e:
                last_err = e; src[prod] = f"err{attempt + 1}"
                for v in vars_: win.pop(v, None)
                time.sleep(5 * (attempt + 1))
            finally:
                if h is not None:
                    try: h.close()
                    except Exception: pass
        if last_err is not None:
            raise RuntimeError(f"{day} {hhmm} {prod} read failed after 3 attempts: {str(last_err)[:120]}")
    if "CloudMask" not in win:
        return {}, src
    inside = fin & (r >= R0) & (r < R1) & (c >= C0) & (c < C1)
    ri = np.where(inside, r - R0, 0).astype(int); ci = np.where(inside, c - C0, 0).astype(int)
    out = {}
    for v in ALL_VARS:
        if v not in win:
            continue
        a = win[v][ri, ci]
        out[v] = np.where(inside, a, -128).astype(np.int8) if v in INT_VARS else np.where(inside, a, np.nan).astype(np.float32)
    return out, src


def process(f, a):
    try:
        return _process(f, a)
    except Exception as e:
        import traceback
        fr = re.search(r"match_(\d{5}[A-H])", f).group(1)
        return f"{fr}: ERROR {type(e).__name__}: {str(e)[:200]} | {traceback.format_exc().splitlines()[-3]}"


def _process(f, a):
    fr = re.search(r"match_(\d{5}[A-H])", f).group(1)
    df = pd.read_parquet(f)
    tags = [tag_of(k) for k in a.offsets]
    if not a.overwrite and all(f"CloudMask_{t}" in df for t in tags):
        return f"{fr}: has columns, skip"
    if "rowp" not in df or "slot_t" not in df:
        return f"{fr}: no AHI pixel assignment, skip"
    t0 = time.time(); n = len(df)
    r_all = df["rowp"].to_numpy(dtype=float, na_value=np.nan); c_all = df["colp"].to_numpy(dtype=float, na_value=np.nan)
    cols = {}
    for t in tags:
        for v in ALL_VARS:
            cols[f"{v}_{t}"] = np.full(n, -128, np.int8) if v in INT_VARS else np.full(n, np.nan, np.float32)
        cols[f"ahi_sat_{t}"] = np.zeros(n, np.int8)
    status = []
    for slot, idx in df.groupby("slot_t").indices.items():
        for k in a.offsets:
            s = (pd.Timestamp(slot) + pd.Timedelta(seconds=600 * int(k))).to_pydatetime(); t = tag_of(k)
            out, src = read_slot(r_all[idx], c_all[idx], s, a.ahi_local)
            if not out:
                status.append(f"{s:%H%M}:missing({len(idx)})"); continue
            for v, arr in out.items():
                cols[f"{v}_{t}"][idx] = arr
            cols[f"ahi_sat_{t}"][idx] = 8 if any("h08" in x for x in src.values()) else 9
            status.append(f"{s:%H%M}:ok({len(idx)})")
    for k, v in cols.items():
        df[k] = v
    tmp = f + ".tmp"; df.to_parquet(tmp, index=False); os.replace(tmp, f)
    main_mask = df["CloudMask_p"].values if "CloudMask_p" in df else np.full(n, -128, np.int8)   # frames whose own slots were all missing
    agree = {t: float(np.mean(cols[f"CloudMask_{t}"][cols[f"CloudMask_{t}"] >= 0] == main_mask[cols[f"CloudMask_{t}"] >= 0]))
             if (cols[f"CloudMask_{t}"] >= 0).any() else np.nan for t in tags}
    return f"{fr}: {n} profiles, slots {' '.join(status)}, mask agreement with main slot " + \
        " ".join(f"{t}={v:.3f}" for t, v in agree.items()) + f", {time.time() - t0:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("matchup_dir"); ap.add_argument("--offsets", default="-2,-1,1,2"); ap.add_argument("--month", default="")
    ap.add_argument("--start", default=""); ap.add_argument("--end", default=""); ap.add_argument("--frames", default="")
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--ahi-local", default="./data/ahi"); ap.add_argument("--max", type=int, default=0)
    a = ap.parse_args(); a.offsets = [int(v) for v in a.offsets.split(",") if v.strip()]
    files = []
    for f in sorted(glob.glob(os.path.join(a.matchup_dir, "match_*.parquet"))):
        fr = re.search(r"match_(\d{5}[A-H])", f).group(1)
        if a.frames and fr not in a.frames.split(","): continue
        if a.month or a.start or a.end:
            t = pd.read_parquet(f, columns=["t_utc"]).iloc[0, 0]
            if a.month and f"{t:%Y%m}" != a.month: continue
            if a.start and t < pd.Timestamp(a.start): continue
            if a.end and t >= pd.Timestamp(a.end): continue
        files.append(f)
    if a.max: files = files[:a.max]
    print(f"{len(files)} frames, offsets {a.offsets}, workers {a.workers}", flush=True)
    if a.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.workers) as ex:
            for msg in ex.map(process, files, [a] * len(files)):
                print(msg, flush=True)
    else:
        for f in files:
            print(process(f, a), flush=True)


if __name__ == "__main__":
    main()
