#!/usr/bin/env python3
"""Collocate EarthCARE JSG profiles (ATL_CTH + ATL_TC + AC__TC) with Himawari-9 NOAA enterprise L2 cloud products
(CMSK / CHGT / CPHS on the 2-km fixed grid). One parquet per frame, one row per JSG profile inside the study box.

Pixel assignment, three variants per profile:
  nominal  (row0, col0): ground point of the profile projected with h = 0
  parallax (rowp, colp): cloud top (lat, lon, h = ATLID CTH) projected -> the pixel in which AHI sees that cloud top
  pcnear   (rowq, colq): pixel whose product Latitude_Pc/Longitude_Pc is nearest to the profile (NOAA's own correction)
Time: scan-line time of the assigned row from the HSD table (ahi_timing.py); the 10-min slot minimising |dt| is used.
AHI files are read from --ahi-local (data/ahi/YYYY/MM/DD/HHMM/) when present, else from the public AWS bucket via HTTPS
range requests (fsspec block cache), only the window covering the track.

Usage: match_ec_ahi.py OUTDIR --frames 05948D[,...] | --date 20250615 | --month 202506 [--ec DIR] [--timing JSON]
       [--box 100,150,20,50] [--ahi-local DIR] [--workers 4] [--overwrite]
"""
import argparse, os, sys, glob, re, json, time, datetime as dt, urllib.request, xml.etree.ElementTree as ET
import numpy as np, pandas as pd, h5py
from scipy import ndimage
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ahi_geo import latlonh_to_rowcol, rowcol_to_latlon, viewing_zenith, LineTimes

EPOCH = dt.datetime(2000, 1, 1)
BUCKET = "https://noaa-himawari9.s3.amazonaws.com"
BUCKET_H8 = "https://noaa-himawari8.s3.amazonaws.com"   # Himawari-8 backup-operation periods (2025-10-12 .. 2025-11-25): NOAA
                                                         # products are published in the Himawari-8 bucket, none in the -9 bucket
PREFIX = "AHI-L2-FLDK-Clouds"
BLOCK = 512 << 10      # HTTPS range-read block; the products are gzip-chunked 200x200 (~60 KB per float chunk), a track window touches
                       # ~10 separate chunk rows per variable, so 2 MB blocks moved ~4x more bytes than needed (2026-10-28)
FILL = -999.0
AHI_VARS = {"CMSK": ["CloudMask", "CloudProbability", "CloudMaskQualFlag"],
            "CHGT": ["CldTopHght", "CldTopPres", "CldTopTemp", "CloudHgtQF", "ZcError", "CldOptDpth", "CldTopEmss", "InverFlag", "Latitude_Pc", "Longitude_Pc"],
            "CPHS": ["CloudPhase", "CloudType"]}
EXTRACT = ["CloudMask", "CloudProbability", "CloudMaskQualFlag", "CldTopHght", "CldTopPres", "CldTopTemp", "CloudHgtQF", "ZcError",
           "CldOptDpth", "CldTopEmss", "InverFlag", "CloudPhase", "CloudType"]
ATL_CLOUD = (1, 2, 3)                      # A-TC classification: warm liquid, supercooled liquid, ice
AC_HYDRO = (5, 6) + tuple(range(8, 22))    # AC-TC synergetic: precipitation + cloud classes; class 7 "no rain or ice (possible liquid)"
                                           # is a non-detection placeholder (present in 70% of ATLID-clear columns) -> excluded; 2-4 clutter excluded
CPR_CLOUD = (2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15)


# ----------------------------------------------------------------------------------------------- helpers
def solar_zenith(t_utc, lat, lon):
    """Approximate solar zenith angle (deg) from datetime64 array, lat, lon (deg)."""
    t = pd.DatetimeIndex(pd.to_datetime(t_utc))
    doy = t.day_of_year.values + (t.hour.values + t.minute.values / 60 + t.second.values / 3600) / 24.0
    g = 2 * np.pi / 365.25 * (doy - 1)
    decl = 0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g) \
        - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    tst = (t.hour.values * 60 + t.minute.values + t.second.values / 60) + eqt + 4 * lon
    ha = np.deg2rad(tst / 4 - 180)
    la = np.deg2rad(lat)
    cz = np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)
    return np.rad2deg(np.arccos(np.clip(cz, -1, 1)))


def layers_from_mask(cloud, height, min_gap_bins=3):
    """cloud: (n, nz) bool with index 0 = top. Returns dict of per-profile layer stats (NaN when no layer)."""
    n, nz = cloud.shape
    if min_gap_bins > 1:                                   # close gaps shorter than min_gap_bins
        st = np.zeros((1, 2 * min_gap_bins - 1), bool); st[0, :] = True
        closed = ndimage.binary_closing(cloud, structure=st)
        cloud = closed | cloud
    above = np.zeros_like(cloud); above[:, 1:] = cloud[:, :-1]
    below = np.zeros_like(cloud); below[:, :-1] = cloud[:, 1:]
    tops = cloud & ~above; bottoms = cloud & ~below
    nlay = tops.sum(1)
    any_ = nlay > 0
    first_top = np.where(any_, tops.argmax(1), 0); last_bot = np.where(any_, nz - 1 - bottoms[:, ::-1].argmax(1), 0)
    # lowest layer top: last top index
    last_top = np.where(any_, nz - 1 - tops[:, ::-1].argmax(1), 0)
    # base of the uppermost layer: first bottom index
    first_bot = np.where(any_, bottoms.argmax(1), 0)
    idx = np.arange(n)
    h = lambda k: np.where(any_, height[idx, k], np.nan)
    return {"nlayers": nlay.astype(np.int16), "top": h(first_top), "base_top_layer": h(first_bot),
            "lowest_top": h(last_top), "lowest_base": h(last_bot)}


def s3_list(day, slot, tries=4):
    """(bucket, keys) of a 10-min slot: the Himawari-9 bucket first, then the Himawari-8 bucket (backup operation)."""
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    for bucket in (BUCKET, BUCKET_H8):
        url = f"{bucket}/?list-type=2&prefix={PREFIX}/{day[:4]}/{day[4:6]}/{day[6:]}/{slot}/&max-keys=100"
        for i in range(tries):
            try:
                x = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "rs4"}), timeout=60).read()
                keys = [k.find("s3:Key", ns).text for k in ET.fromstring(x).findall("s3:Contents", ns)]
                break
            except Exception as e:                               # transient SSL EOF / timeouts on the public bucket
                if i == tries - 1:
                    raise
                time.sleep(3 * (i + 1))
        if keys:
            return bucket, keys
    return BUCKET, []


def sat_tag(name):
    return "h08" if "_h08_" in name.lower() else "h09"


def open_ahi(day, slot, prod, local_dir):
    """Return an open h5py.File for product prod (CMSK/CHGT/CPHS) of a slot, local if available else remote.
    The second value tags the source and satellite: local-h09, remote-h08, ... or 'missing'."""
    if local_dir:
        loc = glob.glob(os.path.join(local_dir, day[:4], day[4:6], day[6:], slot, f"AHI-{prod}_*.nc"))
        if loc:
            return h5py.File(loc[0], "r"), "local-" + sat_tag(loc[0])
    bucket, keys = s3_list(day, slot)
    keys = [k for k in keys if f"AHI-{prod}_" in k]
    if not keys:
        return None, "missing"
    import fsspec, aiohttp
    fs = fsspec.filesystem("https", client_kwargs={"timeout": aiohttp.ClientTimeout(total=180, sock_read=60)})
    f = fs.open(f"{bucket}/{keys[0]}", "rb", cache_type="blockcache", block_size=BLOCK)   # hung reads time out -> retry/ERROR
    return h5py.File(f, "r"), "remote-" + sat_tag(keys[0])


# ----------------------------------------------------------------------------------------------- EarthCARE side
def load_frame(ec_dir, frame, box):
    x0, x1, y0, y1 = box
    fc = sorted(glob.glob(f"{ec_dir}/ATL_CTH_2A/*_{frame}.h5")); ft = sorted(glob.glob(f"{ec_dir}/ATL_TC__2A/*_{frame}.h5"))
    fa = sorted(glob.glob(f"{ec_dir}/AC__TC__2B/*_{frame}.h5"))
    if not fc or not ft:
        return None
    with h5py.File(fc[-1]) as h:
        sd = h["ScienceData"]
        lat = sd["latitude"][...]; lon = sd["longitude"][...]; t = sd["time"][...]
        k = np.where((lat > y0) & (lat < y1) & (lon > x0) & (lon < x1))[0]
        if k.size < 50:
            return None
        i0, i1 = int(k.min()), int(k.max()) + 1; sl = slice(i0, i1)
        d = {"profile": np.arange(i0, i1), "lat": lat[sl], "lon": lon[sl], "t_ec": t[sl],
             "ec_cth": sd["ATLID_cloud_top_height"][sl], "ec_cth_q": sd["quality_status"][sl],
             "ec_cth_conf": sd["ATLID_cloud_top_height_confidence"][sl], "ec_thick_cth": sd["ATLID_thick_cloud_top_height"][sl],
             "ec_class": sd["simplified_uppermost_cloud_classification"][sl],
             # baseline BD (2026-08-04 on) renamed tropopause_height_wmo -> tropopause_height (and dropped the CALIPSO one)
             "ec_tropopause": sd["tropopause_height_wmo" if "tropopause_height_wmo" in sd else "tropopause_height"][sl]}
        baseline = re.search(r"ECA_EX(\w{2})_", os.path.basename(fc[-1])).group(1)
    for key in ("ec_cth", "ec_thick_cth", "ec_tropopause"):
        d[key] = np.where(d[key] > 1e30, np.nan, d[key]).astype(np.float32)
    with h5py.File(ft[-1]) as h:
        sd = h["ScienceData"]
        n_t = sd["latitude"].shape[0]
        if n_t != lat.size:                                   # should not happen (same JSG), guard anyway
            return None
        cls = sd["classification"][sl]; hgt = sd["height"][sl]; simp = sd["simple_classification"][sl]
        d["elevation"] = sd["elevation"][sl]
        top_first = hgt[0, 0] > hgt[0, -1]
        if not top_first:
            cls = cls[:, ::-1]; hgt = hgt[:, ::-1]; simp = simp[:, ::-1]
        cloud = np.isin(cls, ATL_CLOUD)
        L = layers_from_mask(cloud, hgt)
        d["atl_cloud"] = (L["nlayers"] > 0).astype(np.int8); d["atl_nlayers"] = L["nlayers"]; d["atl_top"] = L["top"].astype(np.float32)
        d["atl_top_base"] = L["base_top_layer"].astype(np.float32); d["atl_lowest_top"] = L["lowest_top"].astype(np.float32)
        d["atl_lowest_base"] = L["lowest_base"].astype(np.float32)
        # phase of the uppermost cloud bin
        idx = np.arange(cls.shape[0]); first = np.where(cloud.any(1), cloud.argmax(1), 0)
        d["atl_top_class"] = np.where(cloud.any(1), cls[idx, first], 0).astype(np.int8)
        d["atl_attenuated"] = (simp == -1).any(1).astype(np.int8)
        d["atl_aerosol"] = np.isin(cls, (10, 11, 12, 13, 14, 15)).any(1).astype(np.int8)
    if fa:
        with h5py.File(fa[-1]) as h:
            sd = h["ScienceData"]
            if sd["latitude"].shape[0] == lat.size:
                syn = sd["synergetic_target_classification"][sl]; hg = sd["height"][sl]; cpr = sd["CPR_target_classification"][sl]
                if hg[0, 0] < hg[0, -1]:
                    syn = syn[:, ::-1]; hg = hg[:, ::-1]; cpr = cpr[:, ::-1]
                L = layers_from_mask(np.isin(syn, AC_HYDRO), hg)
                d["ac_cloud"] = (L["nlayers"] > 0).astype(np.int8); d["ac_nlayers"] = L["nlayers"]; d["ac_top"] = L["top"].astype(np.float32)
                d["ac_top_base"] = L["base_top_layer"].astype(np.float32); d["ac_lowest_top"] = L["lowest_top"].astype(np.float32)
                d["ac_lowest_base"] = L["lowest_base"].astype(np.float32)
                Lc = layers_from_mask(np.isin(cpr, CPR_CLOUD), hg)
                d["cpr_cloud"] = (Lc["nlayers"] > 0).astype(np.int8); d["cpr_top"] = Lc["top"].astype(np.float32); d["cpr_nlayers"] = Lc["nlayers"]
    df = pd.DataFrame(d)
    df["frame"] = frame; df["baseline"] = baseline
    df["t_utc"] = pd.to_datetime(EPOCH) + pd.to_timedelta(df["t_ec"], unit="s")
    df["sza"] = solar_zenith(df["t_utc"], df["lat"].values, df["lon"].values).astype(np.float32)
    df["vza"] = viewing_zenith(df["lat"].values, df["lon"].values).astype(np.float32)
    return df


# ----------------------------------------------------------------------------------------------- AHI side
def assign_pixels(df, lt):
    r0, c0 = latlonh_to_rowcol(df["lat"].values, df["lon"].values, 0.0)
    hp = np.where(np.isfinite(df["ec_cth"].values) & (df["ec_cth"].values > 0), df["ec_cth"].values, 0.0)
    rp, cp = latlonh_to_rowcol(df["lat"].values, df["lon"].values, hp)
    df["row0"] = pd.array(np.rint(r0), dtype="Int32"); df["col0"] = pd.array(np.rint(c0), dtype="Int32")
    df["rowp"] = pd.array(np.rint(rp), dtype="Int32"); df["colp"] = pd.array(np.rint(cp), dtype="Int32")
    # slot choice: minimise |t_ec - (T_slot + f(row0))| over 10-min slots
    f = lt(np.nan_to_num(r0, nan=2750.0))
    tsec = df["t_ec"].values - f                                 # time the slot nominal would need to be
    slot_sec = np.rint(tsec / 600.0) * 600.0
    df["slot_t"] = pd.to_datetime(EPOCH) + pd.to_timedelta(slot_sec, unit="s")
    df["dt_s"] = (df["t_ec"].values - (slot_sec + f)).astype(np.float32)   # EarthCARE minus AHI scan time
    return df


def fcol(df, name):
    return df[name].to_numpy(dtype=float, na_value=np.nan)


def read_window(h, var, r0, r1, c0, c1):
    a = h[var][r0:r1, c0:c1]
    if a.dtype.kind == "f":
        a = np.where(a <= FILL, np.nan, a).astype(np.float32)
    return a


def match_slot(df, slot, local_dir, log):
    """Fill AHI columns for the rows of df belonging to one slot (modifies df in place). Returns status string."""
    day = slot.strftime("%Y%m%d"); hhmm = slot.strftime("%H%M")
    rows = np.concatenate([fcol(df, "row0"), fcol(df, "rowp")])
    cols = np.concatenate([fcol(df, "col0"), fcol(df, "colp")])
    rows = rows[np.isfinite(rows)]; cols = cols[np.isfinite(cols)]
    if rows.size == 0:
        return "nopix"
    pad = 25
    R0, R1 = max(int(rows.min()) - pad, 0), min(int(rows.max()) + pad + 1, 5500)
    C0, C1 = max(int(cols.min()) - pad, 0), min(int(cols.max()) + pad + 1, 5500)
    win = {}; src = {}
    for prod, vars_ in AHI_VARS.items():
        last_err = None
        for attempt in range(3):                                 # retry the whole product on transient remote-read errors
            h = None; last_err = None
            try:
                h, how = open_ahi(day, hhmm, prod, local_dir)
                src[prod] = how
                if h is None:
                    break
                for v in vars_:
                    win[v] = read_window(h, v, R0, R1, C0, C1)
                break
            except Exception as e:
                last_err = e; src[prod] = f"err{attempt+1}"
                for v in vars_: win.pop(v, None)
                time.sleep(5 * (attempt + 1))
            finally:
                if h is not None:
                    try: h.close()
                    except Exception: pass
        if last_err is not None:                                 # product exists on AWS but could not be read -> frame ERROR (retried later)
            raise RuntimeError(f"{day} {hhmm} {prod} read failed after 3 attempts: {str(last_err)[:120]}")
    if "CloudMask" not in win:
        return "missing"                                         # slot absent from the archive
    # pc-nearest assignment via KD-tree on the parallax-corrected coordinates of the window (cloudy pixels only)
    if "Latitude_Pc" in win:
        lp = win["Latitude_Pc"]; lq = win["Longitude_Pc"]
        ok = np.isfinite(lp) & np.isfinite(lq)
        if ok.sum() > 10:
            rr, cc = np.nonzero(ok)
            tree = cKDTree(np.c_[lp[ok], lq[ok] * np.cos(np.deg2rad(lp[ok]))])
            dist, j = tree.query(np.c_[df["lat"].values, df["lon"].values * np.cos(np.deg2rad(df["lat"].values))])
            df["rowq"] = pd.array(rr[j] + R0, dtype="Int32"); df["colq"] = pd.array(cc[j] + C0, dtype="Int32"); df["distq_km"] = (dist * 111.2).astype(np.float32)
    for tag, rc in (("0", ("row0", "col0")), ("p", ("rowp", "colp")), ("q", ("rowq", "colq"))):
        if rc[0] not in df:
            continue
        r = fcol(df, rc[0]); c = fcol(df, rc[1])
        inside = np.isfinite(r) & np.isfinite(c) & (r >= R0) & (r < R1) & (c >= C0) & (c < C1)
        ri = np.where(inside, r - R0, 0).astype(int); ci = np.where(inside, c - C0, 0).astype(int)
        for v in EXTRACT:
            if v not in win:
                continue
            a = win[v][ri, ci]
            if a.dtype.kind == "f":
                df[f"{v}_{tag}"] = np.where(inside, a, np.nan).astype(np.float32)
            else:
                df[f"{v}_{tag}"] = np.where(inside, a, -128).astype(np.int8)
    df["ahi_src"] = ",".join(f"{k}:{v}" for k, v in src.items())
    df["ahi_sat"] = np.int8(8 if any("h08" in v for v in src.values()) else 9)   # Himawari-8 during backup operation
    return "ok"


# ----------------------------------------------------------------------------------------------- driver
def process_frame(frame, a, lt):
    try:
        return _process_frame(frame, a, lt)
    except Exception as e:                                       # never kill the pool because of one frame
        import traceback
        return f"{frame}: ERROR {type(e).__name__}: {str(e)[:200]} | {traceback.format_exc().splitlines()[-3]}"


def _process_frame(frame, a, lt):
    out = os.path.join(a.outdir, f"match_{frame}.parquet")
    if os.path.exists(out) and not a.overwrite:
        return f"{frame}: exists"
    t0 = time.time()
    df = load_frame(a.ec, frame, a.box)
    if df is None:
        return f"{frame}: no profiles in box / files missing"
    df = assign_pixels(df, lt)
    parts = []; status = []
    for slot, g in df.groupby("slot_t"):
        g = g.copy()
        st = match_slot(g, slot.to_pydatetime(), a.ahi_local, None)
        status.append(f"{slot:%H%M}:{st}({len(g)})"); parts.append(g)
    df = pd.concat(parts).sort_values("profile")
    df.to_parquet(out, index=False)
    n_ok = int(df["CloudMask_0"].ge(0).sum()) if "CloudMask_0" in df else 0
    return (f"{frame}: {len(df)} profiles, matched {n_ok}, slots {' '.join(status)}, |dt| median {np.nanmedian(np.abs(df['dt_s'])):.0f}s "
            f"max {np.nanmax(np.abs(df['dt_s'])):.0f}s, {time.time()-t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir"); ap.add_argument("--frames", default=""); ap.add_argument("--date", default=""); ap.add_argument("--month", default="")
    ap.add_argument("--ec", default="./data/earthcare"); ap.add_argument("--timing", default="./out/ahi_timing/line_times_20250615_0600.json")
    ap.add_argument("--box", default="100,150,20,50"); ap.add_argument("--ahi-local", default="./data/ahi")
    ap.add_argument("--workers", type=int, default=1); ap.add_argument("--overwrite", action="store_true"); ap.add_argument("--max", type=int, default=0)
    a = ap.parse_args(); a.box = [float(v) for v in a.box.split(",")]
    os.makedirs(a.outdir, exist_ok=True)
    lt = LineTimes(a.timing)
    files = sorted(glob.glob(f"{a.ec}/ATL_CTH_2A/*.h5"))
    frames = []
    for f in files:
        m = re.search(r"ATL_CTH_2A_(\d{8})T\d{6}Z_\d{8}T\d{6}Z_(\d{5}[A-H])\.h5", f)
        if not m: continue
        d, fr = m.groups()
        if a.frames and fr not in a.frames.split(","): continue
        if a.date and d != a.date: continue
        if a.month and d[:6] != a.month: continue
        frames.append(fr)
    frames = sorted(set(frames))
    if a.max: frames = frames[:a.max]
    print(f"{len(frames)} frames", flush=True)
    if a.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.workers) as ex:
            for msg in ex.map(process_frame, frames, [a] * len(frames), [lt] * len(frames)):
                print(msg, flush=True)
    else:
        for fr in frames:
            print(process_frame(fr, a, lt), flush=True)


if __name__ == "__main__":
    main()
