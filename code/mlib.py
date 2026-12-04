"""Shared helpers for analyses over the per-frame matchup parquets (match_ec_ahi.py + match_ec_ptree.py output).

load(): reads only the requested columns from every frame file (frames lacking a required column are skipped, missing
optional columns are filled), applies the |dt| cut and adds month / day / sat columns.
skill(): 2x2 contingency scores. boot(): frame-level bootstrap confidence intervals for any statistic.
"""
import glob, os
import numpy as np, pandas as pd, pyarrow.parquet as pq

CLASS = {0: "no cloud", 1: "thick", 2: "thin", 3: "thin/thick", 4: "thick/thick", 5: "thin/thin", 6: "cloud-influenced"}
BASE_COLS = ["frame", "profile", "t_ec", "t_utc", "dt_s", "sza", "vza", "lat", "lon", "baseline"]
FRAME_LENGTHS = "./out/frame_lengths.csv"


CTH_REF = os.environ.get("RS4_CTH_REF", "tc")   # reference cloud-top height: "tc" = ATL_TC uppermost cloud top (main, decided
                                               # 2026-10-29: complete and consistent with the mask reference), "cth" = ATL_CTH


def add_ref_cth(df, source=None):
    """Column 'ref_cth' (m): reference cloud-top height for ATL_TC-cloudy columns, NaN otherwise.
    source 'tc' -> atl_top (uppermost ATL_TC cloud layer, gaps < 3 bins closed); 'cth' -> ATLID_cloud_top_height (ATL_CTH,
    missing for ~25% of TC-cloudy columns, miss rate rising with processing baseline)."""
    source = source or CTH_REF
    cloudy = df["atl_cloud"].eq(1)
    src = df["atl_top"] if source == "tc" else df["ec_cth"]
    df["ref_cth"] = src.where(cloudy).astype(np.float32)
    return df


LANDMASK = "./out/landmask_0p02.npz"
NE_LAND = "./.cache/cartopy/shapefiles/natural_earth/physical/ne_50m_land.shp"


def is_land(lat, lon, path=LANDMASK):
    """Land flag from Natural Earth 50m land polygons on a 0.02 deg grid over 95-155E, 15-55N (built once and cached).
    Do not use the EarthCARE 'elevation' for this: it is height above the ellipsoid (open sea ~25-45 m in East Asia)."""
    if not os.path.exists(path):
        build_landmask(path)
    z = np.load(path); m, lat0, lon0, res = z["mask"], float(z["lat0"]), float(z["lon0"]), float(z["res"])
    i = np.clip(np.rint((np.asarray(lat, float) - lat0) / res).astype(int), 0, m.shape[0] - 1)
    j = np.clip(np.rint((np.asarray(lon, float) - lon0) / res).astype(int), 0, m.shape[1] - 1)
    return m[i, j]


def build_landmask(path=LANDMASK, shp=NE_LAND, res=0.02, box=(95.0, 155.0, 15.0, 55.0)):
    import shapely, cartopy.io.shapereader as shpreader
    geoms = [g for g in shpreader.Reader(shp).geometries()]
    land = shapely.union_all([g for g in geoms if g.intersects(shapely.box(box[0], box[2], box[1], box[3]))])
    lats = np.arange(box[2], box[3] + res / 2, res); lons = np.arange(box[0], box[1] + res / 2, res)
    LO, LA = np.meshgrid(lons, lats)
    shapely.prepare(land)
    mask = shapely.contains_xy(land, LO.ravel(), LA.ravel()).reshape(LA.shape)
    np.savez_compressed(path, mask=mask, lat0=box[2], lon0=box[0], res=res)
    return mask


def dedupe_overlap(df, lengths_csv=FRAME_LENGTHS):
    """Consecutive EarthCARE frames overlap by ~200 JSG profiles (~27 s, e.g. 21.6-23.4N between D and E halves); the same
    profile then appears in two frame parquets with frame-edge processing differences (ATLID cloud flag agrees only ~70%).
    Keep, per profile time, the copy farthest from its own frame edge. Needs 'frame', 'profile', 't_ec'."""
    n = pd.read_csv(lengths_csv, dtype={"frame": str}).set_index("frame")["n_profiles"]
    nf = df["frame"].map(n).fillna(df["profile"].max() + 1).to_numpy()
    edge = np.minimum(df["profile"].to_numpy(), nf - 1 - df["profile"].to_numpy())
    key = np.rint(df["t_ec"].to_numpy() * 10).astype(np.int64)
    order = np.lexsort((-edge, key))                       # within each time key, largest edge distance first
    keep = np.zeros(len(df), bool); k = key[order]
    keep[order[np.r_[True, k[1:] != k[:-1]]]] = True
    return df[keep]


def frame_files(matchup_dir):
    return sorted(glob.glob(os.path.join(matchup_dir, "match_*.parquet")))


def load(matchup_dir, columns, months=None, maxdt=300.0, need=(), start=None, end=None, verbose=True):
    """columns: extra columns to read (BASE_COLS are always read). need: columns a frame must have to be used.
    months: iterable of 'YYYYMM' (None = all). start/end: 'YYYY-MM-DD' bounds on t_utc (inclusive/exclusive)."""
    columns = list(columns)
    for t in ("0", "p"):                                   # jx_valid_<t> was written as QA != 0 (always 1): derive it from jx_ret_<t>
        if f"jx_valid_{t}" in columns and f"jx_ret_{t}" not in columns: columns.append(f"jx_ret_{t}")
    want_ref = "ref_cth" in columns
    if want_ref:                                           # derived column, built after loading
        columns = [c for c in columns if c != "ref_cth"] + [c for c in ("atl_cloud", "atl_top", "ec_cth") if c not in columns]
    want = list(dict.fromkeys(BASE_COLS + columns)); out = []; n_skip = 0
    months = set(months) if months else None
    for f in frame_files(matchup_dir):
        try:
            names = set(pq.read_schema(f).names)
        except Exception as e:
            n_skip += 1; continue
        if any(c not in names for c in need):
            n_skip += 1; continue
        d = pd.read_parquet(f, columns=[c for c in want if c in names])
        if d.empty: continue
        m = f"{d['t_utc'].iloc[0]:%Y%m}"
        if months and m not in months: continue
        if start and d["t_utc"].iloc[0] < pd.Timestamp(start): continue
        if end and d["t_utc"].iloc[0] >= pd.Timestamp(end): continue
        for c in want:
            if c not in d:
                d[c] = np.int8(9) if c == "ahi_sat" else np.nan
        d["month"] = m; out.append(d)
    if not out:
        raise SystemExit("no frames loaded")
    df = pd.concat(out, ignore_index=True)
    nraw = len(df); df = dedupe_overlap(df)
    if verbose: print(f"frame-overlap duplicates removed: {nraw - len(df)} ({100 * (nraw - len(df)) / nraw:.1f}%)", flush=True)
    n0 = len(df); df = df[df["dt_s"].abs() <= maxdt].copy()
    df["day"] = df["sza"] < 85
    if want_ref:
        add_ref_cth(df)
        if verbose: print(f"reference CTH = {'ATL_TC uppermost top' if CTH_REF == 'tc' else 'ATL_CTH'} (RS4_CTH_REF={CTH_REF})", flush=True)
    for t in ("0", "p"):                                   # valid JAXA pixel = retrieval flag clear(2), failed(3), low(4) or high(5) confidence
        if f"jx_ret_{t}" in df and f"jx_valid_{t}" in df:
            df[f"jx_valid_{t}"] = df[f"jx_ret_{t}"].ge(2).astype(np.int8)
    if "ahi_sat" in df: df["sat"] = df["ahi_sat"].fillna(9).astype(np.int8)
    if verbose: print(f"loaded {df['frame'].nunique()} frames, {len(df)} profiles (of {n0}; {n_skip} files skipped)", flush=True)
    return df


def skill(obs, fc):
    """obs, fc boolean arrays -> POD, FAR, HSS, bias ratio, counts."""
    obs = np.asarray(obs, bool); fc = np.asarray(fc, bool)
    a = int((obs & fc).sum()); b = int((~obs & fc).sum()); c = int((obs & ~fc).sum()); d = int((~obs & ~fc).sum()); n = a + b + c + d
    pod = a / (a + c) if a + c else np.nan; far = b / (a + b) if a + b else np.nan
    exp = ((a + c) * (a + b) + (d + c) * (d + b)) / n if n else np.nan
    hss = (a + d - exp) / (n - exp) if n and n != exp else np.nan
    return dict(n=n, hits=a, false=b, miss=c, corrneg=d, POD=pod, FAR=far, HSS=hss, acc=(a + d) / n if n else np.nan,
                bias_ratio=(a + b) / (a + c) if a + c else np.nan)


def cth_stats(d_km):
    d = np.asarray(d_km, float); d = d[np.isfinite(d)]
    if d.size == 0:
        return dict(n=0, bias=np.nan, median=np.nan, mae=np.nan, rmse=np.nan, rsd=np.nan)
    return dict(n=int(d.size), bias=float(d.mean()), median=float(np.median(d)), mae=float(np.abs(d).mean()),
                rmse=float(np.sqrt((d ** 2).mean())), rsd=float(1.4826 * np.median(np.abs(d - np.median(d)))))


def skill_ci(obs, fc, frames, nboot=500, seed=0):
    """skill() plus frame-bootstrap 95% CIs of POD, FAR and HSS, computed from per-frame 2x2 counts (resampling frames
    with replacement = multinomial frame weights); fast for millions of rows. Returns dict with *_lo/*_hi keys."""
    obs = np.asarray(obs, bool); fc = np.asarray(fc, bool)
    s = skill(obs, fc)
    _, inv = np.unique(np.asarray(frames), return_inverse=True); G = inv.max() + 1
    cnt = np.stack([np.bincount(inv, obs & fc, G), np.bincount(inv, ~obs & fc, G), np.bincount(inv, obs & ~fc, G),
                    np.bincount(inv, ~obs & ~fc, G)], 1)
    t = np.random.default_rng(seed).multinomial(G, np.full(G, 1.0 / G), size=nboot) @ cnt
    a, b, c, d = t.T; n = a + b + c + d
    with np.errstate(invalid="ignore", divide="ignore"):
        exp = ((a + c) * (a + b) + (d + c) * (d + b)) / n
        reps = {"POD": a / (a + c), "FAR": b / (a + b), "HSS": (a + d - exp) / (n - exp)}
    for k, v in reps.items():
        s[f"{k}_lo"], s[f"{k}_hi"] = np.nanpercentile(v, [2.5, 97.5])
    return s


def boot(df, fn, n=200, seed=0, by="frame"):
    """Frame-level bootstrap of fn(sub_df) -> dict of scalars. Returns dict name -> (value, lo95, hi95)."""
    rng = np.random.default_rng(seed); groups = df[by].values; uniq = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in uniq}
    base = fn(df); keys = [k for k, v in base.items() if isinstance(v, (int, float, np.floating, np.integer))]
    samples = {k: [] for k in keys}
    for _ in range(n):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([idx_by[g] for g in pick])
        r = fn(df.iloc[idx])
        for k in keys: samples[k].append(r[k])
    return {k: (base[k], float(np.nanpercentile(samples[k], 2.5)), float(np.nanpercentile(samples[k], 97.5))) for k in keys}


def fmt_ci(t, nd=3):
    v, lo, hi = t
    return f"{v:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def md_table(df, floatfmt=3):
    """DataFrame -> markdown table (no tabulate dependency)."""
    cols = list(df.columns)
    def f(x):
        if isinstance(x, (float, np.floating)):
            return "" if np.isnan(x) else f"{x:.{floatfmt}f}"
        return str(x)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f(r[c]) for c in cols) + " |")
    return "\n".join(lines)
