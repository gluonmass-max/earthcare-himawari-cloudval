#!/usr/bin/env python3
"""Build the AHI full-disk scan-line timing table from Himawari Standard Data (HSD) segment headers (block 9),
and check the fixed-grid projection against the Latitude/Longitude arrays of a NOAA L2 file.

Usage:
  ahi_timing.py build OUT_JSON --date 20250615 --slot 0600 [--band 13] [--sat H09] [--cache DIR]
  ahi_timing.py check-geo L2_FILE                      # projection vs Latitude/Longitude arrays
  ahi_timing.py check-ptree LINE_JSON PTREE_NC         # table vs P-Tree per-pixel 'Hour' field
HSD files are fetched from https://noaa-himawari9.s3.amazonaws.com/AHI-L1b-FLDK/YYYY/MM/DD/HHMM/ (bz2, ~1-3 MB each).
Header blocks are walked sequentially (block number, uint16 length). Block 1: obs start/end (MJD doubles at bytes 46/54).
Block 7: segment number (byte 4), first line (uint16 at byte 5). Block 9: n (uint16 at 3) pairs of (uint16 line, double MJD).
Line numbers in block 9 are absolute (1..5500), so no segment offset is added.
"""
import argparse, bz2, json, os, struct, sys, urllib.request, datetime as dt
import numpy as np

BUCKET = "https://noaa-himawari9.s3.amazonaws.com/AHI-L1b-FLDK"
MJD0 = dt.datetime(1858, 11, 17)


def fetch(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 1000:
        return dest
    r = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "rs4"}), timeout=120)
    with open(dest + ".part", "wb") as f:
        f.write(r.read())
    os.replace(dest + ".part", dest); return dest


def parse_header(raw):
    """Walk header blocks; return dict with start/end MJD, segment number, first line, and block-9 (line, mjd) pairs."""
    pos = 0; out = {"pairs": []}
    while pos + 3 <= len(raw):
        bnum = raw[pos]; blen = struct.unpack_from("<H", raw, pos + 1)[0]
        if bnum == 1:
            out["mjd_start"], out["mjd_end"] = struct.unpack_from("<dd", raw, pos + 46)
            out["total_header_len"] = struct.unpack_from("<I", raw, pos + 70)[0]
            out["timeline"] = struct.unpack_from("<H", raw, pos + 44)[0]
        elif bnum == 2:
            out["ncols"], out["nlines"] = struct.unpack_from("<HH", raw, pos + 5)
        elif bnum == 3:
            out["sub_lon"] = struct.unpack_from("<d", raw, pos + 3)[0]
            out["cfac"], out["lfac"] = struct.unpack_from("<II", raw, pos + 11)
            out["coff"], out["loff"] = struct.unpack_from("<ff", raw, pos + 19)
        elif bnum == 7:
            out["nseg"] = raw[pos + 3]; out["seg"] = raw[pos + 4]; out["first_line"] = struct.unpack_from("<H", raw, pos + 5)[0]
        elif bnum == 9:
            n = struct.unpack_from("<H", raw, pos + 3)[0]
            for i in range(n):
                ln, t = struct.unpack_from("<Hd", raw, pos + 5 + i * 10)
                out["pairs"].append((int(ln), float(t)))
        if "total_header_len" in out and pos + blen >= out["total_header_len"]:
            break
        if blen == 0: break
        pos += blen
        if bnum >= 12: break
    return out


def build(a):
    os.makedirs(a.cache, exist_ok=True)
    d = a.date; s = a.slot
    pairs = []; meta = {}
    for seg in range(1, 11):
        name = f"HS_{a.sat}_{d}_{s}_B{a.band:02d}_FLDK_R20_S{seg:02d}10.DAT.bz2"
        url = f"{BUCKET}/{d[:4]}/{d[4:6]}/{d[6:]}/{s}/{name}"
        p = fetch(url, os.path.join(a.cache, name))
        raw = bz2.open(p).read(4000)
        h = parse_header(raw)
        if seg == 1:
            meta = {k: h[k] for k in ("mjd_start", "mjd_end", "sub_lon", "cfac", "lfac", "coff", "loff", "ncols", "nlines") if k in h}
        pairs += h["pairs"]
        print(f"seg {seg}: first_line {h.get('first_line')} n_pairs {len(h['pairs'])} lines {h['pairs'][0][0]}..{h['pairs'][-1][0]}", flush=True)
    pairs = sorted(set(pairs))
    nominal = dt.datetime.strptime(d + s, "%Y%m%d%H%M")
    secs = [((MJD0 + dt.timedelta(days=t)) - nominal).total_seconds() for _, t in pairs]
    rows0 = [ln - 1 for ln, _ in pairs]
    t_start = MJD0 + dt.timedelta(days=meta["mjd_start"]); t_end = MJD0 + dt.timedelta(days=meta["mjd_end"])
    out = {"satellite": a.sat, "band": a.band, "date": d, "slot": s, "nominal": nominal.isoformat(),
           "obs_start": t_start.isoformat(), "obs_end": t_end.isoformat(), "n_pairs": len(pairs),
           "sub_lon": meta.get("sub_lon"), "cfac": meta.get("cfac"), "coff": meta.get("coff"),
           "row0": rows0, "seconds_after_nominal": secs}
    json.dump(out, open(a.out_json, "w"))
    print(f"{len(pairs)} (row, time) pairs; obs {t_start:%H:%M:%S.%f}..{t_end:%H:%M:%S.%f}; "
          f"row0 {rows0[0]} -> +{secs[0]:.1f}s, row0 {rows0[-1]} -> +{secs[-1]:.1f}s; "
          f"rows 772..1140 -> +{np.interp(772, rows0, secs):.1f}..+{np.interp(1140, rows0, secs):.1f}s")


def check_geo(a):
    import h5py
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from ahi_geo import latlonh_to_rowcol
    with h5py.File(a.l2_file) as h:
        lat = h["Latitude"]; lon = h["Longitude"]
        rng = np.random.default_rng(1); err = []
        for r, c in zip(rng.integers(100, 5400, 400), rng.integers(100, 5400, 400)):
            la, lo = float(lat[r, c]), float(lon[r, c])
            if la < -900: continue
            rr, cc = latlonh_to_rowcol(la, lo, 0.0)
            err.append((float(rr) - r, float(cc) - c, la, lo))
    e = np.array(err)
    print(f"{len(e)} samples: row err mean {e[:,0].mean():+.3f} max|.| {np.abs(e[:,0]).max():.3f}; "
          f"col err mean {e[:,1].mean():+.3f} max|.| {np.abs(e[:,1]).max():.3f} (pixels)")
    k = np.abs(e[:, 0]).argmax(); print("worst row:", e[k])


def check_ptree(a):
    import netCDF4
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from ahi_geo import latlonh_to_rowcol, LineTimes
    lt = LineTimes(a.line_json)
    ds = netCDF4.Dataset(a.ptree_nc); plat = ds["latitude"][:]; plon = ds["longitude"][:]; hour = ds["Hour"]
    slot = dt.datetime.strptime(os.path.basename(a.ptree_nc).split("_")[2] + os.path.basename(a.ptree_nc).split("_")[3], "%Y%m%d%H%M")
    print("P-Tree slot", slot, "table slot", lt.meta.get("nominal"))
    for la, lo in [(50, 120), (40, 122), (36, 122), (32, 125), (25, 130), (10, 140), (0, 140.7), (-20, 150), (-40, 150)]:
        i = int(np.argmin(np.abs(plat - la))); j = int(np.argmin(np.abs(plon - lo)))
        hv = hour[i, j]
        if np.ma.is_masked(hv): print(f"  lat {la} lon {lo}: ptree fill"); continue
        pt = (float(hv) - slot.hour) * 3600.0 - slot.minute * 60.0
        r, c = latlonh_to_rowcol(la, lo, 0.0)
        print(f"  lat {la:5.1f} lon {lo:6.1f}: row {float(r):7.1f}  table +{float(lt(r)):6.1f}s   ptree +{pt:6.1f}s   diff {float(lt(r)) - pt:+.1f}s")


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("out_json"); b.add_argument("--date", required=True); b.add_argument("--slot", required=True)
    b.add_argument("--band", type=int, default=13); b.add_argument("--sat", default="H09"); b.add_argument("--cache", default="./data/ahi_hsd_hdr")
    g = sub.add_parser("check-geo"); g.add_argument("l2_file")
    p = sub.add_parser("check-ptree"); p.add_argument("line_json"); p.add_argument("ptree_nc")
    a = ap.parse_args()
    {"build": build, "check-geo": check_geo, "check-ptree": check_ptree}[a.cmd](a)


if __name__ == "__main__":
    main()
