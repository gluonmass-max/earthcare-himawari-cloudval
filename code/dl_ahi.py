#!/usr/bin/env python3
"""Download Himawari-9 NOAA enterprise L2 cloud files (CMSK / CHGT / CPHS, full disk, 10 min) from the
public bucket noaa-himawari9 for the 10-min slots that overlap EarthCARE frames listed in a frames CSV,
or for explicit slots.

Usage: dl_ahi.py OUTDIR (--frames FRAMES_CSV [--date 2025-06-15] [--pad-min 10] | --slots 202506150500,202506150510)
       [--products CMSK,CHGT,CPHS] [--max N] [--workers 4]
Files go to OUTDIR/YYYY/MM/DD/HHMM/<name>.nc . Existing files with matching size are skipped.
"""
import argparse, csv, os, sys, time, urllib.request, datetime as dt, xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

BUCKET = "https://noaa-himawari9.s3.amazonaws.com/"
PREFIX = "AHI-L2-FLDK-Clouds/"


def list_slot(slot):
    """slot = 'YYYYMMDDHHMM' -> list of (key, size)."""
    p = f"{PREFIX}{slot[:4]}/{slot[4:6]}/{slot[6:8]}/{slot[8:12]}/"
    url = BUCKET + "?list-type=2&prefix=" + p
    for i in range(5):
        try:
            x = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "rs4-dl"}), timeout=60).read()
            ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
            root = ET.fromstring(x)
            return [(c.find("s:Key", ns).text, int(c.find("s:Size", ns).text)) for c in root.findall("s:Contents", ns)]
        except Exception as e:
            print(f"  list retry {i+1}: {e}", file=sys.stderr); time.sleep(5 * (i + 1))
    return []


def fetch(key, size, outdir):
    dest = os.path.join(outdir, key[len(PREFIX):])
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        return key, size, 0.0, "skip"
    tmp = dest + ".part"; t = time.time()
    for i in range(6):
        try:
            have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            if have >= size:
                os.remove(tmp); have = 0
            hdr = {"User-Agent": "rs4-dl"}
            if have: hdr["Range"] = f"bytes={have}-"          # resume a stalled transfer
            with urllib.request.urlopen(urllib.request.Request(BUCKET + key, headers=hdr), timeout=90) as r, open(tmp, "ab" if have else "wb") as f:
                while True:
                    b = r.read(4 << 20)                          # socket timeout 90 s applies per read
                    if not b: break
                    f.write(b)
            if os.path.getsize(tmp) != size:
                raise RuntimeError(f"size mismatch {os.path.getsize(tmp)} != {size}")
            os.replace(tmp, dest)
            return key, size, time.time() - t, "ok"
        except Exception as e:
            print(f"  retry {i+1} {key.split('/')[-1]}: {e}", file=sys.stderr); time.sleep(10 * (i + 1))
    return key, size, time.time() - t, "fail"


def slots_from_frames(csv_path, date, pad_min):
    slots = set()
    for r in csv.DictReader(open(csv_path)):
        if date and not r["sensing"].startswith(date.replace("-", "")): continue
        if not r["start"]: continue
        s = dt.datetime.fromisoformat(r["start"].replace("Z", "+00:00")).replace(tzinfo=None)
        e = dt.datetime.fromisoformat(r["end"].replace("Z", "+00:00")).replace(tzinfo=None) if r["end"] else s + dt.timedelta(minutes=11)
        t = (s - dt.timedelta(minutes=pad_min)).replace(second=0, microsecond=0); t -= dt.timedelta(minutes=t.minute % 10)
        while t <= e + dt.timedelta(minutes=pad_min):
            slots.add(t.strftime("%Y%m%d%H%M")); t += dt.timedelta(minutes=10)
    return sorted(slots)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir"); ap.add_argument("--frames", default=""); ap.add_argument("--date", default="")
    ap.add_argument("--pad-min", type=int, default=0); ap.add_argument("--slots", default="")
    ap.add_argument("--products", default="CMSK,CHGT,CPHS"); ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    slots = a.slots.split(",") if a.slots else slots_from_frames(a.frames, a.date, a.pad_min)
    prods = set("AHI-" + p for p in a.products.split(","))
    print(f"{len(slots)} slots: {slots[:6]}{' ...' if len(slots) > 6 else ''}")
    todo = []
    for s in slots:
        keys = list_slot(s)
        sel = [(k, n) for k, n in keys if k.split("/")[-1][:8] in prods]
        if not sel: print(f"  {s}: no files in bucket", flush=True)
        todo += sel
    if a.max: todo = todo[:a.max]
    print(f"{len(todo)} files, {sum(n for _, n in todo)/1e9:.2f} GB", flush=True)
    t0 = time.time(); got = 0; st = {"ok": 0, "skip": 0, "fail": 0}
    with ThreadPoolExecutor(a.workers) as ex:
        for key, size, dt_, s in ex.map(lambda kn: fetch(kn[0], kn[1], a.outdir), todo):
            st[s] += 1
            if s == "ok": got += size
            print(f"{s:4s} {key.split('/')[-1]} {size/1e6:.0f} MB {dt_:.0f}s", flush=True)
    el = time.time() - t0
    print(f"done {st} {got/1e9:.2f} GB in {el:.0f}s ({got/1e6/max(el,1):.1f} MB/s)")


if __name__ == "__main__":
    main()
