#!/usr/bin/env python3
"""Query the ESA MAAP STAC catalogue for EarthCARE L2 frames over an East-Asia box and write a
deduplicated frame list (one row per frame x product, newest baseline kept).

Usage: catalog_earthcare.py OUTDIR [--start 2025-06-01] [--end 2025-07-01] [--bbox 100,20,150,50]
Writes OUTDIR/catalog_<start>_<end>.json (raw items) and OUTDIR/frames_<start>_<end>.csv.
No login needed for the search. Download needs an EO Sign In token (see dl_earthcare.py).
"""
import argparse, json, os, sys, time, urllib.request, urllib.parse, csv, datetime as dt

STAC = "https://catalog.maap.eo.esa.int/catalogue/collections/EarthCAREL2Validated_MAAP/items"
PRODUCTS = ["ATL_TC__2A", "ATL_CTH_2A", "ATL_EBD_2A", "CPR_CLD_2A", "CPR_TC__2A", "AC__TC__2B", "MSI_CM__2A", "AM__CTH_2B"]


def fetch(url, tries=6):
    for i in range(tries):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "rs4-catalog"}), timeout=120)
            return json.load(r)
        except Exception as e:
            print(f"  retry {i+1}: {e}", file=sys.stderr)
            time.sleep(5 * (i + 1))
    raise RuntimeError("STAC fetch failed: " + url)


def search(bbox, t0, t1):
    """Page through the catalogue one day at a time (limit 1000 is enough per day)."""
    items = []
    d = t0
    while d < t1:
        d2 = min(d + dt.timedelta(days=1), t1)
        q = {"bbox": bbox, "datetime": f"{d:%Y-%m-%dT%H:%M:%SZ}/{d2:%Y-%m-%dT%H:%M:%SZ}", "limit": 1000}
        js = fetch(STAC + "?" + urllib.parse.urlencode(q))
        feats = js.get("features", [])
        items += feats
        print(f"{d:%Y-%m-%d}: {len(feats)} items", flush=True)
        d = d2
    return items


def parse_id(fid):
    # fixed-width: ECA_EXBA_ATL_TC__2A_20250615T173634Z_20250929T172006Z_05956B
    #              0123456789         19                 36                 53
    if len(fid) < 60 or fid[3] != "_" or fid[8] != "_":
        raise ValueError(fid)
    baseline = fid[6:8]            # 'BA'
    product = fid[9:19]            # 'ATL_TC__2A' (double underscores kept)
    sensing = fid[20:36]; processing = fid[37:53]; frame = fid[54:60]
    return baseline, product, sensing, processing, frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--start", default="2025-06-01")
    ap.add_argument("--end", default="2025-07-01")
    ap.add_argument("--bbox", default="100,20,150,50")
    ap.add_argument("--from-json", action="store_true", help="reuse the saved raw catalogue instead of querying")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    t0 = dt.datetime.fromisoformat(a.start); t1 = dt.datetime.fromisoformat(a.end)
    raw = os.path.join(a.outdir, f"catalog_{a.start}_{a.end}.json")
    if a.from_json and os.path.exists(raw):
        items = json.load(open(raw)); print("raw items (cached):", len(items))
    else:
        items = search(a.bbox, t0, t1)
        json.dump(items, open(raw, "w"))
        print("raw items:", len(items), "->", raw)
    from collections import Counter
    print("all products in catalogue:", dict(sorted(Counter(parse_id(it["id"])[1] for it in items if len(it["id"]) >= 60).items())))

    best = {}   # (product, sensing, frame) -> item with newest baseline/processing
    for it in items:
        try:
            baseline, product, sensing, processing, frame = parse_id(it["id"])
        except Exception:
            continue
        if product not in PRODUCTS:
            continue
        key = (product, sensing, frame)
        if key not in best or (baseline, processing) > best[key][0]:
            assets = it["assets"]
            href = [v["href"] for k, v in assets.items() if v["href"].endswith((".h5", ".ZIP", ".zip"))]
            best[key] = ((baseline, processing), it, href[0] if href else "")
    rows = []
    for (product, sensing, frame), ((baseline, processing), it, href) in sorted(best.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        pr = it["properties"]
        rows.append({"product": product, "frame": frame, "sensing": sensing, "baseline": baseline, "processing": processing,
                     "start": pr.get("start_datetime") or pr.get("datetime"), "end": pr.get("end_datetime", ""),
                     "orbit_dir": pr.get("sat:orbit_state", pr.get("orbitDirection", "")), "id": it["id"], "href": href,
                     "bbox": ";".join(f"{x:.2f}" for x in it.get("bbox", []))})
    out = os.path.join(a.outdir, f"frames_{a.start}_{a.end}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    from collections import Counter
    c = Counter(r["product"] for r in rows)
    print("unique frames per product:", dict(c))
    print("baselines:", dict(Counter((r["product"], r["baseline"]) for r in rows)))
    print("->", out)


if __name__ == "__main__":
    main()
