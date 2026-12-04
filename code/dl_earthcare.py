#!/usr/bin/env python3
"""Download EarthCARE L2 frames listed by catalog_earthcare.py from the ESA MAAP data endpoint.

Authentication (ESA MAAP docs, catalog.maap.eo.esa.int/doc/examples/ESAMAAP_ecdataaccess.html):
  1. Log in with EO Sign In and generate a 90-day *offline token* at
     https://portal.maap.eo.esa.int/ini/services/auth/token/90dToken.php
  2. Save it to ./.secrets/maap_token (one line) or export MAAP_TOKEN.
  3. This script exchanges the offline token for a short-lived access token at the MAAP IAM
     (client_id 'offline-token' + the public client secret printed in ESA's docs) and sends it as
     'Authorization: Bearer <access_token>'. The access token is refreshed every 20 min or on HTTP 401.
     If the exchange fails (e.g. the file holds a direct long-lasting token), the token is used as-is.

Usage: dl_earthcare.py FRAMES_CSV OUTDIR [--products ATL_TC__2A,ATL_CTH_2A,...] [--frames 05956B,...]
       [--date 2025-06-15] [--yellow-sea] [--max N] [--check] [--token-file PATH]
Files go to OUTDIR/<product>/<id>.h5 ; partial files resume; existing complete files are skipped.
Exit code 2 if no usable token.
"""
import os, argparse, csv, os, sys, time, json, socket, urllib.request, urllib.parse, urllib.error

IAM_URL = "https://iam.maap.eo.esa.int/realms/esa-maap/protocol/openid-connect/token"
CLIENT_ID = "offline-token"
CLIENT_SECRET = os.environ.get("MAAP_CLIENT_SECRET", "")   # public value documented by ESA MAAP (see the MAAP data-access docs); set it in the environment
LOCAL_PROXY = os.environ.get("RS4_PROXY", "127.0.0.1:10808")   # v2rayN/xray "mixed" inbound (HTTP CONNECT + SOCKS5)
PROXY = {"mode": "auto", "on": False}


def local_proxy():
    """(host, port) of the local proxy if its port accepts connections, else None."""
    hp = LOCAL_PROXY if PROXY["mode"] in ("auto", "force") else PROXY["mode"]
    host, port = hp.rsplit(":", 1)
    try:
        socket.create_connection((host, int(port)), timeout=3).close(); return host, int(port)
    except OSError:
        return None


def use_proxy():
    """Route all urllib traffic through the local proxy (direct MAAP/IAM access is unreliable on some networks)."""
    px = local_proxy()
    if not px:
        return False
    url = f"http://{px[0]}:{px[1]}"
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({"http": url, "https": url})))
    PROXY["on"] = True; print(f"using local proxy {px[0]}:{px[1]}", flush=True)
    return True


class Auth:
    def __init__(self, token_file):
        self.offline = os.environ.get("MAAP_TOKEN") or (open(token_file).read().strip() if os.path.exists(token_file) else "")
        self.access = ""; self.t_access = 0; self.direct = False

    def refresh(self):
        if not self.offline:
            return ""
        data = urllib.parse.urlencode({"client_id": CLIENT_ID, "client_secret": CLIENT_SECRET, "grant_type": "refresh_token",
                                       "refresh_token": self.offline, "scope": "offline_access openid"}).encode()
        try:
            r = urllib.request.urlopen(urllib.request.Request(IAM_URL, data=data, headers={"User-Agent": "rs4-dl"}), timeout=60)
            js = json.load(r); self.access = js.get("access_token", ""); self.t_access = time.time()
            print(f"access token obtained (expires_in={js.get('expires_in')} s)", flush=True)
            self.direct = False
        except urllib.error.HTTPError as e:
            body = e.read()[:200]
            print(f"token exchange failed: HTTP {e.code} {body!r}; will try the token directly as Bearer", flush=True)
            self.access = self.offline; self.t_access = time.time(); self.direct = True
        except Exception as e:
            print(f"token exchange error: {e}; will try the token directly as Bearer", flush=True)
            self.access = self.offline; self.t_access = time.time(); self.direct = True
        return self.access

    def header(self):
        if not self.access or (not self.direct and time.time() - self.t_access > 1200):
            self.refresh()
        return {"User-Agent": "rs4-dl", "Authorization": "Bearer " + self.access} if self.access else {"User-Agent": "rs4-dl"}


def download(href, dest, auth, tries=5):
    tmp = dest + ".part"
    for i in range(tries):
        try:
            have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            hdr = auth.header()
            if have: hdr["Range"] = f"bytes={have}-"
            with urllib.request.urlopen(urllib.request.Request(href, headers=hdr), timeout=120) as r:
                if have and r.status != 206:
                    have = 0                                   # server ignored Range: start over
                total = int(r.headers.get("Content-Length", 0)) + have
                with open(tmp, "ab" if have else "wb") as f:
                    while True:
                        b = r.read(4 << 20)
                        if not b: break
                        f.write(b)
            n = os.path.getsize(tmp)
            if total and n != total:
                raise RuntimeError(f"size mismatch {n} != {total}")
            with open(tmp, "rb") as f:
                magic = f.read(8)
            if magic[:4] != b"\x89HDF":
                raise RuntimeError(f"not an HDF5 file (magic {magic!r})")
            os.replace(tmp, dest)
            return n, 200, "ok"
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):                             # token expired or refresh failed during a network glitch:
                if i < tries - 1 and not auth.direct:            # refresh and retry with backoff instead of giving up
                    print(f"  auth {e.code}, refreshing token (attempt {i+1})", file=sys.stderr, flush=True)
                    time.sleep(30 * (i + 1)); auth.refresh(); continue
                return None, e.code, "auth"
            if e.code == 416:                                   # range not satisfiable -> restart
                if os.path.exists(tmp): os.remove(tmp)
            print(f"  retry {i+1}: HTTP {e.code}", file=sys.stderr); time.sleep(10 * (i + 1))
        except Exception as e:                               # connection-level failure (reset, timeout, truncated body)
            print(f"  retry {i+1}: {e}", file=sys.stderr)
            if i >= 1 and PROXY["mode"] != "none" and not PROXY["on"] and use_proxy():
                continue                                     # auto: switch to the local proxy after 2 direct failures
            time.sleep(10 * (i + 1))
    return None, -1, "failed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_csv"); ap.add_argument("outdir")
    ap.add_argument("--products", default="ATL_TC__2A,ATL_CTH_2A,CPR_CLD_2A,AC__TC__2B")
    ap.add_argument("--frames", default=""); ap.add_argument("--date", default="")
    ap.add_argument("--yellow-sea", action="store_true", help="only frames whose bbox touches 117-127E, 32-41N")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--shard", default="", help="i/n: process only rows with index %% n == i (for parallel streams)")
    ap.add_argument("--check", action="store_true", help="only test the token on the first file (HEAD-like 1 KB range read)")
    ap.add_argument("--token-file", default="./.secrets/maap_token")
    ap.add_argument("--proxy", default="auto", help="none | auto (direct, switch to local proxy after repeated connection "
                                                   "failures) | force (local proxy from the start) | host:port")
    a = ap.parse_args()
    PROXY["mode"] = a.proxy
    if a.proxy not in ("none", "auto") and not use_proxy():
        print("proxy requested but its port is closed:", LOCAL_PROXY if a.proxy == "force" else a.proxy); sys.exit(2)
    auth = Auth(a.token_file)
    if not auth.offline:
        print("NO TOKEN: export MAAP_TOKEN or write the offline token to", a.token_file); sys.exit(2)
    auth.refresh()
    prods = set(a.products.split(",")); frames = set(filter(None, a.frames.split(",")))

    def touches_ys(bb):
        try:
            x0, y0, x1, y1 = [float(v) for v in bb.split(";")]
        except Exception:
            return False
        return x0 < 127 and x1 > 117 and y0 < 41 and y1 > 32

    rows = [r for r in csv.DictReader(open(a.frames_csv)) if r["product"] in prods and r["href"]
            and (not frames or r["frame"] in frames) and (not a.date or r["sensing"].startswith(a.date.replace("-", "")))
            and (not a.yellow_sea or touches_ys(r["bbox"]))]
    if a.max: rows = rows[:a.max]
    if a.shard:
        i, n = [int(x) for x in a.shard.split("/")]; rows = rows[i::n]
    print(f"{len(rows)} files selected")
    if a.check:
        r = rows[0]; hdr = auth.header(); hdr["Range"] = "bytes=0-1023"
        try:
            resp = urllib.request.urlopen(urllib.request.Request(r["href"], headers=hdr), timeout=60)
            print("CHECK OK:", resp.status, resp.headers.get("Content-Type"), "Content-Range:", resp.headers.get("Content-Range"), r["id"])
        except urllib.error.HTTPError as e:
            print("CHECK FAILED: HTTP", e.code, e.read()[:200]); sys.exit(2)
        return
    n_ok = n_skip = n_fail = 0; t0 = time.time(); total = 0
    for r in rows:
        d = os.path.join(a.outdir, r["product"]); os.makedirs(d, exist_ok=True)
        dest = os.path.join(d, r["id"] + ".h5")
        if os.path.exists(dest) and os.path.getsize(dest) > 1000:
            n_skip += 1; continue
        t = time.time(); n, status, what = download(r["href"], dest, auth)
        if n is None:
            n_fail += 1; print(f"FAIL {status} {what} {r['id']}", flush=True)
            if what == "auth":
                print("Server rejected the token (HTTP %s). Stop." % status); sys.exit(2)
            continue
        n_ok += 1; total += n
        print(f"OK {r['id']} {n/1e6:.1f} MB in {time.time()-t:.1f}s", flush=True)
    dt_ = time.time() - t0
    print(f"done: ok={n_ok} skip={n_skip} fail={n_fail} {total/1e6:.0f} MB in {dt_:.0f}s ({total/1e6/max(dt_,1):.1f} MB/s)")


if __name__ == "__main__":
    main()
