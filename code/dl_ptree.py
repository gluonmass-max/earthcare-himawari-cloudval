#!/usr/bin/env python3
"""Download JAXA P-Tree Himawari-9 L2 Cloud Property (CLP) files over SFTP (ftp.ptree.jaxa.jp:2051).

Remote layout: /pub/himawari/L2/CLP/<VER>/<YYYYMM>/<DD>/<HH>/NC_H09_<YYYYMMDD>_<HHMM>_L2CLP<VER>_FLDK.02401_02401.nc
Credentials: two lines (user, password) in --cred (default ./.secrets/ptree); never printed.

Slot selection, one of:
  --frames-csv CSV      rows with 'ys_in' (YYYY-MM-DD HH:MM:SS, UTC) [and 'daynight']: for each row take the 10-min
                        slot containing ys_in plus --before/--after neighbouring slots (default 1/1 -> 3 files per frame)
  --start/--end/--hours  all 10-min slots of the given hours (e.g. --hours 05,06,17) for each day in [start, end]
Files go to OUTDIR/<YYYYMM>/<file>; existing files with the remote size are skipped; .part is used while downloading.
Usage: dl_ptree.py OUTDIR (--frames-csv F | --start YYYYMMDD --end YYYYMMDD --hours HH,HH) [--day-only] [--version 010]
"""
import argparse, csv, os, sys, time, datetime as dt, socket, struct
import paramiko

HOST, PORT = "ftp.ptree.jaxa.jp", 2051
LOCAL_PROXY = os.environ.get("RS4_PROXY", "127.0.0.1:10808")   # v2rayN/xray "mixed" inbound (SOCKS5 + HTTP)


def proxy_addr(mode):
    """--proxy none | auto | host:port. 'auto' = use the local proxy if its port accepts connections (direct SFTP to
    JAXA is reset on this host when the TUN is off; the proxy path works)."""
    if mode == "none":
        return None
    hp = LOCAL_PROXY if mode == "auto" else mode.replace("socks5://", "")
    host, port = hp.rsplit(":", 1)
    try:
        socket.create_connection((host, int(port)), timeout=3).close()
        return host, int(port)
    except OSError:
        if mode != "auto":
            raise
        return None


def socks5_connect(proxy, host, port, timeout=30):
    """Minimal SOCKS5 CONNECT (no auth) -> connected socket to host:port through the proxy."""
    s = socket.create_connection(proxy, timeout=timeout)
    s.sendall(b"\x05\x01\x00")
    if s.recv(2) != b"\x05\x00":
        raise OSError("socks5: handshake refused")
    hb = host.encode()
    s.sendall(b"\x05\x01\x00\x03" + bytes([len(hb)]) + hb + struct.pack(">H", port))
    r = s.recv(4)
    if r[:2] != b"\x05\x00":
        raise OSError(f"socks5: connect failed (rep={r[1] if len(r) > 1 else '?'})")
    if r[3] == 1: s.recv(6)
    elif r[3] == 3: s.recv(s.recv(1)[0] + 2)
    elif r[3] == 4: s.recv(18)
    return s


def connect(cred, proxy_mode="auto"):
    u, p = open(cred).read().split()
    px = proxy_addr(proxy_mode)
    sock = socks5_connect(px, HOST, PORT) if px else socket.create_connection((HOST, PORT), timeout=30)
    tr = paramiko.Transport(sock); tr.banner_timeout = 30; tr.connect(username=u, password=p)
    sf = paramiko.SFTPClient.from_transport(tr); sf.get_channel().settimeout(120)   # stalled transfer -> error, not hang
    sf._rs4_via = f"socks5 {px[0]}:{px[1]}" if px else "direct"
    return tr, sf


def slots_from_frames(path, before, after, day_only):
    out = set()
    for r in csv.DictReader(open(path)):
        if day_only and r.get("daynight", "day") != "day":
            continue
        t = dt.datetime.strptime(r["ys_in"], "%Y-%m-%d %H:%M:%S")
        base = t.replace(minute=(t.minute // 10) * 10, second=0, microsecond=0)
        for k in range(-before, after + 1):
            out.add(base + dt.timedelta(minutes=10 * k))
    return sorted(out)


def slots_from_range(start, end, hours):
    d0 = dt.datetime.strptime(start, "%Y%m%d"); d1 = dt.datetime.strptime(end, "%Y%m%d")
    out = []
    d = d0
    while d <= d1:
        for h in hours:
            for m in range(0, 60, 10):
                out.append(d.replace(hour=h, minute=m))
        d += dt.timedelta(days=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--frames-csv"); ap.add_argument("--before", type=int, default=1); ap.add_argument("--after", type=int, default=1)
    ap.add_argument("--start"); ap.add_argument("--end"); ap.add_argument("--hours", default="")
    ap.add_argument("--day-only", action="store_true")
    ap.add_argument("--version", default="010")
    ap.add_argument("--cred", default="./.secrets/ptree")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--shard", default="", help="i/n: only every n-th slot starting at i (parallel connections)")
    ap.add_argument("--proxy", default="auto", help="none | auto | host:port (SOCKS5); auto = local proxy if its port is open")
    a = ap.parse_args()
    if a.frames_csv:
        slots = slots_from_frames(a.frames_csv, a.before, a.after, a.day_only)
    elif a.start and a.end and a.hours:
        slots = slots_from_range(a.start, a.end, [int(h) for h in a.hours.split(",")])
    else:
        sys.exit("give --frames-csv or --start/--end/--hours")
    if a.max: slots = slots[:a.max]
    if a.shard:
        i, n = [int(x) for x in a.shard.split("/")]; slots = slots[i::n]
        if not slots: print("no slots in this shard"); return
    print(f"{len(slots)} slots {slots[0]:%Y-%m-%d %H:%M} .. {slots[-1]:%Y-%m-%d %H:%M}", flush=True)
    tr, sf = connect(a.cred, a.proxy); print(f"connected ({sf._rs4_via})", flush=True)
    n_ok = n_skip = n_fail = 0; total = 0; t0 = time.time()
    hour_cache = {}                                              # remote hour dir -> list of file names

    def remote_name(sf, s):
        """File name for slot s in its remote hour dir: the satellite prefix is NC_H09_ normally but NC_H08_ while
        Himawari-8 serves as backup (e.g. from 2025-10-11/12), so look the name up instead of assuming it."""
        rdir = f"/pub/himawari/L2/CLP/{a.version}/{s:%Y%m}/{s:%d}/{s:%H}"
        if rdir not in hour_cache:
            try:
                hour_cache[rdir] = sf.listdir(rdir)
            except FileNotFoundError:
                hour_cache[rdir] = []
        tag = f"_{s:%Y%m%d}_{s:%H%M}_L2CLP{a.version}_FLDK.02401_02401.nc"
        hits = sorted(n for n in hour_cache[rdir] if n.endswith(tag) and n.startswith("NC_H0"))
        return rdir, (hits[-1] if hits else None)               # prefer H09 over H08 if both exist

    for s in slots:
        ldir = os.path.join(a.outdir, f"{s:%Y%m}"); os.makedirs(ldir, exist_ok=True)
        for attempt in range(4):
            try:
                rdir, name = remote_name(sf, s)
                if name is None:
                    raise FileNotFoundError(rdir + f"/*_{s:%Y%m%d}_{s:%H%M}_*")
                rpath = rdir + "/" + name; lpath = os.path.join(ldir, name); tmp = lpath + ".part"
                rsize = sf.stat(rpath).st_size
                if os.path.exists(lpath) and os.path.getsize(lpath) == rsize:
                    n_skip += 1; break
                t = time.time(); sf.get(rpath, tmp)
                if os.path.getsize(tmp) != rsize:
                    raise IOError(f"size mismatch {os.path.getsize(tmp)} != {rsize}")
                os.replace(tmp, lpath); n_ok += 1; total += rsize
                print(f"OK {name} {rsize/1e6:.1f} MB {time.time()-t:.1f}s", flush=True); break
            except FileNotFoundError as e:
                n_fail += 1; print(f"MISSING {e}", flush=True); break
            except Exception as e:
                print(f"  retry {attempt+1} {s:%Y%m%d_%H%M}: {e}", file=sys.stderr, flush=True); time.sleep(5 * (attempt + 1))
                hour_cache.clear()
                try:
                    tr.close()
                except Exception:
                    pass
                for k in range(3):                               # reconnect (proxy re-probed each time)
                    try:
                        tr, sf = connect(a.cred, a.proxy); print(f"  reconnected ({sf._rs4_via})", flush=True); break
                    except Exception as e2:
                        print(f"  reconnect {k+1} failed: {e2}", file=sys.stderr, flush=True); time.sleep(20 * (k + 1))
        else:
            n_fail += 1; print(f"FAIL {s:%Y%m%d_%H%M}", flush=True)
    dt_ = time.time() - t0
    print(f"done: ok={n_ok} skip={n_skip} fail={n_fail} {total/1e6:.0f} MB in {dt_:.0f}s ({total/1e6/max(dt_,1):.1f} MB/s)")


if __name__ == "__main__":
    main()
