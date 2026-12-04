#!/usr/bin/env python3
"""Himawari-8/9 AHI full-disk fixed-grid geometry (2 km, 5500x5500) and scan-line timing.

Forward projection (CGMS LRIT/HRIT normalized geostationary projection, WGS84 ellipsoid) for a point at geodetic
(lat, lon) and height h above the ellipsoid -> fractional 0-based (row, col) of the NOAA L2 / HSD 2-km grid.
Using h = cloud-top height gives the pixel in which the geostationary imager sees that cloud top (forward parallax).
Parameters from the HSD user's guide: sub_lon 140.7, CFAC=LFAC=20466275, COFF=LOFF=2750.5, sat distance 42164 km.
Validated 2026-10-28 against the Latitude/Longitude arrays of AHI-CHGT files (see ahi_timing.py --check-geo).

Line timing: load_line_times(json) -> callable seconds_after_nominal(row) from the table built by ahi_timing.py.
"""
import json
import numpy as np

SUB_LON = 140.7
CFAC = LFAC = 20466275.0
COFF = LOFF = 2750.5
H_SAT = 42164.0          # km, distance Earth centre - satellite
A_EQ = 6378.137          # km
B_POL = 6356.7523        # km
E2 = 1.0 - (B_POL / A_EQ) ** 2
DEG = np.pi / 180.0


def latlonh_to_rowcol(lat, lon, h_m=0.0):
    """lat, lon in degrees (arrays ok), h_m height above ellipsoid in metres -> (row, col) fractional, 0-based.
    Returns NaN where the point is not visible from the satellite."""
    lat = np.asarray(lat, dtype=float); lon = np.asarray(lon, dtype=float); h = np.asarray(h_m, dtype=float) / 1000.0
    phi = lat * DEG; lam = (lon - SUB_LON) * DEG
    n = A_EQ / np.sqrt(1.0 - E2 * np.sin(phi) ** 2)
    x = (n + h) * np.cos(phi) * np.cos(lam)
    y = (n + h) * np.cos(phi) * np.sin(lam)
    z = (n * (1.0 - E2) + h) * np.sin(phi)
    r1 = H_SAT - x; r2 = -y; r3 = z
    rn = np.sqrt(r1 ** 2 + r2 ** 2 + r3 ** 2)
    sx = np.arctan2(-r2, r1) / DEG                     # scan angle, degrees, +east
    sy = np.arcsin(-r3 / rn) / DEG                     # +south
    col = COFF + sx * (2.0 ** -16) * CFAC - 1.0        # 0-based fractional index
    row = LOFF + sy * (2.0 ** -16) * LFAC - 1.0
    # visibility: the satellite must be above the local horizon (vector to satellite . position vector > 0)
    vis = (r1 * x + (-r2) * y + r3 * z) > 0
    row = np.where(vis, row, np.nan); col = np.where(vis, col, np.nan)
    return row, col


def rowcol_to_latlon(row, col):
    """Inverse CGMS projection: 0-based fractional (row, col) -> geodetic (lat, lon) of the ellipsoid surface point.
    NaN where the line of sight misses the Earth."""
    row = np.asarray(row, dtype=float); col = np.asarray(col, dtype=float)
    x = ((col + 1.0) - COFF) / (CFAC * 2.0 ** -16) * DEG
    y = ((row + 1.0) - LOFF) / (LFAC * 2.0 ** -16) * DEG
    cx, cy, sx, sy = np.cos(x), np.cos(y), np.sin(x), np.sin(y)
    k = (A_EQ / B_POL) ** 2
    q = cy ** 2 + k * sy ** 2
    disc = (H_SAT * cx * cy) ** 2 - q * (H_SAT ** 2 - A_EQ ** 2)
    with np.errstate(invalid="ignore"):
        sd = np.sqrt(disc)
        sn = (H_SAT * cx * cy - sd) / q
        s1 = H_SAT - sn * cx * cy; s2 = sn * sx * cy; s3 = -sn * sy
        sxy = np.sqrt(s1 ** 2 + s2 ** 2)
        lon = (np.arctan2(s2, s1) / DEG + SUB_LON + 180.0) % 360.0 - 180.0
        lat = np.arctan(k * s3 / sxy) / DEG
    bad = ~(disc >= 0)
    lat = np.where(bad, np.nan, lat); lon = np.where(bad, np.nan, lon)
    return lat, lon


def viewing_zenith(lat, lon, h_m=0.0):
    """Satellite viewing zenith angle (degrees) at a point."""
    lat = np.asarray(lat, dtype=float); lon = np.asarray(lon, dtype=float); h = np.asarray(h_m, dtype=float) / 1000.0
    phi = lat * DEG; lam = (lon - SUB_LON) * DEG
    n = A_EQ / np.sqrt(1.0 - E2 * np.sin(phi) ** 2)
    p = np.stack([(n + h) * np.cos(phi) * np.cos(lam), (n + h) * np.cos(phi) * np.sin(lam), (n * (1.0 - E2) + h) * np.sin(phi)], -1)
    s = np.array([H_SAT, 0.0, 0.0])
    up = np.stack([np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)], -1)   # geodetic up
    v = s - p; v /= np.linalg.norm(v, axis=-1, keepdims=True)
    return np.arccos(np.clip((v * up).sum(-1), -1, 1)) / DEG


class LineTimes:
    """Seconds after the nominal slot time as a function of (0-based) row, piecewise linear from the HSD table."""
    def __init__(self, path):
        d = json.load(open(path))
        self.rows = np.asarray(d["row0"], dtype=float); self.secs = np.asarray(d["seconds_after_nominal"], dtype=float)
        self.meta = {k: v for k, v in d.items() if k not in ("row0", "seconds_after_nominal")}

    def __call__(self, row):
        return np.interp(np.asarray(row, dtype=float), self.rows, self.secs)
