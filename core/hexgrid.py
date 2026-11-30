"""Hexagon heatmap: a regular honeycomb of hexes laid out ON THE GROUND (metres), projected into
the image, so it reads as a structured grid lying on the road (the Demo view).

  ground transform  image -> ground homography fitted from the camera's own to_world (DJI
                    telemetry pose, or the manual calibration); without a ground scale the hexes
                    are laid out in image pixels instead
  lattice           flat-top hexes `hex_m` metres across the flats (default 5 m: about one car
                    length / one lane)
  values per hex    from the heat grid (core/heatgrid.py), no new data:
                      vehicles  = max passes over its cells (each vehicle adds <= 1 per cell)
                      speed     = sum speed_sum / sum speed_n                     (km/h)
                      density   = mean occupied share of its road cells           (0..1)
                      road      = share of its cells any vehicle used
  shown             vehicles >= min_vehicles and road >= min_road, so the honeycomb follows the
                    roads and nothing is drawn on buildings or footpaths

Also the flow-arrow geometry (simplified + smoothed centre line -> tapered ribbon with an
arrowhead) used by the Paths layer. Both renderers only fill the polygons written here.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

SQ3 = math.sqrt(3.0)
ALPHA_LEVELS = (0.30, 0.38, 0.46, 0.55)        # by vehicle volume (log), quantised: same in both renderers
# Density view honeycomb ("cells", ~2.5 m): light cells faint, moderate / heavy solid, so the eye
# goes to where it gets busy; soft light-tinted borders. Mirrored in web/src/overlay/heat.ts.
CELL_FILL = (0.14, 0.42, 0.55)                 # by density band (light, moderate, heavy)
CELL_LEVEL_STEP = 0.04                         # + per volume level (0..3)
CELL_EDGE = (0.35, 0.70, 0.80)                 # border opacity by band


def cell_edge_rgb(rgb):
    """The light tint of a band colour used for the cell borders."""
    return tuple(min(255, int(c * 0.5 + 128)) for c in rgb)


# --------------------------------------------------------------------------- ground transform
def fit_ground_h(to_world, W: int, H: int, nx: int = 24, ny: int = 14) -> np.ndarray | None:
    """Image -> ground (metres) homography from a camera's to_world on a grid of image points."""
    xs = np.linspace(0.02 * W, 0.98 * W, nx)
    ys = np.linspace(0.02 * H, 0.98 * H, ny)
    pts = np.array([(x, y) for y in ys for x in xs], np.float64)
    try:
        g = np.asarray(to_world(pts), np.float64).reshape(-1, 2)
    except Exception:
        return None
    ok = np.isfinite(g).all(1)
    if ok.sum() < 12:
        return None
    Hm, _ = cv2.findHomography(pts[ok], g[ok], 0)
    if Hm is None or not np.isfinite(Hm).all():
        return None
    # the fit must reproduce the metres (flat ground): reject a degenerate one
    err = np.hypot(*(cv2.perspectiveTransform(pts[ok].reshape(-1, 1, 2), Hm).reshape(-1, 2) - g[ok]).T)
    span = float(np.ptp(g[ok], axis=0).max())
    if not span or np.median(err) > 0.05 * span:
        return None
    return Hm


# --------------------------------------------------------------------------- lattice
def _axial_round(qf, rf):
    xf, zf = qf, rf
    yf = -xf - zf
    rx, ry, rz = np.round(xf), np.round(yf), np.round(zf)
    dx, dy, dz = np.abs(rx - xf), np.abs(ry - yf), np.abs(rz - zf)
    fix_x = (dx > dy) & (dx > dz)
    fix_z = ~fix_x & (dz >= dy)
    rx = np.where(fix_x, -ry - rz, rx)
    rz = np.where(fix_z, -rx - ry, rz)
    return rx.astype(np.int64), rz.astype(np.int64)


def hex_of(pts, R: float):
    """Flat-top hex (axial q, r) of ground points; R = circumradius."""
    p = np.asarray(pts, float).reshape(-1, 2)
    q = (2.0 / 3.0) * p[:, 0] / R
    r = (-p[:, 0] / 3.0 + SQ3 / 3.0 * p[:, 1]) / R
    return _axial_round(q, r)


def hex_center(q, r, R: float):
    return np.column_stack([R * 1.5 * np.asarray(q, float), R * SQ3 * (np.asarray(r, float) + np.asarray(q, float) / 2)])


def hex_corners(c, R: float, inset: float = 0.0) -> np.ndarray:
    a = np.radians(np.arange(6) * 60.0)
    rr = R * (1.0 - inset)
    return np.column_stack([c[0] + rr * np.cos(a), c[1] + rr * np.sin(a)])


def build_hexes(arr: dict, observed_s: float, cell_px: float, W: int, H: int, Hg: np.ndarray | None,
                hex_m: float = 5.0, min_vehicles: int = 3, min_road: float = 0.4,
                fallback_px: float | None = None, inset: float = 0.07, shape: str = "hex") -> dict:
    """Hexes of one epoch from its heat-grid arrays. Hg: image -> ground homography (None: hexes
    in image pixels, `fallback_px` across). shape="square": a square grid (tiles `hex_m` wide)
    instead of the honeycomb; same output format (the ring has 4 corners)."""
    rows, cols = arr["passes"].shape
    cy, cx = np.mgrid[0:rows, 0:cols]
    px = np.column_stack([((cx + 0.5) * cell_px).ravel(), ((cy + 0.5) * cell_px).ravel()])
    inside = (px[:, 0] < W) & (px[:, 1] < H)
    ground = Hg is not None
    if ground:
        w = Hg[2, 0] * px[:, 0] + Hg[2, 1] * px[:, 1] + Hg[2, 2]
        inside &= w > 1e-9                                       # in front of the camera
        g = cv2.perspectiveTransform(px.reshape(-1, 1, 2), Hg).reshape(-1, 2)
        width = float(hex_m)
    else:
        g = px.copy()
        width = float(fallback_px or 60.0)
    R = width / SQ3                                              # flats `width` apart
    sel = np.nonzero(inside & np.isfinite(g).all(1))[0]
    passes = arr["passes"].ravel()[sel].astype(np.float64)
    ssum = arr["speed_sum"].ravel()[sel].astype(np.float64)
    sn = arr["speed_n"].ravel()[sel].astype(np.float64)
    occ = arr["occ_s"].ravel()[sel].astype(np.float64)
    if shape == "square":
        q, r = np.floor(g[sel, 0] / width).astype(int), np.floor(g[sel, 1] / width).astype(int)
    else:
        q, r = hex_of(g[sel], R)
    keys, inv = np.unique(np.column_stack([q, r]), axis=0, return_inverse=True)
    inv = inv.ravel()
    n = len(keys)
    ncell = np.bincount(inv, minlength=n).astype(float)
    road = passes > 0
    nroad = np.bincount(inv, weights=road, minlength=n)
    veh = np.zeros(n)
    np.maximum.at(veh, inv, passes)
    S = np.bincount(inv, weights=ssum, minlength=n)
    N = np.bincount(inv, weights=sn, minlength=n)
    O = np.bincount(inv, weights=np.where(road, occ, 0.0), minlength=n)
    Hinv = np.linalg.inv(Hg) if ground else None
    out = []
    for k in np.argsort(keys[:, 0] * 100003 + keys[:, 1], kind="stable"):
        if veh[k] < min_vehicles or nroad[k] < min_road * ncell[k]:
            continue
        if shape == "square":
            c = (keys[k].astype(float) + 0.5) * width
            hw = 0.5 * width * (1 - inset)
            ring = np.array([[c[0] - hw, c[1] - hw], [c[0] + hw, c[1] - hw], [c[0] + hw, c[1] + hw], [c[0] - hw, c[1] + hw]])
        else:
            c = hex_center([keys[k, 0]], [keys[k, 1]], R)[0]
            ring = hex_corners(c, R, inset)
        if ground:
            ring = cv2.perspectiveTransform(ring.reshape(-1, 1, 2), Hinv).reshape(-1, 2)
            c_img = cv2.perspectiveTransform(c.reshape(1, 1, 2), Hinv).reshape(2)
        else:
            c_img = c
        area = abs(cv2.contourArea(ring.astype(np.float32)))
        if area <= 0 or ncell[k] * cell_px * cell_px < 0.5 * area / (1 - inset) ** 2:
            continue                                             # mostly outside the frame
        spd = S[k] / N[k] if N[k] > 0 else None
        dens = min(1.0, O[k] / nroad[k] / observed_s) if observed_s > 0 and nroad[k] else None
        out.append([round(float(c_img[0]), 1), round(float(c_img[1]), 1),
                    [round(float(v), 1) for v in ring.ravel()], int(veh[k]),
                    None if spd is None else round(float(spd), 1),
                    None if dens is None else round(float(dens), 4)])
    vmax = float(np.percentile([h[3] for h in out], 90)) if out else 1.0
    return {"size_m": hex_m if ground else None, "ground": ground, "vol_p90": vmax, "hexes": out}


def alpha_level(vehicles: float, vol_p90: float) -> int:
    """0..3: busier hexes are more solid (quantised so both renderers match)."""
    v = math.log1p(max(0.0, vehicles)) / math.log1p(max(1.0, vol_p90))
    return int(min(3, max(0, math.floor(v * 4))))


# --------------------------------------------------------------------------- flow arrows
def simplify(line, eps: float) -> np.ndarray:
    a = np.asarray(line, np.float32).reshape(-1, 1, 2)
    return cv2.approxPolyDP(a, eps, False).reshape(-1, 2).astype(float)


def chaikin(a: np.ndarray, n: int = 2) -> np.ndarray:
    for _ in range(n):
        if len(a) < 3:
            return a
        q = 0.75 * a[:-1] + 0.25 * a[1:]
        r = 0.25 * a[:-1] + 0.75 * a[1:]
        a = np.vstack([a[:1], np.column_stack([q, r]).reshape(-1, 2), a[-1:]])
    return a


def arrow_polygon(line, width: float) -> tuple[list, list]:
    """Tapered ribbon (60 % -> 100 % of `width`) along a smooth line, with an arrowhead at its end.
    Returns (polygon points, smoothed centre line)."""
    a = np.asarray(line, float)
    L = float(np.hypot(*np.diff(a, axis=0).T).sum()) if len(a) > 1 else 0.0
    if L < 3 * width:
        return [], a.tolist()
    a = chaikin(simplify(a, 0.015 * L), 2)
    head = min(2.6 * width, 0.35 * L)
    seg = np.hypot(*np.diff(a, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    body = a[cum <= cum[-1] - head]
    end = np.interp(cum[-1] - head, cum, a[:, 0]), np.interp(cum[-1] - head, cum, a[:, 1])
    body = np.vstack([body, end]) if len(body) else np.array([a[0], end])
    if len(body) < 2:
        return [], a.tolist()
    d = np.gradient(body, axis=0)
    nrm = np.column_stack([-d[:, 1], d[:, 0]])
    nrm /= np.maximum(np.hypot(*nrm.T), 1e-9)[:, None]
    t = np.linspace(0.6, 1.0, len(body))[:, None] * width / 2
    left, right = body + nrm * t, body - nrm * t
    tip = a[-1]
    dirv = tip - body[-1]
    dirv /= max(float(np.hypot(*dirv)), 1e-9)
    n2 = np.array([-dirv[1], dirv[0]]) * width * 1.15
    poly = np.vstack([left, body[-1] + n2, tip, body[-1] - n2, right[::-1]])
    return [[round(float(x), 1), round(float(y), 1)] for x, y in poly], a.tolist()
