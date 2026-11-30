"""Snap a flight's georeferencing onto the real road network (OpenStreetMap), from the traffic.

Telemetry-only placement is off by a few metres to tens of metres: GPS (1-3 m), compass /
gimbal yaw (1-3 deg -> 2-5 m at 100 m range) and above all the height above the road (it scales
every distance from the point under the drone). Those errors are, to first order, ONE similarity
transform of the whole ground picture about the point under the drone:

    p' = c + s * R(theta) * (p - c) + t        c = drone position, s = height error, theta = yaw
                                                error, t = GPS error

Over a video the vehicles draw the roads they drive on, so the transform is fitted from them:
every moving vehicle's ground position (contact point, each frame's own pose) and heading must
lie ON an OSM road and run ALONG it. Score map: per road-orientation bin (30 deg), a proximity
score (1 at a centre line, 0 beyond `reach_m`) rasterised from the OSM centre lines; each
vehicle sample adds the score of its cell in the bins compatible with its heading. The best
(theta, s) comes from a grid search, the shift from template matching (FFT) for each, plus a
mild prior towards no correction, so a single straight road (shift along it unobservable) stays
put along its length.

The SCALE (height above the road) is not fitted by default: from one hover view the road layout
hardly constrains it (only roads at different distances from the drone would), and any reward
for traffic near a centre line lets "shrink everything" win (tested: 0.78 on perfectly placed
traffic). The height comes from the vehicle-size check instead (core/selfcal.py). Pass `scales`
to fit it anyway.

The correction is used only when it clearly puts more of the traffic on roads (see `accept`).
OSM in Indian cities is mostly traced from satellite imagery, so the result agrees with both the
street map and the satellite layer to the extent they agree with each other.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import time
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("roadalign")
CACHE = Path(__file__).resolve().parent.parent / "out" / "osm_cache"
OVERPASS = ("https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter",
            "https://overpass.private.coffee/api/interpreter")
USER_AGENT = "traffic-ai-flightmap/1.0"
DRIVABLE = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
            "service", "living_street", "road", "motorway_link", "trunk_link", "primary_link",
            "secondary_link", "tertiary_link"}
NBINS = 6                                              # road orientation bins of 30 deg (undirected)
# approximate half-width of the carriageway (m) by OSM class: anywhere on the road scores the same,
# so squeezing the traffic towards the centre line earns nothing (it biased the scale)
HALF_WIDTH = {"motorway": 6.0, "trunk": 6.0, "primary": 6.0, "secondary": 5.0, "tertiary": 4.0,
              "motorway_link": 3.5, "trunk_link": 3.5, "primary_link": 3.5, "secondary_link": 3.5,
              "tertiary_link": 3.5}
DEFAULT_HALF_WIDTH = 3.0
SLOPE = 0.25


# --------------------------------------------------------------------------- OSM roads
def fetch_roads(lat_min, lon_min, lat_max, lon_max, timeout: int = 40, rounds: int = 3,
                retry_wait_s: float = 20.0) -> list[dict] | None:
    """Drivable OSM ways in the box: [{"name", "highway", "pts": [[lat, lon], ...], "bridge",
    "layer", "lanes", "width", "oneway"}], cached. All mirrors are asked at once, `rounds` times
    (waiting longer each time) before giving up; then an older cache of the box without the
    extra tags is used if there is one."""
    box = [round(lat_min, 4), round(lon_min, 4), round(lat_max, 4), round(lon_max, 4)]
    old_key = hashlib.sha1(json.dumps(box).encode()).hexdigest()[:16]
    key = hashlib.sha1(json.dumps(box + ["v2"]).encode()).hexdigest()[:16]
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"roads_{key}.json"
    if path.exists():
        try:
            return json.loads(path.read_text())
        except ValueError:
            pass
    q = f'[out:json][timeout:{timeout - 5}];way["highway"]({box[0]},{box[1]},{box[2]},{box[3]});out geom;'
    body = urllib.parse.urlencode({"data": q}).encode()

    def ask(url):
        req = urllib.request.Request(url, data=body, headers={"User-Agent": USER_AGENT})
        return json.loads(urllib.request.urlopen(req, timeout=timeout).read())

    from concurrent.futures import ThreadPoolExecutor, as_completed
    for attempt in range(rounds):                      # all mirrors at once; the first answer wins
        ex = ThreadPoolExecutor(len(OVERPASS))
        futs = {ex.submit(ask, u): u for u in OVERPASS}
        try:
            for f in as_completed(futs):
                try:
                    data = f.result()
                except Exception as exc:               # rate limit / 502 / timeout: the others may answer
                    log.info("OSM roads from %s failed (%s)", futs[f], exc)
                    continue
                roads = [{"name": e.get("tags", {}).get("name"), "highway": e["tags"]["highway"],
                          "pts": [[g["lat"], g["lon"]] for g in e.get("geometry", [])],
                          **{k: e["tags"][k] for k in ("bridge", "layer", "lanes", "width", "oneway")
                             if k in e.get("tags", {})}}
                         for e in data.get("elements", []) if e.get("type") == "way"
                         and e.get("tags", {}).get("highway") in DRIVABLE and len(e.get("geometry", [])) > 1]
                path.write_text(json.dumps(roads))
                return roads
        finally:
            ex.shutdown(wait=False, cancel_futures=True)   # do not wait for the slow mirrors
        if attempt < rounds - 1:
            time.sleep(retry_wait_s * (attempt + 1))
    return _cached_area(box, old_key)


def _cached_area(box, old_key) -> list[dict] | None:
    """OSM unreachable: the roads of earlier downloads that cover this box's centre (merged,
    newest tags first), else the old cache of exactly this box."""
    clat, clon = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    merged: dict = {}
    files = sorted(CACHE.glob("roads_*.json"), key=lambda f: -f.stat().st_mtime)
    for f in files:
        try:
            roads = json.loads(f.read_text()) or []
        except (OSError, ValueError):
            continue
        pts = np.array([q for r in roads for q in r["pts"]], float).reshape(-1, 2)
        if not len(pts) or not (pts[:, 0].min() <= clat <= pts[:, 0].max() and pts[:, 1].min() <= clon <= pts[:, 1].max()):
            continue
        for r in roads:
            k = (r.get("highway"), r.get("name"), tuple(map(tuple, r["pts"][:2])), len(r["pts"]))
            if k not in merged or len(r) > len(merged[k]):
                merged[k] = r
    if merged:
        log.info("OSM unreachable: using %d cached roads around this place", len(merged))
        return list(merged.values())
    old = CACHE / f"roads_{old_key}.json"
    if old.exists():
        try:
            return json.loads(old.read_text())
        except ValueError:
            pass
    return None


def nearest_road_name(roads_en: list[tuple[np.ndarray, dict]], p, max_m: float = 25.0) -> str | None:
    """Name of the closest named drivable road to east/north point p (within max_m)."""
    best, name = max_m, None
    p = np.asarray(p, float)
    for pts, r in roads_en:
        if not r.get("name") or len(pts) < 2:
            continue
        a, b = pts[:-1], pts[1:]
        ab = b - a
        L2 = np.maximum((ab ** 2).sum(1), 1e-9)
        u = np.clip(((p - a) * ab).sum(1) / L2, 0, 1)
        d = np.hypot(*(a + ab * u[:, None] - p).T).min()
        if d < best:
            best, name = d, r["name"]
    return name


# --------------------------------------------------------------------------- fit
def _score_maps(roads_en, e0, n0, cols, rows, cell, reach_m):
    """Per orientation bin: on the road surface (centre line +- half-width) 1 at the centre line
    down to 1 - SLOPE at the edge (a gentle pull to the centre: two-way traffic centres the road,
    yet squeezing the lanes together earns little), then falling to 0 at `reach_m` beyond the
    edge, float32."""
    lines = [np.zeros((rows, cols), np.uint8) for _ in range(NBINS)]
    centre = [np.zeros((rows, cols), np.uint8) for _ in range(NBINS)]
    hwimg = [np.zeros((rows, cols), np.float32) for _ in range(NBINS)]
    for pts, r in roads_en:
        g = np.column_stack([(pts[:, 0] - e0) / cell, (n0 - pts[:, 1]) / cell]).round().astype(np.int32)
        th = max(1, int(round(2 * HALF_WIDTH.get(r.get("highway"), DEFAULT_HALF_WIDTH) / cell)))
        for a, b, pa, pb in zip(g[:-1], g[1:], pts[:-1], pts[1:]):
            ang = math.degrees(math.atan2(pb[0] - pa[0], pb[1] - pa[1])) % 180.0
            k = int(ang // (180 / NBINS)) % NBINS
            for kk in (k, (k + 1) % NBINS if ang % (180 / NBINS) > 90 / NBINS else (k - 1) % NBINS):
                A, B = tuple(int(x) for x in a), tuple(int(x) for x in b)
                cv2.line(lines[kk], A, B, 1, th)
                cv2.line(centre[kk], A, B, 1, 1)
                cv2.line(hwimg[kk], A, B, float(th * cell / 2), th)
    maps = []
    for m, c, hw in zip(lines, centre, hwimg):
        if not m.any():
            maps.append(np.zeros((rows, cols), np.float32))
            continue
        d_out = cv2.distanceTransform((1 - m).astype(np.uint8), cv2.DIST_L2, 5) * cell
        d_c = cv2.distanceTransform((1 - c).astype(np.uint8), cv2.DIST_L2, 5) * cell
        inside = 1.0 - SLOPE * np.clip(d_c / np.maximum(hw, cell), 0.0, 1.0)
        outside = (1.0 - SLOPE) * np.clip(1.0 - d_out / reach_m, 0.0, 1.0)
        maps.append(np.where(m > 0, inside, outside).astype(np.float32))
    return maps


def _bins(heading_deg):
    return (np.floor((np.asarray(heading_deg) % 180.0) / (180 / NBINS)).astype(int)) % NBINS


def apply(corr: dict, en) -> np.ndarray:
    p = np.asarray(en, float).reshape(-1, 2)
    if not corr:
        return p
    c = np.asarray(corr["center_en"], float)
    th = math.radians(corr["theta_deg"])
    Rm = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])   # clockwise = compass +
    return c + corr["scale"] * (p - c) @ Rm.T + np.asarray(corr["shift_en"], float)


def invert(corr: dict, en) -> np.ndarray:
    p = np.asarray(en, float).reshape(-1, 2)
    if not corr:
        return p
    c = np.asarray(corr["center_en"], float)
    th = math.radians(corr["theta_deg"])
    Rm = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])
    return c + ((p - np.asarray(corr["shift_en"], float) - c) @ Rm) / corr["scale"]


def on_road_share(pts_en, roads_en, margin_m: float = 1.5) -> float:
    """Share of points on a drivable road surface (centre line +- the class half-width, plus
    `margin_m` for OSM / lane-width slack)."""
    p = np.asarray(pts_en, float).reshape(-1, 2)
    if not len(p) or not roads_en:
        return 0.0
    e0, n0 = p.min(0) - 50
    e1, n1 = p.max(0) + 50
    cell = 0.5
    cols, rows = int((e1 - e0) / cell) + 1, int((n1 - n0) / cell) + 1
    m = np.zeros((rows, cols), np.uint8)
    for pts, r in roads_en:
        g = np.column_stack([(pts[:, 0] - e0) / cell, (n1 - pts[:, 1]) / cell]).round().astype(np.int32)
        th = max(1, int(round(2 * (HALF_WIDTH.get(r.get("highway"), DEFAULT_HALF_WIDTH) + margin_m) / cell)))
        cv2.polylines(m, [g.reshape(-1, 1, 2)], False, 1, th)
    q = np.column_stack([(p[:, 0] - e0) / cell, (n1 - p[:, 1]) / cell]).round().astype(int)
    q[:, 0] = np.clip(q[:, 0], 0, cols - 1)
    q[:, 1] = np.clip(q[:, 1], 0, rows - 1)
    return float((m[q[:, 1], q[:, 0]] > 0).mean())


def fit(pts_en, headings_deg, roads_en, center_en, *, reach_m: float = 10.0, max_shift_m: float = 30.0,
        thetas=np.arange(-12.0, 12.01, 0.5), scales=(1.0,), cell: float = 1.0,
        prior_shift_m: float = 25.0, prior_theta_deg: float = 15.0, prior_scale: float = 0.5) -> dict | None:
    """Similarity correction (see module doc) or None when there is too little to go on."""
    p = np.asarray(pts_en, float).reshape(-1, 2)
    hd = np.asarray(headings_deg, float).reshape(-1)
    if len(p) < 30 or not roads_en:
        return None
    if len(p) > 6000:                                          # plenty: keep it fast
        sel = np.random.default_rng(0).choice(len(p), 6000, replace=False)
        p, hd = p[sel], hd[sel]
    c = np.asarray(center_en, float)
    lo = np.minimum(p.min(0), c) - (np.ptp(p, 0).max() * 0.5 + max_shift_m + 2 * reach_m)
    hi = np.maximum(p.max(0), c) + (np.ptp(p, 0).max() * 0.5 + max_shift_m + 2 * reach_m)
    e0, n0 = lo[0], hi[1]
    cols, rows = int((hi[0] - lo[0]) / cell) + 1, int((hi[1] - lo[1]) / cell) + 1
    maps = _score_maps(roads_en, e0, n0, cols, rows, cell, reach_m)
    S = int(round(max_shift_m / cell))
    best = None
    results = {}
    for th in thetas:
        bins = _bins(hd + th)
        for s in scales:
            corr = {"center_en": c.tolist(), "theta_deg": float(th), "scale": float(s), "shift_en": [0.0, 0.0]}
            q = apply(corr, p)
            g = np.column_stack([(q[:, 0] - e0) / cell, (n0 - q[:, 1]) / cell])
            gx0, gy0 = int(np.floor(g[:, 0].min())), int(np.floor(g[:, 1].min()))
            gx1, gy1 = int(np.ceil(g[:, 0].max())) + 1, int(np.ceil(g[:, 1].max())) + 1
            if gx0 - S < 0 or gy0 - S < 0 or gx1 + S > cols or gy1 + S > rows:
                continue
            resp = None
            for k in range(NBINS):
                mk = bins == k
                if not mk.any():
                    continue
                tpl = np.zeros((gy1 - gy0, gx1 - gx0), np.float32)
                np.add.at(tpl, (np.round(g[mk, 1]).astype(int) - gy0, np.round(g[mk, 0]).astype(int) - gx0), 1.0)
                tpl = np.pad(tpl, 1)                                # matchTemplate needs >= 2x2
                img = maps[k][gy0 - S - 1:gy1 + S + 1, gx0 - S - 1:gx1 + S + 1]
                r = cv2.matchTemplate(img, tpl, cv2.TM_CCORR)
                resp = r if resp is None else resp + r
            if resp is None:
                continue
            resp = resp / len(p)                                    # mean score per sample, 0..1
            yy, xx = np.mgrid[-S:S + 1, -S:S + 1] * cell
            prior = ((xx ** 2 + yy ** 2) / prior_shift_m ** 2 + (th / prior_theta_deg) ** 2
                     + (math.log(s) / math.log(1 + prior_scale)) ** 2) * 0.02
            tot = resp[: 2 * S + 1, : 2 * S + 1] - prior
            iy, ix = np.unravel_index(int(np.argmax(tot)), tot.shape)
            val = float(tot[iy, ix])
            results[(round(float(th), 3), round(float(s), 3))] = val
            if best is None or val > best[0]:
                best = (val, float(th), float(s), float((ix - S) * cell), float(-(iy - S) * cell),
                        float(resp[iy, ix]))
    if best is None:
        return None
    zero = {"center_en": c.tolist(), "theta_deg": 0.0, "scale": 1.0, "shift_en": [0.0, 0.0]}
    out = {"center_en": c.tolist(), "theta_deg": round(best[1], 2), "scale": round(best[2], 4),
           "shift_en": [round(best[3], 2), round(best[4], 2)], "score": round(best[5], 4),
           "score_before": round(_score(p, hd, maps, e0, n0, cell, zero), 4), "n_points": int(len(p))}
    return out


def _score(p, hd, maps, e0, n0, cell, corr):
    q = apply(corr, p)
    g = np.column_stack([(q[:, 0] - e0) / cell, (n0 - q[:, 1]) / cell]).round().astype(int)
    rows, cols = maps[0].shape
    ok = (g[:, 0] >= 0) & (g[:, 0] < cols) & (g[:, 1] >= 0) & (g[:, 1] < rows)
    b = _bins(hd + corr["theta_deg"])
    return float(np.mean([maps[b[i]][g[i, 1], g[i, 0]] if ok[i] else 0.0 for i in range(len(g))]))


def accept(corr: dict | None, share_before: float, share_after: float) -> bool:
    """Use the correction only when it clearly helps and the result is plausible."""
    return bool(corr) and share_after >= max(0.5, share_before + 0.03) and corr["score"] > corr["score_before"]


class AlignedTransformer:
    """A per-frame transformer whose ground output is corrected by a fitted similarity."""

    dynamic = True

    def __init__(self, vt, corr: dict):
        self.vt, self.corr = vt, corr

    def __getattr__(self, k):                     # alpha, f, cy, alt, T, i, ... from the real one
        return getattr(self.vt, k)

    def set_time(self, ts: float):
        self.vt.set_time(ts)

    def to_world(self, pts):
        w = np.asarray(self.vt.to_world(pts), float).reshape(-1, 2)
        ok = np.isfinite(w).all(1)
        out = np.full_like(w, np.nan)
        out[ok] = apply(self.corr, w[ok])
        return out

    def inside(self, pts):
        return self.vt.inside(pts)

    def to_image(self, pts_m):
        return self.vt.to_image(invert(self.corr, pts_m))

    @property
    def e0(self):
        return float(apply(self.corr, [[self.vt.e0, self.vt.n0]])[0, 0])

    @property
    def n0(self):
        return float(apply(self.corr, [[self.vt.e0, self.vt.n0]])[0, 1])


# --------------------------------------------------------------------------- road corridors
LANE_M = 3.3
BRIDGE_DECK_M = 6.5                                     # flyover deck height above the road per layer


def road_width(r: dict) -> float:
    """Carriageway width (m) of an OSM way: its `width` tag, else lanes x 3.3 m, else by class
    (a one-way half of a dual carriageway gets half)."""
    try:
        w = float(str(r.get("width", "")).split()[0].replace(",", "."))
        if 2.0 <= w <= 60.0:
            return w
    except (ValueError, IndexError):
        pass
    try:
        n = int(str(r.get("lanes", "")).split(";")[0])
        if 1 <= n <= 12:
            return n * LANE_M
    except ValueError:
        pass
    w = 2 * HALF_WIDTH.get(r.get("highway"), DEFAULT_HALF_WIDTH)
    return w / 2 + 1.0 if r.get("oneway") in ("yes", "1", "true") and w > 7.0 else w


def is_bridge(r: dict) -> bool:
    return r.get("bridge") not in (None, "no") or str(r.get("layer", "0")) not in ("0", "", "-1", "-2")


def deck_height(r: dict) -> float:
    try:
        layer = max(1, int(str(r.get("layer", "1")).split(";")[0]))
    except ValueError:
        layer = 1
    return BRIDGE_DECK_M * layer


class RoadCorridors:
    """The road surface around the traffic as a 0.5 m raster (east/north): every drivable OSM way
    buffered by its width (road_width) plus `margin_m`. `bridges`: only flyover decks; `ground`:
    only roads at street level (None: all)."""

    def __init__(self, roads_en, bounds_en, margin_m: float = 1.5, cell: float = 0.5, bridges: bool | None = None):
        lo = np.asarray(bounds_en[0], float) - 60
        hi = np.asarray(bounds_en[1], float) + 60
        self.cell, self.e0, self.n1 = cell, float(lo[0]), float(hi[1])
        self.cols, self.rows = int((hi[0] - lo[0]) / cell) + 1, int((hi[1] - lo[1]) / cell) + 1
        while self.cols * self.rows > 16_000_000:           # a very large area: coarser cells
            self.cell *= 1.5
            self.cols, self.rows = int((hi[0] - lo[0]) / self.cell) + 1, int((hi[1] - lo[1]) / self.cell) + 1
        m = np.zeros((self.rows, self.cols), np.uint8)
        self.n_ways = 0
        for pts, r in roads_en:
            if bridges is not None and is_bridge(r) != bridges:
                continue
            g = self._grid(pts).round().astype(np.int32)
            th = max(1, int(round((road_width(r) + 2 * margin_m) / self.cell)))
            cv2.polylines(m, [g.reshape(-1, 1, 2)], False, 1, th)
            self.n_ways += 1
        self.mask = m > 0
        self._idx = None

    def _grid(self, en):
        en = np.asarray(en, float).reshape(-1, 2)
        return np.column_stack([(en[:, 0] - self.e0) / self.cell, (self.n1 - en[:, 1]) / self.cell])

    def inside(self, en) -> np.ndarray:
        g = self._grid(en).round().astype(int)
        ok = (g[:, 0] >= 0) & (g[:, 0] < self.cols) & (g[:, 1] >= 0) & (g[:, 1] < self.rows)
        out = np.zeros(len(g), bool)
        out[ok] = self.mask[g[ok, 1], g[ok, 0]]
        return out

    def share(self, en) -> float:
        en = np.asarray(en, float).reshape(-1, 2)
        return float(self.inside(en).mean()) if len(en) else 0.0

    def snap(self, en, max_m: float):
        """Points moved onto the nearest road surface when within `max_m` of it; (points, moved
        or already inside mask)."""
        from scipy import ndimage
        if self._idx is None:
            self._dist, self._idx = ndimage.distance_transform_edt(~self.mask, return_indices=True)
        en = np.asarray(en, float).reshape(-1, 2).copy()
        g = self._grid(en).round().astype(int)
        ok = (g[:, 0] >= 0) & (g[:, 0] < self.cols) & (g[:, 1] >= 0) & (g[:, 1] < self.rows)
        good = np.zeros(len(en), bool)
        for k in np.nonzero(ok)[0]:
            r, c = g[k, 1], g[k, 0]
            d = self._dist[r, c] * self.cell
            if d == 0:
                good[k] = True
            elif d <= max_m:
                rr, cc = self._idx[0][r, c], self._idx[1][r, c]
                en[k] = [self.e0 + cc * self.cell, self.n1 - rr * self.cell]
                good[k] = True
        return en, good

    def area_share(self, ring_en, n: int = 7) -> float:
        """Share of a polygon's area on the road (sampled on an n x n grid inside it)."""
        ring = np.asarray(ring_en, float).reshape(-1, 2)
        lo, hi = ring.min(0), ring.max(0)
        xs, ys = np.meshgrid(np.linspace(lo[0], hi[0], n), np.linspace(lo[1], hi[1], n))
        p = np.column_stack([xs.ravel(), ys.ravel()])
        inp = cv2.pointPolygonTest
        c = ring.astype(np.float32).reshape(-1, 1, 2)
        p = p[[inp(c, (float(x), float(y)), False) >= 0 for x, y in p]]
        return self.share(p) if len(p) else 0.0


def level_chooser(ground: RoadCorridors, decks: RoadCorridors, min_share: float = 0.6, margin: float = 0.2):
    """choose_level(ground_path, deck_path) -> True when a track drives on a flyover deck: its
    deck-height placement follows a deck clearly better than its street-level placement follows
    a street."""
    def choose(g_path, d_path) -> bool:
        sd = decks.share(d_path)
        return sd >= min_share and sd >= ground.share(g_path) + margin
    return choose
