"""Road density sections: the road split into one area per direction of traffic, coloured by how
much of it vehicles cover (the dashboard's "Road density" layer).

Learning (from the overlay data the worker already wrote, every box of every frame; no AI):
  1. moving vehicles mark the grid cells under their footprint (lower half of the box) with
     their heading, 8 bins of 45 deg; a cell is road when >= `min_tracks` moving vehicles
     used it (as core/roadmap.py RoadMap, which only keeps the axis and so cannot tell the two
     sides of a road apart);
  2. a cell is directional when one heading (a 90 deg span) holds >= 65 % of its vehicles, else
     mixed (a junction centre);
  3. sections: directional cells grown into areas of one direction (neighbours < 30 deg apart,
     every cell < 50 deg from the area's mean; the two sides of a road are 180 deg apart, so
     they separate by themselves); thick blobs of mixed cells are
     junction sections; stray cells (the centre line, small bits) join their best neighbour;
  4. each section is cut into stretches along the flow (about `slice_m` metres (10), the scale taken
     from car sizes; else 1/6 of the section) so a queue colours only its own end;
  5. a flow line per direction area (its centre line, upstream -> downstream) to carry the
     count badge;
  6. members (for the counts): vehicles that travelled >= 1 body length inside a section
     moving its way (junctions: any way); areas fewer than 5 vehicles used are not shown.
A camera move (worker `view_resets`) starts a new epoch, learned separately.

Colour (SectionsModel, the same maths as web/src/overlay/sections.ts), from two measurements:
  occupancy of a stretch = road area covered by vehicle footprints inside it / its area,
  footprints clipped to the stretch (exact rectangle-cell overlap on the label grid), a cell
  never counted above 100 %, persons never;
  speed of a stretch = mean km/h of the vehicles standing in it (ground point inside);
  both averaged over a short window, then one fixed rule for every section (`level_of`):
    red    packed (>= bands[1] covered) AND slow (< slow_kmh, the congestion limit)
    yellow packed but moving, or busy (>= bands[0]) and slow
    green  otherwise (free flowing)
  Without calibrated speeds the colour falls back to coverage alone.
"""
from __future__ import annotations

import base64
import heapq
import math
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

VERSION = 1
CELLS_ACROSS = 96            # learning grid, as RoadMap
N_BINS = 8
FINE = 2                     # label grid cells per learning cell (occupancy is measured on it)
HI = 6                       # polygon resolution per learning cell
DIR_SHARE = 0.65
JOIN_DEG = 30.0             # neighbouring cells of one direction
REGION_DEG = 50.0           # any cell vs its direction area's mean heading
MIN_SECTION_CELLS = 12
MIN_JUNCTION_CELLS = 9
MIN_MEMBERS = 5              # areas fewer vehicles used are noise (not shown)
MAX_SLICES = 12
CAR_LENGTH_M = 4.4
REL_MOVING = 0.3             # body lengths per second (core/roadmap.py TrackHistory)
BANDS = (0.08, 0.20)         # starting values: light < 8 % covered <= moderate < 20 % <= heavy
BAND_RGB = ((12, 163, 12), (250, 178, 25), (208, 59, 59))   # dashboard STATUS good / warning / critical
BAND_NAMES = ("free", "busy", "jammed")
SLOW_KMH = 10.0              # default; the worker passes the camera's congestion_speed_kmh


def band_of(occ: float, bands=BANDS) -> int:
    """Coverage alone (used when there is no speed)."""
    return 0 if occ < bands[0] else (1 if occ < bands[1] else 2)


def level_of(occ: float, kmh: float, bands=BANDS, slow_kmh: float = SLOW_KMH) -> int:
    """0 free / 1 busy / 2 jammed, from coverage AND speed (see the module docstring)."""
    if not math.isfinite(kmh):
        return band_of(occ, bands)
    packed, busy, slow = occ >= bands[1], occ >= bands[0], kmh < slow_kmh
    if packed and slow:
        return 2
    if packed or (busy and slow):
        return 1
    return 0


# --------------------------------------------------------------------------- tracks
@dataclass
class Track:
    tid: int
    cls: int
    t: np.ndarray            # video seconds
    box: np.ndarray          # (n, 4) x1 y1 x2 y2
    edge: np.ndarray         # box cut by the frame edge


def collect_tracks(frames, fps: float, skip_cls: set[int], gap_s: float = 2.0) -> list[Track]:
    """frames: iterable of (frame index, rows [tid, cls, x1, y1, x2, y2, kmh10, flags]).
    A track with a hole longer than `gap_s` (a live reconnect reusing an ID) is split."""
    acc: dict[int, list] = {}
    for fi, rows in frames:
        for r in rows:
            if int(r[1]) in skip_cls:
                continue
            acc.setdefault(int(r[0]), []).append((fi, r[1], r[2], r[3], r[4], r[5], r[7]))
    out = []
    for tid in sorted(acc):
        a = np.asarray(acc[tid], float)
        a = a[np.argsort(a[:, 0], kind="stable")]
        t = a[:, 0] / fps
        cuts = np.nonzero(np.diff(t) > gap_s)[0] + 1
        for seg in np.split(np.arange(len(a)), cuts):
            s = a[seg]
            cls = int(np.bincount(s[:, 1].astype(int)).argmax())
            out.append(Track(tid, cls, s[:, 0] / fps, s[:, 2:6], (s[:, 6].astype(int) & 2) > 0))
    return out


@dataclass
class Motion:
    t: np.ndarray
    box: np.ndarray
    x: np.ndarray            # smoothed ground point (bottom centre)
    y: np.ndarray
    size: np.ndarray
    moving: np.ndarray
    ang: np.ndarray          # heading (rad, image coords)


def motion(tr: Track, lag_s: float = 0.5) -> Motion | None:
    ok = ~tr.edge
    t, b = tr.t[ok], tr.box[ok]
    if len(t) < 3:
        return None
    x = ndimage.uniform_filter1d((b[:, 0] + b[:, 2]) / 2, 5, mode="nearest")
    y = ndimage.uniform_filter1d(b[:, 3], 5, mode="nearest")
    size = np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])
    j = np.clip(np.searchsorted(t, t - lag_s, side="right") - 1, 0, len(t) - 1)
    dt, dx, dy = t - t[j], x - x[j], y - y[j]
    rel = np.hypot(dx, dy) / np.maximum(dt, 1e-6) / np.maximum(size, 1.0)
    moving = (dt >= 0.25) & (rel > REL_MOVING)
    return Motion(t, b, x, y, size, moving, np.arctan2(dy, dx))


def _bin(ang):
    return np.round((np.asarray(ang) + math.pi) / (2 * math.pi / N_BINS)).astype(int) % N_BINS


BIN_ANG = -math.pi + np.arange(N_BINS) * 2 * math.pi / N_BINS


def _angdiff(a, b):
    return np.abs((np.asarray(a) - np.asarray(b) + math.pi) % (2 * math.pi) - math.pi)


# --------------------------------------------------------------------------- learning
class _Grid:
    def __init__(self, W: int, H: int):
        self.W, self.H = int(W), int(H)
        self.cell = max(8, self.W // CELLS_ACROSS)
        self.gw, self.gh = -(-self.W // self.cell), -(-self.H // self.cell)

    def footprint(self, box) -> np.ndarray:
        x1, y1, x2, y2 = map(float, box)
        c = self.cell
        cx1, cx2 = int(max(0, x1) // c), int(min(self.W - 1, x2) // c)
        cy1, cy2 = int(max(0, (y1 + y2) / 2) // c), int(min(self.H - 1, y2) // c)
        if cx2 < cx1 or cy2 < cy1:
            return np.zeros(0, int)
        return (np.arange(cy1, cy2 + 1)[:, None] * self.gw + np.arange(cx1, cx2 + 1)[None, :]).ravel()

    def cell_of(self, x, y):
        gx = np.clip((np.asarray(x) // self.cell).astype(int), 0, self.gw - 1)
        gy = np.clip((np.asarray(y) // self.cell).astype(int), 0, self.gh - 1)
        return gy, gx


def _regions(dirc: np.ndarray, head: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Region growing over 8-neighbours, strongest cells first: a cell joins when its heading
    differs < JOIN_DEG from the neighbour it is reached from AND < REGION_DEG from the region's
    mean heading, so turning flows that merge gradually still end up as separate directions."""
    gh, gw = dirc.shape
    lab = np.full((gh, gw), -1)
    near, wide = math.radians(JOIN_DEG), math.radians(REGION_DEG)
    cells = np.argwhere(dirc)
    order = np.lexsort((cells[:, 1], cells[:, 0], -weight[dirc]))
    rid = 0
    for y0, x0 in cells[order]:
        if lab[y0, x0] >= 0:
            continue
        lab[y0, x0] = rid
        acc = complex(math.cos(head[y0, x0]), math.sin(head[y0, x0]))
        q = deque([(y0, x0)])
        while q:
            y, x = q.popleft()
            mean = math.atan2(acc.imag, acc.real)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = y + dy, x + dx
                    if (dy or dx) and 0 <= ny < gh and 0 <= nx < gw and dirc[ny, nx] and lab[ny, nx] < 0 \
                            and _angdiff(head[y, x], head[ny, nx]) < near and _angdiff(mean, head[ny, nx]) < wide:
                        lab[ny, nx] = rid
                        acc += complex(math.cos(head[ny, nx]), math.sin(head[ny, nx]))
                        q.append((ny, nx))
        rid += 1
    return lab


def _geodesic(mask: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    gh, gw = mask.shape
    d = np.full(mask.shape, np.inf)
    d[start] = 0.0
    q = [(0.0, start)]
    steps = [(dy, dx, math.hypot(dy, dx)) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    while q:
        dist, (y, x) = heapq.heappop(q)
        if dist > d[y, x]:
            continue
        for dy, dx, w in steps:
            ny, nx = y + dy, x + dx
            if 0 <= ny < gh and 0 <= nx < gw and mask[ny, nx] and dist + w < d[ny, nx]:
                d[ny, nx] = dist + w
                heapq.heappush(q, (dist + w, (ny, nx)))
    return d


def _flow_line(inside: np.ndarray, dist: np.ndarray, d: np.ndarray, dmax: float, px: float):
    """Centre line of a direction area, upstream -> downstream (image px): per step along the flow
    (geodesic distance d, 0 = upstream), the point deepest inside the area; smoothed."""
    if dmax <= 1:
        return None
    nb = int(np.clip(dmax / 1.5, 3, 40))
    edges = np.linspace(0, dmax + 1e-6, nb + 1)
    pts = []
    for i in range(nb):
        sel = inside & (d >= edges[i]) & (d < edges[i + 1])
        if not sel.any():
            continue
        y, x = np.unravel_index(int(np.argmax(np.where(sel, dist, -1))), dist.shape)
        pts.append(((x + 0.5) * px, (y + 0.5) * px))
    if len(pts) < 2:
        return None
    a = np.asarray(pts, float)
    if len(a) >= 3:
        a[1:-1] = (a[:-2] + a[1:-1] + a[2:]) / 3
    return [[round(float(x), 1), round(float(y), 1)] for x, y in a]


def learn_epoch(tracks: list[Track], W: int, H: int, t0: float, t1: float | None,
                car_cls: int | None, slice_m: float = 10.0, min_tracks: int = 3) -> dict:
    """Sections of one epoch (stable view) from the tracks' samples inside [t0, t1)."""
    g = _Grid(W, H)
    n = g.gh * g.gw
    counts = np.zeros((N_BINS, n), np.int32)
    total = np.zeros(n, np.int32)
    mots: list[tuple[Track, Motion]] = []
    for tr in tracks:
        sel = (tr.t >= t0) & ((tr.t < t1) if t1 is not None else True)
        if sel.sum() < 3:
            continue
        m = motion(Track(tr.tid, tr.cls, tr.t[sel], tr.box[sel], tr.edge[sel]))
        if m is None:
            continue
        mots.append((tr, m))
        idx = np.nonzero(m.moving)[0]
        if not len(idx):
            continue
        cells, bins = [], []
        for i in idx:
            c = g.footprint(m.box[i])
            cells.append(c)
            bins.append(np.full(len(c), _bin(m.ang[i])))
        cells, bins = np.concatenate(cells), np.concatenate(bins)
        key = np.unique(cells * N_BINS + bins)
        np.add.at(counts, (key % N_BINS, key // N_BINS), 1)
        np.add.at(total, np.unique(cells), 1)

    road = total >= min_tracks
    s2 = counts + np.roll(counts, -1, 0)              # two neighbouring bins: a 90 deg span
    best = s2.argmax(0)
    share = s2.max(0) / np.maximum(counts.sum(0), 1)
    dirc = road & (share >= DIR_SHARE)
    win = np.stack([(best + k) % N_BINS for k in (0, 1)])
    vec = sum(np.take_along_axis(counts, win[k:k + 1], 0)[0] * np.exp(1j * BIN_ANG[win[k]]) for k in range(2))
    vec = np.where(dirc, vec, 0)
    V = vec.reshape(g.gh, g.gw)
    Vs = ndimage.uniform_filter(V.real, 3) + 1j * ndimage.uniform_filter(V.imag, 3)
    head = np.angle(np.where(np.abs(Vs) > 0, Vs, V))      # smoothed over 3x3 cells
    dirc2, road2 = dirc.reshape(g.gh, g.gw), road.reshape(g.gh, g.gw)
    mixed = road2 & ~dirc2

    sec = np.full((g.gh, g.gw), -1)
    kinds: list[str] = []
    comp = _regions(dirc2, head, np.abs(V))
    for root in range(int(comp.max()) + 1):
        m = comp == root
        if m.sum() >= MIN_SECTION_CELLS:
            sec[m] = len(kinds)
            kinds.append("direction")
    core = ndimage.binary_opening(mixed, np.ones((3, 3), bool))
    jl, nj = ndimage.label(core, np.ones((3, 3), bool))
    for k in range(1, nj + 1):
        m = jl == k
        if m.sum() >= MIN_JUNCTION_CELLS:
            sec[m & (sec < 0)] = len(kinds)
            kinds.append("junction")

    # stray road cells (centre line, small bits) join the neighbour that their traffic matches
    cnt = counts.reshape(N_BINS, g.gh, g.gw)
    tot = total.reshape(g.gh, g.gw)
    for _ in range(6):
        todo = np.argwhere(road2 & (sec < 0))
        if not len(todo):
            break
        new = []
        for y, x in todo:
            cand: dict[int, float] = {}
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = y + dy, x + dx
                    if (dy or dx) and 0 <= ny < g.gh and 0 <= nx < g.gw and sec[ny, nx] >= 0:
                        s = int(sec[ny, nx])
                        if kinds[s] == "junction":
                            sc = 0.5 * tot[y, x]
                        else:
                            b = int(_bin(head[ny, nx]))
                            sc = float(cnt[[(b - 1) % N_BINS, b, (b + 1) % N_BINS], y, x].sum())
                        cand[s] = max(cand.get(s, -1.0), sc)
            if cand:
                new.append((y, x, max(sorted(cand), key=lambda s: cand[s])))
        if not new:
            break
        for y, x, s in new:
            sec[y, x] = s
    for s in range(len(kinds)):                       # holes inside a section
        m = ndimage.binary_fill_holes(ndimage.binary_closing(sec == s, np.ones((3, 3), bool)))
        sec[m & (sec < 0)] = s
    # keep non-empty sections, numbered by their first cell (deterministic)
    keep = sorted([s for s in range(len(kinds)) if (sec == s).any()],
                  key=lambda s: int(np.argmax((sec == s).ravel())))
    remap = {s: i for i, s in enumerate(keep)}
    sec = np.vectorize(lambda v: remap.get(int(v), -1))(sec) if keep else np.full_like(sec, -1)
    kinds = [kinds[s] for s in keep]
    ns = len(kinds)

    # members and car sizes per section (ground points on the learning grid)
    unit = np.exp(1j * head)
    sec_head = []
    for s in range(ns):
        v = (unit * np.abs(V))[sec == s].sum()
        sec_head.append(float(np.angle(v)) if kinds[s] == "direction" and abs(v) > 0 else None)
    members: list[list] = [[] for _ in range(ns)]
    car_sizes: list[list] = [[] for _ in range(ns)]
    for tr, m in mots:
        gy, gx = g.cell_of(m.x, m.y)
        sid = sec[gy, gx]
        if car_cls is not None and tr.cls == car_cls:
            for s in np.unique(sid[sid >= 0]):
                car_sizes[s].extend(m.size[sid == s].tolist())
        step = np.hypot(np.diff(m.x), np.diff(m.y))
        sang = np.arctan2(np.diff(m.y), np.diff(m.x))
        size = float(np.median(m.size))
        for s in np.unique(sid[sid >= 0]):
            s = int(s)
            inside = sid == s
            both = inside[:-1] & inside[1:]
            travel = float(step[both].sum())
            if travel < size:
                continue
            if kinds[s] == "direction":
                loc = head[gy[:-1][both], gx[:-1][both]]
                cos = float((np.cos(sang[both] - loc) * step[both]).sum() / max(travel, 1e-9))
                if cos < 0.5:
                    continue
            members[s].append([tr.tid, tr.cls, round(float(m.t[np.argmax(inside)]), 2)])

    # stretches, polygons, label grid
    hi_w, hi_h = g.gw * HI, g.gh * HI
    soft = np.zeros((max(ns, 1), hi_h, hi_w), np.float32)
    dfield = np.zeros((max(ns, 1), hi_h, hi_w), np.float32)
    meta = []
    k = max(3, HI | 1)
    for s in range(ns):
        m = sec == s
        ys, xs = np.nonzero(m)
        start = (ys[0], xs[0])
        d0 = _geodesic(m, start)
        far = np.unravel_index(np.argmax(np.where(np.isfinite(d0), d0, -1)), m.shape)
        d = _geodesic(m, far)
        d[~np.isfinite(d)] = 0
        dmax = float(d[m].max())
        h = sec_head[s]
        if h is not None and dmax > 0:
            near, farc = m & (d < 0.25 * dmax), m & (d > 0.75 * dmax)
            fy, fx = np.argwhere(farc).mean(0)
            ny, nx = np.argwhere(near).mean(0)
            if (fx - nx) * math.cos(h) + (fy - ny) * math.sin(h) < 0:
                d = np.where(m, dmax - d, 0)                 # 0 = upstream end
        L_px = (dmax + 1) * g.cell
        if kinds[s] == "junction" or dmax < 3:
            nsl = 1
        else:
            cs = car_sizes[s]
            if len(cs) >= 15:
                px_per_m = float(np.median(cs)) / CAR_LENGTH_M
                nsl = int(round(L_px / max(1.0, slice_m * px_per_m)))
            else:
                nsl = 6
            nsl = int(np.clip(nsl, 1, min(MAX_SLICES, max(1, int(dmax // 3)))))
        _, (iy, ix) = ndimage.distance_transform_edt(~m, return_indices=True)
        dfull = d[iy, ix].astype(np.float32)
        soft[s] = cv2.GaussianBlur(cv2.resize(m.astype(np.float32), (hi_w, hi_h), interpolation=cv2.INTER_LINEAR),
                                   (k, k), HI * 0.5)
        dfield[s] = cv2.resize(dfull, (hi_w, hi_h), interpolation=cv2.INTER_LINEAR)
        meta.append((dmax, nsl))
    secmap = np.full((hi_h, hi_w), -1, np.int32)
    if ns:
        am = soft[:ns].argmax(0)
        secmap = np.where(soft[:ns].max(0) > 0.5, am, -1)
    slicemap = np.zeros((hi_h, hi_w), np.int32)
    out_secs = []
    nxt = 1
    px = g.cell / HI
    for s in range(ns):
        dmax, nsl = meta[s]
        if len(members[s]) < MIN_MEMBERS:
            continue
        if nxt + nsl - 1 > 255:
            nsl = 255 - nxt + 1
        if nsl <= 0:
            continue
        inside = secmap == s
        if not inside.any():
            continue
        part = np.clip((dfield[s] / max(dmax, 1e-6) * nsl).astype(int), 0, nsl - 1)
        slicemap[inside] = nxt + part[inside]
        slices = []
        for i in range(nsl):
            mk = (slicemap == nxt + i).astype(np.uint8)
            cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            polys = []
            for c in cs:
                if cv2.contourArea(c) < 4:
                    continue
                c = cv2.approxPolyDP(c, 0.8, True).reshape(-1, 2).astype(float)
                pts = np.clip((c + 0.5) * px, 0, [g.W, g.H])
                polys.append([[round(float(a), 1), round(float(b), 1)] for a, b in pts])
            slices.append({"id": nxt + i, "polygons": polys})
        # badge: deepest point of the middle stretch
        dist = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5)
        flow = _flow_line(inside, dist, dfield[s], dmax, px) if kinds[s] == "direction" else None
        if kinds[s] == "direction":
            mid = inside & (np.abs(dfield[s] - dmax / 2) <= 0.15 * max(dmax, 1))
            if mid.any():
                dist = np.where(mid, dist, 0)
        by, bx = np.unravel_index(int(np.argmax(dist)), dist.shape)
        cy, cx = min(g.gh - 1, by // HI), min(g.gw - 1, bx // HI)
        arrow = float(head[cy, cx]) if kinds[s] == "direction" and sec[cy, cx] == s and dirc2[cy, cx] else sec_head[s]
        out_secs.append({
            "id": "", "kind": kinds[s],
            "heading_deg": None if sec_head[s] is None else round(math.degrees(sec_head[s]), 1),
            "arrow_deg": None if arrow is None else round(math.degrees(arrow), 1),
            "badge": [round((bx + 0.5) * px, 1), round((by + 0.5) * px, 1)],
            "flow": flow,
            "slices": slices,
            "members": sorted(members[s], key=lambda r: (r[2], r[0])),
        })
        nxt += nsl
    # label grid (FINE per learning cell): sampled from the polygon-resolution map
    step = HI // FINE
    fine = slicemap[step // 2::step, step // 2::step][: g.gh * FINE, : g.gw * FINE].astype(np.uint8)
    return {"sections": out_secs, "labels": base64.b64encode(fine.tobytes()).decode() if out_secs else "",
            "grid": {"cell": g.cell / FINE, "w": g.gw * FINE, "h": g.gh * FINE}}


def add_arrows(sections: list, W: int, min_share: float = 0.05, min_vehicles: int = 10):
    """Flow arrows (Paths layer): only the main directions (>= min_share of all vehicles and >=
    min_vehicles), each a smooth tapered ribbon whose width grows with its share."""
    from core.hexgrid import arrow_polygon
    total = sum(len(s["members"]) for s in sections if s["kind"] == "direction") or 1
    for s in sections:
        n = len(s["members"])
        share = n / total
        s["share"] = round(share, 4)
        s["major"] = bool(s["kind"] == "direction" and s.get("flow") and n >= min_vehicles
                          and share >= min_share)
        s["arrow"], s["arrow_line"] = None, None
        if s["major"]:
            width = W * (0.005 + 0.012 * math.sqrt(share))
            poly, line = arrow_polygon(s["flow"], width)
            if poly:
                s["arrow"], s["arrow_line"] = poly, [[round(x, 1), round(y, 1)] for x, y in line]
            else:
                s["major"] = False


def build(index: dict, frames, bands=BANDS, slice_m: float = 10.0, min_tracks: int = 3,
          complete: bool = False, slow_kmh: float = SLOW_KMH, min_share: float = 0.05) -> dict:
    """sections.json content from an overlay index and its frames (iterable of (idx, rows))."""
    classes = list(index["classes"])
    W, H, fps = int(index["width"]), int(index["height"]), float(index["fps"])
    skip = {i for i, c in enumerate(classes) if c == "person"}
    car = classes.index("car") if "car" in classes else None
    tracks = collect_tracks(frames, fps, skip)
    t_start = float(index.get("start_s", 0.0))
    cuts = sorted(float(t) for t in index.get("view_resets", []) if float(t) > t_start)
    bounds = [t_start] + cuts + [None]
    epochs, grid = [], None
    for e, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        ep = learn_epoch(tracks, W, H, a, b, car, slice_m, min_tracks)
        grid = ep.pop("grid")
        for i, s in enumerate(ep["sections"]):
            s["id"] = f"e{e}s{i + 1}"
        add_arrows(ep["sections"], W, min_share)
        epochs.append({"id": e, "t_start": round(a, 3), "t_end": None if b is None else round(b, 3), **ep})
    if grid is None:
        grid = learn_epoch([], W, H, 0, None, car)["grid"]
    return {"version": VERSION, "complete": bool(complete), "updated_until_s": index.get("processed_until_s"),
            "frame": {"w": W, "h": H}, "grid": grid, "bands": [float(bands[0]), float(bands[1])],
            "slow_kmh": float(slow_kmh), "slice_m": slice_m, "epochs": epochs}


# --------------------------------------------------------------------------- occupancy (playback)
class SectionsModel:
    """Occupancy, counts and colours at playback time (mirror of web/src/overlay/sections.ts)."""

    def __init__(self, data: dict, classes: list[str]):
        self.bands = tuple(data.get("bands") or BANDS)
        self.slow_kmh = float(data.get("slow_kmh") or SLOW_KMH)
        g = data["grid"]
        self.cell, self.gw, self.gh = float(g["cell"]), int(g["w"]), int(g["h"])
        self.person = {i for i, c in enumerate(classes) if c == "person"}
        self.epochs = []
        for ep in data.get("epochs", []):
            raw = base64.b64decode(ep["labels"]) if ep.get("labels") else b""
            lab = (np.frombuffer(raw, np.uint8).reshape(self.gh, self.gw) if raw
                   else np.zeros((self.gh, self.gw), np.uint8))          # an epoch with no areas
            nsl = max([sl["id"] for s in ep["sections"] for sl in s["slices"]], default=0)
            slice_sec = np.full(nsl + 1, -1)
            for si, s in enumerate(ep["sections"]):
                for sl in s["slices"]:
                    slice_sec[sl["id"]] = si
            cells = np.bincount(lab.ravel(), minlength=nsl + 1)[: nsl + 1].astype(float)
            self.epochs.append(dict(raw=ep, labels=lab, slice_sec=slice_sec, cells=cells,
                                    t0=float(ep["t_start"]), t1=ep["t_end"]))

    def epoch_at(self, t: float):
        for ep in self.epochs:
            if ep["t0"] <= t + 1e-9 and (ep["t1"] is None or t < ep["t1"]):
                return ep
        return None

    def frame_stats(self, ep, rows, hidden: set[int] = frozenset()):
        """One frame: (occupancy per stretch id [0 unused], vehicles now per section,
        sum of km/h and number of vehicles with a speed per stretch)."""
        c = self.cell
        cov = np.zeros((self.gh, self.gw), np.float64)
        lab = ep["labels"]
        now = np.zeros(len(ep["raw"]["sections"]), int)
        spd = np.zeros(len(ep["cells"]))
        nsp = np.zeros(len(ep["cells"]))
        for r in rows:
            k = int(r[1])
            if k in self.person or k in hidden:
                continue
            x1, y1, x2, y2 = float(r[2]), float(r[3]), float(r[4]), float(r[5])
            ym = (y1 + y2) / 2
            cx0, cx1 = max(0, int(x1 // c)), min(self.gw - 1, int((x2 - 1e-9) // c))
            cy0, cy1 = max(0, int(ym // c)), min(self.gh - 1, int((y2 - 1e-9) // c))
            if cx1 >= cx0 and cy1 >= cy0:
                xs = np.arange(cx0, cx1 + 1) * c
                ys = np.arange(cy0, cy1 + 1) * c
                ox = np.clip(np.minimum(x2, xs + c) - np.maximum(x1, xs), 0, None)
                oy = np.clip(np.minimum(y2, ys + c) - np.maximum(ym, ys), 0, None)
                cov[cy0:cy1 + 1, cx0:cx1 + 1] += np.outer(oy, ox)
            gx, gy = int((x1 + x2) / 2 // c), int(y2 // c)
            if 0 <= gx < self.gw and 0 <= gy < self.gh and lab[gy, gx]:
                sl = int(lab[gy, gx])
                s = ep["slice_sec"][sl]
                if s >= 0:
                    now[s] += 1
                if len(r) > 6 and r[6] >= 0:
                    spd[sl] += r[6] / 10.0
                    nsp[sl] += 1
        np.minimum(cov, c * c, out=cov)
        n = len(ep["cells"])
        got = np.bincount(lab.ravel(), weights=cov.ravel(), minlength=n)[:n]
        occ = np.where(ep["cells"] > 0, got / np.maximum(ep["cells"] * c * c, 1e-9), 0.0)
        occ[0] = 0.0
        return occ, now, spd, nsp

    def levels(self, occ, kmh) -> np.ndarray:
        return np.array([level_of(float(o), float(v), self.bands, self.slow_kmh) for o, v in zip(occ, kmh)], int)

    @staticmethod
    def totals_at(ep, t: float, hidden: set[int] = frozenset()) -> list[int]:
        out = []
        for s in ep["raw"]["sections"]:
            m = s["members"]
            lo, hi = 0, len(m)
            while lo < hi:
                mid = (lo + hi) // 2
                if m[mid][2] <= t:
                    lo = mid + 1
                else:
                    hi = mid
            out.append(lo if not hidden else sum(1 for r in m[:lo] if r[1] not in hidden))
        return out


class Fader:
    """Colour shown per stretch: eases towards the computed band colour (~0.5 s, video time);
    snaps after a seek. It only smooths between computed colours, never holds a value."""

    TAU = 0.15

    def __init__(self):
        self.cur: dict[int, np.ndarray] = {}
        self.t: float | None = None

    def step(self, t: float, target: dict[int, tuple]) -> dict[int, tuple]:
        snap = self.t is None or t < self.t or t - self.t > 1.0
        k = 1.0 if snap else 1 - math.exp(-(t - self.t) / self.TAU)
        out = {}
        for i, rgb in target.items():
            v = np.asarray(rgb, float)
            c = self.cur.get(i)
            c = v if c is None else c + (v - c) * k
            self.cur[i] = c
            out[i] = tuple(int(round(x)) for x in c)
        self.t = t
        return out


def window_occupancy(model: SectionsModel, ep, rows_of, frame: int, fps: float, window_s: float,
                     hidden: set[int] = frozenset(), cache: dict | None = None):
    """Over the frames in [t - window, t] (Instant = 0 s): mean occupancy per stretch, the
    vehicles now per section at `frame`, and the mean km/h per stretch (nan = no speed).
    rows_of(frame) -> rows; `cache` keeps per-frame stats."""
    cache = {} if cache is None else cache
    n = max(0, int(round(window_s * fps)))
    acc, k = None, 0
    now = None
    spd = nsp = 0.0
    hk = tuple(sorted(hidden))
    for f in range(frame - n, frame + 1):
        key = (id(ep), f, hk)
        st = cache.get(key)
        if st is None:
            st = model.frame_stats(ep, rows_of(f), hidden)
            cache[key] = st
        if f == frame:
            now = st[1]
        acc = st[0].copy() if acc is None else acc + st[0]
        spd, nsp = spd + st[2], nsp + st[3]
        k += 1
    if len(cache) > 4000:
        for old in sorted(cache, key=lambda x: x[1])[: len(cache) - 2000]:
            cache.pop(old, None)
    with np.errstate(invalid="ignore", divide="ignore"):
        kmh = np.where(nsp > 0, spd / np.maximum(nsp, 1e-9), np.nan)
    return acc / max(k, 1), now, kmh


def point_on_line(line, frac: float) -> tuple[float, float, float]:
    """(x, y, heading rad) at `frac` of a polyline's length."""
    a = np.asarray(line, float)
    seg = np.hypot(*np.diff(a, axis=0).T)
    L = float(seg.sum())
    if L <= 0:
        return float(a[0, 0]), float(a[0, 1]), 0.0
    target, acc = frac * L, 0.0
    for i, l in enumerate(seg):
        if acc + l >= target or i == len(seg) - 1:
            u = 0 if l == 0 else (target - acc) / l
            p = a[i] + (a[i + 1] - a[i]) * min(1.0, max(0.0, u))
            d = a[i + 1] - a[i]
            return float(p[0]), float(p[1]), float(math.atan2(d[1], d[0]))
        acc += l
    return float(a[-1, 0]), float(a[-1, 1]), 0.0


BADGE_FRACS = (0.5, 0.35, 0.65, 0.2, 0.8)


def place_badge(line, w: float, h: float, placed: list) -> tuple[float, float]:
    """Top-left of a w x h badge centred on the flow line at 50 % of its length, else 35 / 65 /
    20 / 80 % (first spot that overlaps no badge already placed); `placed` gets the box."""
    best = None
    for f in BADGE_FRACS:
        x, y, _ = point_on_line(line, f)
        box = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        if best is None:
            best = box
        if all(box[2] <= q[0] or box[0] >= q[2] or box[3] <= q[1] or box[1] >= q[3] for q in placed):
            best = box
            break
    placed.append(best)
    return best[0], best[1]
