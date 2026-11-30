"""Hexagon heatmap and traffic flow built ON THE GROUND, frame by frame, for the Flight map.

The Demo-view heatmap (core/heatgrid.py) accumulates in IMAGE pixels per epoch and is put on the
ground afterwards with one homography per epoch. That needs a still camera: every "camera moved"
starts a new epoch, so a drifting / re-aimed drone (or a false alarm) splits the map into many
short, nearly empty epochs whose hexagons are stacked on top of each other.

Here every detection is placed on the ground with ITS OWN frame's camera pose (the telemetry
transformer's to_world), so camera motion does not matter at all, and everything lands in one
ground grid:

  ground contact   a vehicle touches the road at its footprint centre, not at the box bottom
                   (the near edge) or the box centre (in the air): drone_geoloc.contact_fraction
                   moves the point up the box by an amount that depends on how steeply the
                   camera looks down (nadir -> box centre, shallow -> box bottom)
  tracks           each track's ground path is smoothed with a centred window (offline: no lag)
  passes / speed   a moving track paints its path once into a 0.5 m grid (like HeatGrid.add_track)
  occupied time    every `sample_s`: each vehicle's real ground footprint (class length x width,
                   turned along its driving direction; a parked one as a disc of the same area)
                   and the camera's ground footprint for the observed time, so density = share of
                   the time THAT cell was in view during which a vehicle stood on it. (The image
                   heat grid's 0.4 x box-width disc covers ~1/5 of a car on the ground; in the
                   image it was inflated by perspective instead.)
  hexagons         core.hexgrid.build_hexes on that ground grid (same lattice, same filters and
                   the same meaning of vehicles / km/h / density as the Demo view)
  flow             per hexagon, the main driving directions of the tracks that crossed it
                   (up to two, e.g. both directions of a road), for the hexagon tooltips
  routes           the traffic-flow map: tracks that follow the same path (same lane / turn) are
                   grouped, each group drawn once as an arrow ribbon along a real vehicle's
                   smoothed ground path, as wide as its share of the traffic
  uncertain views  a detection whose expected ground error is above `max_sigma_m` is left out of
                   the hexagons, flow and road fit (kept on the objects layer, flagged): with
                   `sigma_deg` of gimbal-pitch uncertainty the error is ~ h * sigma / sin^2(depression),
                   e.g. 4 m at 25 deg from 80 m up. Never flatter than `min_depression_deg`.
  flyovers         with `raised` (a transformer for a plane `plane_m` above the road) and
                   `choose_level(ground_path, raised_path) -> bool`, each track is placed on the
                   flyover deck instead of the road under it when its path follows the deck
"""
from __future__ import annotations

import math
from collections import defaultdict

import cv2
import numpy as np
from scipy import ndimage

from core.geo import footprint
from core.hexgrid import SQ3, arrow_polygon, build_hexes, chaikin, hex_center, hex_of
from drone_geoloc import contact_fraction

# (ground extent along the viewing direction ~ mean of length and width, height) in metres
CLASS_DIMS = {
    "car": (3.1, 1.5), "lcv": (3.6, 2.2), "truck": (6.0, 3.2), "bus": (7.0, 3.2),
    "motorcycle": (1.4, 1.4), "bicycle": (1.2, 1.4), "auto_rickshaw": (2.1, 1.8), "person": (0.5, 1.7),
}
DEFAULT_DIMS = (2.0, 1.5)
# ground footprint (length, width) in metres, for the occupied time
CLASS_SIZE = {
    "car": (4.4, 1.8), "lcv": (5.0, 2.0), "truck": (8.0, 2.5), "bus": (11.0, 2.6),
    "motorcycle": (2.0, 0.8), "bicycle": (1.8, 0.6), "auto_rickshaw": (2.8, 1.4),
}
DEFAULT_SIZE = (4.0, 1.8)


def vehicle_polygon(e: float, n: float, heading_deg: float | None, cls: str) -> np.ndarray:
    """Ground footprint (east/north) of a vehicle: a rectangle along its heading, or a disc-like
    octagon of the same area when the heading is unknown (parked / too short a track)."""
    L, Wd = CLASS_SIZE.get(cls, DEFAULT_SIZE)
    if heading_deg is None:
        r = math.sqrt(L * Wd / math.pi)
        a = np.radians(np.arange(8) * 45.0)
        return np.column_stack([e + r * np.cos(a), n + r * np.sin(a)])
    d = np.array([math.sin(math.radians(heading_deg)), math.cos(math.radians(heading_deg))])
    q = np.array([d[1], -d[0]])
    c = np.array([e, n])
    return np.array([c + d * L / 2 + q * Wd / 2, c + d * L / 2 - q * Wd / 2,
                     c - d * L / 2 - q * Wd / 2, c - d * L / 2 + q * Wd / 2])


def depression_deg(vt, v: float) -> float:
    """How steeply (deg below horizontal) the camera looks at image row v; 90 when unknown."""
    alpha, f, cy = getattr(vt, "alpha", None), getattr(vt, "f", None), getattr(vt, "cy", None)
    if alpha is None or not f:
        return 90.0
    return math.degrees(alpha + math.atan((v - cy) / f))


def contact_pixels(boxes, class_names, vt) -> np.ndarray:
    """(N,2) image points where each object touches the ground (footprint centre)."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    out = np.empty((len(b), 2))
    for i, (x1, y1, x2, y2) in enumerate(b):
        depth, height = CLASS_DIMS.get(class_names[i], DEFAULT_DIMS)
        f = contact_fraction(depression_deg(vt, y2), depth, height)
        out[i] = (0.5 * (x1 + x2), y2 - f * (y2 - y1))
    return out


def _directions(headings_deg: list[float], min_share: float = 0.2, min_n: int = 2) -> list[list]:
    """Up to two main directions [deg, vehicles, share] of a set of headings (one per vehicle)."""
    h = np.asarray(headings_deg, float)
    n = len(h)
    if n < min_n:
        return []
    out, left = [], np.ones(n, bool)
    for _ in range(2):
        if left.sum() < min_n:
            break
        hl = h[left]
        # densest 90-degree window
        diff = np.abs((hl[:, None] - hl[None, :] + 180.0) % 360.0 - 180.0)
        best = int(np.argmax((diff <= 45.0).sum(1)))
        member = np.abs((h - hl[best] + 180.0) % 360.0 - 180.0) <= 45.0
        member &= left
        k = int(member.sum())
        if k < min_n or k / n < min_share:
            break
        r = np.radians(h[member])
        deg = math.degrees(math.atan2(np.sin(r).sum(), np.cos(r).sum())) % 360.0
        out.append([round(deg, 1), k, round(k / n, 2)])
        left &= np.abs((h - deg + 180.0) % 360.0 - 180.0) > 60.0
    return out


def arrow_polygon_en(center, deg: float, length: float) -> np.ndarray:
    """Arrow (east/north metres) pointing along compass heading `deg`, centred on `center`."""
    d = np.array([math.sin(math.radians(deg)), math.cos(math.radians(deg))])
    nrm = np.array([d[1], -d[0]])
    c = np.asarray(center, float)
    tail, tip = c - d * length / 2, c + d * length / 2
    neck = tip - d * 0.38 * length
    sw, hw = 0.09 * length, 0.26 * length
    return np.array([tail + nrm * sw, neck + nrm * sw, neck + nrm * hw, tip, neck - nrm * hw,
                     neck - nrm * sw, tail - nrm * sw])


def _resample(line: np.ndarray, step: float) -> np.ndarray:
    seg = np.hypot(*np.diff(line, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    d = np.arange(0.0, cum[-1] + 1e-9, step)
    return np.column_stack([np.interp(d, cum, line[:, 0]), np.interp(d, cum, line[:, 1])])


def _follows(path: np.ndarray, ref: np.ndarray, max_m: float, max_deg: float = 40.0) -> bool:
    """Does `path` run along `ref` (every point within max_m of it, in the same direction)?"""
    a, b = ref[:-1], ref[1:]
    ab = b - a
    L2 = np.maximum((ab ** 2).sum(1), 1e-9)
    u = np.clip(((path[:, None, :] - a[None]) * ab[None]).sum(2) / L2[None], 0, 1)
    proj = a[None] + ab[None] * u[..., None]
    d = np.hypot(*(proj - path[:, None, :]).transpose(2, 0, 1))
    k = d.argmin(1)
    if np.mean(d[np.arange(len(path)), k]) > max_m or np.max(d[np.arange(len(path)), k]) > 2 * max_m:
        return False
    hp = np.gradient(path, axis=0)
    hr = ab[k]
    cosang = (hp * hr).sum(1) / np.maximum(np.hypot(*hp.T) * np.hypot(*hr.T), 1e-9)
    return float(np.mean(cosang)) > math.cos(math.radians(max_deg))


def flow_routes(paths: list, min_len_m: float = 12.0, join_m: float = 3.5, min_vehicles: int = 3,
                min_share: float = 0.02) -> list[dict]:
    """Group moving tracks by the path they take; one representative line per group.
    paths: [(smoothed east/north path, mean km/h)]. Longest tracks seed the groups; a track joins
    the first group whose seed it runs along (mean distance <= join_m, same direction)."""
    cand = [(_resample(np.asarray(p, float), 1.0), v) for p, v in paths
            if len(p) > 1 and np.hypot(*np.diff(np.asarray(p, float), axis=0).T).sum() >= min_len_m]
    cand.sort(key=lambda x: -len(x[0]))
    groups: list[dict] = []
    for line, v in cand:
        sub = line[:: max(1, len(line) // 15)]
        for g in groups:
            if _follows(sub, g["ref"], join_m):
                g["n"] += 1
                g["kmh"].append(v)
                break
        else:
            groups.append({"ref": line, "n": 1, "kmh": [v]})
    total = max(1, len(cand))
    out = []
    for g in groups:
        if g["n"] < min_vehicles or g["n"] < min_share * total:
            continue
        line = chaikin(g["ref"][:: max(1, len(g["ref"]) // 40)], 2)
        poly, centre = route_polygon(line, g["n"])
        if not poly:
            continue
        end = np.asarray(centre[-1]) - np.asarray(centre[max(0, len(centre) - 4)])
        kmh = [k for k in g["kmh"] if k is not None and math.isfinite(k)]
        out.append({"poly_en": np.asarray(poly, float), "line_en": np.asarray(centre, float), "vehicles": g["n"],
                    "share": round(g["n"] / total, 3), "kmh": round(float(np.median(kmh)), 1) if kmh else None,
                    "deg": round(math.degrees(math.atan2(end[0], end[1])) % 360.0, 1)})
    out.sort(key=lambda r: -r["vehicles"])
    return out


def ground_sigma_m(alt_m: float, depression: float, sigma_deg: float = 0.5) -> float:
    """Expected ground error (m) of a point seen `depression` deg below horizontal from `alt_m` up,
    for `sigma_deg` of camera-angle uncertainty (d range / d angle = h / sin^2)."""
    s = math.sin(math.radians(max(depression, 1.0)))
    return alt_m * math.radians(sigma_deg) / (s * s)


def route_polygon(line_en, vehicles: int):
    """Arrow ribbon (east/north) along a route centre line, as wide as its share of the traffic."""
    width = float(np.clip(1.0 + 0.45 * math.sqrt(vehicles), 1.6, 5.0))
    return arrow_polygon(np.asarray(line_en, float), width)


def build_ground_heat(index: dict, rows_of, vt, *, hex_m: float = 5.0, min_vehicles: int = 3,
                      min_road: float = 0.4, cell_m: float = 0.5, sample_s: float = 0.2,
                      min_path_m: float = 6.0, smooth_s: float = 0.6, edge_px: float | None = None,
                      min_depression_deg: float = 15.0, max_sigma_m: float = 5.0, sigma_deg: float = 0.5,
                      raised=None, choose_level=None, max_cells: int = 4_000_000) -> dict:
    """Ground hexagons + flow from the overlay rows ([tid, cls, x1, y1, x2, y2, kmh10, flags])."""
    fps = float(index["fps"])
    W, H = int(index["width"]), int(index["height"])
    t0, t1 = float(index.get("start_s", 0.0)), float(index.get("processed_until_s", 0.0))
    classes = list(index.get("classes") or [])
    edge = float(edge_px if edge_px is not None else 0.004 * W)
    name = lambda c: classes[int(c)] if 0 <= int(c) < len(classes) else ""

    tracks: dict[int, list] = defaultdict(list)     # tid -> [t, e, n, kmh, ground width, sample #, u, v, e', n']
    track_cls: dict[int, str] = {}
    lowconf: list = []                              # (sample #, tid, cls, e, n): too uncertain to map
    n_shallow = 0
    samples = []                                    # (t, camera footprint (K,2) or None)
    next_s = t0
    for f in range(int(math.ceil(t0 * fps)), int(math.floor(t1 * fps)) + 1):
        t = f / fps
        rows = rows_of(f)
        take = t >= next_s - 1e-9
        if not rows and not take:
            continue
        vt.set_time(t)
        if raised is not None:
            raised.set_time(t)
        sidx = len(samples) if take else -1
        if rows:
            a = np.asarray(rows, float).reshape(-1, 8)
            names = [name(c) for c in a[:, 1]]
            whole = (a[:, 2] > edge) & (a[:, 4] < W - edge) & (a[:, 5] < H - edge)
            sel = np.nonzero(whole)[0]          # people too: they are placed (live), never counted as traffic
            if len(sel):
                dep = np.array([depression_deg(vt, y2) for y2 in a[sel, 5]])
                alt = float(getattr(vt, "alt", 0.0) or 0.0)
                sig = np.array([ground_sigma_m(alt, d_, sigma_deg) for d_ in dep]) if alt > 0 else np.zeros(len(dep))
                steep = (dep >= min_depression_deg) & (sig <= max_sigma_m)
                n_shallow += int((~steep).sum())
                if take and (~steep).any():               # still shown (faded) on the objects layer
                    loose = sel[~steep & (dep >= min_depression_deg)]
                    if len(loose):
                        gl = np.asarray(vt.to_world(contact_pixels(a[loose, 2:6], [names[i] for i in loose], vt)), float)
                        for j, i in enumerate(loose):
                            if np.isfinite(gl[j]).all():
                                lowconf.append((sidx, int(a[i, 0]), names[i], float(gl[j, 0]), float(gl[j, 1])))
                sel = sel[steep]
            if len(sel):
                cp = contact_pixels(a[sel, 2:6], [names[i] for i in sel], vt)
                g = np.asarray(vt.to_world(cp), float)
                gr = np.asarray(raised.to_world(cp), float) if raised is not None else g
                ends = np.asarray(vt.to_world(np.column_stack([a[sel][:, [2, 4]].ravel(),
                                                               np.repeat(a[sel, 5], 2)])), float).reshape(-1, 2, 2)
                bw = np.hypot(*(ends[:, 1] - ends[:, 0]).T)
                for j, i in enumerate(sel):
                    if not (np.isfinite(g[j]).all() and np.isfinite(bw[j])):
                        continue
                    kmh = a[i, 6] / 10.0 if a[i, 6] > 0 else np.nan
                    tracks[int(a[i, 0])].append((t, g[j, 0], g[j, 1], kmh, bw[j], sidx, cp[j, 0], cp[j, 1],
                                                 gr[j, 0], gr[j, 1]))
                    track_cls[int(a[i, 0])] = names[i]
        if take:
            next_s += sample_s
            samples.append((t, footprint(vt.to_world, W, H)))

    fps_all = [s[1] for s in samples if s[1] is not None]
    out = {"cell_m": cell_m, "hex_m": hex_m, "tracks": len(tracks), "moving_tracks": 0, "hexes": [],
           "skipped_shallow": n_shallow, "samples": [], "live": [], "routes": [], "raised_tracks": 0,
           "sample_times": [round(float(x[0]), 3) for x in samples]}
    if not fps_all or not tracks:
        return out

    # ---- ground grid over everything the camera saw
    allp = np.vstack(fps_all)
    e_min, n_min = allp.min(0) - 3 * hex_m
    e_max, n_max = allp.max(0) + 3 * hex_m
    while ((e_max - e_min) / cell_m) * ((n_max - n_min) / cell_m) > max_cells:
        cell_m *= 1.5
    cols, rows_n = int(math.ceil((e_max - e_min) / cell_m)), int(math.ceil((n_max - n_min) / cell_m))
    out["cell_m"] = cell_m
    Hg = np.array([[cell_m, 0, e_min], [0, -cell_m, n_max], [0, 0, 1]], float)   # grid (col,row) -> E,N
    to_grid = lambda en: np.column_stack([(np.asarray(en)[:, 0] - e_min) / cell_m,
                                          (n_max - np.asarray(en)[:, 1]) / cell_m])

    # ---- every track: smoothed ground path; moving ones: passes, speed, headings
    occ_polys: dict[int, list] = defaultdict(list)   # sample # -> vehicle footprints (E,N)
    route_paths: list = []
    passes = np.zeros((rows_n, cols), np.uint16)
    ssum = np.zeros((rows_n, cols), np.float32)
    sn = np.zeros((rows_n, cols), np.uint16)
    R = hex_m / SQ3
    headings: dict[tuple, list] = defaultdict(list)
    win = max(1, int(round(smooth_s * fps)))
    for tid, pts in tracks.items():
        a = np.array(pts, float)
        cls = track_cls.get(tid, "")
        person = cls == "person"
        if (raised is not None and choose_level is not None and not person and len(a) >= 3
                and np.isfinite(a[:, 8:10]).all() and choose_level(a[:, 1:3], a[:, 8:10])):
            a[:, 1:3] = a[:, 8:10]                    # on the flyover deck, not the road under it
            out["raised_tracks"] += 1
        if len(a) < 3:
            for p in a:
                if p[5] >= 0:
                    if not person:
                        occ_polys[int(p[5])].append(vehicle_polygon(p[1], p[2], None, cls))
                    out["live"].append((int(p[5]), tid, cls, float(p[1]), float(p[2]), None))
            continue
        k = min(win, len(a)) | 1
        en = np.column_stack([ndimage.uniform_filter1d(a[:, 1], k, mode="nearest"),
                              ndimage.uniform_filter1d(a[:, 2], k, mode="nearest")])
        step = np.hypot(*np.diff(en, axis=0).T)
        dt = np.maximum(np.diff(a[:, 0]), 1e-3)
        if (step / dt > 70.0).any():                 # > 250 km/h between frames: a broken track
            good = np.concatenate([[True], step / dt <= 70.0])
            en, a = en[good], a[good]
            step = np.hypot(*np.diff(en, axis=0).T)
        moving = len(en) >= 3 and step.sum() >= (2.0 if person else min_path_m)
        hd_obs = (np.degrees(np.arctan2(*np.gradient(en, axis=0).T)) % 360.0) if moving else None
        for i, p in enumerate(a):
            if p[5] >= 0:
                h_i = None if hd_obs is None else float(hd_obs[i])
                out["live"].append((int(p[5]), tid, cls, float(en[i, 0]), float(en[i, 1]), h_i))
                if person:
                    continue
                occ_polys[int(p[5])].append(vehicle_polygon(en[i, 0], en[i, 1], h_i, cls))
                if h_i is not None:                   # for fitting the georeferencing to the roads
                    out["samples"].append((float(en[i, 0]), float(en[i, 1]), h_i, float(p[0]),
                                           float(p[6]), float(p[7])))
        if person or not moving:
            continue                                  # parked / barely moved: paints nothing
        out["moving_tracks"] += 1
        v = a[:, 3]
        ok = np.isfinite(v)
        if ok.any():
            v = np.interp(np.arange(len(v)), np.nonzero(ok)[0], v[ok])
        else:                                         # no worker speed: from the smoothed path
            v = np.concatenate([[0.0], step / dt[: len(step)] * 3.6])
        route_paths.append((en, float(np.nanmedian(v)) if np.isfinite(v).any() else None))
        g = to_grid(en)
        th = max(1, int(round(0.8 * float(np.median(a[:, 4])) / cell_m)))
        q = np.round(g).astype(np.int32)
        x0, y0 = max(0, int(q[:, 0].min()) - th - 2), max(0, int(q[:, 1].min()) - th - 2)
        x1, y1 = min(cols, int(q[:, 0].max()) + th + 3), min(rows_n, int(q[:, 1].max()) + th + 3)
        if x1 <= x0 or y1 <= y0:
            continue
        ql = q - [x0, y0]
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.polylines(mask, [ql.reshape(-1, 1, 2)], False, 1, th)
        spd = np.full(mask.shape, np.nan, np.float32)       # speed of the segment drawn last there
        for i in range(len(ql) - 1):
            sp = 0.5 * (v[i] + v[i + 1])
            if math.isfinite(sp):
                cv2.line(spd, tuple(int(x) for x in ql[i]), tuple(int(x) for x in ql[i + 1]), float(sp), th)
        m = mask > 0
        roi = (slice(y0, y1), slice(x0, x1))
        passes[roi][m] += 1                                  # one mask per track: at most +1
        s = m & np.isfinite(spd)
        ssum[roi][s] += spd[s]
        sn[roi][s] += 1
        # one heading per (track, hexagon): along the smoothed path, resampled every ~1 m
        cum = np.concatenate([[0.0], np.cumsum(step)])
        d = np.arange(0.0, cum[-1], 1.0)
        p = np.column_stack([np.interp(d, cum, en[:, 0]), np.interp(d, cum, en[:, 1])])
        if len(p) < 2:
            continue
        hd = np.degrees(np.arctan2(*np.gradient(p, axis=0).T)) % 360.0   # atan2(dE, dN): compass
        qq, rr = hex_of(p, R)
        per = defaultdict(list)
        for key, hh in zip(zip(qq.tolist(), rr.tolist()), hd):
            per[key].append(hh)
        for key, hs in per.items():
            r_ = np.radians(hs)
            headings[key].append(math.degrees(math.atan2(np.sin(r_).sum(), np.cos(r_).sum())) % 360.0)

    # ---- observed and occupied time (a cell covered by two vehicles at once counts once)
    observed = np.zeros((rows_n, cols), np.float32)
    occ = np.zeros((rows_n, cols), np.float32)
    for k in range(len(samples) - 1):
        t, fp = samples[k]
        dt = samples[k + 1][0] - t
        if fp is None or dt <= 0 or dt > 1.0:
            continue
        view = np.zeros((rows_n, cols), np.uint8)
        cv2.fillPoly(view, [np.round(to_grid(fp)).astype(np.int32)], 1)
        observed[view > 0] += dt
        if occ_polys.get(k):
            m = np.zeros((rows_n, cols), np.uint8)
            cv2.fillPoly(m, [np.round(to_grid(pg)).astype(np.int32) for pg in occ_polys[k]], 1)
            occ[(m > 0) & (view > 0)] += dt

    out["routes"] = flow_routes(route_paths)
    out["live"] += [(si, tid, cls, e, n, None, 1) for si, tid, cls, e, n in lowconf]
    share = np.where(observed > 0, np.minimum(occ / np.maximum(observed, 1e-6), 1.0), 0.0).astype(np.float32)
    arr = {"passes": passes, "speed_sum": ssum, "speed_n": sn, "occ_s": share}
    X = build_hexes(arr, 1.0, 1.0, cols, rows_n, Hg, hex_m=hex_m, min_vehicles=min_vehicles,
                    min_road=min_road)
    for cx, cy, ring, veh, spd, dens in X["hexes"]:
        ring_en = cv2.perspectiveTransform(np.asarray(ring, float).reshape(-1, 1, 2), Hg).reshape(-1, 2)
        c_en = cv2.perspectiveTransform(np.array([[[cx, cy]]], float), Hg).reshape(2)
        q, r = hex_of(c_en[None, :], R)
        key = (int(q[0]), int(r[0]))
        centre = hex_center([key[0]], [key[1]], R)[0]
        out["hexes"].append({"ring_en": ring_en, "center_en": centre, "vehicles": veh, "kmh": spd,
                             "density": dens, "flow": _directions(headings.get(key, []))})
    return out
