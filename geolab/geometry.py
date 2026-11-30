"""Old vs new placement of every tracked vehicle on the ground (lat/lon, frame by frame).

OLD = the Flight-map logic as it was on 2026-11-30 morning, frozen here so later changes to the
main app never move the baseline:
  height     motion parallax when the drone moves, else the LONGEST-BOX-SIDE size check
             (max(box w, box h) in metres vs the vehicle LENGTH; correction applied outside
             0.8-1.25) - biased high in oblique views, where cars show their width
  gate       only a fixed 15 deg minimum depression
  road fit   rotation + shift onto OSM roads, accepted on a >= 5 point on-road gain
  no flyover decks, no snapping onto the road

NEW = today's logic:
  height     entered take-off height > motion parallax > DIRECTION-AWARE size check (each
             moving vehicle as a 3D box of its class size, turned along its driving direction,
             projected into the image; the height scale that matches the detected box; applied
             outside 0.88-1.12 with >= 30 vehicles) > barometric
  gate       expected ground error h * 0.5 deg / sin^2(depression) <= 5 m (else "uncertain")
  road fit   rotation + shift, accepted on a >= 3 point gain
  flyovers   a track whose deck-height placement follows an OSM bridge better than its street
             placement follows a street is put on the deck (6.5 m per layer)
  snapping   vehicles within 5 m of the road surface (OSM width / lanes) are put on it;
             farther ones are flagged uncertain
"""
from __future__ import annotations

import logging
import math

import numpy as np

from core import roadalign as ra
from core import selfcal
from core.geo import GeoFrame, footprint
from core.groundheat import build_ground_heat, contact_pixels
from core.telemetry import TelemetryTransformer

log = logging.getLogger("geolab.geometry")
VEHICLES = {"car", "motorcycle", "auto_rickshaw", "bus", "truck", "lcv", "bicycle"}
OLD_LENGTH_M = {"car": 4.4, "motorcycle": 2.0, "auto_rickshaw": 2.8}
SAMPLE_S = 0.1                                       # dot positions 10x a second


def _vt(tele, W, H, model, offset=0.0, note="barometric"):
    return TelemetryTransformer(tele, W, H, None, offset, 10.0, 400.0, model, note)


def _sample_frames(rows: dict, n: int) -> list[int]:
    fr = sorted(f for f, r in rows.items() if r)
    if not fr:
        return []
    return [fr[int(i)] for i in np.linspace(0, len(fr) - 1, min(n, len(fr))).round()]


def old_size_ratio(rows, classes, vt, fps, W, H, n_frames: int = 24) -> dict | None:
    """This morning's check: longest box side (m, at the box bottom's lateral scale) vs length."""
    ratios = []
    for f in _sample_frames(rows, n_frames):
        vt.set_time(f / fps)
        for tid, c, x1, y1, x2, y2 in rows[f]:
            ref = OLD_LENGTH_M.get(classes[c])
            if ref is None or x1 <= 2 or y1 <= 2 or x2 >= W - 3 or y2 >= H - 3:
                continue
            xc = (x1 + x2) / 2
            a, b = vt.to_world([[xc - 50, y2], [xc + 50, y2]])
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                continue
            m = max(x2 - x1, y2 - y1) * float(np.hypot(*(b - a))) / 100.0
            if m > 0:
                ratios.append(ref / m)
    if len(ratios) < 20:
        return None
    return {"ratio": round(float(np.median(ratios)), 4), "n": len(ratios)}


def new_size_ratio(rows, classes, vt, fps, W, H, gap_s: float = 0.4, every_s: float = 1.0) -> dict | None:
    """Direction-aware check on the tracked boxes: heading from each vehicle's own motion."""
    by_track: dict[int, dict[int, list]] = {}
    for f, rr in rows.items():
        for tid, c, *box in rr:
            by_track.setdefault(tid, {})[f] = (c, box)
    gap = max(1, int(round(gap_s * fps)))
    step = max(1, int(round(every_s * fps)))
    scales = []
    for tid, fr in by_track.items():
        frames = sorted(fr)
        for f in frames[::step]:
            g = f + gap
            if g not in fr:
                continue
            c, box = fr[f]
            dims = selfcal.VEHICLE_BOX_M.get(classes[c])
            x1, y1, x2, y2 = box
            if dims is None or x1 <= 2 or y1 <= 2 or x2 >= W - 3 or y2 >= H - 3:
                continue
            b2 = fr[g][1]
            move_px = math.hypot((b2[0] + b2[2] - x1 - x2) / 2, (b2[1] + b2[3] - y1 - y2) / 2)
            if move_px < max(3.0, 0.12 * (x2 - x1)):
                continue                                   # parked: direction unknown
            vt.set_time(f / fps)
            pa = selfcal._footprint_centre(vt, box, dims)
            vt.set_time(g / fps)
            pb = selfcal._footprint_centre(vt, b2, dims)
            mv = pb - pa
            if not np.isfinite(mv).all():
                continue
            vt.set_time(f / fps)
            s = selfcal._box_scale(vt, box, math.degrees(math.atan2(mv[0], mv[1])), dims)
            if s is not None:
                scales.append(s)
    if len(scales) < 12:
        return None
    sc = np.asarray(scales)
    return {"ratio": round(float(np.median(sc)), 4), "n": int(len(sc)),
            "iqr": [round(float(x), 3) for x in np.percentile(sc, [25, 75])]}


def heights(uri, tele, rows, classes, fps, W, H, model, t0, t1, takeoff_height_m=None) -> dict:
    """Ground offset (rel_alt - true height above the road) for the old and the new logic."""
    baro = _vt(tele, W, H, model)
    seg = (tele["t"] >= t0) & (tele["t"] <= t1)
    seg = seg if seg.any() else np.ones(len(tele["t"]), bool)
    rel = float(np.median(tele["rel_alt"][seg]))
    out = {"rel_alt_m": round(rel, 2)}
    parallax = None
    try:
        cal = selfcal.measure_height(uri, tele, W, H, model)
        if cal:
            e, n = float(np.median(tele["east"][seg])), float(np.median(tele["north"][seg]))
            if math.hypot(e - cal["east"], n - cal["north"]) <= 300:
                parallax = cal["offset_m"]
    except Exception as exc:
        log.warning("parallax height failed: %s", exc)
    old_sz = old_size_ratio(rows, classes, baro, fps, W, H)
    new_sz = new_size_ratio(rows, classes, baro, fps, W, H)
    out["size_check_old"], out["size_check_new"] = old_sz, new_sz
    # old
    if parallax is not None:
        out["old"] = {"offset_m": parallax, "source": "motion parallax"}
    elif old_sz and not 0.8 <= old_sz["ratio"] <= 1.25:
        out["old"] = {"offset_m": rel * (1 - old_sz["ratio"]), "source": f"longest-side size check x{old_sz['ratio']:.2f}"}
    else:
        out["old"] = {"offset_m": 0.0, "source": "barometric (rel_alt)"}
    # new
    if takeoff_height_m is not None:
        out["new"] = {"offset_m": -float(takeoff_height_m), "source": f"entered: take-off point {takeoff_height_m:g} m above the road"}
    elif parallax is not None:
        out["new"] = {"offset_m": parallax, "source": "motion parallax"}
    elif new_sz and new_sz["n"] >= 30 and not 0.88 <= new_sz["ratio"] <= 1.12:
        out["new"] = {"offset_m": rel * (1 - new_sz["ratio"]), "source": f"direction-aware size check x{new_sz['ratio']:.2f} ({new_sz['n']} vehicles)"}
    else:
        out["new"] = {"offset_m": 0.0, "source": "barometric (rel_alt)"}
    for k in ("old", "new"):
        out[k]["height_m"] = round(rel - out[k]["offset_m"], 1)
        out[k]["offset_m"] = round(out[k]["offset_m"], 2)
    return out


def _accept(corr, before, after, gain):
    return bool(corr) and after >= max(0.5, before + gain) and corr["score"] > corr["score_before"]


def _fit(gh, vt, geo, tele, t0, t1, gain, roads_cache: dict):
    """Rotation + shift onto the OSM roads. Returns (roads_en or None, corr or None, transformer)."""
    s = np.asarray(gh.get("samples") or [], float).reshape(-1, 6)
    if len(s) < 30:
        return None, None, vt
    if "roads" not in roads_cache:
        ll = geo.to_latlon(s[:, :2])
        lo, hi = ll.min(0) - 0.002, ll.max(0) + 0.002
        try:
            roads_cache["roads"] = ra.fetch_roads(lo[0], lo[1], hi[0], hi[1], rounds=2, retry_wait_s=10.0)
        except Exception as exc:
            log.warning("OSM roads: %s", exc)
            roads_cache["roads"] = None
    roads = roads_cache["roads"]
    if not roads:
        return None, None, vt
    roads_en = [(geo.to_enu(np.asarray(r["pts"], float)), r) for r in roads]
    seg = (tele["t"] >= t0) & (tele["t"] <= t1)
    seg = seg if seg.any() else np.ones(len(tele["t"]), bool)
    centre = [float(np.median(tele["east"][seg])), float(np.median(tele["north"][seg]))]
    corr = ra.fit(s[:, :2], s[:, 2], roads_en, centre)
    if corr is None:
        return roads_en, None, vt
    before = ra.on_road_share(s[:, :2], roads_en)
    after = ra.on_road_share(ra.apply(corr, s[:, :2]), roads_en)
    corr.update(on_road_before=round(before, 3), on_road_after=round(after, 3), applied=_accept(corr, before, after, gain))
    return roads_en, corr, (ra.AlignedTransformer(vt, corr) if corr["applied"] else vt)


def place(det: dict, tele: dict, hts: dict, model: str | None, progress=None) -> dict:
    """Old and new ground positions of every vehicle, every SAMPLE_S, in lat/lon."""
    fps, W, H = det["fps"], det["width"], det["height"]
    classes = det["classes"]
    rows = det["rows"]
    t0, t1 = det["first_frame"] / fps, (det["last_frame"] - 1) / fps
    index = {"fps": fps, "width": W, "height": H, "start_s": t0, "processed_until_s": t1, "classes": classes}
    rows_of = lambda f: [[*r[:6], 0, 0] for r in rows.get(f, [])]
    geo = GeoFrame.from_tele(tele)
    cache: dict = {}
    vt_old = _vt(tele, W, H, model, hts["old"]["offset_m"], hts["old"]["source"])
    vt_new = _vt(tele, W, H, model, hts["new"]["offset_m"], hts["new"]["source"])
    out: dict = {"osm": "off"}

    # ---- OLD
    gh = build_ground_heat(index, rows_of, vt_old, sample_s=SAMPLE_S, min_depression_deg=15.0, max_sigma_m=1e9)
    roads_en, corr_old, vt_o = _fit(gh, vt_old, geo, tele, t0, t1, 0.05, cache)
    if vt_o is not vt_old:
        gh = build_ground_heat(index, rows_of, vt_o, sample_s=SAMPLE_S, min_depression_deg=15.0, max_sigma_m=1e9)
    gh_old = gh
    if progress:
        progress(0.4)

    # ---- NEW
    gh = build_ground_heat(index, rows_of, vt_new, sample_s=SAMPLE_S)
    roads_en, corr_new, vt_n = _fit(gh, vt_new, geo, tele, t0, t1, 0.03, cache)
    corridors = None
    flyover = 0
    if roads_en:
        out["osm"] = "roads" if cache.get("roads") else "off"
        e, n = tele["east"], tele["north"]
        bounds = ([e.min() - 450, n.min() - 450], [e.max() + 450, n.max() + 450])
        corridors = ra.RoadCorridors(roads_en, bounds)
        raised = chooser = None
        decks = [r for _, r in roads_en if ra.is_bridge(r)]
        if decks:
            deck_c = ra.RoadCorridors(roads_en, bounds, bridges=True)
            if deck_c.n_ways:
                base = vt_new.corrected({}, plane_m=max(ra.deck_height(r) for r in decks))
                raised = ra.AlignedTransformer(base, corr_new) if corr_new and corr_new["applied"] else base
                chooser = ra.level_chooser(ra.RoadCorridors(roads_en, bounds, bridges=False), deck_c)
        if vt_n is not vt_new or chooser is not None:
            gh = build_ground_heat(index, rows_of, vt_n, sample_s=SAMPLE_S, raised=raised, choose_level=chooser)
        flyover = gh.get("raised_tracks", 0)
    elif cache.get("roads") is None:
        out["osm"] = "unreachable"
    gh_new = gh
    if progress:
        progress(0.8)

    # ---- dots
    def dots(g, snap: bool):
        live = [v for v in g["live"] if v[2] in VEHICLES]
        if not live:
            return []
        en = np.array([[v[3], v[4]] for v in live], float)
        low = np.array([1 if len(v) > 6 and v[6] else 0 for v in live])
        if snap and corridors is not None:
            ok = low == 0
            if ok.any():
                s_en, good = corridors.snap(en[ok], 5.0)
                en[ok] = s_en
                lw = low[ok]
                lw[~good] = 1
                low[ok] = lw
        ll = geo.to_latlon(en)
        cix = {c: i for i, c in enumerate(classes)}
        return [[int(v[0]), int(v[1]), cix.get(v[2], -1), round(float(a), 7), round(float(b), 7), int(lo)]
                for v, (a, b), lo in zip(live, ll, low) if np.isfinite(a) and np.isfinite(b)]

    out["old"], out["new"] = dots(gh_old, False), dots(gh_new, True)
    out["t"] = [round(float(x), 3) for x in gh_new["sample_times"]]
    out["t_old"] = [round(float(x), 3) for x in gh_old["sample_times"]]
    out["classes"] = classes
    out["alignment"] = {"old": corr_old, "new": corr_new}
    out["flyover_tracks"] = int(flyover)

    # ---- drone route and view, once a second
    route = []
    for t in np.arange(t0, t1 + 1e-6, 1.0):
        vt_n.set_time(float(t))
        (lat, lon), = geo.to_latlon([[vt_n.e0, vt_n.n0]])
        fp = footprint(vt_n.to_world, W, H)
        route.append({"t": round(float(t), 2), "lat": round(float(lat), 7), "lon": round(float(lon), 7),
                      "view": [] if fp is None else [[round(float(a), 7), round(float(b), 7)] for a, b in geo.to_latlon(fp)]})
    out["route"] = route

    # ---- accuracy summary against the road surface
    def share(g_dots):
        if corridors is None or not g_dots:
            return None
        en = geo.to_enu(np.array([[d[3], d[4]] for d in g_dots]))
        return round(float(corridors.share(en)), 3)
    if roads_en:
        out["roads"] = [{"pts": [[round(p[0], 7), round(p[1], 7)] for p in r["pts"]], "bridge": ra.is_bridge(r),
                         "width": round(ra.road_width(r), 1), "name": r.get("name")} for _, r in roads_en]
    out["accuracy"] = {"on_road_old": share(out["old"]), "on_road_new": share([d for d in out["new"] if not d[5]]),
                       "on_road_new_all": share(out["new"]),
                       "uncertain_new": round(float(np.mean([d[5] for d in out["new"]])), 3) if out["new"] else None,
                       "dots_old": len(out["old"]), "dots_new": len(out["new"])}
    return out
