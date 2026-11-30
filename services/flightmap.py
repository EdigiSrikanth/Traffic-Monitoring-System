"""Flight map data: where the drone flew, what it saw, and where each event happened, in
latitude / longitude, from the DJI telemetry and the results already on disk (no AI again):

    out/<cam>/overlay/flight.json
        geo        false when the video has no GPS telemetry
        route      one point per second: [t, lat, lon, height above road (m), heading (deg)]
        views      one polygon per second: the ground area in view ([[lat, lon], ...])
        pins       events placed on the map (congestion = one pin per jam, with its outline;
                   stopped / wrong way / overspeed / pedestrian = where the vehicle was)
        hexes      the hexagon heatmap on the map. With DJI telemetry it is built on the ground from
                   every frame's own camera pose (core/groundheat.py: one set for the whole video,
                   independent of camera moves); otherwise from the Demo-view heatmap, per epoch
        flows      traffic-flow arrows (main driving directions per hexagon), ground builds only
        live       every vehicle's ground position every 0.2 s ({"t": [...], "v": [[sample, track,
                   class, lat, lon, heading], ...]}), so the map moves with the video
        alignment  the correction that snapped the telemetry placement onto the OSM roads the
                   traffic drives on (core/roadalign.py), when one was found and accepted
        address    approximate address of the place (OSM): road, area, city ...
        osm_status "pending" (built offline; the OSM step comes next), "done", "failed" or "off"

Two stages, so a run never waits on the network: the worker builds the map OFFLINE right after
processing (osm=False), then a detached `python -m services.flightmap` (refine_later) adds the
road fit and the address once OpenStreetMap answers, and rewrites flight.json.
        summary    for the Flight map overview page

    ./run.sh -m services.flightmap out/<cam>/overlay --camera-id <cam>
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from core.geo import GeoFrame, footprint

log = logging.getLogger("flightmap")
FILE = "flight.json"
VEHICLE_EVENTS = ("stopped", "wrong_way", "overspeed", "pedestrian_on_carriageway")
LEVEL_ORDER = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}


def _r(x, n=6):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def _ll(geo: GeoFrame, en) -> list:
    return [[_r(a), _r(b)] for a, b in geo.to_latlon(en) if np.isfinite(a) and np.isfinite(b)]


def _vehicle_row(rows_of, tid: int, frame: int, fps: float):
    """A track's overlay row at (or near) `frame`, and its time."""
    for df in [0] + [d for k in range(1, int(2 * fps)) for d in (-k, k)]:
        for r in rows_of(frame + df):
            if int(r[0]) == int(tid):
                return r, (frame + df) / fps
    return None, None


def _ground_point(vt, row, classes) -> np.ndarray:
    """Where the vehicle touches the road (footprint centre), in east/north metres."""
    from core.groundheat import contact_pixels
    c = int(row[1])
    name = classes[c] if 0 <= c < len(classes) else ""
    return np.asarray(vt.to_world(contact_pixels([row[2:6]], [name], vt)), float)


def _road_alignment(gh: dict, geo: GeoFrame, vt, t0: float, t1: float):
    """Fit the telemetry placement onto the OSM roads the traffic drives on. Returns
    (roads in east/north, alignment dict or None, transformer to use): the compass / GPS error as
    a rotation + shift of the ground picture. (A gimbal-pitch bias was tried too: from the roads
    it is not observable - a 1 deg error mostly shifts the traffic ALONG the road.) FLIGHTMAP_ROAD_ALIGN=0: roads only (names, road
    surface), no correction; FLIGHTMAP_OSM=0: no OpenStreetMap requests at all."""
    samples = np.asarray(gh.get("samples") or [], float).reshape(-1, 6)
    if len(samples) < 30 or os.getenv("FLIGHTMAP_OSM", "1") == "0":       # no OSM requests at all
        return None, None, vt
    from core import roadalign as ra
    ll = geo.to_latlon(samples[:, :2])
    lo, hi = ll.min(0) - 0.0015, ll.max(0) + 0.0015            # ~150 m around the traffic
    roads = ra.fetch_roads(lo[0], lo[1], hi[0], hi[1])
    if not roads:
        return None, None, vt
    roads_en = [(geo.to_enu(np.asarray(r["pts"], float)), r) for r in roads]
    if os.getenv("FLIGHTMAP_ROAD_ALIGN", "1") == "0":
        return roads_en, None, vt
    T = vt.T
    seg = (T["t"] >= t0) & (T["t"] <= max(t1, t0 + 1e-3))
    seg = seg if seg.any() else np.ones(len(T["t"]), bool)
    centre = [float(np.median(T["east"][seg])), float(np.median(T["north"][seg]))]
    corr = ra.fit(samples[:, :2], samples[:, 2], roads_en, centre)
    if corr is None:
        return roads_en, None, vt
    before = ra.on_road_share(samples[:, :2], roads_en)
    after = ra.on_road_share(ra.apply(corr, samples[:, :2]), roads_en)
    corr.update(on_road_before=round(before, 3), on_road_after=round(after, 3),
                applied=ra.accept(corr, before, after))
    log.info("road alignment: rot %+.1f deg, shift %s m, on road %.0f%% -> %.0f%%, %s",
             corr["theta_deg"], corr["shift_en"], 100 * before, 100 * after,
             "applied" if corr["applied"] else "not applied")
    if not corr["applied"]:
        return roads_en, corr, vt
    return roads_en, corr, ra.AlignedTransformer(vt, corr)


def _raised(vt, corr, plane_m: float):
    """The same (corrected) camera, casting onto a flyover deck `plane_m` above the road."""
    from core.roadalign import AlignedTransformer
    base = getattr(vt, "vt", vt)                              # unwrap an AlignedTransformer
    if not hasattr(base, "corrected"):
        return None
    r = base.corrected({}, plane_m=plane_m)
    return AlignedTransformer(r, corr) if corr and corr.get("applied") else r


def _on_roads(gh: dict, corridors) -> dict:
    """Keep the drawn layers on the road surface (after the road fit): hexagons with less than
    half their area on a road are dropped, flow ribbons are moved sideways onto the road (up to
    8 m), vehicles within 5 m of a road are put on it, farther ones flagged as uncertain."""
    from core.groundheat import route_polygon
    n0 = len(gh["hexes"])
    gh["hexes"] = [h for h in gh["hexes"] if corridors.area_share(h["ring_en"]) >= 0.5]
    routes = []
    for r in gh.get("routes", []):
        line, good = corridors.snap(r["line_en"], 8.0)
        line = line[good]
        if len(line) < 2:
            continue
        poly, centre = route_polygon(line, r["vehicles"])
        if poly:
            routes.append({**r, "poly_en": np.asarray(poly, float), "line_en": np.asarray(centre, float)})
    gh["routes"] = routes
    live = gh.get("live") or []
    idx = [k for k, v in enumerate(live) if v[2] != "person" and (len(v) < 7 or not v[6])]
    if idx:
        en, good = corridors.snap([[live[k][3], live[k][4]] for k in idx], 5.0)
        for j, k in enumerate(idx):
            v = live[k]
            live[k] = (v[0], v[1], v[2], float(en[j, 0]), float(en[j, 1]), v[5], 0 if good[j] else 1)
    return {"hexes_before": n0, "hexes_after": len(gh["hexes"])}


def _live(gh: dict, geo: GeoFrame, classes: list) -> dict:
    """Vehicle positions per sample time, compact: {"t": [...], "classes": [...], "v": [[sample,
    track, class index, lat, lon, heading or null], ...]}."""
    live = gh.get("live") or []
    cls_ix = {c: i for i, c in enumerate(classes)}
    if not live:
        return {"t": gh.get("sample_times", []), "classes": classes, "v": []}
    en = np.array([[v[3], v[4]] for v in live], float)
    ll = geo.to_latlon(en)
    rows = [[int(v[0]), int(v[1]), cls_ix.get(v[2], -1), _r(a), _r(b), None if v[5] is None else round(v[5])]
            + ([1] if len(v) > 6 and v[6] else []) for v, (a, b) in zip(live, ll)]
    rows.sort(key=lambda r: (r[0], r[1]))
    return {"t": gh.get("sample_times", []), "classes": classes, "v": rows}


def _objects_summary(live: dict | None, every: int = 5, cap: int = 1500) -> dict | None:
    """For the overview map: where each kind of object was over the flight (one position per
    object about every second, at most `cap`) and how many distinct objects of each class."""
    if not live or not live.get("v"):
        return None
    classes = live.get("classes") or []
    pts = [[r[3], r[4], r[2]] for r in live["v"] if r[0] % every == 0 and not (len(r) > 6 and r[6])]
    if len(pts) > cap:
        pts = pts[:: int(math.ceil(len(pts) / cap))]
    seen: dict[int, set] = {}
    for r in live["v"]:
        seen.setdefault(r[2], set()).add(r[1])
    return {"classes": classes, "pts": pts,
            "counts": {classes[c]: len(t) for c, t in seen.items() if 0 <= c < len(classes)}}


def _addresses(out: dict, geo: GeoFrame, gh: dict | None, roads_en) -> None:
    """out["address"] for the place (centre of the traffic, else of the view) and the road name of
    every pin. Silently skipped when offline. Disabled with FLIGHTMAP_ADDRESS=0."""
    if os.getenv("FLIGHTMAP_ADDRESS", "1") == "0":
        return
    from core import geocode
    from core.roadalign import nearest_road_name
    centre_en = None
    if gh and gh.get("hexes"):
        w = np.array([h["vehicles"] for h in gh["hexes"]], float)
        c = np.array([h["center_en"] for h in gh["hexes"]], float)
        centre_en = (c * w[:, None]).sum(0) / w.sum()
    elif out["views"]:
        v = [np.asarray(x, float) for x in out["views"] if len(x) > 2]
        if v:
            centre_en = geo.to_enu(v[len(v) // 2]).mean(0)
    if centre_en is None:
        return
    road = nearest_road_name(roads_en, centre_en) if roads_en else None
    (lat, lon), = geo.to_latlon([centre_en])
    try:
        out["address"] = geocode.place(float(lat), float(lon), road)
    except Exception as exc:                              # never fail the map over an address
        log.info("address lookup failed: %s", exc)
    if roads_en:
        for p in out["pins"]:
            if p.get("lat") is not None:
                p["road"] = nearest_road_name(roads_en, geo.to_enu([[p["lat"], p["lon"]]])[0])


def _road_layers(index, rows_of, vt, vt_fit, align, gh, roads_en, hex_m, t0, t1, out) -> dict:
    """With the OSM roads: rebuild with the road fit, flyover traffic on its deck, and keep the
    layers on the road surface (when the placement agrees with the roads at all)."""
    from core import roadalign as ra
    from core.groundheat import build_ground_heat
    T = vt.T
    seg = (T["t"] >= t0) & (T["t"] <= max(t1, t0 + 1e-3))
    seg = seg if seg.any() else np.ones(len(T["t"]), bool)
    e, n = T["east"][seg], T["north"][seg]
    reach = float(getattr(vt, "max_range", 400.0)) + 50
    bounds = ([e.min() - reach, n.min() - reach], [e.max() + reach, n.max() + reach])
    decks = [(p, r) for p, r in roads_en if ra.is_bridge(r)]
    raised = chooser = None
    if decks:
        ground_c = ra.RoadCorridors(roads_en, bounds, bridges=False)
        deck_c = ra.RoadCorridors(roads_en, bounds, bridges=True)
        if deck_c.n_ways:
            raised = _raised(vt_fit, align, max(ra.deck_height(r) for _, r in decks))
            chooser = ra.level_chooser(ground_c, deck_c) if raised is not None else None
    if vt_fit is not vt or chooser is not None:
        gh = build_ground_heat(index, rows_of, vt_fit, hex_m=hex_m, raised=raised, choose_level=chooser)
    allc = ra.RoadCorridors(roads_en, bounds)
    smp = np.asarray(gh.get("samples") or [], float).reshape(-1, 6)
    share = allc.share(smp[:, :2]) if len(smp) else 0.0
    info = {"on_road": round(share, 3), "flyover_tracks": gh.get("raised_tracks", 0)}
    if share >= 0.6:                       # the placement matches the roads: keep the layers on them
        info.update(_on_roads(gh, allc))
    out["road_fit"] = info
    log.info("road layers: %s", info)
    return gh


def build(index: dict, tl: dict, rows_of, vt, heat: dict | None = None, ground: dict | None = None,
          name: str = "", osm: bool = True) -> dict:
    fps = float(index["fps"])
    W, H = int(index["width"]), int(index["height"])
    t0, t1 = float(index.get("start_s", 0.0)), float(index.get("processed_until_s", 0.0))
    out = {"version": 1, "camera_id": index.get("camera_id"), "name": name or index.get("name") or index.get("camera_id"),
           "base_time": index.get("base_time"), "start_s": t0, "end_s": t1, "geo": False,
           "route": [], "views": [], "pins": [], "hexes": []}
    T = getattr(vt, "T", None)
    if vt is None or not isinstance(T, dict) or "lat" not in T or not np.any(T["lat"]):
        out["summary"] = {"geo": False}
        return out
    geo = GeoFrame.from_tele(T)
    out["geo"] = True
    out["origin"] = [geo.lat_ref, geo.lon_ref]

    # ---- traffic on the ground (per-frame pose), then snap the whole placement onto the roads
    gh, roads_en = None, None
    hex_m = next((ep["hex"].get("size_m") for ep in (heat or {}).get("epochs", [])
                  if (ep.get("hex") or {}).get("size_m")), None) or 5.0
    if getattr(vt, "dynamic", False):
        from core.groundheat import build_ground_heat
        gh = build_ground_heat(index, rows_of, vt, hex_m=float(hex_m))
        roads_en, align, vt_fit = _road_alignment(gh, geo, vt, t0, t1) if osm else (None, None, vt)
        if align is not None:
            out["alignment"] = align
        if roads_en:
            gh = _road_layers(index, rows_of, vt, vt_fit, align, gh, roads_en, float(hex_m), t0, t1, out)
        vt = vt_fit
        if not gh["hexes"] and not gh["moving_tracks"]:
            gh = None                                 # nothing moved: keep whatever the Demo view had

    # ---- route and the area in view, once a second
    for t in np.arange(t0, t1 + 1e-6, 1.0):
        vt.set_time(float(t))
        (lat, lon), = geo.to_latlon([[vt.e0, vt.n0]])
        out["route"].append([round(float(t), 2), _r(lat), _r(lon), round(float(vt.alt), 1),
                             round(float(T["yaw"][vt.i]) % 360.0, 1)])
        fp = footprint(vt.to_world, W, H)
        out["views"].append(_ll(geo, fp) if fp is not None else [])

    # ---- events on the map
    classes = list(index.get("classes") or [])
    events = sorted(tl.get("events", []), key=lambda e: e[0])
    jams: dict[int, dict] = {}
    for t, typ, tid, sev, p in events:
        p = p or {}
        if typ == "congestion" and p.get("jam_id") is not None:
            j = jams.setdefault(p["jam_id"], {"t": t, "polygon": p.get("polygon"), "level": p.get("level", "LOW"),
                                              "vehicles": p.get("vehicles", 0), "duration_s": p.get("duration_s", 0),
                                              "snapshot": None, "clip": None})
            if LEVEL_ORDER.get(p.get("level"), 0) > LEVEL_ORDER.get(j["level"], 0):
                j["level"] = p["level"]
            j["vehicles"] = max(j["vehicles"], p.get("vehicles", 0))
            j["duration_s"] = max(j["duration_s"], p.get("duration_s", 0))
            j["snapshot"] = j["snapshot"] or p.get("snapshot")
            j["clip"] = j["clip"] or p.get("clip")
        elif typ == "congestion_cleared" and p.get("jam_id") in jams:
            j = jams[p["jam_id"]]
            j["duration_s"] = max(j["duration_s"], p.get("duration_s", 0))
            j["vehicles"] = max(j["vehicles"], p.get("peak_vehicles", 0))
        elif typ in VEHICLE_EVENTS and tid is not None:
            row, tt = _vehicle_row(rows_of, tid, int(round(t * fps)), fps)
            if row is None:
                continue
            vt.set_time(float(tt))
            en = _ground_point(vt, row, classes)
            if not np.isfinite(en).all():
                continue
            (lat, lon), = geo.to_latlon(en)
            out["pins"].append({"t": round(float(t), 2), "type": typ, "track_id": int(tid), "lat": _r(lat), "lon": _r(lon),
                                "kmh": p.get("kmh"), "line": p.get("line"), "cls": p.get("cls"),
                                "snapshot": p.get("snapshot"), "clip": p.get("clip"), "severity": sev})
    for jid, j in jams.items():
        poly = np.asarray(j["polygon"] or [], float).reshape(-1, 2)
        if len(poly) < 3:
            continue
        vt.set_time(float(j["t"]))
        en = vt.to_world(poly)
        en = en[np.isfinite(en).all(1)]
        if len(en) < 3:
            continue
        (lat, lon), = geo.to_latlon([en.mean(0)])
        out["pins"].append({"t": round(float(j["t"]), 2), "type": "congestion", "jam_id": jid, "level": j["level"],
                            "vehicles": j["vehicles"], "duration_s": j["duration_s"], "lat": _r(lat), "lon": _r(lon),
                            "polygon": _ll(geo, en), "snapshot": j["snapshot"], "clip": j["clip"]})
    out["pins"].sort(key=lambda p: p["t"])
    if osm:
        _addresses(out, geo, gh, roads_en)
    off = os.getenv("FLIGHTMAP_OSM", "1") == "0"
    out["osm_status"] = ("off" if off else "pending" if not osm
                         else "done" if (roads_en is not None or out.get("address")) else "failed")

    # ---- the hexagon heatmap, on the ground
    out["flows"] = []
    if gh is not None:
        from core.heatscale import make_scale
        out["heat_scale"] = (heat or {}).get("heat_scale") or make_scale(limit_kmh=index.get("limit_kmh"))
        out["hex_source"] = "ground"
        for h in gh["hexes"]:
            out["hexes"].append({"epoch": 0, "ring": _ll(geo, h["ring_en"]), "vehicles": h["vehicles"],
                                 "kmh": h["kmh"], "density": h["density"], "flow": h["flow"]})

        for r in gh.get("routes", []):               # flow: one ribbon per route the traffic takes
            out["flows"].append({"poly": _ll(geo, r["poly_en"]), "line": _ll(geo, r["line_en"]), "deg": r["deg"],
                                 "vehicles": r["vehicles"], "share": r["share"], "kmh": r["kmh"]})
        out["live"] = _live(gh, geo, classes)
    elif heat:
        out["heat_scale"] = heat.get("heat_scale")
        out["hex_source"] = "image_epochs"
        for ep in heat.get("epochs", []):
            X = ep.get("hex") or {}
            if not X.get("ground") or not X.get("hexes"):
                continue
            Hg = None
            if ground:
                from services.heatmap import _ground_for
                Hg = _ground_for(ground, ep["t_start"], ep["t_end"])
            if Hg is None:
                from core.hexgrid import fit_ground_h
                vt.set_time(float(ep["t_start"]) + 0.5)
                Hg = fit_ground_h(vt.to_world, W, H)
            if Hg is None:
                continue
            for cx, cy, ring, veh, spd, dens in X["hexes"]:
                g = cv2.perspectiveTransform(np.asarray(ring, float).reshape(-1, 1, 2), np.asarray(Hg, float)).reshape(-1, 2)
                out["hexes"].append({"epoch": ep["id"], "ring": _ll(geo, g), "vehicles": veh, "kmh": spd, "density": dens})

    # ---- overview
    pts = np.array([[p[1], p[2]] for p in out["route"] if p[1] is not None], float)
    if len(pts):
        allp = np.vstack([pts] + [np.array([[p["lat"], p["lon"]]]) for p in out["pins"] if p["lat"] is not None])
        step = max(1, len(out["route"]) // 200)
        counts: dict[str, int] = {}
        for p in out["pins"]:
            counts[p["type"]] = counts.get(p["type"], 0) + 1
        out["summary"] = {
            "geo": True, "bbox": [[_r(allp[:, 0].min()), _r(allp[:, 1].min())], [_r(allp[:, 0].max()), _r(allp[:, 1].max())]],
            "centre": [_r(pts[:, 0].mean()), _r(pts[:, 1].mean())],
            "route": [[p[1], p[2]] for p in out["route"][::step]],
            "counts": counts, "vehicles": sum(1 for v in tl.get("vehicles", []) if v[1] != "person"),
            "hotspots": [{k: p.get(k) for k in ("t", "level", "vehicles", "duration_s", "lat", "lon", "snapshot")}
                         for p in sorted((p for p in out["pins"] if p["type"] == "congestion"),
                                         key=lambda p: (-LEVEL_ORDER.get(p["level"], 0), -(p["duration_s"] or 0)))]}
    else:
        out["summary"] = {"geo": False}
    # overall indicators for the overview map: vehicle-weighted speed and occupancy of the road seen
    hx = [h for h in out["hexes"] if h["vehicles"]]
    w = np.array([h["vehicles"] for h in hx], float)
    sp = np.array([np.nan if h["kmh"] is None else h["kmh"] for h in hx], float)
    de = np.array([np.nan if h["density"] is None else h["density"] for h in hx], float)
    ok_s, ok_d = np.isfinite(sp), np.isfinite(de)
    worst = max((p.get("level") for p in out["pins"] if p["type"] == "congestion"),
                key=lambda l: LEVEL_ORDER.get(l, 0), default=None)
    out["summary"].update(
        name=out["name"], base_time=out["base_time"], duration_s=round(t1 - t0, 1),
        speed_kmh=_r(float((sp[ok_s] * w[ok_s]).sum() / w[ok_s].sum()), 1) if ok_s.any() else None,
        density=_r(float((de[ok_d] * w[ok_d]).sum() / w[ok_d].sum()), 4) if ok_d.any() else None,
        worst_level=worst, heat_scale=out.get("heat_scale"), address=out.get("address"),
        osm_status=out.get("osm_status"),
        hexes=[[h["ring"], h["kmh"], h["density"], h["vehicles"]] for h in out["hexes"]],
        flows=[[f["poly"], f["kmh"], f["vehicles"]] for f in out.get("flows", [])],
        objects=_objects_summary(out.get("live")))
    return out


def _camera_cfg(camera_id: str):
    """The camera config; a stored config that today's schema rejects only because of its lanes
    (e.g. a lane saved with width 0) is loaded without them (lanes do not affect the map)."""
    from services.store import get_camera_row, load_camera_cfg, load_env
    from core.config import CameraCfg
    load_env()
    try:
        return load_camera_cfg(camera_id)
    except Exception:
        raw = dict((get_camera_row(camera_id) or {}).get("config") or {})
        raw.pop("lanes", None)
        return CameraCfg.model_validate(raw)


def refine_later(overlay_dir, camera_id: str) -> None:
    """Start the OSM stage (road fit + address) in a detached process: it outlives the worker and
    rewrites flight.json when it is done. Its log: out/logs/<camera>_flightmap.log."""
    if os.getenv("FLIGHTMAP_OSM", "1") == "0":
        return
    import subprocess
    root = Path(__file__).resolve().parent.parent
    logs = root / "out" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with open(logs / f"{camera_id}_flightmap.log", "ab") as lf:
        subprocess.Popen([sys.executable, "-m", "services.flightmap", str(overlay_dir), "--camera-id", camera_id],
                         cwd=root, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True,
                         env={**os.environ, "PYTHONPATH": f"{root}{os.pathsep}{root / '.pydeps'}"})


def build_file(overlay_dir, vt=None, camera_id: str | None = None, name: str = "", cfg=None,
               osm: bool = True) -> dict | None:
    """Write flight.json. `vt`: the run's transformer (worker); else built from the camera config.
    osm=False: no network (the worker); the OSM step follows via refine_later()."""
    from services.overlay import read_timeline
    from services.render import OverlayFrames
    d = Path(overlay_dir)
    try:
        index = json.loads((d / "index.json").read_bytes())
    except (OSError, ValueError):
        return None
    t0 = time.perf_counter()
    if vt is None and (cfg is not None or camera_id):
        try:
            if cfg is None:
                cfg = _camera_cfg(camera_id)
            from services.worker import Pipeline
            vt = Pipeline._make_transformer(cfg, int(index["width"]), int(index["height"]))
            name = name or cfg.name
        except Exception as exc:
            log.warning("flight map: camera %s not usable (%s)", camera_id, exc)
    heat = None
    try:
        heat = json.loads((d / "heat.json").read_bytes())
    except (OSError, ValueError):
        pass
    from services.heatmap import read_ground
    tl = read_timeline(d) or {}
    data = build(index, tl, OverlayFrames(d, index).rows, vt, heat, read_ground(d), name, osm=osm)
    tmp = d / (FILE + ".tmp")
    tmp.write_bytes(json.dumps(data, separators=(",", ":")).encode())
    os.replace(tmp, d / FILE)
    log.info("flight map: geo=%s, %d route points, %d pins, %d hexes, %.1f s", data["geo"], len(data["route"]),
             len(data["pins"]), len(data["hexes"]), time.perf_counter() - t0)
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("overlay", type=Path)
    ap.add_argument("--camera-id", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return 0 if build_file(a.overlay, camera_id=a.camera_id) is not None else 1


if __name__ == "__main__":
    sys.exit(main())
