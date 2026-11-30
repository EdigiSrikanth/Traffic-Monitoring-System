"""Flight map: route, area in view and events in latitude / longitude (core/geo.py,
services/flightmap.py)."""
import json
import math

import numpy as np
import pytest

from core.geo import GeoFrame, footprint
from core.telemetry import TelemetryTransformer
from services.flightmap import build

W, H, FPS = 1920, 1080, 10.0
LAT0, LON0 = 17.4349, 78.4841


def tele(seconds=30, pitch=-90.0, yaw=0.0, alt=100.0, v_north=5.0):
    t = np.arange(0, seconds, 0.1)
    north = v_north * t
    lat = LAT0 + north / 110_540.0
    lon = np.full_like(t, LON0)
    d = {"t": t, "focal": np.full_like(t, 24.0), "zoom": np.ones_like(t), "lat": lat, "lon": lon,
         "rel_alt": np.full_like(t, alt), "abs_alt": np.full_like(t, alt), "yaw": np.full_like(t, yaw),
         "pitch": np.full_like(t, pitch), "roll": np.zeros_like(t)}
    lat_mid = math.radians(float(np.median(lat)))
    d["east"] = (d["lon"] - lon[0]) * 111_320.0 * math.cos(lat_mid)
    d["north"] = (d["lat"] - lat[0]) * 110_540.0
    return d


def vt_of(d, **kw):
    return TelemetryTransformer(d, W, H, hfov_deg=60.0, **kw)


def test_enu_and_latlon_round_trip():
    g = GeoFrame(LAT0, LON0, LAT0)
    en = np.array([[0, 0], [1500, -800], [-2000, 2000]], float)
    back = g.to_enu(g.to_latlon(en))
    assert np.abs(back - en).max() < 0.01
    # matches parse_dji_srt's forward maths on its own data
    d = tele()
    gf = GeoFrame.from_tele(d)
    ll = gf.to_latlon(np.column_stack([d["east"], d["north"]]))
    assert np.abs(ll[:, 0] - d["lat"]).max() < 1e-9 and np.abs(ll[:, 1] - d["lon"]).max() < 1e-9


def test_footprint_straight_down_and_oblique():
    vt = vt_of(tele())
    vt.set_time(0.0)
    fp = footprint(vt.to_world, W, H)
    w = np.ptp(fp[:, 0])
    assert w == pytest.approx(2 * 100 * math.tan(math.radians(30)), rel=0.03)    # 115 m across
    assert abs(fp[:, 0].mean()) < 2 and abs(fp[:, 1].mean()) < 2                  # centred under the drone
    vt2 = vt_of(tele(pitch=-30.0), max_range_m=300.0)
    vt2.set_time(0.0)
    fp2 = footprint(vt2.to_world, W, H)
    near = fp2[np.argmin(fp2[:, 1])]
    far_w = np.ptp(fp2[fp2[:, 1] >= np.percentile(fp2[:, 1], 80)][:, 0])
    near_w = np.ptp(fp2[fp2[:, 1] <= np.percentile(fp2[:, 1], 20)][:, 0])
    assert far_w > near_w, "a trapezoid: wider far away"
    assert np.hypot(*fp2.T).max() <= 300.0 + 1e-6, "clipped at the maximum range"
    assert near[1] > 0


def _index(seconds):
    return {"fps": FPS, "width": W, "height": H, "start_s": 0.0, "processed_until_s": float(seconds),
            "camera_id": "c", "base_time": "2026-11-24T09:24:08+00:00", "classes": ["car", "person"]}


def test_route_events_and_hexes_on_the_map():
    d = tele(seconds=20)
    vt = vt_of(d)
    # a car whose ground contact (straight down: the box centre) is the image centre at t=5 s
    # (frame 50) -> straight below the drone then
    rows = {50: [[7, 0, 930, 520, 990, 560, 0, 0]]}
    jam_poly = [[860, 440], [1060, 440], [1060, 640], [860, 640]]
    tl = {"events": [[5.0, "stopped", 7, "warning", {"snapshot": "a.jpg"}],
                     [8.0, "congestion", None, "info", {"jam_id": 1, "level": "LOW", "vehicles": 6, "duration_s": 3,
                                                       "polygon": jam_poly, "snapshot": "j.jpg"}],
                     [20.0, "congestion", None, "warning", {"jam_id": 1, "level": "MEDIUM", "vehicles": 9, "duration_s": 15,
                                                           "polygon": jam_poly}],
                     [25.0, "congestion_cleared", None, "info", {"jam_id": 1, "duration_s": 22, "peak_vehicles": 11}],
                     [6.0, "stopped", 99, "warning", {}]],                 # no box for track 99: no pin
          "vehicles": [[7, "car", 0, 0, 1.0, 9.0, None, None], [8, "person", 0, 0, 1.0, 2.0, None, None]]}
    out = build(_index(20), tl, lambda f: rows.get(f, []), vt, name="Test road")
    assert out["geo"] and len(out["route"]) == 21
    t, lat, lon, alt, hdg = out["route"][10]
    assert lat == pytest.approx(LAT0 + 50 / 110_540.0, abs=1e-6) and lon == pytest.approx(LON0, abs=1e-6)
    assert alt == pytest.approx(100.0) and hdg == pytest.approx(0.0)
    assert len(out["views"]) == 21 and len(out["views"][0]) >= 4
    pins = {p["type"]: p for p in out["pins"]}
    car = pins["stopped"]
    assert car["track_id"] == 7 and car["snapshot"] == "a.jpg"
    assert car["lat"] == pytest.approx(LAT0 + 25 / 110_540.0, abs=3e-6)          # under the drone at t=5 s
    jam = pins["congestion"]
    assert jam["level"] == "MEDIUM" and jam["vehicles"] == 11 and jam["duration_s"] == 22 and jam["snapshot"] == "j.jpg"
    assert len(jam["polygon"]) == 4 and jam["lat"] == pytest.approx(LAT0 + 40 / 110_540.0, abs=5e-6)
    assert len(out["pins"]) == 2, "the event without a vehicle box is not placed"
    s = out["summary"]
    assert s["geo"] and s["counts"] == {"stopped": 1, "congestion": 1} and s["vehicles"] == 1
    assert s["hotspots"][0]["level"] == "MEDIUM" and s["name"] == "Test road"
    json.dumps(out)


def test_no_telemetry_means_no_map():
    out = build(_index(10), {"events": []}, lambda f: [], None)
    assert out["geo"] is False and out["summary"]["geo"] is False and out["route"] == []


def test_hexagons_are_placed_on_the_ground():
    from core.hexgrid import fit_ground_h
    d = tele(seconds=5, v_north=0.0)
    vt = vt_of(d)
    vt.set_time(0.0)
    Hg = fit_ground_h(vt.to_world, W, H)
    ring = [940, 520, 980, 520, 990, 540, 980, 560, 940, 560, 930, 540]
    heat = {"heat_scale": {"speed_kmh": [10, 30], "density": [0.15, 0.4]},
            "epochs": [{"id": 0, "t_start": 0.0, "t_end": None,
                        "hex": {"ground": True, "hexes": [[960, 540, ring, 12, 25.0, 0.2]]}}]}
    out = build(_index(5), {"events": []}, lambda f: [], vt, heat=heat, ground={0.0: Hg.tolist()})
    (h,) = out["hexes"]
    lat = np.mean([p[0] for p in h["ring"]])
    assert lat == pytest.approx(LAT0, abs=2e-6) and h["kmh"] == 25.0 and h["vehicles"] == 12


def test_hexagons_and_flow_are_built_on_the_ground_from_each_frame():
    """With per-frame telemetry the hexagons come from the vehicles' ground positions (not the
    Demo-view heat epochs) and carry the driving direction."""
    d = tele(seconds=12, v_north=0.0)
    vt = vt_of(d)
    rows = {}
    for f in range(121):
        t = f / FPS
        vt.set_time(t)
        out_f = []
        for k in range(6):                                  # cars driving north along x = 0
            n = -60 + 10.0 * t - 15 * k
            px = vt.to_image(np.array([[-0.9, n - 2.2], [0.9, n + 2.2]]))
            x1, y1 = px.min(0)
            x2, y2 = px.max(0)
            if 10 < y1 and y2 < H - 10:
                out_f.append([k + 1, 0, x1, y1, x2, y2, 360, 0])
        rows[f] = out_f
    out = build(_index(12), {"events": []}, lambda f: rows.get(f, []), vt)
    assert out["hex_source"] == "ground" and out["hexes"]
    lons = np.array([np.mean([p[1] for p in h["ring"]]) for h in out["hexes"]])
    assert np.abs(lons - LON0).max() < 6 / 106_000, "on the road (within a hexagon of x = 0)"
    assert out["flows"] and all(abs(((f["deg"] + 180) % 360) - 180) < 10 for f in out["flows"]), "northbound"
    s = out["summary"]                                         # the overview page's views
    assert len(s["flows"]) == len(out["flows"]) and s["flows"][0][2] >= 3
    assert s["objects"]["counts"] == {"car": 6} and s["objects"]["pts"] and s["objects"]["classes"][s["objects"]["pts"][0][2]] == "car"
    json.dumps(out)


def test_offline_build_never_touches_the_network_and_is_marked_pending(monkeypatch):
    """The worker builds the map with osm=False (no network: its heartbeat must keep going); the
    OpenStreetMap step follows in a separate process."""
    from core import geocode, roadalign
    monkeypatch.setenv("FLIGHTMAP_OSM", "1")
    monkeypatch.setenv("FLIGHTMAP_ADDRESS", "1")
    boom = lambda *a, **k: (_ for _ in ()).throw(AssertionError("network used"))
    monkeypatch.setattr(roadalign, "fetch_roads", boom)
    monkeypatch.setattr(geocode, "reverse", boom)
    d = tele(seconds=5, v_north=0.0)
    out = build(_index(5), {"events": []}, lambda f: [], vt_of(d), osm=False)
    assert out["osm_status"] == "pending" and out["summary"]["osm_status"] == "pending"
    monkeypatch.setenv("FLIGHTMAP_OSM", "0")
    assert build(_index(5), {"events": []}, lambda f: [], vt_of(d), osm=False)["osm_status"] == "off"
