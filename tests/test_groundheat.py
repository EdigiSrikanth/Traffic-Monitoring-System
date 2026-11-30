"""Ground-built hexagons and traffic flow (core/groundheat.py), the ground-contact point, and
camera-motion detection that ignores the traffic (core/roadmap.py CameraMotion)."""
import math

import cv2
import numpy as np
import pytest

from core.groundheat import _directions, build_ground_heat, contact_pixels, vehicle_polygon
from core.roadmap import CameraMotion
from core.telemetry import TelemetryTransformer

W, H, FPS = 1920, 1080, 10.0
CLASSES = ["car", "person"]


def tele(seconds=20.0, alt=60.0, pitch=-90.0, yaw=0.0, v_north=0.0, yaw_rate=0.0):
    t = np.arange(0, seconds + 1, 0.1)
    d = {"t": t, "focal": np.full_like(t, 24.0), "zoom": np.ones_like(t),
         "lat": 17.4 + v_north * t / 110_540.0, "lon": np.full_like(t, 78.4),
         "rel_alt": np.full_like(t, alt), "abs_alt": np.full_like(t, alt),
         "yaw": yaw + yaw_rate * t, "pitch": np.full_like(t, pitch), "roll": np.zeros_like(t)}
    d["east"] = np.zeros_like(t)
    d["north"] = v_north * t
    return d


def make_rows(vt, seconds, cars, fps=FPS):
    """cars: [(tid, lane_north_m, east0_m, v_east_m_s)] driving along an east-west road.
    Boxes are drawn around each car's ground footprint as the camera sees it that frame."""
    rows = {}
    for f in range(int(seconds * fps) + 1):
        t = f / fps
        vt.set_time(t)
        out = []
        for tid, lane, e0, v in cars:
            e = e0 + v * t
            corners = np.array([[e - 2.2, lane - 0.9], [e + 2.2, lane - 0.9], [e + 2.2, lane + 0.9], [e - 2.2, lane + 0.9]])
            px = vt.to_image(corners)
            x1, y1 = px.min(0)
            x2, y2 = px.max(0)
            if x1 > 10 and x2 < W - 10 and y1 > 10 and y2 < H - 10:
                out.append([tid, 0, x1, y1, x2, y2, int(abs(v) * 36), 0])
        rows[f] = out
    return rows


def index(seconds):
    return {"fps": FPS, "width": W, "height": H, "start_s": 0.0, "processed_until_s": float(seconds),
            "classes": CLASSES}


def run(d, seconds, cars, **kw):
    vt = TelemetryTransformer(d, W, H, hfov_deg=70.0)
    rows = make_rows(vt, seconds, cars)
    return build_ground_heat(index(seconds), lambda f: rows.get(f, []), vt, **kw)


def two_way_traffic(n=8):
    # eastbound on the south lane (-3 m), westbound on the north lane (+3 m), 10 m/s = 36 km/h
    cars = [(i, -3.0, -45.0 - 12 * i, 10.0) for i in range(n)]
    cars += [(100 + i, 3.0, 45.0 + 12 * i, -10.0) for i in range(n)]
    return cars


def test_hexagons_lie_on_the_road_with_both_directions():
    out = run(tele(), 20.0, two_way_traffic())
    assert out["moving_tracks"] == 16 and out["hexes"]
    north = np.array([h["center_en"][1] for h in out["hexes"]])
    assert np.abs(north).max() < 8.0, "nothing far off the road"
    for h in out["hexes"]:
        assert h["kmh"] == pytest.approx(36.0, abs=1.0)
        assert 0.0 < h["density"] <= 1.0
        assert h["vehicles"] >= 3
    flows = {round(f[0] / 90) % 4 for h in out["hexes"] for f in h["flow"]}
    assert flows == {1, 3}, "eastbound (90) and westbound (270)"
    south = [h for h in out["hexes"] if h["center_en"][1] < -2 and h["flow"]]
    assert south and all(abs(h["flow"][0][0] - 90) < 10 for h in south)


def test_camera_motion_does_not_move_the_hexagons():
    """Drone drifting north while turning: the hexagons stay on the same ground road."""
    still = run(tele(), 20.0, two_way_traffic())
    moving = run(tele(v_north=0.8, yaw=0.0, yaw_rate=1.5), 20.0, two_way_traffic())
    a = {tuple(np.round(h["center_en"], 3)) for h in still["hexes"]}
    b = {tuple(np.round(h["center_en"], 3)) for h in moving["hexes"]}
    assert len(a & b) >= 0.7 * len(a)
    nb = np.array([h["center_en"][1] for h in moving["hexes"]])
    assert np.abs(nb).max() < 8.0


def test_density_counts_real_vehicle_area():
    """One car parked on the road for the whole clip: its hexagon reads far busier than the rest."""
    out = run(tele(seconds=10), 10.0, [(1, 0.0, 0.0, 0.0)] + [(10 + i, 0.0, -30 - 10 * i, 10.0) for i in range(6)])
    centre = min(out["hexes"], key=lambda h: np.hypot(*h["center_en"]))
    others = [h["density"] for h in out["hexes"] if h is not centre and abs(h["center_en"][1]) < 3]
    assert centre["density"] > 0.35 and centre["density"] > 3 * np.median(others)


def test_shallow_views_are_skipped():
    # cars ~90 m ahead of a drone 20 m up: seen 12-13 deg below horizontal (< 15)
    out = run(tele(pitch=-13.0, alt=20.0), 10.0, [(i, 86.0 + 3 * i, -20.0, 10.0) for i in range(4)])
    assert out["skipped_shallow"] > 0


def test_contact_point_between_box_bottom_and_centre():
    vt = TelemetryTransformer(tele(), W, H, hfov_deg=70.0)
    vt.set_time(0.0)
    (u, v), = contact_pixels([[900, 500, 1000, 600]], ["car"], vt)
    assert (u, v) == pytest.approx((950.0, 550.0), abs=1.0), "nadir: the box centre"
    vt2 = TelemetryTransformer(tele(pitch=-30.0), W, H, hfov_deg=70.0)
    vt2.set_time(0.0)
    (_, v2), = contact_pixels([[900, 800, 1000, 900]], ["car"], vt2)
    assert 850.0 < v2 < 900.0, "oblique: closer to the bottom edge"


def test_flow_directions_and_vehicle_polygon():
    assert _directions([88, 92, 90, 270, 268]) == [[90.0, 3, 0.6], [269.0, 2, 0.4]]
    assert _directions([10]) == []
    rect = vehicle_polygon(0.0, 0.0, 90.0, "car")
    assert np.ptp(rect[:, 0]) == pytest.approx(4.4) and np.ptp(rect[:, 1]) == pytest.approx(1.8)
    disc = vehicle_polygon(0.0, 0.0, None, "car")
    assert abs(cv2.contourArea(disc.astype(np.float32))) == pytest.approx(4.4 * 1.8, rel=0.15)


def test_camera_motion_ignores_traffic_when_boxes_are_given():
    rng = np.random.default_rng(1)
    bg = cv2.GaussianBlur((rng.random((1080, 1920)) * 255).astype(np.uint8), (0, 0), 2)
    bg = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
    patch = cv2.cvtColor(cv2.GaussianBlur((rng.random((700, 1500)) * 255).astype(np.uint8), (0, 0), 2),
                         cv2.COLOR_GRAY2BGR)
    plain, masked = CameraMotion(every=1), CameraMotion(every=1)
    fired_plain = fired_masked = 0
    for k in range(6):                      # a large "convoy" sliding across a still background
        img = bg.copy()
        x = 100 + 60 * k
        img[200:900, x:x + 1500 // 2] = patch[:, :1500 // 2]
        boxes = np.array([[x, 200, x + 750, 900]], float)
        fired_plain += plain.update(img)
        fired_masked += masked.update(img, boxes)
    assert fired_masked == 0
    assert plain.last_shift > masked.last_shift


def test_flow_routes_follow_the_lanes():
    """One ribbon per route the traffic takes, on its own lane, pointing the way it drives."""
    out = run(tele(), 20.0, two_way_traffic())
    routes = sorted(out["routes"], key=lambda r: r["deg"])
    assert [r["vehicles"] for r in routes] == [8, 8]
    east, west = routes
    assert east["deg"] == pytest.approx(90.0, abs=5) and west["deg"] == pytest.approx(270.0, abs=5)
    assert np.abs(east["line_en"][:, 1] + 3.0).max() < 1.0, "on the south lane"
    assert np.abs(west["line_en"][:, 1] - 3.0).max() < 1.0, "on the north lane"
    assert east["kmh"] == pytest.approx(36.0, abs=1.0)


def test_people_are_placed_live_but_never_counted_as_traffic():
    vt = TelemetryTransformer(tele(), W, H, hfov_deg=70.0)
    rows = make_rows(vt, 20.0, two_way_traffic())
    for f, rs in rows.items():                               # a pedestrian walking along the kerb
        vt.set_time(f / FPS)
        e = -20 + 1.2 * f / FPS
        px = vt.to_image(np.array([[e - 0.3, 8.0], [e + 0.3, 8.6]]))
        rs.append([900, 1, *px.min(0), *px.max(0), 40, 0])
    with_person = build_ground_heat(index(20.0), lambda f: rows.get(f, []), vt)
    vt2 = TelemetryTransformer(tele(), W, H, hfov_deg=70.0)
    rows2 = make_rows(vt2, 20.0, two_way_traffic())
    without = build_ground_heat(index(20.0), lambda f: rows2.get(f, []), vt2)
    people = [v for v in with_person["live"] if v[2] == "person"]
    assert people and all(v[1] == 900 for v in people)
    assert people[-1][5] == pytest.approx(90.0, abs=15), "walking east"
    assert with_person["moving_tracks"] == without["moving_tracks"] == 16
    assert [h["vehicles"] for h in with_person["hexes"]] == [h["vehicles"] for h in without["hexes"]]
    assert len(with_person["samples"]) == len(without["samples"]), "not used for the road fit"
