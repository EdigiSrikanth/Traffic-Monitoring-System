"""Hexagon heatmap (core/hexgrid.py), flow arrows and the Demo view banner."""
import json
import math

import cv2
import numpy as np
import pytest

from core.hexgrid import (ALPHA_LEVELS, alpha_level, arrow_polygon, build_hexes, fit_ground_h, hex_center,
                          hex_corners, hex_of)

W, H = 1920, 1080


def oblique_h():
    """A camera looking obliquely at flat ground: image -> ground metres (far rows = smaller)."""
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = np.float32([[-60, 120], [60, 120], [15, 0], [-15, 0]])      # top of image is 120 m away
    return cv2.getPerspectiveTransform(src, dst).astype(float)


def test_lattice_is_regular_in_ground_metres():
    R = 5 / math.sqrt(3)
    c = hex_center([0, 1, 0], [0, 0, 1], R)
    assert np.hypot(*(c[1] - c[0])) == pytest.approx(5.0) and np.hypot(*(c[2] - c[0])) == pytest.approx(5.0)
    ring = hex_corners(c[0], R)
    assert np.allclose(np.hypot(*(ring - c[0]).T), R)
    q, r = hex_of(c, R)
    assert list(zip(q, r)) == [(0, 0), (1, 0), (0, 1)]
    # every point belongs to the hex whose centre is nearest
    pts = np.random.default_rng(0).uniform(-30, 30, (500, 2))
    q, r = hex_of(pts, R)
    cc = hex_center(q, r, R)
    assert (np.hypot(*(pts - cc).T) <= R + 1e-9).all()


def test_fit_ground_h_reproduces_the_camera():
    Hg = oblique_h()
    to_world = lambda p: cv2.perspectiveTransform(np.asarray(p, float).reshape(-1, 1, 2), Hg).reshape(-1, 2)
    Hm = fit_ground_h(to_world, W, H)
    pts = np.float64([[100, 100], [1500, 900], [960, 540]])
    assert np.allclose(to_world(pts), cv2.perspectiveTransform(pts.reshape(-1, 1, 2), Hm).reshape(-1, 2), atol=1e-3)
    assert fit_ground_h(lambda p: np.full((len(p), 2), np.nan), W, H) is None


def _grid(passes_fn, cell=4.0, speed=20.0, occ=1.0):
    rows, cols = int(math.ceil(H / cell)), int(W / cell)
    cy, cx = np.mgrid[0:rows, 0:cols]
    p = passes_fn((cx + 0.5) * cell, (cy + 0.5) * cell).astype(np.uint16)
    return {"passes": p, "speed_sum": (p * speed).astype(np.float32), "speed_n": p.copy(),
            "occ_s": np.where(p > 0, occ, 0).astype(np.float32)}, cell


def test_hexes_follow_the_road_and_foreshorten():
    road = lambda x, y: np.where(np.abs(x - 960) < 250, 8, 0)          # a vertical road band
    arr, cell = _grid(road)
    out = build_hexes(arr, 10.0, cell, W, H, oblique_h(), hex_m=5.0)
    hx = out["hexes"]
    assert out["ground"] and out["size_m"] == 5.0 and len(hx) > 10
    xs = np.array([h[0] for h in hx])
    assert (np.abs(xs - 960) < 330).all(), "no hexes off the road"
    area = lambda h: abs(cv2.contourArea(np.float32(h[2]).reshape(-1, 2)))
    far = [area(h) for h in hx if h[1] < 300]
    near = [area(h) for h in hx if h[1] > 800]
    assert np.mean(far) < 0.5 * np.mean(near), "far hexes are smaller in pixels"
    assert all(h[3] == 8 and h[4] == pytest.approx(20.0) and 0 <= h[5] <= 1 for h in hx)


def test_aggregation_and_filters():
    # two vehicles at 20 and 40 km/h over the same cells -> 30; a lightly used spot is hidden
    rows, cols = 270, 480
    p = np.zeros((rows, cols), np.uint16)
    p[100:140, 200:280] = 2
    p[10:12, 10:12] = 1
    arr = {"passes": p, "speed_sum": (p > 1) * 60.0 + (p == 1) * 5.0, "speed_n": p.astype(np.uint16),
           "occ_s": np.where(p > 0, 2.0, 0).astype(np.float32)}
    out = build_hexes(arr, 4.0, 4.0, W, H, None, fallback_px=60, min_vehicles=2)
    assert out["ground"] is False and out["hexes"]
    assert all(h[4] == pytest.approx(30.0) and h[3] == 2 for h in out["hexes"])
    assert all(h[5] == pytest.approx(0.5) for h in out["hexes"])
    assert all(not (h[0] < 60 and h[1] < 60) for h in out["hexes"]), "1 vehicle < min_vehicles"
    # road share: a hex only grazed by the road is not shown
    p2 = np.zeros_like(p)
    p2[:, 240] = 5
    arr2 = {"passes": p2, "speed_sum": p2 * 10.0, "speed_n": p2, "occ_s": p2.astype(np.float32)}
    assert build_hexes(arr2, 4.0, 4.0, W, H, None, fallback_px=60)["hexes"] == []


def test_alpha_levels_by_volume():
    assert alpha_level(0, 100) == 0 and alpha_level(100, 100) == 3 and alpha_level(1000, 100) == 3
    assert len(ALPHA_LEVELS) == 4 and ALPHA_LEVELS == tuple(sorted(ALPHA_LEVELS))


def test_flow_arrow_is_smooth_and_points_downstream():
    t = np.linspace(0, 1, 40)
    line = np.column_stack([100 + 1200 * t, 500 + 80 * np.sin(6 * t) + np.random.default_rng(1).normal(0, 3, 40)])
    poly, centre = arrow_polygon(line, 30)
    P = np.asarray(poly)
    c = np.asarray(centre)
    assert len(P) > 10 and np.allclose(c[0], line[0], atol=1) and np.allclose(c[-1], line[-1], atol=1)
    tip = P[np.argmax(P[:, 0])]
    assert np.hypot(*(tip - line[-1])) < 2, "the arrowhead is at the downstream end"
    ang = np.degrees(np.arctan2(*np.diff(c, axis=0)[:, ::-1].T))
    assert np.abs(np.diff(ang)).max() < 25, "no zig-zag"
    assert arrow_polygon([[0, 0], [10, 0]], 30)[0] == [], "too short for an arrow"


def test_minor_directions_get_no_arrow():
    from core.roadsections import add_arrows
    secs = [{"kind": "direction", "members": [[0, 0, 0.0]] * n, "flow": [[0, 100 * k], [800, 100 * k + 10]]}
            for k, n in enumerate((80, 30, 4))] + [{"kind": "junction", "members": [[0, 0, 0.0]] * 20, "flow": None}]
    add_arrows(secs, W)
    assert [s["major"] for s in secs] == [True, True, False, False]
    assert secs[0]["arrow"] and secs[2]["arrow"] is None
    w0 = np.ptp(np.asarray(secs[0]["arrow"])[:, 1]) - 10
    w1 = np.ptp(np.asarray(secs[1]["arrow"])[:, 1]) - 10
    assert w0 > w1, "a busier direction gets a wider arrow"


def test_banner_status_follows_congestion():
    from services.render import banner_status
    poly = [[0, 0], [10, 0], [10, 10]]
    ev = [[5.0, "congestion", None, "info", {"jam_id": 1, "level": "LOW", "polygon": poly, "duration_s": 3}],
          [9.0, "congestion", None, "warning", {"jam_id": 1, "level": "MEDIUM", "polygon": poly, "duration_s": 15}],
          [12.0, "congestion_cleared", None, "info", {"jam_id": 1, "duration_s": 18}]]
    assert [banner_status(ev, t) for t in (1, 6, 10, 13)] == [None, "LOW", "MEDIUM", None]


def test_server_hex_layer_only_paints_inside_hexes(tmp_path):
    from services.render import HeatLayer
    road = lambda x, y: np.where(np.abs(x - 960) < 250, 8, 0)
    arr, cell = _grid(road)
    ep = {"id": 0, "t_start": 0.0, "t_end": None, "file": "x", "observed_s": 10.0,
          "hex": build_hexes(arr, 10.0, cell, W, H, oblique_h())}
    (tmp_path / "heat.json").write_text(json.dumps({"rows": 1, "cols": 1, "cell_px": cell, "speed": True,
        "heat_scale": {"speed_kmh": [10, 30], "density": [0.15, 0.4]}, "epochs": [ep]}))
    lay = HeatLayer(tmp_path, W, H, style="hex")
    img = np.full((H, W, 3), 100, np.uint8)
    out = lay.draw(img.copy(), 1.0, "speed")
    painted = (out != 100).any(2)
    inside = np.zeros((H, W), np.uint8)
    for h in ep["hex"]["hexes"]:
        cv2.fillPoly(inside, [np.asarray(h[2], float).reshape(-1, 2).round().astype(np.int32)], 1)
    assert painted.any() and not (painted & (cv2.dilate(inside, np.ones((5, 5), np.uint8)) == 0)).any()
    # yellow (20 km/h) hexes, see-through
    c = out[inside.astype(bool)].mean(0)
    assert c[2] > c[0], "yellow-ish (more red than blue in BGR)"
