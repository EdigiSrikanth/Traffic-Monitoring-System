"""Automatic lanes from trajectories (core/lanedetect.py)."""
import math

import numpy as np

from core.lanedetect import _trim_hooks, detect

W, H, FPS = 1920, 1080, 10.0
INDEX = {"classes": ["car", "person"], "width": W, "height": H, "fps": FPS, "start_s": 0.0}
CAR = (40, 80)                                    # box w, h in px (a car ~80 px long)


def _route(kind: str, n: int = 60):
    """Bottom-centre points of a route, in travel order."""
    s = np.linspace(0, 1, n)
    if kind == "straight_up":                     # x = 900, bottom -> top
        return np.stack([np.full(n, 900.0), 1000 - 900 * s], 1)
    if kind == "turn_right":                      # same approach, then right to x = 1800
        a = np.stack([np.full(n // 2, 900.0), np.linspace(1000, 550, n // 2)], 1)
        b = np.stack([np.linspace(900, 1800, n - n // 2), 550 - 200 * np.sin(np.linspace(0, math.pi / 2, n - n // 2))], 1)
        return np.vstack([a, b])
    if kind == "straight_down":                   # the other carriageway, top -> bottom
        return np.stack([np.full(n, 1150.0), 100 + 900 * s], 1)
    raise ValueError(kind)


def _frames(spec, seed=0):
    """spec: [(kind, vehicles)]. Each vehicle drives its route with a small lateral offset."""
    rng = np.random.default_rng(seed)
    per_frame: dict[int, list] = {}
    tid = 0
    for kind, nveh in spec:
        r = _route(kind)
        for v in range(nveh):
            tid += 1
            off = rng.normal(0, 12)
            start = v * 8
            d = np.gradient(r, axis=0)
            nrm = np.stack([d[:, 1], -d[:, 0]], 1) / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
            pts = r + nrm * off
            for k, (x, y) in enumerate(pts):
                w, h = CAR
                per_frame.setdefault(start + k, []).append([tid, 0, x - w / 2, y - h, x + w / 2, y, 300, 0])
    for f in sorted(per_frame):
        yield f, per_frame[f]


def _heading(lane):
    c = np.asarray(lane["centre"], float)
    d = c[-1] - c[0]
    return math.degrees(math.atan2(d[1], d[0]))


def test_separates_straight_turn_and_opposite_direction():
    res = detect(INDEX, _frames([("straight_up", 12), ("turn_right", 10), ("straight_down", 9)]))
    lanes = res["lanes"]
    assert len(lanes) == 3, [(l["vehicles"], _heading(l)) for l in lanes]
    heads = sorted(round(_heading(l)) for l in lanes)
    up = [h for h in heads if -100 < h < -80]
    down = [h for h in heads if 80 < h < 100]
    turn = [h for h in heads if -60 < h < 0]           # up and to the right
    assert len(up) == 1 and len(down) == 1 and len(turn) == 1, heads
    counts = sorted(l["vehicles"] for l in lanes)
    assert counts == [9, 10, 12]


def test_lane_geometry_is_consistent():
    res = detect(INDEX, _frames([("straight_up", 10)]))
    (l,) = res["lanes"]
    c, L, R = (np.asarray(l[k], float) for k in ("centre", "left", "right"))
    assert len(c) == len(L) == len(R) == 40
    w = np.hypot(*(L - R).T)
    # spread (sd 12 px -> ~25 px between the 15th and 85th percentile) + the car's width (40 px)
    assert 50 < np.median(w) < 120 and abs(l["width_px"] - np.median(w)) < 2
    assert abs(c[:, 0].mean() - 900) < 15             # centred on the traffic
    # left of travel: going up (y decreasing) the left edge is at smaller x
    assert (L[:, 0] < R[:, 0]).all()


def test_too_little_traffic_gives_no_lanes():
    assert detect(INDEX, _frames([("straight_up", 2)]))["lanes"] == []
    assert detect(INDEX, iter([]))["lanes"] == []


def test_trim_hooks_removes_a_bent_back_end():
    line = np.stack([np.full(30, 100.0), np.linspace(0, 290, 30)], 1)
    hooked = np.vstack([[[140.0, 30.0], [120.0, 10.0]], line])   # two points bending back at the start
    out = _trim_hooks(hooked)
    assert np.allclose(out[0], line[0])
