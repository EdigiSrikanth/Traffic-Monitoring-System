"""Hand-drawn lanes: geometry, which vehicles use which lane (overlaps, U-turns, diversions),
occupancy and the lane analytics file (core/lanes.py, services/lanes.py)."""
import numpy as np
import pytest

from core.config import CameraCfg, LaneCfg
from core.lanes import Lane, LANE_PALETTE, lane_color
from services.lanes import build

W, H, FPS = 1920, 1080, 10.0
CLASSES = ["car", "person", "bus"]


def lane(id_, left, right, **kw):
    return LaneCfg(id=id_, left=left, right=right, **kw)


def idx(seconds):
    return {"width": W, "height": H, "fps": FPS, "classes": CLASSES, "start_s": 0.0,
            "processed_until_s": float(seconds), "done": True}


def car(tid, x, y2, w=60, h=40, kmh=300, cls=0):
    return [tid, cls, int(x - w / 2), int(y2 - h), int(x + w / 2), int(y2), kmh, 0]


def drive(paths, seconds=40, every=10):
    """paths: list of functions u (0..1 progress) -> (x, y); a vehicle starts on each every
    `every` frames and takes 8 s."""
    frames, tid, active = [], 0, []
    for f in range(int(seconds * FPS)):
        if f % every == 0:
            for k, p in enumerate(paths):
                tid += 1
                active.append((tid, f, k))
        rows = []
        for t_, f0, k in active:
            u = (f - f0) / (8 * FPS)
            if 0 <= u <= 1:
                x, y = paths[k](u)
                rows.append(car(t_, x, y))
        frames.append((f, rows))
    done = sum(1 for _, f0, _ in active if f0 + 8 * FPS < seconds * FPS)   # finished the whole route
    return frames, tid, done


def test_geometry_direction_and_reversed_edge():
    a = Lane(lane("a", [[100, 500], [1800, 500]], [[1800, 560], [100, 560]]), 0)   # right edge clicked backwards
    assert np.allclose(a.right[0], [100, 560]) and a.dirs[0][0] > 0.99
    assert a.width == pytest.approx(60) and a.length == pytest.approx(1700)
    st, d = a.locate([[100, 530], [950, 530], [1800, 530]])
    assert np.allclose(st, [0, 0.5, 1], atol=0.01) and (d[:, 0] > 0.99).all()
    assert all(-5 < ar[2] < 5 for ar in a.arrows()), "arrows point the way of travel"
    assert lane_color(lane("x", [[0, 0], [1, 1]], [[0, 1], [1, 2]]), 13) == LANE_PALETTE[1]
    assert lane_color(lane("x", [[0, 0], [1, 1]], [[0, 1], [1, 2]], color="#123456"), 0) == "#123456"


def test_two_way_road_each_lane_gets_its_own_direction():
    east = lambda u: (60 + 1800 * u, 540)
    west = lambda u: (1860 - 1800 * u, 620)
    frames, n, _ = drive([east, west])
    lanes = [lane("eb", [[0, 500], [1920, 500]], [[0, 560], [1920, 560]], name="Eastbound"),
             lane("wb", [[1920, 650], [0, 650]], [[1920, 590], [0, 590]], name="Westbound")]
    out = build(idx(40), frames, lanes)
    s = {l["id"]: l["summary"] for l in out["lanes"]}
    assert s["eb"]["vehicles"] == pytest.approx(n / 2, abs=2) and s["wb"]["vehicles"] == pytest.approx(n / 2, abs=2)
    eb_ids = {m[0] for m in out["members"]["eb"]}
    wb_ids = {m[0] for m in out["members"]["wb"]}
    assert not eb_ids & wb_ids and all(t % 2 == 1 for t in eb_ids)
    assert s["eb"]["mean_kmh"] == pytest.approx(30.0) and s["eb"]["by_class"] == {"car": len(eb_ids)}
    assert out["transitions"] == []
    assert len(out["series"]["t"]) == 40 and max(out["series"]["eb"]["now"]) > 0
    assert out["lanes"][0]["name"] == "Eastbound" and out["lanes"][0]["color"] == LANE_PALETTE[0]


def test_wrong_way_vehicles_are_not_counted_in_a_lane():
    west_on_eb = lambda u: (1860 - 1800 * u, 540)          # driving against the eastbound lane
    frames, n, _ = drive([west_on_eb], seconds=20)
    out = build(idx(20), frames, [lane("eb", [[0, 500], [1920, 500]], [[0, 560], [1920, 560]])])
    assert out["lanes"][0]["summary"]["vehicles"] == 0


def test_u_turn_lane_and_diversion_transitions():
    # main lane eastbound along y=540; a U-turn lane from (1500,540) curving back west at y=640
    main = lane("main", [[0, 515], [1600, 515]], [[0, 565], [1600, 565]])
    ang = np.linspace(-np.pi / 2, np.pi / 2, 12)
    uturn = lane("uturn", [[1500 + 70 * np.cos(a), 590 + 75 * np.sin(a)] for a in ang] + [[1300, 665]],
                 [[1500 + 25 * np.cos(a), 590 + 25 * np.sin(a)] for a in ang] + [[1300, 615]])
    back = lane("back", [[1350, 665], [0, 665]], [[1350, 615], [0, 615]])

    def turner(u):                                         # straight, U-turn, then back west
        if u < 0.45:
            return 100 + 1400 * (u / 0.45), 540
        if u < 0.65:
            a = -np.pi / 2 + np.pi * (u - 0.45) / 0.2
            return 1500 + 50 * np.cos(a), 590 + 50 * np.sin(a)
        return 1500 - 1300 * (u - 0.65) / 0.35, 640
    frames, _, n = drive([turner], seconds=30)
    out = build(idx(30), frames, [main, uturn, back])
    s = {l["id"]: l["summary"]["vehicles"] for l in out["lanes"]}
    assert s["main"] >= n - 3 and s["uturn"] >= n - 3 and s["back"] >= n - 3
    tr = {(a, b): k for a, b, k in out["transitions"]}
    assert tr.get(("main", "uturn"), 0) >= n - 3 and tr.get(("uturn", "back"), 0) >= n - 3


def test_overlapping_lanes_merge():
    # two approaches merge into one road: the shared part is drawn as its own lane
    a = lane("from_north", [[900, 0], [900, 500]], [[960, 0], [960, 500]])
    b = lane("from_west", [[0, 520], [880, 520]], [[0, 580], [880, 580]])
    m = lane("merged", [[880, 500], [1920, 500]], [[880, 600], [1920, 600]])
    north = lambda u: (930, 40 + 480 * (u / 0.5)) if u < 0.5 else (930 + 900 * (u - 0.5) / 0.5, 550)
    west = lambda u: (60 + 820 * (u / 0.5), 550) if u < 0.5 else (880 + 900 * (u - 0.5) / 0.5, 560)
    frames, _, n = drive([north, west], seconds=30)
    out = build(idx(30), frames, [a, b, m])
    s = {l["id"]: l["summary"]["vehicles"] for l in out["lanes"]}
    assert s["merged"] >= n - 4 and s["from_north"] >= n / 2 - 2 and s["from_west"] >= n / 2 - 2
    tr = {(x, y): k for x, y, k in out["transitions"]}
    assert tr.get(("from_north", "merged"), 0) >= n / 2 - 2 and tr.get(("from_west", "merged"), 0) >= n / 2 - 2


def test_occupancy_of_a_queue_and_the_density_bands():
    frames = []
    for f in range(200):                                   # 10 parked buses cover the first part of the lane
        frames.append((f, [car(500 + k, 130 + 120 * k, 560, w=110, h=60, kmh=0, cls=2) for k in range(10)]))
    out = build(idx(20), frames, [lane("q", [[0, 500], [1920, 500]], [[0, 560], [1920, 560]])])
    s = out["lanes"][0]["summary"]
    # lower half of each box (110 x 30) of a 1920 x 60 lane, 10 buses: ~28 %
    assert s["mean_occ"] == pytest.approx(10 * 110 * 30 / (1920 * 60), abs=0.04)
    assert s["band_share"][2] == pytest.approx(1.0), "heavy all the time"
    assert s["vehicles"] == 10 and s["mean_kmh"] == 0


def test_lanes_in_camera_config_and_none_drawn():
    cfg = CameraCfg.model_validate({"id": "c", "source": {"uri": "x.mp4"}, "model": {"weights": "w.pt"},
                                    "lanes": [{"id": "l1", "left": [[0, 0], [10, 0]], "right": [[0, 5], [10, 5]]}]})
    assert cfg.lanes[0].id == "l1" and cfg.lanes[0].color == ""
    with pytest.raises(ValueError):
        LaneCfg(id="x", left=[[0, 0]], right=[[0, 5], [10, 5]])
    assert build(idx(5), [], [])["lanes"] == []


def test_brush_lane_keeps_its_stroke_and_width():
    cfg = CameraCfg.model_validate({"id": "c", "source": {"uri": "x.mp4"}, "model": {"weights": "w.pt"},
                                    "lanes": [{"id": "l1", "name": "Main", "left": [[0, 470], [1920, 470]],
                                               "right": [[0, 530], [1920, 530]], "centre": [[0, 500], [1920, 500]],
                                               "width_px": 60}]})
    ln = cfg.lanes[0]
    assert ln.centre == [(0, 500), (1920, 500)] or ln.centre == [[0, 500], [1920, 500]]
    assert ln.width_px == 60
    a = Lane(ln, 0)
    assert a.width == pytest.approx(60) and a.dirs[0][0] > 0.99
