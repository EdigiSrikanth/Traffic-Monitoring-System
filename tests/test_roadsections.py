"""Road density sections: one area per direction of traffic, coloured by measured occupancy."""
import base64
import gzip
import json
import math
import time

import numpy as np
import pytest

from core.roadsections import (BANDS, SectionsModel, band_of, build, level_of, window_occupancy)

W, H, FPS = 1920, 1080, 10.0
CLASSES = ["car", "person", "bus"]


def _veh(tid, x, y2, w=80, h=40, cls=0, kmh=300):
    return [tid, cls, int(x - w / 2), int(y2 - h), int(x + w / 2), int(y2), kmh, 0]


def two_way_road(seconds=60, every_s=1.0, speed=150.0, lanes_a=(500, 530), lanes_b=(590, 620)):
    """Direction A drives left -> right on the upper side, B right -> left on the lower side."""
    frames, tid, cars = [], 0, []
    for f in range(int(seconds * FPS)):
        t = f / FPS
        if f % int(every_s * FPS) == 0:
            for y in lanes_a:
                tid += 1
                cars.append((tid, t, 1, y))
            for y in lanes_b:
                tid += 1
                cars.append((tid, t, -1, y))
        rows = []
        for (k, t0, d, y) in cars:
            x = (-30 + (t - t0) * speed) if d > 0 else (W + 30 - (t - t0) * speed)
            if 45 <= x <= W - 45:
                rows.append(_veh(k, x, y))
        frames.append((f, rows))
    return frames, tid


def index(**kw):
    return {"width": W, "height": H, "fps": FPS, "classes": CLASSES, "start_s": 0.0,
            "processed_until_s": 60.0, **kw}


@pytest.fixture(scope="module")
def road():
    frames, n = two_way_road()
    return build(index(), frames, complete=True), frames, n


def _sections(data):
    return data["epochs"][0]["sections"]


def test_two_way_road_gives_one_area_per_side(road):
    data, frames, n = road
    secs = _sections(data)
    dirs = [s for s in secs if s["kind"] == "direction"]
    assert len(dirs) == 2, [(s["kind"], s["heading_deg"]) for s in secs]
    h = sorted(s["heading_deg"] for s in dirs)
    assert abs(abs(h[1] - h[0]) - 180) < 20, h
    # upper side drives right (heading ~0), lower side left (~180)
    upper = min(dirs, key=lambda s: s["badge"][1])
    lower = max(dirs, key=lambda s: s["badge"][1])
    assert abs(upper["heading_deg"]) < 20 and abs(abs(lower["heading_deg"]) - 180) < 20
    assert upper["badge"][1] < 560 < lower["badge"][1]
    # no overlap: one stretch id per label cell, and both sides' cells are disjoint by construction
    lab = np.frombuffer(base64.b64decode(data["epochs"][0]["labels"]), np.uint8)
    ids_u = {sl["id"] for sl in upper["slices"]}
    ids_l = {sl["id"] for sl in lower["slices"]}
    assert ids_u.isdisjoint(ids_l) and set(np.unique(lab)) - {0} <= ids_u | ids_l
    # every vehicle that drove through is a member of its own side only
    assert len(upper["members"]) >= 0.8 * (n / 2) and len(lower["members"]) >= 0.8 * (n / 2)
    up_ids = {m[0] for m in upper["members"]}
    lo_ids = {m[0] for m in lower["members"]}
    assert not (up_ids & lo_ids)
    assert [m[2] for m in upper["members"]] == sorted(m[2] for m in upper["members"])
    assert len(upper["slices"]) > 1, "a long road is cut into stretches"


def test_one_way_road_is_one_section():
    frames, _ = two_way_road(lanes_b=())
    secs = _sections(build(index(), frames))
    assert len([s for s in secs if s["kind"] == "direction"]) == 1


def test_parked_vehicles_and_people_never_make_road():
    frames = []
    for f in range(600):
        rows = [_veh(1, 300, 300), _veh(2, 900, 800, cls=1)]       # parked car + standing person
        rows += [_veh(10 + k, 500 + 3 * k, 200, cls=1) for k in range(3)]   # walking people
        frames.append((f, rows))
    assert _sections(build(index(), frames)) == []


def _model(data):
    return SectionsModel(data, CLASSES)


def _stretch_cover_rows(model, ep, sid, share, tid0=1000, cls=0):
    """Rows of parked cars filling about `share` of stretch `sid` (footprint = lower half)."""
    lab = ep["labels"]
    c = model.cell
    ys, xs = np.nonzero(lab == sid)
    area = len(ys) * c * c
    rows, covered = [], 0.0
    order = np.lexsort((xs, ys))
    taken = np.zeros_like(lab, bool)
    for i in order:
        if covered >= share * area:
            break
        y, x = ys[i], xs[i]
        if taken[y, x]:
            continue
        # one 1-cell footprint: box of height 2 cells, lower half = this cell
        rows.append([tid0 + len(rows), cls, x * c, (y - 1) * c, (x + 1) * c, (y + 1) * c, 0, 0])
        taken[y, x] = True
        covered += c * c
    return rows


def test_colour_comes_from_coverage_and_speed(road):
    data, _, _ = road
    m = _model(data)
    ep = m.epochs[0]
    sid = _sections(data)[0]["slices"][0]["id"]
    assert m.slow_kmh == 10.0
    #            covered  km/h  -> 0 free / 1 busy / 2 jammed
    for share, kmh10, want in ((0.05, 0, 0), (0.05, 400, 0),        # little covered: free
                               (0.12, 400, 0), (0.12, 50, 1),       # busy: yellow only when slow
                               (0.30, 400, 1), (0.30, 50, 2),       # packed: red only when slow
                               (0.30, -1, 2), (0.12, -1, 1)):       # no speed: coverage alone
        rows = [r[:6] + [kmh10, 0] for r in _stretch_cover_rows(m, ep, sid, share)]
        occ, kmh, = window_occupancy(m, ep, {0: rows}.get, 0, 10.0, 0.0)[::2]
        assert occ[sid] == pytest.approx(share, abs=0.02)
        assert (kmh[sid] == pytest.approx(kmh10 / 10)) if kmh10 >= 0 else np.isnan(kmh[sid])
        assert m.levels(occ, kmh)[sid] == want, (share, kmh10)
    assert level_of(0.3, 9.9) == 2 and level_of(0.3, 10.0) == 1 and band_of(0.3) == 2


def test_footprint_is_clipped_and_capped(road):
    data, _, _ = road
    m = _model(data)
    ep = m.epochs[0]
    c = m.cell
    lab = ep["labels"]
    # a horizontal boundary between two stretches of the upper side
    a = _sections(data)[0]["slices"][0]["id"]
    b = _sections(data)[0]["slices"][1]["id"]
    ys, xs = np.nonzero(lab == a)
    found = None
    for y, x in zip(ys, xs):
        if x + 1 < lab.shape[1] and lab[y, x + 1] == b:
            found = (y, x)
            break
    assert found, "adjacent stretches"
    y, x = found
    box = [1, 0, x * c, (y - 1) * c, (x + 2) * c, (y + 1) * c, 0, 0]   # footprint = 2 cells, one in each
    occ, *_ = m.frame_stats(ep, [box])
    assert occ[a] * ep["cells"][a] == pytest.approx(1.0) and occ[b] * ep["cells"][b] == pytest.approx(1.0)
    # the same box three times does not cover more than the cells it is on
    occ3, *_ = m.frame_stats(ep, [box, box[:], box[:]])
    assert occ3[a] == pytest.approx(occ[a])
    # a person standing there adds nothing; a hidden class adds nothing
    assert m.frame_stats(ep, [[2, 1] + box[2:]])[0][a] == 0
    assert m.frame_stats(ep, [box], hidden={0})[0][a] == 0


def test_other_side_adds_nothing(road):
    data, _, _ = road
    m = _model(data)
    ep = m.epochs[0]
    up, lo = sorted([s for s in _sections(data)], key=lambda s: s["badge"][1])[:2]
    rows = _stretch_cover_rows(m, ep, lo["slices"][0]["id"], 0.5)
    occ, now, *_ = m.frame_stats(ep, rows)
    assert all(occ[sl["id"]] == 0 for sl in up["slices"])
    assert now[_sections(data).index(lo)] == len(rows) and now[_sections(data).index(up)] == 0


def test_queue_colours_only_its_end_and_follows_time(road):
    data, _, _ = road
    m = _model(data)
    ep = m.epochs[0]
    sec = _sections(data)[0]
    first, last = sec["slices"][0]["id"], sec["slices"][-1]["id"]
    queue = _stretch_cover_rows(m, ep, last, 0.35)
    occ, *_ = m.frame_stats(ep, queue)
    assert band_of(occ[last]) == 2 and band_of(occ[first]) == 0
    # vehicles arrive, then leave: light -> moderate -> heavy -> light (Instant window)
    timeline = [[], _stretch_cover_rows(m, ep, last, 0.12), queue, []]
    frames = {i: rows for i, rows in enumerate(timeline)}
    bands = [band_of(window_occupancy(m, ep, frames.get, i, 1.0, 0.0)[0][last]) for i in range(4)]
    assert bands == [0, 1, 2, 0]
    # a 2 s window averages: frames 0..19 heavy, then empty
    fr = {i: (queue if i < 20 else []) for i in range(40)}
    avg, *_ = window_occupancy(m, ep, fr.get, 39, 10.0, 2.0)          # 21 frames, the first heavy
    assert avg[last] == pytest.approx(occ[last] / 21, rel=1e-6)
    avg, *_ = window_occupancy(m, ep, fr.get, 29, 10.0, 2.0)          # frames 9..29: 11 heavy of 21
    assert avg[last] == pytest.approx(occ[last] * 11 / 21, rel=1e-6)


def test_totals_at_time_and_class_filter(road):
    data, _, _ = road
    m = _model(data)
    ep = m.epochs[0]
    sec = _sections(data)[0]
    mem = sec["members"]
    t = mem[len(mem) // 2][2]
    tot = m.totals_at(ep, t)[0]
    assert tot == sum(1 for r in mem if r[2] <= t)
    assert m.totals_at(ep, -1)[0] == 0 and m.totals_at(ep, 1e9)[0] == len(mem)
    assert m.totals_at(ep, 1e9, hidden={0})[0] == 0          # every synthetic vehicle is a car


def test_camera_move_starts_a_new_epoch():
    frames, _ = two_way_road()
    data = build(index(view_resets=[30.0]), frames)
    eps = data["epochs"]
    assert [(e["t_start"], e["t_end"]) for e in eps] == [(0.0, 30.0), (30.0, None)]
    m = _model(data)
    assert m.epoch_at(10)["raw"]["id"] == 0 and m.epoch_at(45)["raw"]["id"] == 1
    for e in eps:
        assert all(r[2] < 30.0 for s in e["sections"] for r in s["members"]) if e["id"] == 0 else \
            all(r[2] >= 30.0 for s in e["sections"] for r in s["members"])


def test_deterministic(road):
    data, frames, _ = road
    again = build(index(), list(frames), complete=True)
    assert json.dumps(again, sort_keys=True) == json.dumps(data, sort_keys=True)


def test_junction_has_arms_and_a_centre():
    """Two roads crossing (three lanes each way) plus turning traffic through the middle."""
    frames, cars, tid = [], [], 0
    cx, cy, sp = 960, 540, 160.0
    for f in range(int(90 * FPS)):
        t = f / FPS
        if f % 10 == 0:
            for d in range(8):
                for lane in range(3 if d < 4 else 1):
                    tid += 1
                    cars.append((tid, t + lane * 0.37 + 0.13 * d, d, lane))
        rows = []
        for k, t0, d, lane in cars:
            if t < t0:
                continue
            s = (t - t0) * sp - 1100
            off = 25 + 25 * lane
            if d == 0:   x, y = cx + s, cy - off               # eastbound, upper side
            elif d == 1: x, y = cx - s, cy + off + 40          # westbound, lower side
            elif d == 2: x, y = cx + off, cy + s               # southbound, right side
            elif d == 3: x, y = cx - off, cy - s               # northbound, left side
            else:                                              # turns: diagonals across the centre
                q = (t - t0) * sp - 200
                if q > 200:
                    continue
                sx, sy = ((1, 1), (-1, -1), (1, -1), (-1, 1))[d - 4]
                x, y = cx + sx * q * 0.7, cy + sy * q * 0.7
            if 45 <= x <= W - 45 and 45 <= y <= H - 5:
                rows.append(_veh(k, x, y, 50, 40))
        frames.append((f, rows))
    secs = _sections(build(index(processed_until_s=90.0), frames))
    dirs = [s for s in secs if s["kind"] == "direction"]
    juncs = [s for s in secs if s["kind"] == "junction"]
    assert len(juncs) >= 1 and len(dirs) >= 8, [(s["kind"], s["heading_deg"], s["badge"]) for s in secs]
    # the centre belongs to a junction area
    j = juncs[0]
    assert abs(j["badge"][0] - cx) < 200 and abs(j["badge"][1] - cy) < 200
    # arms both ways on both roads
    hs = [s["heading_deg"] for s in dirs]
    for want in (0, 180, 90, -90):
        assert any(abs(((h - want + 180) % 360) - 180) < 25 for h in hs), (want, hs)


def test_performance_on_a_busy_clip():
    frames, _ = two_way_road(seconds=120, every_s=0.5)
    t0 = time.perf_counter()
    data = build(index(processed_until_s=120.0), frames)
    assert time.perf_counter() - t0 < 30
    m = _model(data)
    ep = m.epochs[0]
    t0 = time.perf_counter()
    for f, rows in frames[600:700]:
        m.frame_stats(ep, rows)
    assert (time.perf_counter() - t0) / 100 < 0.02, "occupancy per frame stays cheap"


# --------------------------------------------------------------------------- builder, worker, render, config
def _write_overlay(d, frames, **idx_kw):
    from services.overlay import chunk_name
    d.mkdir(parents=True, exist_ok=True)
    cf = 100
    chunks = {}
    for f, rows in frames:
        chunks.setdefault(f // cf, []).append([f, rows])
    for k, fr in chunks.items():
        (d / chunk_name(k)).write_bytes(gzip.compress(json.dumps({"k": k, "f": fr}).encode()))
    (d / "index.json").write_text(json.dumps(index(chunk_frames=cf, chunks=sorted(chunks), done=True, **idx_kw)))


def test_builder_writes_sections_from_overlay_files(tmp_path, road):
    from services.roadsections import build_file
    data, frames, _ = road
    ov = tmp_path / "overlay"
    _write_overlay(ov, frames)
    out = build_file(ov, complete=True)
    disk = json.loads((ov / "sections.json").read_text())
    assert disk == json.loads(json.dumps(out)) and disk["complete"] is True
    assert json.dumps(disk["epochs"], sort_keys=True) == json.dumps(data["epochs"], sort_keys=True)
    assert build_file(tmp_path / "nothing") is None


def test_worker_builder_runs_in_background_and_at_the_end(tmp_path, road):
    from core.config import PathsCfg
    from services.worker import SectionsBuilder
    _, frames, _ = road
    ov = tmp_path / "overlay"
    _write_overlay(ov, frames)
    b = SectionsBuilder(ov, PathsCfg(rebuild_s=5))
    b.tick(0.0)
    assert b.thread is None
    b.tick(6.0)                                  # first rebuild, in a thread
    assert b.thread is not None
    b.thread.join(30)
    assert json.loads((ov / "sections.json").read_text())["complete"] is False
    b.finish(complete=True)
    assert json.loads((ov / "sections.json").read_text())["complete"] is True
    off = SectionsBuilder(tmp_path / "x", PathsCfg(enabled=False))
    off.tick(100.0), off.finish(True)
    assert not (tmp_path / "x" / "sections.json").exists()
    broken = SectionsBuilder(tmp_path / "missing", PathsCfg())
    broken.finish(True)                          # no overlay: nothing written, nothing raised


def test_server_render_fills_only_the_road_areas(tmp_path, road):
    from services.render import OverlayFrames, SectionsLayer
    data, frames, _ = road
    ov = tmp_path / "overlay"
    _write_overlay(ov, frames)
    (ov / "sections.json").write_text(json.dumps(data))
    idx = json.loads((ov / "index.json").read_text())
    lay = SectionsLayer(ov, idx, OverlayFrames(ov, idx), set(), {"badge": "both", "window": 0, "opacity": 0.3},
                        fill=True)
    img = np.full((H, W, 3), 90, np.uint8)
    lay.update(300, 30.0)
    out = lay.fill(img.copy())
    changed = (out != 90).any(2)
    inside = np.zeros((H, W), np.uint8)
    import cv2
    for s in data["epochs"][0]["sections"]:
        for sl in s["slices"]:
            for p in sl["polygons"]:
                cv2.fillPoly(inside, [np.asarray(p, np.float64).round().astype(np.int32)], 1)
    assert changed.any() and not (changed & (cv2.dilate(inside, np.ones((3, 3), np.uint8)) == 0)).any()
    # the wash is see-through: the road picture is still there under it
    assert out[changed].max() < 200
    # no sections file: nothing drawn
    (ov / "sections.json").unlink()
    none = SectionsLayer(ov, idx, OverlayFrames(ov, idx), set(), {}, fill=True)
    none.update(300, 30.0)
    assert (none.fill(img.copy()) == img).all()


def test_paths_config_defaults_and_validation():
    from core.config import CameraCfg, PathsCfg
    cfg = CameraCfg.model_validate({"id": "c", "source": {"uri": "x.mp4"}, "model": {"weights": "w.pt"}})
    assert cfg.paths.enabled and cfg.paths.bands == (0.08, 0.20)
    with pytest.raises(ValueError):
        PathsCfg(bands=(0.3, 0.1))


def test_a_moving_camera_gives_empty_epochs_that_still_load():
    frames, _ = two_way_road(seconds=20)
    data = build(index(view_resets=[1.0, 2.0, 3.0]), frames)
    assert data["epochs"][1]["sections"] == [] and data["epochs"][1]["labels"] == ""
    m = _model(data)
    ep = m.epoch_at(1.5)
    occ, now, *_ = m.frame_stats(ep, frames[15][1])
    assert len(now) == 0 and not occ.any()



def test_each_direction_has_a_flow_line_downstream(road):
    from core.roadsections import place_badge, point_on_line
    data, _, _ = road
    for s in _sections(data):
        f = np.asarray(s["flow"])
        assert len(f) >= 3
        d = f[-1] - f[0]
        h = math.radians(s["heading_deg"])
        assert d[0] * math.cos(h) + d[1] * math.sin(h) > 0.8 * np.hypot(*d), "drawn upstream -> downstream"
        assert abs(f[:, 1].mean() - s["badge"][1]) < 40, "along the middle of its side"
    line = [[0, 0], [100, 0]]
    assert point_on_line(line, 0.5)[:2] == (50.0, 0.0)
    placed = []
    a = place_badge(line, 20, 10, placed)
    b = place_badge(line, 20, 10, placed)
    assert a == (40.0, -5.0) and b == (10.0, -5.0), "the second badge moves to the first free spot (20 %)"
