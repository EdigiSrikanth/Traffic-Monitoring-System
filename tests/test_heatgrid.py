"""Heatmap: where moving vehicles drove, their local speed, and how much of the time the road was
occupied, on a fine grid; three colours only (core/heatgrid.py, core/heatscale.py)."""
import json
import time

import numpy as np
import pytest

from core.heatgrid import HeatGrid, heat_fields, heat_rgba, load_arrays
from core.heatscale import GREEN, RED, YELLOW, band, band_array, make_scale, speed_bands

W, H = 1920, 1080                       # 480 cols -> 4 px cells


def straight(x0=100, x1=1800, y=500, n=60, kmh=40.0):
    xs = np.linspace(x0, x1, n)
    return np.column_stack([xs, np.full(n, float(y))]), np.arange(n) / 10.0, np.full(n, kmh)


def test_a_straight_track_paints_a_band_about_the_vehicle_width():
    g = HeatGrid(W, H)
    p, t, v = straight()
    assert g.add_track(p, t, v, np.full(len(p), 40.0), "car")
    col = g.cur["passes"][:, 240]                      # mid-road column
    rows = np.nonzero(col)[0]
    width_px = len(rows) * g.cell
    assert 0.8 * 40 * 0.7 <= width_px <= 0.8 * 40 * 1.6
    assert abs(rows.mean() * g.cell - 500) < 2 * g.cell


def test_one_track_adds_at_most_one_pass_per_cell():
    g = HeatGrid(W, H)
    t = np.arange(120) / 10.0                          # a loop that crosses itself + jitter
    ang = np.linspace(0, 4 * np.pi, 120)
    p = np.column_stack([900 + 300 * np.cos(ang), 500 + 200 * np.sin(ang)])
    g.add_track(p, t, np.full(120, 20.0), np.full(120, 40.0), "car")
    assert g.cur["passes"].max() == 1 and g.cur["speed_n"].max() == 1


def test_two_vehicles_average_their_speeds():
    g = HeatGrid(W, H)
    for kmh in (20.0, 40.0):
        p, t, v = straight(kmh=kmh)
        g.add_track(p, t, v, np.full(len(p), 40.0), "car")
    e = g.cur
    m = e["passes"] == 2
    assert m.any()
    assert np.allclose(e["speed_sum"][m] / e["speed_n"][m], 30.0, atol=0.01)


def test_a_slow_stretch_paints_a_lower_speed():
    g = HeatGrid(W, H)
    p, t, _ = straight()
    v = np.where(p[:, 0] < 900, 50.0, 5.0)             # slows into a queue halfway
    g.add_track(p, t, v, np.full(len(p), 40.0), "car")
    e = g.cur
    sp = np.where(e["speed_n"] > 0, e["speed_sum"] / np.maximum(e["speed_n"], 1), np.nan)
    assert np.nanmean(sp[:, 50:200]) > 40 and np.nanmean(sp[:, 260:440]) < 10


def test_people_and_parked_vehicles_paint_nothing():
    g = HeatGrid(W, H)
    p, t, v = straight()
    assert not g.add_track(p, t, v, np.full(len(p), 20.0), "person")
    parked = np.column_stack([np.full(60, 400.0) + np.random.default_rng(0).normal(0, 2, 60), np.full(60, 300.0)])
    assert not g.add_track(parked, t, np.zeros(60), np.full(60, 40.0), "car")
    assert not g.cur["passes"].any()


def test_new_epoch_starts_empty_and_closes_the_old_one():
    g = HeatGrid(W, H)
    p, t, v = straight()
    g.add_track(p, t, v, np.full(len(p), 40.0), "car")
    g.new_epoch(12.5)
    assert g.epochs[0]["t_end"] == 12.5 and g.epochs[1]["t_start"] == 12.5
    assert not g.cur["passes"].any() and g.epochs[0]["passes"].any()


def test_binary_round_trip():
    g = HeatGrid(W, H)
    p, t, v = straight()
    g.add_track(p, t, v, np.full(len(p), 40.0), "car")
    for k in range(50):
        g.add_frame(k * 0.2, [(500, 500)], [40], ["car"])
    head, blobs = g.snapshot()
    a = load_arrays(blobs[0], head["rows"], head["cols"])
    for name in ("passes", "speed_sum", "occ_s", "speed_n"):
        assert np.array_equal(a[name], g.cur[name]), name
    assert head["epochs"][0]["observed_s"] == pytest.approx(9.8) and head["speed"] is True


def test_performance():
    g = HeatGrid(3840, 2160)
    p, t, v = straight(100, 3700, 1000, 300)
    t0 = time.perf_counter()
    for _ in range(20):
        g.add_track(p, t, v, np.full(300, 80.0), "car")
    per_track = (time.perf_counter() - t0) / 20
    rng = np.random.default_rng(1)
    pts = rng.uniform([0, 0], [3840, 2160], (150, 2))
    t0 = time.perf_counter()
    for k in range(50):
        g.add_frame(k * 0.2, pts, np.full(150, 80.0), ["car"] * 150)
    per_frame = (time.perf_counter() - t0) / 50
    t0 = time.perf_counter()
    g.snapshot()
    snap = time.perf_counter() - t0
    assert per_track < 0.05 and per_frame < 0.02 and snap < 0.5, (per_track, per_frame, snap)


def test_three_colours_only_with_the_default_bands():
    sc = make_scale(10, 60)
    assert sc["speed_kmh"] == [10.0, 30.0] and sc["density"] == [0.15, 0.40]
    assert [band("speed", v, sc) for v in (9, 10, 29, 30)] == [RED, YELLOW, YELLOW, GREEN]
    assert [band("density", v, sc) for v in (0.1, 0.2, 0.5)] == [GREEN, YELLOW, RED]
    vals = np.random.default_rng(2).uniform(0, 120, 1000)
    assert set(band_array("speed", vals, sc).tolist()) <= {GREEN, YELLOW, RED}
    assert band("speed", float("nan"), sc) == -1
    assert speed_bands(5, 60) == [5.0, 30.0] and speed_bands(10, 60, (8, 25)) == [8.0, 25.0]


def test_occupied_time_of_standing_and_moving_vehicles():
    g = HeatGrid(W, H)
    for k in range(301):                                # 10 s at 30 fps
        t = k / 30
        g.add_frame(t, [(400, 400), (100 + 300 * t, 800)], [40, 40], ["car", "car"])
    e = g.cur
    c = g.cell
    assert e["observed_s"] == pytest.approx(10.0, abs=0.25)
    assert e["occ_s"][int(400 / c), int(400 / c)] == pytest.approx(10.0, abs=0.3)
    assert e["occ_s"][int(800 / c), int(1600 / c)] < 1.0       # a moving car: well under 1 s per cell


def test_overlapping_vehicles_are_not_counted_twice():
    g = HeatGrid(W, H)
    for k in range(301):
        g.add_frame(k / 30, [(400, 400), (404, 402)], [40, 40], ["car", "car"])
    c = g.cell
    assert g.cur["occ_s"][int(400 / c), int(400 / c)] == pytest.approx(10.0, abs=0.3)   # not 20 s


def test_occupied_time_never_exceeds_observed_time_and_gaps_add_nothing():
    g = HeatGrid(W, H)
    rng = np.random.default_rng(3)
    t = 0.0
    for k in range(400):
        t += 2.5 if k == 200 else 1 / 30                 # one 2.5 s gap
        n = rng.integers(1, 30)
        pts = np.vstack([rng.uniform([0, 0], [W, H], (n, 2)), [[500, 500], [505, 500]]])
        g.add_frame(t, pts, np.full(len(pts), 60.0), ["car"] * len(pts))
    e = g.cur
    assert (e["occ_s"] <= e["observed_s"] + 1e-4).all()
    assert e["observed_s"] < t - 2.0                     # the gap was not counted


def test_people_occupy_nothing():
    g = HeatGrid(W, H)
    for k in range(31):
        g.add_frame(k / 30, [(400, 400)], [40], ["person"])
    assert not g.cur["occ_s"].any()


# --------------------------------------------------------------------------- builder + drawing maths
def _chunks(tmp_path, frames, **kw):
    import gzip
    from services.overlay import chunk_name
    d = tmp_path / "overlay"
    d.mkdir()
    cf, chunks = 100, {}
    for f, rows in frames:
        chunks.setdefault(f // cf, []).append([f, rows])
    for k, fr in chunks.items():
        (d / chunk_name(k)).write_bytes(gzip.compress(json.dumps({"k": k, "f": fr}).encode()))
    idx = {"width": W, "height": H, "fps": 10.0, "classes": ["car", "person"], "start_s": 0.0,
           "processed_until_s": len(frames) / 10, "chunk_frames": cf, "chunks": sorted(chunks), "done": True, **kw}
    (d / "index.json").write_text(json.dumps(idx))
    return d


def _two_way(seconds=40):
    frames, cars, tid = [], [], 0
    for f in range(seconds * 10):
        if f % 10 == 0:
            tid += 2
            cars += [(tid - 1, f, 1, 520, 300), (tid, f, -1, 620, 60)]     # fast upper side, slow lower side
        rows = []
        for k, f0, d, y, kmh in cars:
            x = (-30 + (f - f0) * (kmh / 3.6 * 2) * (1 if d > 0 else 1)) if d > 0 else (W + 30 - (f - f0) * 30)
            if 45 <= x <= W - 45:
                rows.append([k, 0, int(x - 40), y - 40, int(x + 40), y, (kmh if d > 0 else 15) * 10, 0])
        if f % 50 < 30:                                   # a car standing at the kerb part of the time
            rows.append([999, 0, 300, 660, 380, 700, 0, 0])
        frames.append((f, rows))
    return frames


def test_builder_writes_header_and_epochs(tmp_path):
    from services.heatmap import build_file
    d = _chunks(tmp_path, _two_way(), view_resets=[20.0])
    head = build_file(d, complete=True, slow_kmh=10, limit_kmh=60)
    disk = json.loads((d / "heat.json").read_text())
    assert disk == json.loads(json.dumps(head)) and disk["complete"] and disk["speed"]
    assert [(e["t_start"], e["t_end"]) for e in disk["epochs"]] == [(0.0, 20.0), (20.0, None)]
    assert disk["heat_scale"]["speed_kmh"] == [10.0, 30.0] and disk["default_color_by"] == "speed"
    for e in disk["epochs"]:
        a = load_arrays((d / e["file"]).read_bytes(), disk["rows"], disk["cols"])
        assert a["passes"].any() and (a["occ_s"] <= e["observed_s"] + 1e-4).all()


def test_both_modes_paint_the_same_shape_with_different_colours(tmp_path):
    from services.heatmap import build_file
    d = _chunks(tmp_path, _two_way())
    head = build_file(d, slow_kmh=10, limit_kmh=60)
    e = head["epochs"][0]
    a = load_arrays((d / e["file"]).read_bytes(), head["rows"], head["cols"])
    rs, al_s = heat_rgba(a, e["observed_s"], "speed", head["heat_scale"], 0.85, 2)
    rd, al_d = heat_rgba(a, e["observed_s"], "density", head["heat_scale"], 0.85, 2)
    assert ((al_s > 0) == (al_d > 0)).all(), "same road shape in both modes"
    assert (rs != rd).any(), "different colours"
    v, P = heat_fields(a, e["observed_s"], "speed", 1)
    c = head["cell_px"]
    assert v[int(510 / c), 960 // int(c)] > 30 and v[int(610 / c), 960 // int(c)] < 30   # fast vs slow side
    lut = {(12, 163, 12), (250, 178, 25), (208, 59, 59), (0, 0, 0)}
    assert {tuple(x) for x in rs.reshape(-1, 3)} <= lut, "three colours only, no in-between hue"
    assert not (al_s[: int(300 / c) * 2] > 0).any(), "nothing painted where no vehicle drove"


def test_no_speed_opens_in_density(tmp_path):
    from services.heatmap import build_file
    frames = [(f, [[r[0], r[1], *r[2:6], -1, r[7]] for r in rows]) for f, rows in _two_way(20)]
    d = _chunks(tmp_path, frames)
    head = build_file(d)
    assert head["speed"] is False and head["default_color_by"] == "density"


def test_server_render_heat_is_smooth_and_follows_the_mode(tmp_path):
    from services.heatmap import build_file
    from services.render import HeatLayer
    d = _chunks(tmp_path, _two_way())
    build_file(d, slow_kmh=10, limit_kmh=60)
    lay = HeatLayer(d, W, H, style="smooth")
    img = np.full((H, W, 3), 100, np.uint8)
    sp = lay.draw(img.copy(), 5.0, "speed")
    de = lay.draw(img.copy(), 5.0, "density")
    painted = (sp != 100).any(2)
    assert painted.any() and ((de != 100).any(2) == painted).mean() > 0.995
    assert not painted[:400].any(), "nothing above the road"
    # smooth: across the road edge the alpha ramps over several pixels (no hard step)
    col = sp[:, 960].astype(int) - 100
    edge = np.abs(np.diff(col, axis=0)).max()
    assert edge < 40, edge
    assert HeatLayer(tmp_path / "none", W, H).head is None


# ---- accuracy (2026-11-27): vehicle footprint, parked vehicles, ID-switch jumps, honeycomb cells
def test_occupancy_footprint_is_the_lower_half_of_the_box():
    g = HeatGrid(W, H)
    c = g.cell
    for k in range(51):
        g.add_frame(k * 0.2, [(500, 600)], [80], ["car"], boxes=[(460, 500, 540, 600)])
    e = g.cur
    assert e["occ_s"][int(580 / c), int(500 / c)] == pytest.approx(10.0, abs=0.3)   # on the car
    assert e["occ_s"][int(520 / c), int(500 / c)] == 0                                # its upper half (roof / side)
    assert e["occ_s"][int(620 / c), int(500 / c)] == 0                                # road in front of it


def test_parked_vehicles_add_no_occupancy(tmp_path):
    from services.heatmap import build_file
    d = _chunks(tmp_path, _two_way())
    build_file(d, complete=True)
    head = json.loads((d / "heat.json").read_text())
    a = load_arrays((d / head["epochs"][0]["file"]).read_bytes(), head["rows"], head["cols"])
    c = head["cell_px"]
    assert a["occ_s"][int(690 / c), int(340 / c)] == 0            # the car standing at the kerb: not traffic
    assert a["occ_s"][int(600 / c):int(620 / c)].any()            # the moving (slow) lane


def test_an_id_switch_jump_paints_no_streak():
    g = HeatGrid(W, H)
    p = np.array([[100.0 + 10 * i, 300.0] for i in range(30)] + [[100.0 + 10 * i, 900.0] for i in range(30, 60)])
    assert g.add_track(p, np.arange(60) / 10.0, np.full(60, 30.0), np.full(60, 40.0), "car")
    c = g.cell
    assert g.cur["passes"][int(600 / c), int(400 / c)] == 0          # nothing between y=300 and y=900


def test_density_cells_honeycomb_and_squares(tmp_path):
    from core.hexgrid import build_hexes
    from services.heatmap import build_file
    d = _chunks(tmp_path, _two_way())
    head = build_file(d, complete=True)
    ep = head["epochs"][0]
    assert ep["cells"]["hexes"] and len(ep["cells"]["hexes"]) > len(ep["hex"]["hexes"])   # finer than the map
    assert all(len(h[2]) == 12 for h in ep["cells"]["hexes"])
    a = load_arrays((d / ep["file"]).read_bytes(), head["rows"], head["cols"])
    sq = build_hexes(a, ep["observed_s"], head["cell_px"], W, H, None, fallback_px=60, shape="square")
    assert sq["hexes"] and all(len(h[2]) == 8 for h in sq["hexes"])
    assert all(h[5] is None or 0 <= h[5] <= 1 for h in sq["hexes"])
