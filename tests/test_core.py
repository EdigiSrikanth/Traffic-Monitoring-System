"""Unit tests on synthetic detections (no GPU, no model)."""
from datetime import datetime, timezone
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import supervision as sv

from core.analytics import MinuteAggregator, los_from_vc, space_mean_speed
from core.annotate import in_normal
from core.calibration import ViewTransformer
from core.config import CameraCfg
from core.counting import CrossingEvent, LineCounter, ODTracker, ZoneMonitor
from core.daynight import DayNightClassifier
from core.speed import SpeedEstimator
from core.tracker import ByteTrackAdapter, ClassVoter


def dets(boxes, tids, cls=None, conf=None):
    n = len(boxes)
    d = sv.Detections(xyxy=np.asarray(boxes, float).reshape(-1, 4),
                      confidence=np.asarray(conf if conf is not None else [0.9] * n, float),
                      class_id=np.zeros(n, int),
                      tracker_id=np.asarray(tids, int) if tids is not None else None)
    names = np.asarray(cls if cls is not None else ["car"] * n, dtype=object)
    d.data["class_name"] = names
    d.data["stable_class"] = names
    return d


def box_at(x, y_bottom, w=20, h=20):
    return [x - w / 2, y_bottom - h, x + w / 2, y_bottom]


# ---------------------------------------------------------------- counting
def test_line_counts_both_directions_once():
    lc = LineCounter("l1", (0, 100), (400, 100), min_crossing_threshold=2)
    evs = []
    # track 1 moves down (+y): 'out'; track 2 moves up: 'in'
    for k in range(12):
        y1, y2 = 60 + 8 * k, 150 - 8 * k
        evs += lc.update(dets([box_at(100, y1), box_at(300, y2)], [1, 2]), ts=k / 25)
    dirs = sorted((e.track_id, e.direction) for e in evs)
    assert dirs == [(1, "out"), (2, "in")]
    assert dict(lc.totals["out"]) == {"car": 1} and dict(lc.totals["in"]) == {"car": 1}


def test_line_jitter_no_double_count():
    lc = LineCounter("l1", (0, 100), (400, 100), min_crossing_threshold=2)
    ys = [80, 85, 90, 95, 101, 99, 102, 98, 103, 110, 115, 120, 125]   # jitter around the line
    evs = []
    for k, y in enumerate(ys):
        evs += lc.update(dets([box_at(100, y)], [7]), ts=k / 25)
    assert len(evs) == 1 and evs[0].direction == "out"
    # oscillating back and forth through the line again never re-counts the same direction
    for k, y in enumerate([90, 80, 120, 130, 80, 70, 130, 140]):
        evs += lc.update(dets([box_at(100, y)], [7]), ts=1 + k / 25)
    assert sum(e.direction == "out" for e in evs) == 1


def _run(lc, ys, tid=7, x=100, t0=0.0, fps=25):
    evs = []
    for k, y in enumerate(ys):
        evs += lc.update(dets([box_at(x, y)], [tid]), ts=t0 + k / fps)
    return evs


def test_standing_on_the_line_never_counts():
    """A parked bike on the line: its anchor wobbles +-5 px across it for 5 s."""
    lc = LineCounter("l1", (0, 100), (400, 100), min_crossing_threshold=2)
    rng = np.random.default_rng(0)
    ys = 100 + np.repeat(rng.choice([-5, -3, 3, 5], 40), 3)
    assert _run(lc, ys) == []
    assert not lc.totals["in"] and not lc.totals["out"]


def test_parked_near_the_line_one_jump_onto_it_is_not_a_crossing():
    lc = LineCounter("l1", (0, 100), (400, 100), min_crossing_threshold=2)
    ys = [90] * 100 + [101] * 30            # 0.5 length before, then 1 px over it (a box jump)
    assert _run(lc, ys) == []


def test_real_crossing_counts_once_at_the_crossing_time():
    lc = LineCounter("l1", (0, 100), (400, 100), min_crossing_threshold=2)
    ys = [60 + 4 * k for k in range(25)]                      # 60 -> 156 px, 4 px per frame
    evs = _run(lc, ys)
    assert [(e.direction, e.track_id) for e in evs] == [("out", 7)]
    old = _run(LineCounter("l1", (0, 100), (400, 100), min_cross_lengths=0), ys)
    assert evs[0].ts == old[0].ts, "same moment as the zone alone reports it"


def test_crossing_then_stopping_just_past_the_line_counts():
    """Queue at a stop line: the vehicle drove up from far, crosses by 2 px and stops."""
    lc = LineCounter("l1", (0, 100), (400, 100), min_crossing_threshold=2)
    evs = _run(lc, [40 + 4 * k for k in range(16)] + [102] * 50)
    assert [e.direction for e in evs] == ["out"]


def test_track_first_seen_at_the_line_counts_after_driving_on():
    lc = LineCounter("l1", (0, 100), (400, 100), min_crossing_threshold=2)
    evs = _run(lc, [99, 99, 101, 101] + [101 + 3 * k for k in range(1, 10)])
    assert [e.direction for e in evs] == ["out"]
    assert evs[0].ts == pytest.approx(3 / 25), "time of the crossing, not of the confirmation"


def test_wobble_in_then_out_counts_neither():
    lc = LineCounter("l1", (0, 100), (400, 100), min_crossing_threshold=2)
    assert _run(lc, [95] * 10 + [104] * 5 + [96] * 5 + [103] * 5 + [97] * 10) == []


def test_min_cross_lengths_zero_is_the_old_behaviour():
    lc = LineCounter("l1", (0, 100), (400, 100), min_crossing_threshold=2, min_cross_lengths=0)
    assert [e.direction for e in _run(lc, [90] * 10 + [101] * 5)] == ["out"]


def test_wrong_way_only_for_a_real_crossing(tmp_path):
    from core.config import EventsCfg, LineCfg
    from core.events import EventEngine
    cfg = LineCfg(id="L", points=[[0, 100], [400, 100]], forbidden_direction="out")
    assert cfg.min_cross_lengths == 0.8
    eng = EventEngine(EventsCfg(snapshot_dir=str(tmp_path)), "c", [cfg], {})
    img = np.zeros((300, 500, 3), np.uint8)

    def wrong_way(ys, tid):
        lc = LineCounter.from_cfg(cfg)
        return [e for ev in _run(lc, ys, tid) for e in eng.on_crossing(ev, img, box_at(100, 120))]
    assert wrong_way([97] * 20 + [103] * 20 + [98] * 20 + [104] * 20, 1) == []     # parked on it
    out = wrong_way([40 + 4 * k for k in range(30)], 2)
    assert [(e.type, e.track_id) for e in out] == [("wrong_way", 2)]


def test_in_normal_matches_linezone():
    # start->end = +x; moving -y counts as 'in'
    assert np.allclose(in_normal((0, 100), (400, 100)), [0, -1])


def test_zone_and_od():
    za = ZoneMonitor("A", [(0, 0), (100, 0), (100, 100), (0, 100)], "arm")
    zb = ZoneMonitor("B", [(200, 0), (300, 0), (300, 100), (200, 100)], "arm")
    od = ODTracker()
    for x in (50, 120, 250):
        d = dets([box_at(x, 50)], [3])
        od.update(d, {"A": za.update(d), "B": zb.update(d)})
    assert od.finalize(3, "car") == ("A", "B")
    assert od.od[("A", "B")]["car"] == 1


# ---------------------------------------------------------------- tracking
def test_class_voter_majority_weighted():
    v = ClassVoter()
    for name, c in [("car", .9), ("auto_rickshaw", .4), ("car", .8), ("auto_rickshaw", .5)]:
        d = dets([box_at(0, 10)], [1], [name], [c])
        v.update(d)
    assert v.get(1) == "car"
    assert d.data["stable_class"][0] == "car"


def test_bytetrack_adapter_confirms_and_filters():
    cfg = SimpleNamespace(lost_track_seconds=1.0, activation_threshold=0.25,
                          high_conf_threshold=0.45, min_iou=0.1, min_consecutive_frames=2)
    t = ByteTrackAdapter(cfg, fps=25)
    seen = []
    for k in range(5):
        d = dets([box_at(50 + 3 * k, 100, 40, 40)], None)
        out = t.update(d, ts=k / 25)
        assert (out.tracker_id >= 0).all()
        seen += list(out.tracker_id)
    assert len(set(seen)) == 1 and len(seen) >= 3
    t.set_lost_seconds(2.0)
    assert t.t.maximum_time_without_update == pytest.approx(2.0)


# ---------------------------------------------------------------- calibration + speed
RECT = [(100, 100), (500, 100), (600, 400), (0, 400)]   # TL TR BR BL in pixels


def test_view_transformer_roundtrip():
    vt = ViewTransformer(RECT, (10.0, 40.0))
    w = vt.to_world(np.array(RECT, float))
    assert np.allclose(w, [[0, 0], [10, 0], [10, 40], [0, 40]], atol=1e-3)
    p = np.array([[300.0, 250.0], [123.0, 377.0]])
    assert np.abs(vt.to_image(vt.to_world(p)) - p).max() < 0.01     # < 1 cm at this scale
    assert vt.inside([[300, 250]])[0] and not vt.inside([[5, 5]])[0]


def test_view_transformer_ransac_more_points():
    vt4 = ViewTransformer(RECT, (10.0, 40.0))
    extra_px = [(300, 100), (300, 400)]
    world = [(0, 0), (10, 0), (10, 40), (0, 40)] + [tuple(p) for p in vt4.to_world(np.array(extra_px, float))]
    vt6 = ViewTransformer(RECT + extra_px, world_points=world)
    p = np.array([[250.0, 300.0]])
    assert np.allclose(vt6.to_world(p), vt4.to_world(p), atol=1e-2)


@pytest.mark.parametrize("kmh", [20.0, 50.0, 90.0])
def test_speed_estimator_constant_speed(kmh):
    vt = ViewTransformer(gsd_m_per_px=0.05)               # 5 cm per pixel, nadir
    fps = 25.0
    se = SpeedEstimator(vt, fps, window_s=1.0, min_track_s=0.5)
    px_per_frame = kmh / 3.6 / fps / 0.05
    rng = np.random.default_rng(0)
    for k in range(75):
        x = 100 + k * px_per_frame + rng.normal(0, 0.5)   # half-pixel box jitter
        d = dets([box_at(x, 500)], [1])
        s = se.update(d, k / fps, d.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
    assert s[0] == pytest.approx(kmh, rel=0.01)
    med, _ = se.finalize(1)
    assert med == pytest.approx(kmh, rel=0.03)


def test_speed_skips_outside_calibration():
    vt = ViewTransformer(RECT, (10.0, 40.0))
    se = SpeedEstimator(vt, 25)
    for k in range(30):
        d = dets([box_at(5 + k, 50)], [1])                # above the rectangle
        s = se.update(d, k / 25, d.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
    assert np.isnan(s[0])


# ---------------------------------------------------------------- day/night
def test_daynight_hysteresis_no_flicker():
    dn = DayNightClassifier(None, night_below=60, day_above=80, hold_s=30)
    img = lambda v: np.full((40, 40, 3), v, np.uint8)
    assert dn.update(img(150), 0) == ("day", True)
    flips = 0
    for t in range(1, 200):
        v = 70 + (8 if t % 2 else -8)                     # dusk noise inside the band
        flips += dn.update(img(v), t)[1]
    assert flips == 0 and dn.state == "day"
    for t in range(200, 229):
        assert dn.update(img(30), t) == ("day", False)    # hold not yet elapsed
    assert dn.update(img(30), 231) == ("night", True)


# ---------------------------------------------------------------- analytics
def test_aggregator_sms_p85_pcu_los():
    agg = MinuteAggregator("cam", {"car": 1.0, "bus": 3.7}, 60, line_capacity={"l1": 1800},
                           free_flow_kmh=50)
    speeds = [30, 40, 50, 60]
    for i, v in enumerate(speeds):
        agg.add_crossing(CrossingEvent("l1", i, "car", "in", ts=i * 2.0, speed_kmh=v))
    agg.add_crossing(CrossingEvent("l1", 9, "bus", "in", ts=10.0, speed_kmh=None))
    agg.add_occupancy("z", 4); agg.add_occupancy("z", 6)
    b = datetime(2026, 11, 17, tzinfo=timezone.utc)
    flow, lines, zones = MinuteAggregator.flush(agg, b, ["l1"], ["z"])
    car = next(r for r in flow if r["cls"] == "car")
    assert car["volume"] == 4 and car["sms_kmh"] == pytest.approx(space_mean_speed(speeds))
    assert car["sms_kmh"] == pytest.approx(4 / sum(1 / v for v in speeds))
    assert car["p85_kmh"] == pytest.approx(np.percentile(speeds, 85))
    li = next(r for r in lines if r["direction"] == "in")
    assert li["pcu"] == pytest.approx(4 + 3.7) and li["pcu_vph"] == pytest.approx(7.7 * 60)
    assert li["mean_headway_s"] == pytest.approx(2.5)
    assert li["los"] == los_from_vc(7.7 * 60 / 1800, [0.6, 0.7, 0.8, 0.9, 1.0]) == "A"
    lo = next(r for r in lines if r["direction"] == "out")
    assert lo["volume"] == 0 and lo["congestion_index"] is None
    assert zones[0]["mean_occ"] == 5.0 and zones[0]["max_occ"] == 6


def test_los_bands():
    b = [0.6, 0.7, 0.8, 0.9, 1.0]
    assert [los_from_vc(x, b) for x in (0.1, 0.65, 0.75, 0.85, 0.95, 1.2)] == list("ABCDEF")


# ---------------------------------------------------------------- config
def test_config_validation():
    base = {"id": "c", "source": {"uri": "x.mp4"}, "model": {"weights": "w.pt"}}
    cfg = CameraCfg.model_validate(base)
    assert cfg.calibration is None and cfg.model.class_map["two-wheeler"] == "motorcycle"
    with pytest.raises(ValueError):
        CameraCfg.model_validate({**base, "daynight": {"roi": "missing"}})
    with pytest.raises(ValueError):
        CameraCfg.model_validate({**base, "calibration": {"image_points": [[0, 0]] * 3,
                                                          "world_size_m": [1, 1]}})


def test_drop_riders():
    from core.detector import drop_riders
    d = dets([[100, 100, 140, 180], [105, 95, 135, 150], [300, 100, 320, 150]], None,
             ["motorcycle", "person", "person"])
    out = drop_riders(d)
    assert list(out.data["class_name"]) == ["motorcycle", "person"]   # pedestrian kept
    assert out.xyxy[1][0] == 300


def test_speed_validation_matching():
    from datetime import timedelta
    from eval.speed_validation import match, report
    t0 = datetime(2026, 11, 17, 10, tzinfo=timezone.utc)
    vehicles = [(t0 + timedelta(seconds=s), "car", kmh, i)
                for i, (s, kmh) in enumerate([(10, 41.0), (40, 59.0), (70, 19.5), (71, 33.0)])]
    passes = [(t0 + timedelta(seconds=11), 40.0, "car"), (t0 + timedelta(seconds=39), 60.0, "car"),
              (t0 + timedelta(seconds=70.2), 20.0, "car"), (t0 + timedelta(seconds=200), 30.0, "car")]
    m = match(passes, vehicles, tol_s=3)
    assert [x[3] for x in m] == [0, 1, 2, None]
    r = report(m)
    assert r["matched"] == 3 and r["unmatched"] == 1 and r["accept"]
    assert r["mape_pct"] == pytest.approx(np.mean([2.5, 100 / 60, 2.5]), abs=0.01)


# ---------------------------------------------------------------- phase 6 evaluation
def _mot(rows):
    from collections import defaultdict
    d = defaultdict(list)
    for fr, tid, x in rows:
        d[fr].append((tid, x, 0, x + 20, 20))
    return {k: np.array(v, float) for k, v in d.items()}


def test_mot_metrics_perfect_and_idswitch():
    from eval.mot_metrics import evaluate
    gt = _mot([(f, 1, 10 * f) for f in range(1, 11)] + [(f, 2, 500 + 10 * f) for f in range(1, 11)])
    perfect = evaluate(gt, gt)
    assert perfect["MOTA"] == 1.0 and perfect["IDF1"] == 1.0 and perfect["ID_switches"] == 0
    # prediction: object 1 changes id at frame 6, object 2 missed in frames 9-10, one false positive
    pred = _mot([(f, 7 if f < 6 else 8, 10 * f) for f in range(1, 11)] +
                [(f, 9, 500 + 10 * f) for f in range(1, 9)] + [(3, 99, 1000)])
    m = evaluate(gt, pred)
    assert m["ID_switches"] == 1 and m["FN"] == 2 and m["FP"] == 1
    assert m["MOTA"] == pytest.approx(1 - (2 + 1 + 1) / 20)
    # IDF1: id 1 best matched to 7 (5 frames), id 2 to 9 (8 frames) -> 2*13/(20+19)
    assert m["IDF1"] == pytest.approx(2 * 13 / 39, abs=1e-4)


def test_count_eval():
    from eval.count_eval import compare
    gt = {("l1", "in", "car"): 100, ("l1", "in", "motorcycle"): 200, ("l1", "out", "bus"): 10}
    pred = {("l1", "in", "car"): 98, ("l1", "in", "motorcycle"): 203, ("l1", "out", "bus"): 10,
            ("l1", "out", "car"): 1}
    r = compare(pred, gt)
    assert r["total_gt"] == 310 and r["total_pred"] == 312
    assert r["total_abs_error_pct"] == pytest.approx(100 * 2 / 310, abs=0.01)
    assert r["class_abs_error_pct"]["car"] == pytest.approx(1.0) and r["accept"]


# ---------------------------------------------------------------- automatic speed (telemetry / car size)
def _tele(n=90, fps=30.0, alt=50.0, pitch=-90.0, yaw=0.0, v_north=0.0):
    t = np.arange(n) / fps
    north = v_north * t
    return {"t": t, "focal": np.full(n, 24.0), "zoom": np.ones(n), "rel_alt": np.full(n, alt),
            "pitch": np.full(n, pitch), "yaw": np.full(n, yaw), "east": np.zeros(n), "north": north}


def test_telemetry_nadir_scale():
    from core.telemetry import TelemetryTransformer
    T = TelemetryTransformer(_tele(), 1920, 1080)
    w = T.to_world([[960, 540], [1960, 540]])
    gsd = 50.0 / T.f                                    # nadir: altitude / focal px
    assert np.hypot(*(w[1] - w[0])) == pytest.approx(1000 * gsd, rel=1e-6)
    assert w[0] == pytest.approx([0, 0], abs=1e-9)
    up = T.to_world([[960, 440]])[0]                    # image up = heading (north at yaw 0)
    assert up[1] > 0 and abs(up[0]) < 1e-9


def test_telemetry_oblique_roundtrip_and_horizon():
    from core.telemetry import TelemetryTransformer
    T = TelemetryTransformer(_tele(pitch=-30, yaw=54), 1920, 1080)
    px = np.array([[200.0, 1000.0], [960.0, 700.0], [1700.0, 900.0]])
    assert np.abs(T.to_image(T.to_world(px)) - px).max() < 1e-6
    assert not T.inside([[960, 0]])[0]                  # above the horizon: no ground point


def test_telemetry_compensates_drone_motion():
    from core.telemetry import TelemetryTransformer
    fps, v = 30.0, 10.0                                 # drone flies north at 10 m/s (36 km/h)
    T = TelemetryTransformer(_tele(fps=fps, v_north=v), 1920, 1080)
    se = SpeedEstimator(T, fps)
    for k in range(60):
        ts = k / fps
        T.set_time(ts)
        # a parked car: fixed on the ground, so it slides DOWN the image as the drone advances
        d = dets([box_at(960, 540 + v * ts * T.f / 50.0 + 20)], [1])
        s_parked = se.update(d, ts, d.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
    assert s_parked[0] < 1.5                            # ~0 km/h, not 36
    T2 = TelemetryTransformer(_tele(fps=fps, v_north=v), 1920, 1080)
    se2 = SpeedEstimator(T2, fps)
    for k in range(60):                                 # a car keeping pace with the drone
        T2.set_time(k / fps)
        d = dets([box_at(960, 560)], [2])
        s_follow = se2.update(d, k / fps, d.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
    assert s_follow[0] == pytest.approx(36.0, rel=0.02)


def test_vehicle_size_transformer():
    from core.telemetry import VehicleSizeTransformer
    vt = VehicleSizeTransformer(1920, 1080, min_samples=20)
    assert not vt.inside([[960, 500]])[0]
    rng = np.random.default_rng(1)
    for _ in range(30):                                  # cars 90 px long everywhere -> 0.05 m/px
        y = rng.uniform(200, 1000)
        d = dets([[900, y - 40, 990, y]], [1])
        vt.observe(d)
    assert vt.ready
    w = vt.to_world([[960, 500], [1060, 500]])
    assert np.hypot(*(w[1] - w[0])) == pytest.approx(100 * 4.5 / 90, rel=0.05)


# ---------------------------------------------------------------- measured geometry (speed R&D)
def test_camera_intrinsics_measured_and_rule():
    from core.telemetry import camera_intrinsics
    f, k1, note = camera_intrinsics("DJI Matrice 4T", 24.0, 1.0, 1920)
    assert f == pytest.approx(1362.0) and k1 == pytest.approx(0.033) and note.startswith("measured")
    f4k, _, _ = camera_intrinsics("DJI Matrice 4T", 24.0, 1.0, 3840)
    assert f4k == pytest.approx(2724.0)                       # scales with resolution
    f_rule, k1r, _ = camera_intrinsics("Some Drone", 24.0, 1.0, 1920)
    assert f_rule == pytest.approx(1331.3, abs=0.5) and k1r == 0.0   # 4:3 rule, within 2.3 % of measured


def test_dji_focal_already_includes_digital_zoom():
    """Matrice 4T medium tele at 1.16x digital zoom logs focal_len 81.2 (= 70 x 1.16)."""
    from core.telemetry import camera_intrinsics
    f, _, _ = camera_intrinsics("DJI Matrice 4T", 81.2, 1.16, 3840)
    assert f == pytest.approx(81.2 * 3840 / (43.267 * 4 / 5), rel=1e-6)      # not x 1.16 again
    f24, _, _ = camera_intrinsics("DJI Matrice 4T", 24.0, 1.0, 1920)
    assert f24 == pytest.approx(1362.0)                                       # unchanged


def test_distortion_roundtrip():
    from core.telemetry import distort_norm, undistort_norm
    xy = np.array([[0.0, 0.0], [0.5, -0.3], [0.7, 0.39]])
    assert np.abs(distort_norm(undistort_norm(xy, 0.033), 0.033) - xy).max() < 1e-6


def test_parallax_height_formula():
    """Static ground point seen from two drone positions recovers the true height."""
    from core.telemetry import TelemetryTransformer
    n, fps, true_h = 60, 30.0, 41.0
    tele = _tele(n=n, fps=fps, alt=53.0, pitch=-40, yaw=30, v_north=8.0)   # barometer says 53
    tele["east"] = np.zeros(n)
    T = TelemetryTransformer(tele, 1920, 1080)
    # project ground points with the TRUE height to get their pixels in frames 0 and 30
    T.ground_offset = 53.0 - true_h
    ground = np.array([[5.0, 60.0], [-10.0, 75.0], [20.0, 90.0]])
    T.set_time(0.0); pa = T.to_image(ground)
    T.set_time(30 / fps); pb = T.to_image(ground)
    T.ground_offset = 0.0                                   # now "forget" the truth
    T.set_time(0.0); ga, _ = T.unit_ground_offsets(pa); Da = np.array([T.e0, T.n0])
    T.set_time(30 / fps); gb, _ = T.unit_ground_offsets(pb); Db = np.array([T.e0, T.n0])
    dg, dD = gb - ga, Db - Da
    H = -(dg @ dD) / (dg ** 2).sum(1)
    assert np.allclose(H, true_h, rtol=1e-6)


def test_track_speed_straight_and_curved():
    rng = np.random.default_rng(3)
    t = np.arange(0, 3, 1 / 30)
    v = 40 / 3.6
    straight = [(ti, v * ti + rng.normal(0, 0.15), 2 + rng.normal(0, 0.15)) for ti in t]
    assert SpeedEstimator.track_speed(straight) == pytest.approx(40, rel=0.02)
    r, w = 15.0, v / 15.0                                   # quarter circle at 40 km/h
    curved = [(ti, r * np.cos(w * ti), r * np.sin(w * ti)) for ti in t]
    assert SpeedEstimator.track_speed(curved) == pytest.approx(40, rel=0.05)
    assert SpeedEstimator.track_speed(straight[:10]) is None   # too short
