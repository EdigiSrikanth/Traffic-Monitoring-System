"""Discontinuity handling, one lost-track clock and no double counts, on the real Pipeline
with a fake detector (no GPU, no model)."""
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest
import supervision as sv

from core.config import CameraCfg
from core.speed import SpeedEstimator
from core.calibration import ViewTransformer
from core.tracker import ByteTrackAdapter
from services.sink import Sink
from services.worker import Pipeline

FPS = 25.0
GSD = 0.05                      # m per pixel
H = 1080


class ListSink(Sink):
    def __init__(self):
        self.crossings, self.vehicles, self.events = [], [], []

    def crossing(self, row): self.crossings.append(row)
    def vehicle(self, row): self.vehicles.append(row)
    def event(self, row): self.events.append(row)
    def bins(self, *a): pass
    def live(self, msg): pass
    def camera(self, cfg): pass
    def close(self): pass


class FakeDetector:
    """Returns whatever the test put in `self.next` (list of (x_center, y_bottom))."""
    canon_names = np.array(["car"], dtype=object)

    def __init__(self):
        self.next: list[tuple[float, float]] = []

    def set_profile(self, *a):
        pass

    def __call__(self, images):
        n = len(self.next)
        xyxy = np.array([[x - 40, y - 40, x + 40, y] for x, y in self.next], float).reshape(-1, 4)
        d = sv.Detections(xyxy=xyxy, confidence=np.full(n, 0.9), class_id=np.zeros(n, int))
        d.data["class_name"] = np.array(["car"] * n, dtype=object)
        return [d]


def make_pipe(tmp_path, lines=True):
    cfg = CameraCfg.model_validate({
        "id": "t", "source": {"type": "rtsp", "uri": "rtsp://x"}, "model": {"weights": "w.pt"},
        "calibration": {"gsd_m_per_px": GSD},
        "daynight": {"enabled": False},
        "events": {"snapshot_dir": str(tmp_path)},
        "lines": [{"id": "L", "points": [[1000, 0], [1000, H]]}] if lines else [],
    })
    sink, fd = ListSink(), FakeDetector()
    p = Pipeline(cfg, sink, FPS, 1920, H, datetime(2026, 1, 1, tzinfo=timezone.utc), detector=fd)
    return p, sink, fd


IMG = np.full((H, 1920, 3), 128, np.uint8)


def drive(p, fd, xs_by_frame, t0=0.0, epoch_of=None):
    """Feed frames; xs_by_frame: list of lists of (x, y). Returns last ts."""
    ts = t0
    for k, objs in enumerate(xs_by_frame):
        ts = t0 + k / FPS
        fd.next = objs
        p.process(IMG, ts)
    return ts


def test_bytetrack_ids_unique_across_reset_and_active_ids():
    cfg = SimpleNamespace(lost_track_seconds=1.0, activation_threshold=0.25,
                          high_conf_threshold=0.45, min_iou=0.1, min_consecutive_frames=2)
    t = ByteTrackAdapter(cfg, fps=FPS)
    box = lambda x: [x - 20, 80, x + 20, 120]
    ids_a = set()
    for k in range(6):
        d = sv.Detections(xyxy=np.array([box(100 + 3 * k)], float), confidence=np.array([0.9]),
                          class_id=np.zeros(1, int))
        ids_a |= set(t.update(d, ts=k / FPS).tracker_id.tolist())
    assert ids_a and ids_a <= t.active_ids()
    t.reset()
    ids_b = set()
    for k in range(6):
        d = sv.Detections(xyxy=np.array([box(100 + 3 * k)], float), confidence=np.array([0.9]),
                          class_id=np.zeros(1, int))
        ids_b |= set(t.update(d, ts=10 + k / FPS).tracker_id.tolist())
    assert ids_b and not (ids_a & ids_b), "IDs must not be reused after a reset"
    # a track that disappears leaves the active set once the tracker's budget is over
    empty = sv.Detections.empty()
    for k in range(40):
        t.update(empty, ts=11 + k / FPS)
    assert not (ids_b & t.active_ids())


def test_track_finalised_when_tracker_drops_it_and_counted_once(tmp_path):
    p, sink, fd = make_pipe(tmp_path)
    v = 36 / 3.6 / GSD / FPS                     # 36 km/h in px per frame
    frames = [[(800 + k * v, 600)] for k in range(60)]      # crosses x=1000 at k~25
    ts = drive(p, fd, frames)
    assert len(sink.crossings) == 1
    drive(p, fd, [[] for _ in range(100)], t0=ts + 1 / FPS)  # 4 s empty
    assert len(sink.vehicles) == 1
    assert sink.vehicles[0]["median_kmh"] == pytest.approx(36, rel=0.03)
    assert not p.tracks


def test_discontinuity_finalises_resets_and_never_spans_the_gap(tmp_path):
    p, sink, fd = make_pipe(tmp_path)
    v = 36 / 3.6 / GSD / FPS
    # vehicle drives 40 frames (not yet at the line), then the stream breaks for 10 s
    ts = drive(p, fd, [[(400 + k * v, 600)] for k in range(40)])
    assert len(sink.crossings) == 0 and len(p.tracks) == 1
    old_ids = set(p.tracks)
    t_new = ts + 10.0
    p.on_discontinuity(ts, t_new, epoch=1)
    # recorded before the break, with the speed measured before the break
    assert len(sink.vehicles) == 1
    assert sink.vehicles[0]["median_kmh"] == pytest.approx(36, rel=0.05)
    assert [e["type"] for e in sink.events] == ["stream_gap"]
    assert not p.tracks and not p.speed.track and not p.voter.votes
    assert all(not lc.seen and not lc.zone.crossing_state_history for lc in p.lines)
    # after the gap the car is somewhere else (stood still, or moved far): same pixel area
    # as before -> must NOT produce a crossing or a speed from pre-gap positions
    drive(p, fd, [[(1300 + k * v, 600)] for k in range(40)], t0=t_new)
    assert len(sink.crossings) == 0, "a jump across the line during a gap is not a crossing"
    assert not (set(p.tracks) & old_ids), "new tracks get new IDs"
    drive(p, fd, [[] for _ in range(100)], t0=t_new + 2)
    speeds = [r["median_kmh"] for r in sink.vehicles]
    assert len(speeds) == 2 and all(s == pytest.approx(36, rel=0.05) for s in speeds)


def test_speed_gap_split_uses_longest_segment():
    se = SpeedEstimator(ViewTransformer(gsd_m_per_px=GSD), FPS, max_gap_s=2.0)

    def det_at(x):
        d = sv.Detections(xyxy=np.array([[x - 10, 480, x + 10, 500]], float),
                          class_id=np.zeros(1, int), tracker_id=np.array([7]))
        return d
    v = 36 / 3.6 / GSD / FPS
    for k in range(50):                                    # 2 s at 36 km/h
        d = det_at(100 + k * v)
        se.update(d, k / FPS, d.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
    # 10 s hole, then the same ID 3 m further on: a fit across it would give ~1 km/h
    for k in range(20):
        d = det_at(100 + 50 * v + 60 + k * 0.0)            # standing still after the gap
        se.update(d, 12 + k / FPS, d.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
    assert se.gap_splits == 1
    med, _ = se.finalize(7)
    assert med == pytest.approx(36, rel=0.05)


def test_speed_no_split_without_max_gap_keeps_old_behaviour():
    se = SpeedEstimator(ViewTransformer(gsd_m_per_px=GSD), FPS)
    d = sv.Detections(xyxy=np.array([[0, 480, 20, 500]], float), class_id=np.zeros(1, int),
                      tracker_id=np.array([1]))
    a = d.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
    se.update(d, 0.0, a)
    se.update(d, 30.0, a)
    assert se.gap_splits == 0


def test_resurrected_id_is_not_counted_again(tmp_path):
    p, sink, fd = make_pipe(tmp_path)
    v = 36 / 3.6 / GSD / FPS
    ts = drive(p, fd, [[(800 + k * v, 600)] for k in range(60)])
    drive(p, fd, [[] for _ in range(100)], t0=ts + 1 / FPS)
    (tid,) = [r["track_id"] for r in sink.vehicles]
    assert tid in p.finalized
    # simulate a tracker that hands the finished ID out again
    real = p.tracker.update

    def fake_update(det, ts, frame=None):
        out = real(det, ts, frame)
        if len(out):
            out.tracker_id = np.full(len(out), tid)
        return out
    p.tracker.update = fake_update
    t1 = ts + 5
    drive(p, fd, [[(800 + k * v, 600)] for k in range(60)], t0=t1)
    assert len(sink.crossings) == 1, "a finished ID must never be counted twice"
    assert p.n_resurrected > 0


def test_sweep_bounds_per_track_state(tmp_path):
    p, sink, fd = make_pipe(tmp_path)
    for tid in range(1000, 1500):                          # leftovers of IDs that never finished
        p.speed.world[tid] = np.zeros(2)
        p.voter.votes[tid]["car"] += 1
        p.lines[0].zone.crossing_state_history[tid].append(True)
        p.od.first[tid] = "a"
    p._sweep()
    assert not p.speed.world and not p.voter.votes
    assert not p.lines[0].zone.crossing_state_history and not p.od.first


def _frozen_events(frames, fps=25.0, frozen_s=1.0, tmp_path=None):
    from core.config import EventsCfg
    from core.events import EventEngine
    eng = EventEngine(EventsCfg(health_frozen_s=frozen_s, snapshot_dir=str(tmp_path)), "t", [], {})
    out = []
    for k, img in enumerate(frames):
        out += [e for e in eng._health(img, k / fps) if e.type == "health"]
    return out


def test_static_dark_scene_is_not_frozen(tmp_path):
    rng = np.random.default_rng(1)
    base = np.full((360, 640, 3), 25, np.uint8)               # night, almost no noise left
    frames = [np.clip(base + rng.normal(0, 1.5, base.shape), 0, 255).astype(np.uint8)
              for _ in range(60)]
    assert _frozen_events(frames, tmp_path=tmp_path) == []


def test_repeating_frames_are_frozen_day_and_night(tmp_path):
    for level in (25, 140):
        img = np.full((360, 640, 3), level, np.uint8)
        img[100:200, 100:300] = 255 - level
        assert len(_frozen_events([img] * 60, tmp_path=tmp_path)) == 1, level


def test_threshold_band_bright_unchanged_dark_relaxed(tmp_path):
    """Mean thumbnail change 0.1 (between the dark 0.02 and the daylight 0.3 limits): frozen in
    daylight exactly as before; not frozen in a dark scene."""
    for level, expect in ((140, 1), (25, 0)):
        a = np.full((36, 64, 3), level, np.uint8)            # thumbnail size: no resampling
        b = a.copy()
        b.reshape(-1, 3)[: int(0.1 * 36 * 64)] += 1           # 10 % of pixels +1 -> mean diff 0.1
        frames = [a if k % 2 else b for k in range(60)]
        assert len(_frozen_events(frames, tmp_path=tmp_path)) == expect, level
