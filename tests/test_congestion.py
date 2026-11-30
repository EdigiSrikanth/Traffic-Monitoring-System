"""Area congestion with LOW / MEDIUM / HIGH levels (core/congestion.py) and the learned-view
helpers it relies on (core/roadmap.py)."""
import numpy as np
import pytest

from core.config import EventsCfg
from core.congestion import AreaCongestion
from core.roadmap import CameraMotion, RoadMap, TrackHistory


def queue(n=6, x0=100, y=300, size=40, gap=1.2, kmh=1.0, tid0=1):
    """n cars in a row, `gap` vehicle lengths apart (centre to centre)."""
    xs = x0 + np.arange(n) * size * (1 + gap)
    xyxy = np.column_stack([xs, np.full(n, y), xs + size, np.full(n, y + size * 0.5)])
    return dict(tids=np.arange(tid0, tid0 + n), xyxy=xyxy, classes=["car"] * n,
                speeds=np.full(n, kmh), rel=np.full(n, 0.05), counted=np.ones(n, bool))


def feed(eng, ts, q=None):
    if q is None:
        return eng.update(ts, [], np.zeros((0, 4)), [], [], [], [])
    return eng.update(ts, q["tids"], q["xyxy"], q["classes"], q["speeds"], q["rel"], q["counted"])


def run(eng, seconds, q, start=0):
    out = []
    for t in range(start, start + seconds):
        out += [(t, e) for e in feed(eng, float(t), q)]
    return out


def test_crawl_reaches_all_levels_then_clears():
    eng = AreaCongestion(EventsCfg())
    evs = run(eng, 71, queue())
    lv = [(t, e.payload["level"], e.severity) for t, e in evs if e.type == "congestion"]
    assert lv == [(3, "LOW", "info"), (15, "MEDIUM", "warning"), (60, "HIGH", "critical")]
    p = evs[-1][1].payload
    assert p["vehicles"] == 6 and p["duration_s"] == 60.0 and len(p["polygon"]) >= 3
    done = [e for t in range(71, 80) for e in feed(eng, float(t))]      # the queue is gone
    assert [e.type for e in done] == ["congestion_cleared"]
    assert done[0].payload["duration_s"] == 70.0 and done[0].payload["peak_level"] == "HIGH"


def test_short_slowdown_and_small_or_fast_groups_raise_nothing():
    eng = AreaCongestion(EventsCfg())
    assert run(eng, 2, queue()) == []                          # 2 s only
    eng = AreaCongestion(EventsCfg())
    assert run(eng, 30, queue(n=4)) == []                      # fewer than 5 vehicles
    eng = AreaCongestion(EventsCfg())
    assert run(eng, 30, queue(kmh=30)) == []                   # moving traffic
    eng = AreaCongestion(EventsCfg())
    assert run(eng, 30, queue(gap=4)) == []                    # spread out, not packed


def test_vehicles_not_counted_are_ignored():
    """stop_allowed zones and parked vehicles off the road arrive as counted=False."""
    q = queue()
    q["counted"][:] = False
    eng = AreaCongestion(EventsCfg())
    assert run(eng, 30, q) == []


def test_mostly_moving_area_is_not_a_jam():
    slow, fast = queue(n=5), queue(n=5, tid0=50, x0=110, y=310, kmh=40)   # interleaved
    q = {k: np.concatenate([slow[k], fast[k]]) if k != "classes" else slow[k] + fast[k] for k in slow}
    eng = AreaCongestion(EventsCfg())
    assert run(eng, 30, q) == []                               # 5 of 10 slow < 70 %


def test_short_gap_continues_long_gap_restarts():
    eng = AreaCongestion(EventsCfg())
    evs = run(eng, 10, queue())
    evs += [(t, e) for t in (10, 11) for e in feed(eng, float(t))]   # 2 s gap: same jam
    evs += run(eng, 10, queue(), start=12)
    ids = {e.payload["jam_id"] for _, e in evs if e.type == "congestion"}
    lv = [e.payload["level"] for _, e in evs if e.type == "congestion"]
    assert ids == {1} and lv == ["LOW", "MEDIUM"]
    evs = [(t, e) for t in range(22, 33) for e in feed(eng, float(t))]   # 10 s gap: ends
    assert [e.type for _, e in evs] == ["congestion_cleared"]
    evs = run(eng, 5, queue(), start=33)
    assert [e.payload["jam_id"] for _, e in evs] == [2]


def test_custom_thresholds_and_minimum_level():
    cfg = EventsCfg(congestion_low_s=5, congestion_medium_s=10, congestion_high_s=20,
                    congestion_min_level="MEDIUM", congestion_min_vehicles=3)
    eng = AreaCongestion(cfg)
    evs = run(eng, 25, queue(n=3))
    assert [(t, e.payload["level"]) for t, e in evs] == [(10, "MEDIUM"), (20, "HIGH")]
    with pytest.raises(ValueError):
        EventsCfg(congestion_low_s=20, congestion_medium_s=10)


def test_reset_clears_alerted_jams():
    eng = AreaCongestion(EventsCfg())
    run(eng, 5, queue())
    out = eng.reset(5.0, "camera moved")
    assert [e.type for e in out] == ["congestion_cleared"] and out[0].payload["reason"] == "camera moved"
    assert eng.jams == []


def test_queue_standing_at_the_start_counts_from_the_start():
    """Speeds are unknown for the first 2 s (still measuring); the queue was there all along."""
    q = queue()
    unknown = dict(q, speeds=np.full(6, np.nan), rel=np.full(6, np.nan))
    eng = AreaCongestion(EventsCfg())
    evs = run(eng, 2, unknown) + run(eng, 20, q, start=2)
    lv = [(t, e.payload["level"], e.payload["duration_s"]) for t, e in evs]
    assert lv[0] == (3, "LOW", 3.0), lv                      # not at t=5 (2 s late)
    assert lv[1] == (15, "MEDIUM", 15.0)


def test_queue_forming_later_starts_when_found():
    eng = AreaCongestion(EventsCfg())
    moving = queue(kmh=40)
    evs = run(eng, 10, moving) + run(eng, 5, queue(), start=10)
    assert [(t, e.payload["duration_s"]) for t, e in evs] == [(13, 3.0)]


def test_finish_closes_a_jam_with_its_real_length():
    eng = AreaCongestion(EventsCfg())
    run(eng, 40, queue())                                    # LOW, MEDIUM; still jammed at t=39
    out = eng.finish(39.5, "still jammed at the end of the video")
    assert [e.type for e in out] == ["congestion_cleared"]
    p = out[0].payload
    assert p["duration_s"] == 39.0 and p["peak_level"] == "MEDIUM"
    assert p["reason"].startswith("still jammed") and eng.jams == []


# ---- learned view ---------------------------------------------------------------------------
def test_track_history_speed_and_moved():
    h = TrackHistory()
    for i in range(30):                                        # 1 length/s for 3 s
        h.update(i / 10, [7], [(100 + i * 4, 50)], [40])
    assert h.rel_speed(7, 2.9) == pytest.approx(1.0, rel=0.05)
    assert 7 in h.moved
    h.update(0.0, [8], [(10, 10)], [40])
    h.update(3.0, [8], [(12, 10)], [40])
    assert 8 not in h.moved                                    # parked: never moved


def test_road_map_learns_from_moving_vehicles_only():
    r = RoadMap(960, 540)
    for tid in range(12):                                      # traffic along y ~ 300
        for x in range(0, 900, 20):
            r.add(tid, (x, 280, x + 40, 320), 1.0, 0.0)
    assert r.ready
    assert r.on_road([(400, 315)]).all()
    assert not r.on_road([(400, 100)]).any()                   # pavement: nobody drove there
    assert abs(r.axis_at((400, 315))) < 0.1                    # traffic runs left-right


def test_camera_motion_ignores_wobble_detects_a_real_move():
    rng = np.random.default_rng(1)
    base = (rng.random((1080, 1920 + 400)) * 255).astype(np.uint8)
    base = np.dstack([base] * 3)

    def view(dx):
        return np.ascontiguousarray(base[:, dx:dx + 1920])
    cm = CameraMotion(every=1)
    cm.update(view(0))
    assert not any(cm.update(view(5)) for _ in range(4))       # 0.3 % wobble
    assert not cm.update(view(200))                            # 10 %: first sighting
    assert cm.update(view(200))                                # confirmed
