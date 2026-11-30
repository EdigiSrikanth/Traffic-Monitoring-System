"""Pedestrian alerts without zones (core/events.AutoPedestrians) and the unchanged zone rule."""
import numpy as np
import supervision as sv

from core.config import EventsCfg
from core.events import AutoPedestrians, EventEngine
from core.roadmap import RoadMap, TrackHistory


def road():
    r = RoadMap(960, 540)
    for tid in range(1000, 1012):                              # traffic left-right along y 250-350
        for x in range(0, 900, 20):
            r.add(tid, (x, 250, x + 60, 350), 1.0, 0.0)
    return r


def person(tid, x, y):
    d = sv.Detections(xyxy=np.array([[x - 8, y - 40, x + 8, y]], float), tracker_id=np.array([tid]),
                      class_id=np.array([0]))
    d.data["stable_class"] = np.array(["person"], dtype=object)
    return d


def walk(tmp_path, path, tid=1, seconds=7.0, setup=None):
    """path(t) -> (x, y). Returns the events of one person walking it, sampled at 10 fps."""
    eng = EventEngine(EventsCfg(snapshot_dir=str(tmp_path)), "c", [], {})
    ped, r, h = AutoPedestrians(eng.cfg, eng), road(), TrackHistory()
    img = np.zeros((540, 960, 3), np.uint8)
    out = []
    for i in range(int(seconds * 10)):
        t = i / 10
        x, y = path(t)
        d = person(tid(t) if callable(tid) else tid, x, y)
        a = d.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        h.update(t, d.tracker_id, a, [40])
        out += ped.update(img, d, t, np.array([True]), a, r, h, np.array([False]))
    return out


def test_standing_on_the_road_alerts_once(tmp_path):
    evs = walk(tmp_path, lambda t: (400, 320), seconds=12)
    assert len(evs) == 1 and evs[0].payload["how"] == "standing on the road"
    assert evs[0].payload["source"] == "auto" and evs[0].track_id == 1
    assert evs[0].type == "pedestrian_on_carriageway"


def test_walking_along_the_traffic_alerts(tmp_path):
    evs = walk(tmp_path, lambda t: (200 + 25 * t, 320))
    assert [e.payload["how"] for e in evs] == ["walking along the road"]


def test_crossing_the_road_does_not_alert(tmp_path):
    assert walk(tmp_path, lambda t: (400, 255 + 14 * t), seconds=7) == []


def test_pavement_does_not_alert(tmp_path):
    assert walk(tmp_path, lambda t: (400, 480), seconds=10) == []


def test_new_id_at_the_same_place_is_not_a_second_alert(tmp_path):
    evs = walk(tmp_path, lambda t: (400, 320), tid=lambda t: 1 if t < 6 else 2, seconds=14)
    assert len(evs) == 1


def test_off_switch_and_zone_rule_unchanged(tmp_path):
    cfg = EventsCfg(snapshot_dir=str(tmp_path), ped_auto=False)
    eng = EventEngine(cfg, "c", [], {"z": {"carriageway"}})
    ped = AutoPedestrians(cfg, eng)
    d = person(5, 400, 320)
    a = d.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
    assert ped.update(np.zeros((540, 960, 3), np.uint8), d, 9.0, np.array([True]), a, road(),
                      TrackHistory(), np.array([False])) == []
    out = eng.on_frame(np.zeros((540, 960, 3), np.uint8), d, 1.0, np.array([np.nan]), {"z": np.array([True])})
    assert [e.type for e in out] == ["pedestrian_on_carriageway"]   # drawn zone: instant, as before
