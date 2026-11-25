"""One zone with several kinds (e.g. a junction arm that is also a carriageway)."""
import numpy as np
import pytest
import supervision as sv
from pydantic import ValidationError

from core.config import EventsCfg, ZoneCfg
from core.counting import ODTracker, ZoneMonitor
from core.events import EventEngine

P = [[0, 0], [100, 0], [100, 100], [0, 100]]


def test_old_single_kind_still_works():
    z = ZoneCfg(id="a", polygon=P, kind="arm")
    assert z.kinds == ["arm"] and z.kind == "arm" and z.has("arm")
    assert ZoneCfg(id="g", polygon=P).kinds == ["generic"]


def test_kinds_win_and_set_the_main_kind():
    z = ZoneCfg(id="a", polygon=P, kind="generic", kinds=["carriageway", "arm", "arm", "generic"])
    assert z.kinds == ["carriageway", "arm"]          # duplicates and 'generic' dropped
    assert z.kind == "carriageway"
    assert ZoneCfg(id="a", polygon=P, kinds=[]).kinds == ["generic"]
    again = ZoneCfg(**z.model_dump())                 # save -> load round trip
    assert again.kinds == z.kinds and again.kind == z.kind


def test_carriageway_and_crossing_refused():
    with pytest.raises(ValidationError, match="carriageway and crossing"):
        ZoneCfg(id="a", polygon=P, kinds=["carriageway", "crossing"])


def _det(cls, speed_boxes):
    xyxy = np.array(speed_boxes, float)
    d = sv.Detections(xyxy=xyxy, tracker_id=np.arange(1, len(xyxy) + 1),
                      class_id=np.zeros(len(xyxy), int))
    d.data["stable_class"] = np.array(cls, dtype=object)
    return d


def _engine(tmp_path, kinds, **cfg):
    z = ZoneCfg(id="z", polygon=P, kinds=kinds)
    return EventEngine(EventsCfg(snapshot_dir=str(tmp_path), **cfg), "c", [], {z.id: set(z.kinds)}), z


def test_arm_plus_carriageway_raises_pedestrian_event(tmp_path):
    eng, z = _engine(tmp_path, ["arm", "carriageway"])
    img = np.full((120, 120, 3), 128, np.uint8)
    det = _det(["person"], [[40, 40, 50, 60]])
    mask = ZoneMonitor.from_cfg(z).update(det)
    out = eng.on_frame(img, det, 1.0, np.array([np.nan]), {"z": mask})
    assert [e.type for e in out] == ["pedestrian_on_carriageway"]


def test_arm_plus_stop_allowed_suppresses_stopped(tmp_path):
    img = np.full((120, 120, 3), 128, np.uint8)
    det = _det(["car"], [[30, 30, 60, 60]])
    for kinds, expect in ((["arm", "stop_allowed"], 0), (["arm"], 1)):
        eng, z = _engine(tmp_path, kinds, stopped_seconds=2.0, health_frozen_s=999)
        mask = ZoneMonitor.from_cfg(z).update(det)
        n = sum(e.type == "stopped" for t in range(5)
                for e in eng.on_frame(img, det, float(t), np.array([0.0]), {"z": mask}))
        assert n == expect, kinds


def test_od_counts_through_multi_kind_arms():
    a = ZoneCfg(id="north", polygon=P, kinds=["arm", "carriageway"])
    b = ZoneCfg(id="south", polygon=[[0, 200], [100, 200], [100, 300], [0, 300]], kind="arm")
    zones = [ZoneMonitor.from_cfg(z) for z in (a, b)]
    od, cfg = ODTracker(), {z.id: z for z in (a, b)}
    for box in ([40, 40, 60, 60], [40, 240, 60, 260]):
        det = _det(["car"], [box])
        masks = {zm.id: zm.update(det) for zm in zones}
        od.update(det, {zid: m for zid, m in masks.items() if cfg[zid].has("arm")})
    assert od.finalize(1, "car") == ("north", "south")
    assert od.od[("north", "south")]["car"] == 1
