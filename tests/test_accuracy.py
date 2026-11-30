"""Placement accuracy on the Flight map: the height above the road (direction-aware vehicle-size
check, entered take-off height remembered per place), the expected-error gate, flyover decks and keeping the layers on the road surface. No network, no model."""
import math
import shutil
import subprocess

import numpy as np
import pytest
import supervision as sv

from core import roadalign as ra
from core import selfcal
from core.groundheat import ground_sigma_m
from core.telemetry import TelemetryTransformer

W, H = 3840, 2160


def tele(n=90, fps=30.0, alt=50.0, pitch=-90.0, yaw=0.0, e0=0.0, n0=0.0, lat=17.4):
    t = np.arange(n) / fps
    return {"t": t, "focal": np.full(n, 24.0), "zoom": np.ones(n), "rel_alt": np.full(n, alt),
            "pitch": np.full(n, pitch), "yaw": np.full(n, yaw), "east": np.full(n, e0), "north": np.full(n, n0),
            "lat": np.full(n, lat), "lon": np.full(n, 78.47)}


def cuboid_box(T, c, heading, dims):
    L, Wd, Hh = dims
    d = np.array([math.sin(math.radians(heading)), math.cos(math.radians(heading))])
    q = np.array([d[1], -d[0]])
    pts = np.array([[*(c + d * a * L / 2 + q * b * Wd / 2), z] for a in (-1, 1) for b in (-1, 1) for z in (0, Hh)])
    px = T.to_image3(pts)
    return [px[:, 0].min(), px[:, 1].min(), px[:, 0].max(), px[:, 1].max()]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
@pytest.mark.parametrize("pitch", [-25.0, -40.0, -70.0])
def test_size_check_recovers_the_height_in_oblique_views(tmp_path, monkeypatch, pitch):
    """Take-off from a roof: rel_alt says 40 m, the road is 100 m below. Cars drive in every
    direction (most along the view, as on a road seen lengthwise); the check must report ~2.5
    whatever the viewing angle (the old longest-side check said up to ~2x more when oblique)."""
    monkeypatch.setattr(selfcal, "CACHE_DIR", tmp_path / "cache")
    vid = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=10", "-t", "4",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(vid)], check=True)
    assumed = TelemetryTransformer(tele(alt=40.0, pitch=pitch), 640, 360)
    true = TelemetryTransformer(tele(alt=100.0, pitch=pitch), 640, 360)
    dims = selfcal.VEHICLE_BOX_M["car"]
    px = [(x, y) for x in (140, 260, 380, 500) for y in (120, 200, 280)]
    ground = true.to_world(px)
    headings = [0, 0, 180, 10, 170, 90, 45, 0, 180, 270, 0, 135]          # mostly along the view
    calls = [0]

    def detector(imgs):
        moved = calls[0] % 2                                    # every second call: 0.4 s later
        calls[0] += 1
        boxes = [cuboid_box(true, g + moved * 1.6 * np.array([math.sin(math.radians(h)), math.cos(math.radians(h))]), h, dims)
                 for g, h in zip(ground, headings)]
        d = sv.Detections(xyxy=np.array(boxes, float), class_id=np.zeros(len(boxes), int))
        d.data["class_name"] = np.array(["car"] * len(boxes), dtype=object)
        return [d]
    r = selfcal.vehicle_size_scale(str(vid), assumed, detector, 0.0, 3.0, n_frames=4)
    assert r["ratio"] == pytest.approx(2.5, rel=0.04) and r["n"] >= 12
    assert r["median_m"]["car"] == pytest.approx(dims[0] / 2.5, rel=0.05)
    assert selfcal.vehicle_size_scale(str(vid), assumed, None) == r, "cached for the API"


def test_parked_vehicles_do_not_count(tmp_path, monkeypatch):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    monkeypatch.setattr(selfcal, "CACHE_DIR", tmp_path / "cache")
    vid = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=10", "-t", "3",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(vid)], check=True)
    T = TelemetryTransformer(tele(alt=50.0, pitch=-40), 640, 360)

    def detector(imgs):                                         # the same boxes every frame: parked
        d = sv.Detections(xyxy=np.array([[100 + 60 * k, 150, 140 + 60 * k, 180] for k in range(6)], float),
                          class_id=np.zeros(6, int))
        d.data["class_name"] = np.array(["car"] * 6, dtype=object)
        return [d]
    assert selfcal.vehicle_size_scale(str(vid), T, detector, 0.0, 2.0, n_frames=6) is None


def test_corrected_camera_and_raised_plane():
    T = TelemetryTransformer(tele(alt=80.0, pitch=-35.0), W, H)
    p = np.array([[1900.0, 1500.0], [600.0, 900.0]])
    g = T.to_world(p)
    assert np.abs(T.to_image3(np.column_stack([g, np.zeros(2)])) - p).max() < 1e-6
    raised = T.corrected({}, plane_m=6.5)
    r = raised.to_world(p)
    assert np.abs(raised.to_image3(np.column_stack([r, np.zeros(2)])) - p).max() < 1e-6
    # a point on a 6.5 m deck is nearer the drone than the street-level cast of its pixel
    assert np.all(np.hypot(*r.T) < np.hypot(*g.T))
    assert np.abs(T.to_image3(np.column_stack([r, np.full(2, 6.5)])) - p).max() < 1e-6, "same pixel"
    tilted = T.corrected({"pitch": 1.0})
    assert tilted.alpha == pytest.approx(T.alpha + math.radians(1.0)) and T.bias["pitch"] == 0.0, "a copy"


def cross_roads():
    ew = np.column_stack([np.linspace(-150, 150, 31), np.zeros(31)])
    ns = np.column_stack([np.full(31, 40.0), np.linspace(-150, 150, 31)])
    return [(ew, {"name": "Main Road", "highway": "primary"}), (ns, {"name": "Cross Street", "highway": "secondary"})]


def test_road_width_from_osm_tags():
    assert ra.road_width({"highway": "primary", "width": "14"}) == 14.0
    assert ra.road_width({"highway": "primary", "lanes": "3"}) == pytest.approx(9.9)
    assert ra.road_width({"highway": "primary"}) == 12.0
    assert ra.road_width({"highway": "primary", "oneway": "yes"}) == 7.0, "one half of a dual carriageway"
    assert ra.road_width({"highway": "residential"}) == 6.0
    assert ra.is_bridge({"bridge": "yes", "layer": "1"}) and not ra.is_bridge({"bridge": "no"})
    assert ra.deck_height({"bridge": "yes", "layer": "2"}) == 13.0


def test_corridors_snap_and_area_share():
    roads = [(np.array([[-100.0, 0.0], [100.0, 0.0]]), {"highway": "primary", "lanes": "2"})]   # 6.6 m wide
    C = ra.RoadCorridors(roads, ([-100, -50], [100, 50]))                                    # +1.5 m margins
    assert C.inside([[0, 0], [0, 4.5], [0, 6.0]]).tolist() == [True, True, False]
    en, good = C.snap([[0, 7.0], [0, 20.0], [5, 1.0]], 5.0)
    assert good.tolist() == [True, False, True]
    assert abs(en[0, 1]) <= 5.25 and en[2].tolist() == [5, 1.0], "inside stays where it is"
    sq = lambda n0: np.array([[0, n0], [5, n0], [5, n0 + 5], [0, n0 + 5]], float)
    assert C.area_share(sq(-2.5)) == 1.0 and C.area_share(sq(20)) == 0.0
    assert 0.2 < C.area_share(sq(2.0)) < 0.8


def test_level_chooser_puts_flyover_traffic_on_the_deck():
    roads = [(np.array([[-100.0, 0.0], [100.0, 0.0]]), {"highway": "primary", "lanes": "2"}),
             (np.array([[-100.0, 30.0], [100.0, 30.0]]), {"highway": "primary", "lanes": "2", "bridge": "yes", "layer": "1"})]
    b = ([-100, -50], [100, 80])
    choose = ra.level_chooser(ra.RoadCorridors(roads, b, bridges=False), ra.RoadCorridors(roads, b, bridges=True))
    path = lambda n0: np.column_stack([np.linspace(-50, 50, 20), np.full(20, n0)])
    assert choose(path(38.0), path(30.5)), "street-level cast lands off any road, deck cast on the deck"
    assert not choose(path(0.5), path(-4.0)), "a street-level car stays on the street"


def test_expected_error_gate():
    assert ground_sigma_m(80.0, 30.0) == pytest.approx(80 * math.radians(0.5) / 0.25, rel=1e-6)
    assert ground_sigma_m(80.0, 60.0) < 1.0 < 5.0 < ground_sigma_m(160.0, 25.0)


def test_takeoff_height_is_remembered_per_place(tmp_path, monkeypatch):
    from services import sites
    monkeypatch.setattr(sites, "FILE", tmp_path / "sites.json")
    assert sites.lookup(17.4, 78.47) is None
    sites.remember(17.4, 78.47, 42.0, "cam_a", "Morning flight")
    assert sites.lookup(17.4015, 78.4705)["takeoff_height_m"] == 42.0, "within 300 m"
    assert sites.lookup(17.41, 78.47) is None, "1.1 km away: another place"
    sites.remember(17.4005, 78.47, 30.0, "cam_b")
    assert sites.lookup(17.4, 78.47)["takeoff_height_m"] == 30.0 and len(sites._load()) == 1, "replaced"


def test_worker_uses_entered_and_remembered_takeoff_height(tmp_path, monkeypatch):
    from core.config import CameraCfg
    from services import sites
    from services.worker import Pipeline
    monkeypatch.setattr(sites, "FILE", tmp_path / "sites.json")
    base = {"id": "c", "source": {"uri": str(tmp_path / "none.mp4")}, "model": {"weights": "w.pt"}}
    T = Pipeline._telemetry_transformer(CameraCfg.model_validate(
        {**base, "speed": {"height_source": "takeoff", "takeoff_height_m": 40}}), tele(alt=35.0, pitch=-40), W, H)
    assert T.alt == pytest.approx(75.0) and T.report["height_source"].startswith("manual: take-off point 40")
    T = Pipeline._telemetry_transformer(CameraCfg.model_validate(
        {**base, "speed": {"height_source": "height", "height_m": 90}}), tele(alt=35.0, pitch=-40), W, H)
    assert T.alt == pytest.approx(90.0)
    sites.remember(17.4, 78.47, 25.0, "earlier")
    monkeypatch.setattr("core.selfcal.measure_height", lambda *a, **k: None)
    T = Pipeline._telemetry_transformer(CameraCfg.model_validate(base), tele(alt=35.0, pitch=-40), W, H)
    assert T.alt == pytest.approx(60.0) and "saved for this place" in T.report["height_source"]
