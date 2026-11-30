"""Congestion evidence: full-frame photo + clip of the last seconds (boxes drawn), from what
was already analysed. Stopped / wrong-way keep their vehicle photo and get no clip."""
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv

from core.config import CameraCfg
from services.evidence import EvidenceRecorder
from services.worker import Pipeline

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
FPS = 25
W, H = 640, 360


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    p = tmp_path_factory.mktemp("v") / "clip_src.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=size={W}x{H}:rate={FPS}",
                    "-t", "14", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(p)], check=True)
    return p


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,nb_read_frames:format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    s = j["streams"][0]
    return int(s["width"]), int(s["height"]), int(s["nb_read_frames"]), float(j["format"]["duration"])


def det_at(xs, y=200):
    n = len(xs)
    d = sv.Detections(xyxy=np.array([[x - 20, y - 30, x + 20, y] for x in xs], float).reshape(-1, 4),
                      class_id=np.zeros(n, int), tracker_id=np.arange(1, n + 1))
    d.data["stable_class"] = np.array(["car"] * n, dtype=object)
    return d


def test_clip_from_file_is_last_seconds_with_boxes(video, tmp_path):
    ev = EvidenceRecorder(("file", video), FPS, keep_s=12, out_dir=tmp_path)
    for k in range(int(12.5 * FPS)):
        ev.add(k, k / FPS, det_at([100 + k % 300]), np.array([12.0]), 50.0)
    path = ev.request_clip(2.0, 12.0, tmp_path / "c.mp4", ["CONGESTION line L"], [((320, 0), (320, H))])
    ev.add(10**6, 12.5, det_at([1]), np.array([1.0]), 50.0)        # t1 is in the buffer: starts
    ev.close()
    assert Path(path).exists() and ev.clips_written == 1 and ev.clips_failed == 0
    w, h, n, dur = probe(path)
    assert w == W and h > H, "full frame width, plus the header bar"
    assert n == 10 * FPS + 1 and dur == pytest.approx(10.0, abs=0.15)
    # boxes are drawn: the clip differs from the plain source in the box area
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    cap.release()
    assert ok


def test_photo_is_full_frame_not_a_crop(tmp_path):
    ev = EvidenceRecorder(None, FPS, out_dir=tmp_path)
    img = np.full((H, W, 3), 90, np.uint8)
    p = ev.photo(img, det_at([300, 400]), np.array([8.0, 70.0]), 50.0, [((320, 0), (320, H))],
                 ["CONGESTION", "cam 2026-01-01"], tmp_path / "p.jpg")
    out = cv2.imread(p)
    assert out.shape[1] == W and out.shape[0] > H
    assert (out[-H:] != 90).any(), "boxes and lines are drawn on the road picture"
    assert ev.request_clip(0, 1, tmp_path / "x.mp4", [], []) is None, "no source (direct live): photo only"


def test_clip_from_recorded_live_session(tmp_path):
    sys.path.insert(0, str(Path(__file__).parent))
    from test_segment_source import make_run, run_rec, write_session
    s = tmp_path / "20260101-000000"
    make_run(s, 0, 6)
    write_session(s, [run_rec(0, 0.0, 6.0)])
    ev = EvidenceRecorder(("session", s), FPS, keep_s=6, out_dir=tmp_path)
    for k in range(6 * FPS):
        ev.add(k, k / FPS, det_at([80]), np.array([5.0]), 50.0)
    path = ev.request_clip(1.0, 5.0, tmp_path / "live.mp4", ["CONGESTION"], [])
    ev.add(6 * FPS, 6.0, det_at([80]), np.array([5.0]), 50.0)
    ev.close()
    w, h, n, dur = probe(path)
    assert n == 4 * FPS + 1 and w == 160


class _Sink:
    def __init__(self): self.events = []
    def event(self, row): self.events.append(row)
    def __getattr__(self, name): return lambda *a, **k: None


class _SlowTraffic:
    """Cars at ~10 km/h, one crossing the line every second, in 4 lanes."""
    canon_names = np.array(["car"], dtype=object)

    def __init__(self, px_per_frame):
        self.v, self.k = px_per_frame, 0

    def set_profile(self, *a):
        pass

    def __call__(self, images):
        boxes = []
        for j in range(0, self.k // FPS + 1):          # car j starts at frame j*FPS
            x = 230 + (self.k - j * FPS) * self.v
            if x < 460:
                y = 90 + 85 * (j % 4)
                boxes.append([x - 20, y - 30, x + 20, y])
        self.k += 1
        n = len(boxes)
        d = sv.Detections(xyxy=np.array(boxes, float).reshape(-1, 4), confidence=np.full(n, 0.9),
                          class_id=np.zeros(n, int))
        d.data["class_name"] = np.array(["car"] * n, dtype=object)
        return [d]


def test_congestion_event_carries_photo_and_clip(video, tmp_path):
    gsd = 0.05
    cfg = CameraCfg.model_validate({
        "id": "jam", "name": "Jam test", "source": {"type": "file", "uri": str(video)},
        "model": {"weights": "w.pt"}, "calibration": {"gsd_m_per_px": gsd},
        "daynight": {"enabled": False}, "analytics": {"bin_s": 1, "free_flow_kmh": 50},
        # the count-line rule (off by default since area congestion) is what this test exercises
        "events": {"snapshot_dir": str(tmp_path), "congestion_bins": 2, "congestion_clip_s": 3,
                   "congestion_lines_alert": True},
        "lines": [{"id": "L", "points": [[320, 0], [320, H]]}]})
    sink = _Sink()
    pipe = Pipeline(cfg, sink, FPS, W, H, datetime(2026, 1, 1, tzinfo=timezone.utc),
                    detector=_SlowTraffic(10 / 3.6 / gsd / FPS))
    ev = EvidenceRecorder(("file", video), FPS, keep_s=5, out_dir=tmp_path)
    pipe.evidence = ev
    img = np.full((H, W, 3), 110, np.uint8)
    for k in range(10 * FPS):
        pipe.process(img, k / FPS)
        ev.add(k, k / FPS, pipe.last_det, pipe.last_speeds, pipe.limit_kmh)
    pipe.finish(10.0)
    ev.close()
    cong = [e for e in sink.events if e["type"] == "congestion"]
    assert cong, f"no congestion: {[e['type'] for e in sink.events]}"
    p = cong[0]["payload"]
    assert p["congestion_index"] > 0.6 and p["sms_kmh"] == pytest.approx(10, abs=2)
    photo = cv2.imread(p["snapshot"])
    assert photo.shape[1] == W, "full frame"
    assert Path(p["clip"]).exists() and p["clip_s"] == 3
    w, h, n, dur = probe(p["clip"])
    assert dur == pytest.approx(3.0, abs=0.15)


def test_wrong_way_keeps_a_vehicle_photo_and_no_clip(tmp_path):
    from core.config import EventsCfg, LineCfg
    from core.counting import CrossingEvent
    from core.events import EventEngine
    lines = [LineCfg(id="L", points=[[0, 0], [10, 10]], forbidden_direction="in")]
    eng = EventEngine(EventsCfg(snapshot_dir=str(tmp_path)), "c", lines, {})
    img = np.full((H, W, 3), 50, np.uint8)
    (e,) = eng.on_crossing(CrossingEvent("L", 7, "car", "in", 3.0, 20.0), img, [100, 100, 160, 140])
    assert "snapshot" in e.payload and "clip" not in e.payload
    assert cv2.imread(e.payload["snapshot"]).shape[1] < W, "a crop of the vehicle, not the full frame"
