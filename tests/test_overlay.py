import json
from datetime import datetime, timedelta, timezone

import numpy as np
import supervision as sv

from core.config import CameraCfg
from services.overlay import F_EDGE, F_OVER, OverlayWriter, chunk_name, read_chunk


def _cfg():
    return CameraCfg.model_validate({
        "id": "t", "source": {"type": "file", "uri": "x.mp4"}, "model": {"weights": "w.pt"},
        "lines": [{"id": "L", "points": [[0, 500], [1920, 500]]}]})


def _det(n, x0=100.0):
    d = sv.Detections(xyxy=np.array([[x0 + 50 * i, 100, x0 + 50 * i + 40, 140] for i in range(n)], float),
                      class_id=np.zeros(n, int), tracker_id=np.arange(1, n + 1))
    d.data["stable_class"] = np.array(["car"] * n, dtype=object)
    return d


def test_roundtrip_chunks_and_flags(tmp_path):
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    ov = OverlayWriter(tmp_path, _cfg(), 30.0, 1920, 1080, base, limit_kmh=65.0, speed_note="n")
    assert ov.chunk_frames == 300
    for idx in range(0, 650):
        ov.add_frame(idx, _det(2), np.array([70.0, np.nan]))
    # mid-run: chunk 0 and 1 written, chunk 2 in progress
    idx = json.loads((tmp_path / "overlay" / "index.json").read_text())
    assert idx["chunks"] == [0, 1] and idx["processed_until_s"] == 20.0 and not idx["done"]
    ov.crossing({"ts": base + timedelta(seconds=3.5), "line_id": "L", "direction": "in",
                 "cls": "car", "track_id": 1, "speed_kmh": 70.04})
    ov.close()
    idx = json.loads((tmp_path / "overlay" / "index.json").read_text())
    assert idx["done"] and idx["chunks"] == [0, 1, 2]
    assert abs(idx["processed_until_s"] - 650 / 30) < 1e-3
    c1 = read_chunk(tmp_path / "overlay" / chunk_name(1))
    assert c1["f"][0][0] == 300 and c1["f"][-1][0] == 599          # frame index = chunk boundary
    tid, cls, x1, y1, x2, y2, kmh10, flags = c1["f"][0][1][0]
    assert (tid, idx["classes"][cls], x1, kmh10) == (1, "car", 100, 700) and flags & F_OVER
    assert c1["f"][0][1][1][6] == -1                                 # unknown speed
    tl = json.loads((tmp_path / "overlay" / "timeline.json").read_text())
    assert tl["crossings"] == [[3.5, "L", "in", "car", 1, 70.0]]


def test_edge_flag(tmp_path):
    ov = OverlayWriter(tmp_path, _cfg(), 25.0, 1920, 1080, datetime.now(timezone.utc), None, "")
    ov.add_frame(0, _det(1, x0=0.0), np.array([40.0]))
    ov.close()
    row = read_chunk(tmp_path / "overlay" / chunk_name(0))["f"][0][1][0]
    assert row[7] & F_EDGE and not row[7] & F_OVER
