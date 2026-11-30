"""Server-side annotated export (services/render.py)."""
import gzip
import json
import subprocess

import pytest

from services.overlay import chunk_name
from services.render import frame_plan, render


def test_frame_plan_matches_browser_export():
    # fast: same frame rate, frames skipped (export.ts: k = f0 + round(j * speed))
    ks, fps = frame_plan(0, 20, 25.0, 2)
    assert ks == list(range(0, 20, 2)) and fps == 25.0
    ks, _ = frame_plan(10, 20, 25.0, 1.5)
    assert ks == [10 + round(j * 1.5) for j in range(7)]
    # slow motion: every frame, lower output frame rate
    ks, fps = frame_plan(0, 5, 30.0, 0.5)
    assert ks == [0, 1, 2, 3, 4] and fps == 15.0


@pytest.fixture
def clip(tmp_path):
    src = tmp_path / "src.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x240:r=10", "-t", "3",
                    "-pix_fmt", "yuv420p", "-c:v", "libx264", str(src)], check=True)
    ov = tmp_path / "overlay"
    ov.mkdir()
    idx = {"version": 1, "camera_id": "t", "fps": 10.0, "width": 320, "height": 240, "chunk_frames": 10,
           "base_time": "2026-11-25T10:00:00+05:30", "limit_kmh": 50, "speed_note": "Speed: test",
           "lines": [{"id": "l1", "points": [[0, 120], [320, 120]], "in_label": "in", "out_label": "out",
                      "forbidden": None}],
           "zones": [{"id": "z", "polygon": [[10, 10], [100, 10], [100, 100]], "kind": "arm", "kinds": ["arm"]}],
           "classes": ["car", "person"], "chunks": [0, 1, 2], "start_s": 0.0, "processed_until_s": 3.0, "done": True}
    (ov / "index.json").write_text(json.dumps(idx))
    for k in range(3):
        f = [[i, [[1, 0, 50 + i, 60, 90 + i, 100, 620 if i > 15 else 300, 1 if i > 15 else 0],
                  [2, 1, 200, 150, 220, 200, -1, 0]]] for i in range(k * 10, k * 10 + 10)]
        (ov / chunk_name(k)).write_bytes(gzip.compress(json.dumps({"k": k, "f": f}).encode()))
    (ov / "timeline.json").write_text(json.dumps({
        "crossings": [[1.2, "l1", "in", "car", 1, 30.0]],
        "events": [[0.0, "daynight", None, "info", {"state": "day"}]], "vehicles": []}))
    return src, ov


def _frames(p):
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                          "-show_entries", "stream=nb_read_frames,width,height", "-of", "json", str(p)],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)["streams"][0]


def test_render_writes_mp4_and_status(clip, tmp_path):
    src, ov = clip
    out, st = tmp_path / "exp" / "a_2x.mp4", tmp_path / "exp" / "status.json"
    out.parent.mkdir()
    render(src, ov, out, st, 2.0, {"hidden": ["person"], "traces": False})
    info = _frames(out)
    assert (info["width"], info["height"]) == (320, 240)
    assert int(info["nb_read_frames"]) == 15                 # 30 frames at 2x
    s = json.loads(st.read_text())
    assert s["state"] == "done" and s["frac"] == 1.0 and s["size"] > 0
    assert not list(out.parent.glob("*.part.mp4"))


def test_render_cancel_leaves_no_file(clip, tmp_path):
    src, ov = clip
    out, st = tmp_path / "b.mp4", tmp_path / "status.json"
    with pytest.raises(InterruptedError):
        render(src, ov, out, st, 1.0, {}, stop=lambda: True)
    assert not out.exists() and not list(tmp_path.glob("*.part.mp4"))
