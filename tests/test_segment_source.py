"""SegmentSource on synthetic recorded sessions (ffmpeg writes the HLS runs directly)."""
import json
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from core.source import SegmentSource

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
FPS = 25


def make_run(sdir: Path, n: int, seconds: float, endlist=True):
    rdir = sdir / f"run_{n:03d}"
    rdir.mkdir(parents=True)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=size=160x90:rate={FPS}",
                    "-t", str(seconds), "-c:v", "libx264", "-preset", "ultrafast", "-g", str(FPS),
                    "-pix_fmt", "yuv420p", "-f", "hls", "-hls_time", "1", "-hls_list_size", "0",
                    "-hls_playlist_type", "event", "-hls_segment_filename", str(rdir / "seg_%06d.ts"),
                    str(rdir / "index.m3u8")], check=True)
    if not endlist:                       # a run still being recorded
        txt = (rdir / "index.m3u8").read_text().replace("#EXT-X-ENDLIST\n", "")
        (rdir / "index.m3u8").write_text(txt)
    return rdir


def write_session(sdir: Path, runs: list[dict], ended=True):
    (sdir / "session.json").write_text(json.dumps({
        "session": sdir.name, "fps": FPS, "segment_s": 1.0, "runs": runs, "ended": ended}))


def run_rec(n, offset, seconds, ended=True):
    return {"n": n, "dir": f"run_{n:03d}", "wall_start": 1000.0 + offset, "offset_s": offset,
            "segments": int(seconds), "duration_s": seconds, "ended": ended}


@pytest.fixture
def two_runs(tmp_path):
    s = tmp_path / "20260101-000000"
    make_run(s, 0, 3)
    make_run(s, 1, 2)
    write_session(s, [run_rec(0, 0.0, 3.0), run_rec(1, 10.0, 2.0)])
    return s


def frames_of(src, limit=10_000):
    out = []
    for fr in src:
        out.append((fr.index, fr.ts, fr.epoch, fr.image.shape))
        if len(out) >= limit:
            break
    return out


def test_reads_all_frames_with_session_time_and_epoch_per_run(two_runs):
    src = SegmentSource(two_runs, open_timeout_s=5)
    assert (src.width, src.height, src.fps) == (160, 90, FPS)
    fr = frames_of(src)
    assert len(fr) == 5 * FPS, "every frame of both runs, nothing dropped"
    ts = np.array([f[1] for f in fr])
    assert np.all(np.diff(ts) > 0)
    k = 3 * FPS
    assert ts[0] == pytest.approx(0.0) and ts[k] == pytest.approx(10.0), "run 1 starts at its offset"
    assert np.allclose(np.diff(ts[:k]), 1 / FPS, atol=1e-3)
    assert [f[2] for f in fr[:k]] == [0] * k and all(f[2] == 1 for f in fr[k:]), "new run = new epoch"
    assert [f[0] for f in fr] == [int(round(t * FPS)) for t in ts], "overlay index = round(ts*fps)"
    assert src.reconnects == 1


def test_resume_skips_what_was_already_processed(two_runs):
    src = SegmentSource(two_runs, open_timeout_s=5, resume_from_s=2.0)
    fr = frames_of(src)
    assert fr[0][1] == pytest.approx(2.0, abs=1e-3), "the frame AT the resume point is kept"
    assert fr[0][0] == 2 * FPS
    assert len(fr) == 5 * FPS - 2 * FPS


def test_follows_a_growing_session_then_ends(tmp_path):
    s = tmp_path / "20260101-000001"
    make_run(s, 0, 2, endlist=False)
    write_session(s, [run_rec(0, 0.0, 2.0, ended=False)], ended=False)
    src = SegmentSource(s, open_timeout_s=5, poll_s=0.05)
    got, idle = [], 0

    def later():                          # the ingest reconnects and the session ends
        time.sleep(1.5)
        make_run(s, 1, 1)
        write_session(s, [run_rec(0, 0.0, 2.0), run_rec(1, 5.0, 1.0)], ended=True)
    threading.Thread(target=later, daemon=True).start()
    t0 = time.monotonic()
    for fr in src.iter_with_idle(idle_s=0.2):
        if fr is None:
            idle += 1
            assert src.waiting
        else:
            got.append(fr.ts)
        assert time.monotonic() - t0 < 20
    assert idle >= 1, "waits (yields None) while no new segment exists"
    assert len(got) == 3 * FPS and got[-1] == pytest.approx(5.0 + (FPS - 1) / FPS, abs=1e-3)


def test_damaged_segment_is_skipped_not_fatal(two_runs):
    (two_runs / "run_000" / "seg_000001.ts").write_bytes(b"\x00" * 1000)
    fr = frames_of(SegmentSource(two_runs, open_timeout_s=5))
    assert len(fr) == 4 * FPS


def test_open_timeout(tmp_path):
    with pytest.raises(IOError, match="no video"):
        SegmentSource(tmp_path, open_timeout_s=0.5)
