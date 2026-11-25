"""Ingest supervisor against real local streams (ffmpeg test pattern; no camera, no GPU)."""
import os
import shutil
import socket
import subprocess
import threading
import time

import pytest

from services.ingest import Ingest, parse_pdt, parse_playlist, read_json

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@pytest.fixture(autouse=True)
def loopback_ok(monkeypatch):
    monkeypatch.setenv("ALLOW_LOOPBACK_STREAMS", "1")


def free_port(kind=socket.SOCK_STREAM):
    s = socket.socket(socket.AF_INET, kind)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def make_src(out: list[str], seconds: float, fps=25, extra_in=()):
    return subprocess.Popen(
        ["ffmpeg", "-v", "error", "-re", *extra_in, "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate={fps}",
         "-t", str(seconds), "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
         "-g", str(fps), "-pix_fmt", "yuv420p", *out],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def wait_for(cond, timeout):
    t = time.monotonic() + timeout
    while time.monotonic() < t:
        if cond():
            return True
        time.sleep(0.2)
    return False


def test_playlist_and_pdt_parsing(tmp_path):
    (tmp_path / "index.m3u8").write_text(
        "#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXTINF:2.002000,\n"
        "#EXT-X-PROGRAM-DATE-TIME:2026-11-20T15:40:12.824+0530\nseg_000000.ts\n"
        "#EXTINF:1.5,\nseg_000001.ts\n../../etc/passwd\n#EXT-X-ENDLIST\n")
    pl = parse_playlist(tmp_path / "index.m3u8")
    assert [s[0] for s in pl["segments"]] == ["seg_000000.ts", "seg_000001.ts"], "only our segment names"
    assert pl["segments"][0][1] == pytest.approx(2.002) and pl["ended"]
    from datetime import datetime, timezone
    utc = datetime(2026, 11, 20, 10, 10, 12, 824000, tzinfo=timezone.utc).timestamp()   # 15:40 IST
    assert parse_pdt("2026-11-20T15:40:12.824+0530") == pytest.approx(utc, abs=1e-3)


def test_reconnect_makes_a_new_run_with_real_gap_and_stop_ends_session(tmp_path):
    port = free_port()
    url = f"http://127.0.0.1:{port}/live.flv"

    def server():                       # 2 sessions of 5 s with a 3 s outage between
        for _ in range(2):
            make_src(["-f", "flv", "-listen", "1", url], seconds=5).wait()
            time.sleep(3)
    threading.Thread(target=server, daemon=True).start()
    time.sleep(0.5)
    ing = Ingest("t", url, tmp_path, mode="x264", fps=25, segment_s=1.0, backoff_max_s=1.0)
    th = threading.Thread(target=ing.run, daemon=True)
    th.start()
    try:
        assert wait_for(lambda: ing.session and len(ing.session["runs"]) >= 2
                        and ing.session["runs"][1]["segments"] >= 2, 40), ing.status
    finally:
        ing.stop()
        th.join(20)
    s = read_json(tmp_path / ing.session["session"] / "session.json")
    r0, r1 = s["runs"][:2]
    assert s["ended"] and s["fps"] == 25
    assert r0["ended"] and r0["duration_s"] > 3
    gap = r1["offset_s"] - (r0["offset_s"] + r0["duration_s"])
    assert gap > 1.0, "the outage keeps its real length in session time"
    assert parse_playlist(tmp_path / s["session"] / r0["dir"] / "index.m3u8")["ended"]
    assert read_json(tmp_path / "status.json")["state"] == "stopped"
    assert read_json(tmp_path / "current.json")["session"] == s["session"]


def test_stalled_source_is_killed_and_reconnected(tmp_path):
    """UDP sender stops without closing anything: only the segment watchdog can notice."""
    port = free_port(socket.SOCK_DGRAM)
    url = f"udp://127.0.0.1:{port}?fifo_size=100000&overrun_nonfatal=1"
    # long enough to get past FFmpeg's 5 s stream analysis before going silent
    sender = make_src(["-f", "mpegts", f"udp://127.0.0.1:{port}?pkt_size=1316"], seconds=10)
    ing = Ingest("t", url, tmp_path, mode="x264", fps=25, segment_s=1.0, stall_s=3.0,
                 backoff_max_s=1.0, open_s=12.0)
    th = threading.Thread(target=ing.run, daemon=True)
    th.start()
    try:
        assert wait_for(lambda: ing.status["state"] == "live", 20), ing.status
        sender.wait()
        assert wait_for(lambda: ing.status["reconnects"] >= 1, 15), ing.status
        assert "stalled" in (ing.status["last_error"] or "") or ing.status["state"] in ("waiting", "reconnecting")
    finally:
        ing.stop()
        th.join(20)
        sender.kill()


def test_unreachable_source_waits_without_creating_a_session(tmp_path):
    url = f"http://127.0.0.1:{free_port()}/none.flv"
    ing = Ingest("t", url, tmp_path, backoff_max_s=0.5)
    th = threading.Thread(target=ing.run, daemon=True)
    th.start()
    assert wait_for(lambda: ing.status["state"] == "waiting", 20)
    ing.stop()
    th.join(20)
    assert ing.session is None and read_json(tmp_path / "status.json")["state"] == "stopped"


def test_ingest_continues_an_unfinished_session(tmp_path):
    port = free_port()
    url = f"http://127.0.0.1:{port}/live.flv"
    p = make_src(["-f", "flv", "-listen", "1", url], seconds=3)
    time.sleep(0.5)
    a = Ingest("t", url, tmp_path, mode="x264", fps=25, segment_s=1.0)
    th = threading.Thread(target=a.run, daemon=True)
    th.start()
    assert wait_for(lambda: a.session and a.session["runs"], 15)
    sid = a.session["session"]
    p.wait()
    a.stop_ev.set()                                 # simulate a crash: session NOT ended
    th.join(20)
    s = read_json(tmp_path / sid / "session.json")
    s["ended"] = False
    (tmp_path / sid / "session.json").write_text(__import__("json").dumps(s))
    b = Ingest("t", url, tmp_path, mode="x264", fps=25, segment_s=1.0)
    b._open_session(25)
    assert b.session["session"] == sid and len(b.session["runs"]) == len(s["runs"])
