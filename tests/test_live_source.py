"""LiveSource against real local streams made by ffmpeg (no camera, no GPU).

HTTP-FLV server that goes away and comes back -> reconnect = new epoch, ts keeps increasing.
UDP MPEG-TS whose sender restarts -> PTS reset without a reconnect = new epoch.
Skipped when ffmpeg is not installed.
"""
import shutil
import socket
import subprocess
import threading
import time

import numpy as np
import pytest

from core.source import LiveSource

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def free_port(kind=socket.SOCK_STREAM) -> int:
    s = socket.socket(socket.AF_INET, kind)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def ffmpeg_testsrc(out_args: list[str], seconds: float, size="320x180", fps=25) -> subprocess.Popen:
    cmd = ["ffmpeg", "-v", "error", "-re", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate={fps}",
           "-t", str(seconds), "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
           "-g", str(fps), "-pix_fmt", "yuv420p", *out_args]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def collect(src: LiveSource, until, timeout_s: float):
    frames, t_end = [], time.monotonic() + timeout_s
    for fr in src:
        frames.append((fr.index, fr.ts, fr.epoch))
        if until(frames) or time.monotonic() > t_end:
            break
    return frames


def test_http_flv_metadata_and_reconnect():
    port = free_port()
    url = f"http://127.0.0.1:{port}/live.flv"
    stop = threading.Event()

    def server():   # one client per ffmpeg; serve two "sessions" with a 2 s outage between
        for _ in range(2):
            if stop.is_set():
                return
            p = ffmpeg_testsrc(["-f", "flv", "-listen", "1", url], seconds=3)
            p.wait()
            time.sleep(2.0)

    th = threading.Thread(target=server, daemon=True)
    th.start()
    time.sleep(0.5)
    src = LiveSource(url, open_timeout_s=15, read_timeout_s=3)
    try:
        assert (src.width, src.height) == (320, 180), "size must be known before the pipeline is built"
        assert src.fps == pytest.approx(25, abs=0.5)
        frames = collect(src, lambda f: f[-1][2] >= 1 and len([x for x in f if x[2] >= 1]) > 10,
                         timeout_s=25)
    finally:
        stop.set()
        src.close()
    ts = np.array([f[1] for f in frames])
    idx = np.array([f[0] for f in frames])
    epochs = np.array([f[2] for f in frames])
    assert epochs.max() >= 1, f"reconnect not seen: {src.stats()}"
    assert np.all(np.diff(ts) > 0), "ts must be strictly increasing across the reconnect"
    assert np.all(np.diff(idx) > 0)
    k = int(np.argmax(epochs >= 1))
    assert ts[k] - ts[k - 1] > 1.0, "the outage must show up as real elapsed time"
    assert src.reconnects >= 1


def test_udp_sender_restart_is_a_discontinuity():
    port = free_port(socket.SOCK_DGRAM)
    url = f"udp://127.0.0.1:{port}?fifo_size=100000&overrun_nonfatal=1"
    out = ["-f", "mpegts", f"udp://127.0.0.1:{port}?pkt_size=1316"]
    p1 = ffmpeg_testsrc(out, seconds=4)
    try:
        src = LiveSource(url, open_timeout_s=15, read_timeout_s=5)
        try:
            # second sender with a fresh PTS clock, before the read timeout -> no reconnect
            def second():
                p1.wait()
                time.sleep(0.3)
                ffmpeg_testsrc(out, seconds=3).wait()
            threading.Thread(target=second, daemon=True).start()
            frames = collect(src, lambda f: len([x for x in f if x[2] >= 1]) > 10, timeout_s=20)
        finally:
            src.close()
    finally:
        p1.kill()
    ts = np.array([f[1] for f in frames])
    epochs = np.array([f[2] for f in frames])
    assert epochs.max() >= 1, f"PTS restart not detected: {src.stats()}"
    assert np.all(np.diff(ts) > 0)


def test_close_ends_iteration_while_stream_is_down():
    """A Stop must take effect during an outage (the worker closes the source on SIGTERM)."""
    port = free_port()
    url = f"http://127.0.0.1:{port}/live.flv"
    p = ffmpeg_testsrc(["-f", "flv", "-listen", "1", url], seconds=2)
    time.sleep(0.5)
    src = LiveSource(url, open_timeout_s=15, read_timeout_s=3)
    p.wait()                                       # stream gone; source is reconnecting
    done = threading.Event()

    def consume():
        for _ in src:
            pass
        done.set()
    threading.Thread(target=consume, daemon=True).start()
    time.sleep(1.5)
    assert not done.is_set()
    t0 = time.monotonic()
    src.close()
    assert done.wait(3.0), "iteration must end promptly after close()"
    assert time.monotonic() - t0 < 3.0


def test_open_timeout_raises_with_reason():
    port = free_port()
    with pytest.raises(IOError, match="no video"):
        LiveSource(f"http://127.0.0.1:{port}/none.flv", open_timeout_s=2, read_timeout_s=1)


@pytest.mark.parametrize("buffer_mb,expect_drops", [(512.0, False), (0.5, True)])
def test_bursts_are_buffered_and_overload_drops_oldest(buffer_mb, expect_drops):
    """A consumer that starts 1.5 s late gets the whole burst when the buffer fits it; with a
    tiny buffer the oldest frames are dropped and ts stays strictly increasing."""
    port = free_port()
    url = f"http://127.0.0.1:{port}/live.flv"
    p = ffmpeg_testsrc(["-f", "flv", "-listen", "1", url], seconds=4)
    time.sleep(0.5)
    src = LiveSource(url, open_timeout_s=15, read_timeout_s=3, buffer_mb=buffer_mb)
    try:
        time.sleep(1.5)                            # GPU busy: frames pile up
        threading.Timer(5.0, src.close).start()
        ts = [fr.ts for fr in src]
    finally:
        src.close()
        p.kill()
    st = src.stats()
    assert np.all(np.diff(ts) > 0)
    if expect_drops:
        assert st["drops"] > 0 and len(ts) + st["drops"] == st["decoded"]
    else:
        assert st["drops"] == 0 and len(ts) == st["decoded"] >= 50   # > the 1.5 s backlog
