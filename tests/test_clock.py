"""StreamClock: live PTS -> strictly increasing ts with discontinuity epochs (no GPU, no network)."""
import numpy as np
import pytest

from core.source import StreamClock, _open_options, mask_url

FPS = 25.0
DT = 1 / FPS


def feed(clock, pts_list, wall0=100.0, wall_step=DT):
    out = []
    for i, p in enumerate(pts_list):
        out.append(clock.update(p, wall0 + i * wall_step))
    return out


def test_normal_stream_follows_pts():
    c = StreamClock(gap_s=1.0, fps=FPS)
    res = feed(c, [5.0 + i * DT for i in range(50)])
    ts = [t for t, _ in res]
    assert ts[0] == 0.0
    assert np.allclose(np.diff(ts), DT)
    assert not any(e for _, e in res) and c.epoch == 0


def test_pts_wrap_is_unwrapped_not_a_gap():
    c = StreamClock(gap_s=1.0, fps=FPS)
    W = StreamClock.WRAP_S
    pts = [W - 1.0 + i * DT for i in range(50)]            # crosses the 33-bit wrap
    pts = [p - W if p >= W else p for p in pts]
    res = feed(c, pts)
    ts = [t for t, _ in res]
    assert c.epoch == 0, "a PTS wrap must not be a discontinuity"
    assert np.allclose(np.diff(ts), DT, atol=1e-6)


def test_pts_reset_backwards_is_new_epoch_and_ts_keeps_increasing():
    c = StreamClock(gap_s=1.0, fps=FPS)
    pts = [100.0 + i * DT for i in range(25)] + [0.0 + i * DT for i in range(25)]   # encoder restart
    res = feed(c, pts)
    ts = [t for t, _ in res]
    assert np.all(np.diff(ts) > 0), "ts must never go backwards (ByteTrack skips such updates)"
    assert c.epoch == 1
    assert res[25][1] is True and not any(e for _, e in res[26:])
    assert np.allclose(np.diff(ts[25:]), DT)


@pytest.mark.parametrize("gap", [1.5, 10.0, 60.0])
def test_forward_gap_is_new_epoch_with_real_elapsed_time(gap):
    c = StreamClock(gap_s=1.0, fps=FPS)
    a = [i * DT for i in range(25)]
    b = [a[-1] + gap + i * DT for i in range(25)]
    walls = [100 + i * DT for i in range(25)] + [100 + a[-1] + gap + i * DT for i in range(25)]
    res = [c.update(p, w) for p, w in zip(a + b, walls)]
    ts = [t for t, _ in res]
    assert c.epoch == 1 and res[25][1] is True
    assert ts[25] - ts[24] == pytest.approx(gap, abs=1e-6)


def test_small_jitter_below_gap_is_not_a_discontinuity():
    c = StreamClock(gap_s=1.0, fps=FPS)
    pts = [i * DT for i in range(10)] + [10 * DT + 0.5 + i * DT for i in range(10)]   # 0.5 s hiccup
    feed(c, pts)
    assert c.epoch == 0


def test_absurd_forward_pts_jump_is_capped_by_wall_time():
    c = StreamClock(gap_s=1.0, fps=FPS)
    pts = [i * DT for i in range(10)] + [3600 + i * DT for i in range(10)]   # PTS jumps 1 h, wall does not
    res = feed(c, pts)
    ts = [t for t, _ in res]
    assert c.epoch == 1
    assert ts[10] - ts[9] < 2.0


def test_reconnect_starts_new_epoch_and_advances_by_wall_time():
    c = StreamClock(gap_s=1.0, fps=FPS)
    for i in range(10):
        c.update(50 + i * DT, 100 + i * DT)
    last = c.last_ts
    c.reconnect()
    t, new = c.update(0.0, 100 + 9 * DT + 7.0)             # new connection, PTS restarts, 7 s later
    assert new and c.epoch == 1
    assert t - last == pytest.approx(7.0, abs=1e-6)
    t2, new2 = c.update(DT, 100 + 9 * DT + 7.0 + DT)
    assert not new2 and t2 - t == pytest.approx(DT)


def test_duplicate_pts_dropped():
    c = StreamClock(gap_s=1.0, fps=FPS)
    c.update(1.0, 100.0)
    t, new = c.update(1.0, 100.04)
    assert t is None and not new


def test_missing_pts_uses_wall_and_mode_switch_is_epoch():
    c = StreamClock(gap_s=1.0, fps=FPS)
    for i in range(5):
        c.update(None, 100 + i * DT)
    assert c.epoch == 0
    t, new = c.update(77.0, 100 + 5 * DT)                  # PTS appears: never mixed silently
    assert new and c.epoch == 1 and t > 4 * DT


def test_open_options_per_protocol():
    assert _open_options("rtsp://h/x")["rtsp_transport"] == "tcp"
    assert "timeout" not in _open_options("rtmp://h/live/x"), "rtmp 'timeout' is a LISTEN timeout"
    assert _open_options("http://h/live.flv")["reconnect_streamed"] == "1"


def test_mask_url():
    assert mask_url("rtsp://admin:s3cr3t@10.0.0.5:554/s1") == "rtsp://admin:***@10.0.0.5:554/s1"
    assert mask_url("rtmp://host/live/key") == "rtmp://host/live/key"
