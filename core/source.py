"""Frame sources with source-clock timestamps (spec sections 6 and 17).

Speed = distance / time, so `Frame.ts` must be capture time, never wall-clock
processing time. Files: frame_index / fps (epoch is always 0). Live: PTS through
`StreamClock` (unwrapped, strictly increasing, new epoch at every discontinuity).
"""
from __future__ import annotations

import json
import logging
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Frame:
    image: np.ndarray
    index: int
    ts: float           # seconds since stream start, from the source clock
    epoch: int = 0      # increases at every discontinuity (reconnect, timestamp break)


def probe_fps(uri: str) -> tuple[float | None, bool]:
    """Return (nominal fps, is_vfr) using ffprobe; (None, False) if unavailable."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=r_frame_rate,avg_frame_rate", "-of", "json", uri],
            capture_output=True, text=True, timeout=20, check=True).stdout
        s = json.loads(out)["streams"][0]
        r, a = Fraction(s["r_frame_rate"]), Fraction(s["avg_frame_rate"] or "0/1")
        vfr = a > 0 and abs(float(r) - float(a)) / float(r) > 0.01
        return float(r), vfr
    except Exception:
        return None, False


class VideoFileSource:
    """Deterministic file reader: every frame is processed, ts = index / fps."""

    def __init__(self, uri: str, fps_override: float | None = None,
                 start_s: float = 0.0, end_s: float | None = None):
        self.uri = uri
        self.cap = cv2.VideoCapture(uri)
        if not self.cap.isOpened():
            raise IOError(f"cannot open {uri}")
        nominal, vfr = probe_fps(uri)
        if vfr and not fps_override:
            log.warning("%s looks variable-frame-rate; speeds will be wrong. Re-encode: "
                        "ffmpeg -i in.mp4 -vsync cfr -r 25 out.mp4", uri)
        self.fps = float(fps_override or nominal or self.cap.get(cv2.CAP_PROP_FPS) or 25.0)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.start_idx = int(round(start_s * self.fps))
        self.end_idx = int(round(end_s * self.fps)) if end_s else None
        if self.start_idx:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_idx)
        self.drops = 0

    @property
    def n_frames(self) -> int:
        end = self.end_idx if self.end_idx is not None else self.total
        return max(0, min(end, self.total) - self.start_idx)

    def __iter__(self):
        idx = self.start_idx
        try:
            while self.end_idx is None or idx < self.end_idx:
                ok, img = self.cap.read()
                if not ok:
                    break
                yield Frame(img, idx, idx / self.fps)
                idx += 1
        finally:
            self.cap.release()

    def close(self):
        self.cap.release()


class StreamClock:
    """Live PTS -> strictly increasing stream time, with discontinuity epochs.

    Rules (the tracker, speed and counting code depend on them):
      * ts never goes backwards and never repeats: ByteTrack silently SKIPS every update
        whose timestamp is below the last one, and speed needs dt > 0.
      * the 33-bit MPEG-TS PTS wrap (~26.5 h at 90 kHz) is unwrapped, not seen as a jump.
      * the source clock is PTS only. If a connection has no PTS, that connection uses its
        own decode clock; switching between the two is a discontinuity, never a silent mix.
      * a backwards PTS, a forward jump larger than `gap_s`, or a reconnect is a
        DISCONTINUITY: `epoch` increases and the caller must reset per-track state.
        Across a discontinuity ts advances by the real (wall) time that passed, so
        time-based analytics (bins, headways) stay true.
    """

    WRAP_S = 2 ** 33 / 90000.0

    def __init__(self, gap_s: float = 1.0, fps: float = 25.0):
        self.gap_s, self.fps = gap_s, fps
        self.epoch = 0
        self.last_ts: float | None = None
        self._last_wall: float | None = None
        self._prev_raw: float | None = None
        self._prev_u: float | None = None
        self._wrap = 0.0
        self._anchor_u = self._anchor_ts = 0.0
        self._mode: str | None = None          # "pts" | "wall"
        self._broken = False                   # next frame starts a new epoch

    def reconnect(self):
        """The connection was re-opened: the next frame is a discontinuity."""
        self._broken = True
        self._prev_raw = self._prev_u = None
        self._wrap = 0.0

    def update(self, pts: float | None, wall: float) -> tuple[float | None, bool]:
        """(stream ts, new_epoch). ts is None for a duplicate frame (same PTS): drop it."""
        mode = "pts" if pts is not None else "wall"
        raw = pts if pts is not None else wall
        if self._mode is not None and mode != self._mode:
            self._broken = True
            self._prev_raw = self._prev_u = None
            self._wrap = 0.0
        self._mode = mode
        if self._prev_raw is not None and mode == "pts" and raw < self._prev_raw - self.WRAP_S / 2:
            self._wrap += self.WRAP_S                       # 33-bit PTS rolled over
        u = raw + self._wrap
        step = 1.0 / max(self.fps, 1e-3)

        if self.last_ts is None:                            # very first frame
            self._anchor_u, self._anchor_ts = u, 0.0
            self._set(u, raw, 0.0, wall)
            return 0.0, False
        delta = None if self._prev_u is None else u - self._prev_u
        if delta is not None and delta == 0 and not self._broken:
            return None, False                              # duplicate frame
        if self._broken or delta is None or delta < 0 or delta > self.gap_s:
            wall_gap = wall - self._last_wall if self._last_wall is not None else step
            if delta is not None and delta > self.gap_s and not self._broken:
                # a real forward gap in the source; trust it unless it is absurd
                adv = min(delta, max(wall_gap, step) + self.gap_s)
            else:
                adv = wall_gap
            ts = self.last_ts + max(adv, step)
            self.epoch += 1
            self._broken = False
            self._anchor_u, self._anchor_ts = u, ts
            self._set(u, raw, ts, wall)
            return ts, True
        ts = self._anchor_ts + (u - self._anchor_u)
        if ts <= self.last_ts:                              # float noise: keep strictly increasing
            ts = self.last_ts + 1e-6
        self._set(u, raw, ts, wall)
        return ts, False

    def _set(self, u, raw, ts, wall):
        self._prev_u, self._prev_raw, self.last_ts, self._last_wall = u, raw, ts, wall


def _open_options(url: str) -> dict[str, str]:
    """Per-protocol FFmpeg options. Read stalls are handled by the PyAV interrupt timeout."""
    scheme = url.split(":", 1)[0].lower()
    if scheme in ("rtsp", "rtsps"):
        return {"rtsp_transport": "tcp", "timeout": "5000000"}       # socket I/O, microseconds
    if scheme in ("http", "https"):
        return {"rw_timeout": "5000000", "reconnect": "1", "reconnect_streamed": "1",
                "reconnect_delay_max": "10"}
    # rtmp: 'timeout' means LISTEN timeout there, so only the generic AVIO read timeout
    return {"rw_timeout": "5000000"}


class LiveSource:
    """Live network source (RTSP, RTMP, HTTP-FLV, HLS, SRT, UDP) via PyAV.

    * Its own decode thread feeding a bounded FIFO. Network streams arrive in BURSTS (TCP
      buffering, frame-threaded decoding): a latest-frame-only slot dropped ~70 % of the
      frames of a 30 fps stream even with an idle GPU. The FIFO keeps every frame while the
      pipeline keeps up on average and drops the OLDEST only under sustained overload.
      It is bounded by `buffer_s` of video and by `buffer_mb` of memory (4K safe). Queued
      frames stay in decoder format (YUV 4:2:0, half the bytes of BGR); the consumer converts.
      `drops` counts frames dropped that way; `lag_s` is the age of the oldest queued frame.
    * Timestamps come from `StreamClock` (PTS, unwrapped, strictly increasing); every
      reconnect or timestamp break starts a new `Frame.epoch`, on which the worker resets
      tracking, speed and counting state (no speed or count across a gap).
    * `open_timeout_s`: the constructor waits for the first frame, so fps, width and height
      are the stream's real values before the pipeline is built.
    * `read_timeout_s`: a stalled read is interrupted (PyAV interrupt callback) and the
      connection re-opened, for every protocol.
    """

    def __init__(self, url: str, fps_override: float | None = None, open_timeout_s: float = 20.0,
                 read_timeout_s: float = 10.0, gap_s: float = 1.0, buffer_s: float = 5.0,
                 buffer_mb: float = 512.0, backoff_max_s: float = 5.0):
        import av  # noqa: F401  (fail early if PyAV is missing)
        self.url = url
        self._fps_override = fps_override
        self.fps = float(fps_override or 25.0)
        self.read_timeout_s = read_timeout_s
        self.width = self.height = 0
        self.clock = StreamClock(gap_s, self.fps)
        self.cond = threading.Condition()
        self.buf: deque[tuple] = deque()            # (av.VideoFrame, index, ts, epoch)
        self.buffer_s, self.buffer_mb, self.backoff_max_s = buffer_s, buffer_mb, backoff_max_s
        self.maxlen = 2
        self.running = True
        self.drops = self.reconnects = self.decoded = self.duplicates = 0
        self.connected = False
        self.last_error: str | None = None
        self.last_frame_wall: float | None = None
        self._idx = -1
        self._thread = threading.Thread(target=self._loop, daemon=True, name="live-decode")
        self._thread.start()
        with self.cond:
            self.cond.wait_for(lambda: self.width > 0 or not self.running, timeout=open_timeout_s)
        if self.width == 0:
            self.close()
            raise IOError(f"no video from {mask_url(url)} within {open_timeout_s:.0f} s"
                          + (f": {self.last_error}" if self.last_error else ""))

    def _loop(self):
        import av
        backoff, first = 0.5, True
        while self.running:
            c = None
            try:
                c = av.open(self.url, options=_open_options(self.url),
                            timeout=(10.0, self.read_timeout_s))
                vs = c.streams.video[0]
                vs.thread_type = "AUTO"
                if not self._fps_override:
                    rate = vs.average_rate or vs.guessed_rate
                    if rate:
                        self.fps = self.clock.fps = float(rate)
                if not first:
                    self.clock.reconnect()
                    self.reconnects += 1
                first = False
                self.connected, backoff = True, 0.5
                tb = vs.time_base
                for f in c.decode(vs):
                    if not self.running:
                        break
                    pts = float(f.pts * tb) if (f.pts is not None and tb is not None) else None
                    ts, _ = self.clock.update(pts, time.monotonic())
                    if ts is None:
                        self.duplicates += 1
                        continue
                    # overlay contract: frame index = round(ts * fps), strictly increasing
                    self._idx = max(self._idx + 1, int(round(ts * self.fps)))
                    item = (f, self._idx, ts, self.clock.epoch)
                    self.decoded += 1
                    self.last_frame_wall = time.monotonic()
                    with self.cond:
                        if self.width == 0:
                            self.height, self.width = f.height, f.width
                            yuv_bytes = f.width * f.height * 3 // 2
                            self.maxlen = max(2, min(int(self.buffer_s * self.fps),
                                                     int(self.buffer_mb * 2**20 // yuv_bytes)))
                        while len(self.buf) >= self.maxlen:
                            self.buf.popleft()          # sustained overload: drop the oldest
                            self.drops += 1
                        self.buf.append(item)
                        self.cond.notify_all()
                self.last_error = "stream ended"
            except Exception as exc:  # network errors, decoder errors, read timeouts
                self.last_error = str(exc)[:300]
                log.warning("live %s: %s; retry in %.0fs", mask_url(self.url), exc, backoff)
            finally:
                self.connected = False
                if c is not None:
                    try:
                        c.close()
                    except Exception:
                        pass
            if self.running:
                time.sleep(backoff)
                backoff = min(backoff * 2, self.backoff_max_s)
        with self.cond:
            self.cond.notify_all()

    @property
    def lag_s(self) -> float:
        """How far processing is behind the stream: span of the queued frames."""
        with self.cond:
            return (self.buf[-1][2] - self.buf[0][2]) if len(self.buf) > 1 else 0.0

    def stats(self) -> dict:
        return {"connected": self.connected, "decoded": self.decoded, "drops": self.drops,
                "reconnects": self.reconnects, "duplicates": self.duplicates,
                "epoch": self.clock.epoch, "queued": len(self.buf),
                "lag_s": round(self.lag_s, 2), "last_error": self.last_error}

    def __iter__(self):
        for fr in self.iter_with_idle():
            if fr is not None:
                yield fr

    def iter_with_idle(self, idle_s: float = 1.0):
        """Frames, plus `None` every `idle_s` while none arrive (stream down): lets the
        caller raise stream-down events and stay responsive during an outage."""
        while self.running:
            with self.cond:
                self.cond.wait_for(lambda: bool(self.buf) or not self.running, timeout=idle_s)
                item = self.buf.popleft() if (self.buf and self.running) else None
            if item is not None:
                f, idx, ts, epoch = item
                yield Frame(f.to_ndarray(format="bgr24"), idx, ts, epoch)
            elif self.running:
                yield None

    def close(self):
        self.running = False
        with self.cond:
            self.cond.notify_all()


RTSPSource = LiveSource      # backwards-compatible name


def mask_url(url: str) -> str:
    """rtsp://user:pass@host/... -> rtsp://user:***@host/... (for logs and API output)."""
    import re
    return re.sub(r"(://[^:/@]+):[^@/]*@", r"\1:***@", url)


class SegmentSource:
    """Live session recorded by the ingest (services/ingest.py): reads its HLS segments in order.

    The AI reads exactly the bytes the browser plays, so overlay frame index = round(ts * fps)
    is the same on both sides. Session time of a frame = run.offset_s + (pts - first pts of
    the run). A new run (the ingest reconnected) is a DISCONTINUITY: `epoch` increases and the
    worker resets tracking/speed/crossing state. Timestamp breaks inside a run are caught by a
    per-run StreamClock as well.

    Only complete segments are read (the ingest writes them as .tmp and renames). Every frame
    is processed (falling behind is reported as `lag_s`, never silently skipped), and the
    source ends when the session is ended and every listed segment was consumed.

    `resume_from_s`: continue a session after a worker restart; frames BEFORE that session
    time are skipped (the overlay chunks up to it were already written).
    """

    def __init__(self, session_dir, open_timeout_s: float = 60.0, resume_from_s: float | None = None,
                 poll_s: float = 0.25, gap_s: float = 1.0):
        from services.ingest import read_json
        self._read_json = read_json
        self.dir = Path(session_dir)
        self.poll_s, self.gap_s = poll_s, gap_s
        self.resume_from = resume_from_s
        self.running = True
        self.epoch = 0
        self.drops = self.reconnects = self.decoded = 0
        self.width = self.height = 0
        self.last_error: str | None = None
        self.waiting = False                   # no complete segment available right now
        self.last_frame_wall: float | None = None
        self._last_ts: float | None = None
        self._idx = -1
        self._edge_ts = 0.0                    # session time of the newest listed segment's end
        self._ts = 0.0
        t_end = time.monotonic() + open_timeout_s
        while True:
            sess = self._session()
            if sess and sess.get("runs") and sess["runs"][0].get("segments", 0) >= 1:
                break
            if time.monotonic() > t_end:
                raise IOError(f"no video in {self.dir} within {open_timeout_s:.0f} s")
            time.sleep(poll_s)
        self.fps = float(sess["fps"])
        self.wall_start = float(sess["runs"][0]["wall_start"])
        self.session_id = sess["session"]
        first = self.dir / sess["runs"][0]["dir"] / "seg_000000.ts"
        import av
        with av.open(str(first)) as c:
            vs = c.streams.video[0]
            self.width, self.height = vs.codec_context.width, vs.codec_context.height

    def _session(self) -> dict | None:
        return self._read_json(self.dir / "session.json")

    @staticmethod
    def _first_pts(path: Path, default: float) -> float:
        import av
        try:
            with av.open(str(path)) as c:
                vs = c.streams.video[0]
                for f in c.decode(vs):
                    if f.pts is not None:
                        return float(f.pts * vs.time_base)
        except av.error.FFmpegError:
            pass
        return default

    @property
    def lag_s(self) -> float:
        return max(0.0, self._edge_ts - self._ts)

    def stats(self) -> dict:
        return {"connected": not self.waiting, "decoded": self.decoded, "drops": self.drops,
                "reconnects": self.reconnects, "epoch": self.epoch, "lag_s": round(self.lag_s, 2),
                "session": self.session_id, "last_error": self.last_error}

    def __iter__(self):
        for fr in self.iter_with_idle():
            if fr is not None:
                yield fr

    def _start_position(self, runs: list) -> tuple[int, int]:
        """(run index, segment index) to start at; the segment containing resume_from_s."""
        if self.resume_from is None:
            return 0, 0
        from services.ingest import parse_playlist
        for ri, run in enumerate(runs):
            pl = parse_playlist(self.dir / run["dir"] / "index.m3u8")["segments"]
            t = run["offset_s"]
            for si, (_, d, _) in enumerate(pl):
                if t + d > self.resume_from:
                    return ri, si
                t += d
        return max(0, len(runs) - 1), 10 ** 9           # beyond the end: wait for new ones

    def iter_with_idle(self, idle_s: float = 1.0):
        import av
        from services.ingest import parse_playlist
        sess = self._session()
        ri, si = self._start_position(sess["runs"])
        clock: StreamClock | None = None
        run_first: float | None = None
        clock_base: float | None = None
        last_yield = time.monotonic()
        while self.running:
            sess = self._session() or sess
            runs = sess["runs"]
            if ri >= len(runs):
                if sess.get("ended"):
                    return
                self.waiting = True
                time.sleep(self.poll_s)
                if time.monotonic() - last_yield >= idle_s:
                    last_yield = time.monotonic()
                    yield None
                continue
            run = runs[ri]
            pl = parse_playlist(self.dir / run["dir"] / "index.m3u8")
            segs = pl["segments"]
            self._edge_ts = runs[-1]["offset_s"] + runs[-1].get("duration_s", 0.0)
            if si < len(segs):
                self.waiting = False
                path = self.dir / run["dir"] / segs[si][0]
                if clock is None:
                    clock = StreamClock(self.gap_s, self.fps)
                try:
                    with av.open(str(path)) as c:
                        vs = c.streams.video[0]
                        tb = vs.time_base
                        for f in c.decode(vs):
                            if not self.running:
                                return
                            if f.pts is None:
                                continue
                            pts = float(f.pts * tb)
                            if run_first is None:
                                # session time counts from the run's FIRST frame, also when
                                # starting mid-run (resume): read it from the first segment
                                run_first = pts if si == 0 else \
                                    self._first_pts(self.dir / run["dir"] / segs[0][0], pts)
                            if clock_base is None:   # StreamClock starts at 0: anchor it at
                                clock_base = pts - run_first   # this frame's place in the run
                            rel, new = clock.update(pts - run_first, pts - run_first)
                            if rel is None:
                                continue
                            if new:
                                self.epoch += 1          # a timestamp break inside the run
                            ts = run["offset_s"] + clock_base + rel
                            if self._last_ts is not None and ts <= self._last_ts:
                                ts = self._last_ts + 1e-6
                            self._last_ts = self._ts = ts
                            if self.resume_from is not None and ts < self.resume_from - 0.5 / self.fps:
                                continue             # already processed (resume)
                            self._idx = max(self._idx + 1, int(round(ts * self.fps)))
                            self.decoded += 1
                            self.last_frame_wall = time.monotonic()
                            last_yield = time.monotonic()
                            yield Frame(f.to_ndarray(format="bgr24"), self._idx, ts, self.epoch)
                except av.error.FFmpegError as exc:   # a damaged segment: skip it, keep going
                    self.last_error = f"{segs[si][0]}: {exc}"
                    log.warning("segment %s/%s unreadable: %s", run["dir"], segs[si][0], exc)
                si += 1
                continue
            run_done = pl["ended"] or run.get("ended") or ri < len(runs) - 1
            if run_done and si >= len(segs):
                if ri + 1 < len(runs):               # next connection: a discontinuity
                    ri, si, clock, run_first, clock_base = ri + 1, 0, None, None, None
                    self.epoch += 1
                    self.reconnects += 1
                    continue
                if sess.get("ended"):
                    return
            self.waiting = True
            time.sleep(self.poll_s)
            if time.monotonic() - last_yield >= idle_s:
                last_yield = time.monotonic()
                yield None

    def close(self):
        self.running = False


def live_dir(cam_id: str) -> Path:
    return Path(__file__).resolve().parents[1] / "media" / "live" / cam_id


def open_source(cfg, resume_from_s: float | None = None, session_dir=None):
    s = cfg.source
    if s.type == "file":
        return VideoFileSource(s.uri, s.fps_override, s.start_s, s.end_s)
    if s.type == "stream":
        if session_dir is None:
            # the ingest writes current.json when it opens a session; wait for it
            from services.ingest import read_json
            base, t_end = live_dir(cfg.id), time.monotonic() + 60
            while (cur := read_json(base / "current.json")) is None:
                if time.monotonic() > t_end:
                    raise IOError(f"no live session for {cfg.id}: is the ingest running?")
                time.sleep(0.5)
            session_dir = base / cur["session"]
        return SegmentSource(session_dir, resume_from_s=resume_from_s)
    return LiveSource(s.uri, s.fps_override)
