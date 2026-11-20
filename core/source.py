"""Frame sources with source-clock timestamps (spec sections 6 and 17).

Speed = distance / time, so `Frame.ts` must be capture time, never wall-clock
processing time. Files: frame_index / fps. RTSP: PTS * time_base.
"""
from __future__ import annotations

import json
import logging
import subprocess
import threading
import time
from dataclasses import dataclass
from fractions import Fraction

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Frame:
    image: np.ndarray
    index: int
    ts: float           # seconds since stream start, from the source clock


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


class RTSPSource:
    """Live source: own decode thread, latest-frame-only, PTS timestamps, backoff.

    `drops` counts frames replaced before the pipeline consumed them: it measures
    how far processing falls behind. `reconnects` lets the worker reset tracker
    and speed state after a gap (spec section 17).
    """

    def __init__(self, url: str, fps_override: float | None = None):
        import av  # noqa: F401  (fail early if PyAV is missing)
        self.url, self.fps = url, float(fps_override or 25.0)
        self._fps_override = fps_override
        self.width = self.height = 0
        self.latest: Frame | None = None
        self.lock = threading.Lock()
        self.running, self.drops, self.reconnects = True, 0, 0
        self.pts_ok = True
        self._t0: float | None = None
        self._offset = 0.0                  # keeps ts monotonic across reconnects
        self._last_ts, self._last_wall = 0.0, None
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        import av
        backoff, idx = 1.0, 0
        while self.running:
            try:
                c = av.open(self.url, options={"rtsp_transport": "tcp", "timeout": "5000000"})
                vs = c.streams.video[0]
                vs.thread_type = "AUTO"
                if not self._fps_override and vs.average_rate:
                    self.fps = float(vs.average_rate)
                backoff = 1.0
                wall0 = time.monotonic()
                for f in c.decode(vs):
                    if not self.running:
                        break
                    if f.pts is not None and vs.time_base is not None:
                        pts = float(f.pts * vs.time_base)
                    else:
                        self.pts_ok = False
                        pts = time.monotonic() - wall0
                    if self._t0 is None:
                        self._t0 = pts
                        if self._last_wall is not None:   # reconnect: continue the clock
                            self._offset = self._last_ts + (time.monotonic() - self._last_wall)
                    img = f.to_ndarray(format="bgr24")
                    self.height, self.width = img.shape[:2]
                    ts = self._offset + (pts - self._t0)
                    self._last_ts, self._last_wall = ts, time.monotonic()
                    with self.lock:
                        if self.latest is not None:
                            self.drops += 1
                        self.latest = Frame(img, idx, ts)
                    idx += 1
                c.close()
            except Exception as exc:  # network errors, decoder errors
                log.warning("rtsp %s: %s; retry in %.0fs", self.url, exc, backoff)
            if self.running:
                self.reconnects += 1
                self._t0 = None
                time.sleep(backoff)
                backoff = min(backoff * 2, 30.0)

    def __iter__(self):
        while self.running:
            with self.lock:
                fr, self.latest = self.latest, None
            if fr is None:
                time.sleep(0.002)
                continue
            yield fr

    def close(self):
        self.running = False


def open_source(cfg) -> VideoFileSource | RTSPSource:
    s = cfg.source
    if s.type == "file":
        return VideoFileSource(s.uri, s.fps_override, s.start_s, s.end_s)
    return RTSPSource(s.uri, s.fps_override)
