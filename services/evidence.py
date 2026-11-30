"""Evidence for events that concern a whole road rather than one vehicle (congestion).

* Full-frame photo: the whole picture at the moment of the event, with the AI boxes, the
  count lines and a header (event, line, congestion index, average speed, time).
* Short clip: the last `clip_s` seconds before the event, with the same drawing, as MP4.

Nothing is detected again: the boxes come from what the AI already found. The worker keeps
the per-frame results of the last few seconds (numbers only, a few kB) in a ring buffer, and
the frames are read again from the source only when a clip is requested: the video file, or
the recorded live session (the same segments the AI read, so boxes match frame for frame).
Drawing and encoding happen on the CPU in a background thread (x264 ultrafast, ~1-3 s for a
10 s clip); the GPU is not used and the frame loop never waits for it.

Stopped-vehicle and wrong-way events keep their vehicle photo (core/events.py); only
congestion gets the full frame and the clip.
"""
from __future__ import annotations

import logging
import subprocess
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("evidence")

RED, GREEN, AMBER, WHITE = (77, 72, 229), (138, 195, 76), (25, 178, 250), (236, 239, 240)


@dataclass
class FrameRows:
    index: int
    ts: float
    rows: list           # [(x1, y1, x2, y2, label, over_limit)]


def rows_of(det, speeds, limit_kmh: float | None) -> list:
    """Compact drawing data of one frame (vehicles and people the AI tracked)."""
    out = []
    if det is None or len(det) == 0:
        return out
    cls = det.data.get("stable_class", [])
    for (x1, y1, x2, y2), tid, c, v in zip(det.xyxy, det.tracker_id, cls, speeds):
        fin = bool(np.isfinite(v))
        label = f"{c} #{tid}  {v:.0f} km/h" if fin and c != "person" else f"{c} #{tid}"
        over = bool(fin and limit_kmh is not None and v > limit_kmh)
        out.append((int(x1), int(y1), int(x2), int(y2), label, over))
    return out


def draw(img: np.ndarray, rows: list, lines: list, header: list[str], scale: float = 1.0,
         polys: list = ()) -> np.ndarray:
    """Boxes, count lines, highlighted areas (a jam) and a header bar on a copy of `img`
    (already at output size). `polys`: polygons in source pixels."""
    out = img.copy()
    th = max(1, int(round(2 * scale)))
    fs = 0.5 * scale
    if len(polys):
        tint = out.copy()
        for poly in polys:
            pts = (np.asarray(poly, float) * scale).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(tint, [pts], RED)
        out = cv2.addWeighted(tint, 0.22, out, 0.78, 0)
        for poly in polys:
            pts = (np.asarray(poly, float) * scale).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [pts], True, RED, th + 2, cv2.LINE_AA)
    for (p1, p2) in lines:
        cv2.line(out, (int(p1[0] * scale), int(p1[1] * scale)), (int(p2[0] * scale), int(p2[1] * scale)),
                 GREEN, th + 1, cv2.LINE_AA)
    for x1, y1, x2, y2, label, over in rows:
        col = RED if over else WHITE
        a, b = (int(x1 * scale), int(y1 * scale)), (int(x2 * scale), int(y2 * scale))
        cv2.rectangle(out, a, b, col, th, cv2.LINE_AA)
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        cv2.rectangle(out, (a[0], a[1] - tht - 6), (a[0] + tw + 6, a[1]), col, -1)
        cv2.putText(out, label, (a[0] + 3, a[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 20), 1, cv2.LINE_AA)
    # header bar: what, where, numbers, when
    hs = max(0.55, 0.9 * scale)
    lh = int(28 * hs)
    bar = np.zeros((lh * len(header) + 12, out.shape[1], 3), np.uint8)
    bar[:] = (32, 20, 15)
    for i, text in enumerate(header):
        cv2.putText(bar, text, (12, lh * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * hs,
                    AMBER if i == 0 else WHITE, 2 if i == 0 else 1, cv2.LINE_AA)
    return np.vstack([bar, out])


@dataclass
class _ClipJob:
    t0: float
    t1: float
    path: Path
    header: list[str]
    lines: list
    rows: dict = field(default_factory=dict)       # frame index -> rows
    polys: list = field(default_factory=list)


class EvidenceRecorder:
    """Ring buffer of recent per-frame results + background clip writer.

    `source`: ("file", path) | ("session", session_dir) | None (no clips: direct live read).
    """

    def __init__(self, source, fps: float, keep_s: float = 12.0, max_width: int = 1280,
                 out_dir: Path | str = "media/snapshots"):
        self.source, self.fps = source, fps
        self.buf: deque[FrameRows] = deque(maxlen=max(10, int(round(keep_s * fps))))
        self.max_width = max_width
        self.out_dir = Path(out_dir)
        self.pending: list[_ClipJob] = []
        self.threads: list[threading.Thread] = []
        self.clips_written = self.clips_failed = 0

    # ---- per frame (main thread, cheap)
    def add(self, index: int, ts: float, det, speeds, limit_kmh: float | None):
        self.buf.append(FrameRows(index, ts, rows_of(det, speeds, limit_kmh)))
        if self.pending:
            self._start_ready()

    # ---- photo (main thread: one JPEG)
    def photo(self, img: np.ndarray, det, speeds, limit_kmh, lines: list, header: list[str], path: Path,
              polys: list = ()) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        scale = min(1.0, self.max_width / img.shape[1]) if img.shape[1] > 1920 else 1.0
        frame = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img
        cv2.imwrite(str(path), draw(frame, rows_of(det, speeds, limit_kmh), lines, header, scale, polys),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        return str(path)

    # ---- clip (requested in the frame loop, written in a thread)
    def request_clip(self, t0: float, t1: float, path: Path, header: list[str], lines: list,
                     polys: list = ()) -> str | None:
        if self.source is None:
            return None
        self.pending.append(_ClipJob(max(0.0, t0), t1, path, header, lines, polys=list(polys)))
        return str(path)

    def _start_ready(self):
        """Start the jobs whose time range is fully in the buffer (snapshot its rows)."""
        last_ts = self.buf[-1].ts
        for job in [j for j in self.pending if last_ts >= j.t1]:
            self.pending.remove(job)
            job.rows = {f.index: f.rows for f in self.buf if job.t0 - 1e-6 <= f.ts <= job.t1 + 1e-6}
            th = threading.Thread(target=self._write_clip, args=(job,), daemon=True, name="evidence-clip")
            th.start()
            self.threads.append(th)
        self.threads = [t for t in self.threads if t.is_alive()]

    def _frames(self, job: _ClipJob):
        """(index, image) of the source frames in [t0, t1], read again from the source."""
        kind, ref = self.source
        if kind == "file":
            cap = cv2.VideoCapture(str(ref))
            i0, i1 = int(round(job.t0 * self.fps)), int(round(job.t1 * self.fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
            try:
                for i in range(i0, i1 + 1):
                    ok, img = cap.read()
                    if not ok:
                        break
                    yield i, img
            finally:
                cap.release()
        elif kind == "session":
            from core.source import SegmentSource
            src = SegmentSource(ref, open_timeout_s=5, resume_from_s=job.t0)
            try:
                for fr in src:
                    if fr.ts > job.t1 + 0.5 / self.fps:
                        break
                    yield fr.index, fr.image
            finally:
                src.close()

    def _write_clip(self, job: _ClipJob):
        tmp = job.path.with_suffix(".part.mp4")
        proc = None
        try:
            job.path.parent.mkdir(parents=True, exist_ok=True)
            n = 0
            for idx, img in self._frames(job):
                scale = min(1.0, self.max_width / img.shape[1])
                if scale < 1:
                    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                rows = job.rows.get(idx, [])
                t_txt = f"t = {idx / self.fps:7.2f} s"
                frame = draw(img, rows, job.lines, job.header + [t_txt], scale, job.polys)
                if proc is None:
                    h, w = frame.shape[:2]
                    w, h = w - w % 2, h - h % 2
                    proc = subprocess.Popen(
                        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                         "-s", f"{w}x{h}", "-r", f"{self.fps:g}", "-i", "-", "-an",
                         "-c:v", "libx264", "-preset", "ultrafast", "-crf", "26", "-pix_fmt", "yuv420p",
                         "-movflags", "+faststart", "-f", "mp4", str(tmp)],
                        stdin=subprocess.PIPE, stderr=subprocess.PIPE)
                proc.stdin.write(np.ascontiguousarray(frame[:h, :w]).tobytes())
                n += 1
            if proc is None:
                raise RuntimeError("no frames for the clip")
            proc.stdin.close()
            if proc.wait(timeout=60) != 0:
                raise RuntimeError(proc.stderr.read().decode(errors="replace")[-200:])
            tmp.replace(job.path)
            self.clips_written += 1
            log.info("evidence clip %s: %d frames", job.path.name, n)
        except Exception as exc:
            self.clips_failed += 1
            log.warning("evidence clip %s failed: %s", job.path.name, exc)
            if proc is not None and proc.poll() is None:
                proc.kill()
            tmp.unlink(missing_ok=True)

    def close(self, timeout_s: float = 60.0):
        """End of the run: write what is still pending, wait for the writers."""
        if self.pending and self.buf:
            for job in self.pending:                 # the run ended before t1: clip what exists
                job.t1 = min(job.t1, self.buf[-1].ts)
            self._start_ready()
        for t in self.threads:
            t.join(timeout_s)


def stamp(ts: datetime) -> str:
    return ts.astimezone().strftime("%Y-%m-%d %H:%M:%S")
