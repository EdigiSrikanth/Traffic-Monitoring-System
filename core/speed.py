"""Per-vehicle speed from world positions (spec section 10.4).

Live value: least-squares slope of x(t), y(t) over `window_s`, then EMA (for the overlay).
Stored value (finalize): a constant-velocity least-squares fit over the WHOLE track. The
median of short-window speeds is biased upward by position noise (|v + noise| > |v|);
the whole-track fit is the unbiased estimate for straight travel. Curved tracks
(roundabouts, turns) fall back to path length / time on a smoothed trajectory.

Gaps: no fit may span a time hole longer than `max_gap_s` (a live reconnect, or an ID
re-matched after longer than any real occlusion). The track is split into segments at such
a hole and the stored speed comes from the longest segment, never from a line drawn across
the gap (a vehicle that waited or moved during the gap would get an invented speed).
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np


class SpeedEstimator:
    def __init__(self, transformer, fps: float, window_s: float = 1.0,
                 min_track_s: float = 0.5, ema: float = 0.3, max_jump_m: float = 3.0,
                 max_gap_s: float | None = None):
        self.T = transformer
        self.fps = fps
        self.maxlen = max(3, int(round(fps * window_s)))
        self.min_pts = max(3, int(round(fps * min_track_s)))
        self.ema, self.max_jump = ema, max_jump_m
        self.max_gap_s = max_gap_s                 # None = never split (old behaviour)
        self.hist: dict[int, deque] = defaultdict(lambda: deque(maxlen=self.maxlen))
        self.smooth: dict[int, float] = {}
        self.samples: dict[int, list[float]] = defaultdict(list)
        self.track: dict[int, list[tuple[float, float, float]]] = defaultdict(list)   # current segment
        self.done_segs: dict[int, list[list[tuple[float, float, float]]]] = defaultdict(list)
        self.last_seen: dict[int, float] = {}      # last ts a track had a valid position
        self.world: dict[int, np.ndarray] = {}     # latest world position per track
        self.gap_splits = 0
        self._ver = getattr(transformer, "version", 0)

    def reset(self):
        """Forget every track (stream discontinuity: positions before it are not comparable)."""
        for d in (self.hist, self.smooth, self.samples, self.track, self.done_segs,
                  self.last_seen, self.world):
            d.clear()

    def forget(self, tid: int):
        for d in (self.hist, self.smooth, self.samples, self.track, self.done_segs,
                  self.last_seen, self.world):
            d.pop(tid, None)

    def _split(self, tid: int):
        """Close the current segment of a track at a time gap."""
        tr = self.track.get(tid)
        if tr:
            self.done_segs[tid].append(tr)
            self.track[tid] = []
        h = self.hist.get(tid)
        if h:
            h.clear()
        self.smooth.pop(tid, None)
        self.gap_splits += 1

    def update(self, det, ts: float, anchors_px: np.ndarray, skip: np.ndarray | None = None) -> np.ndarray:
        """`skip`: detections whose position is unreliable this frame (box cut by the frame
        edge): kept in the track but not used for speed."""
        speeds = np.full(len(det), np.nan)
        ver = getattr(self.T, "version", 0)
        if ver != self._ver:            # the scale was (re)fitted: old positions are not comparable
            self._ver = ver
            self.hist.clear()
            self.smooth.clear()
            self.track.clear()
            self.done_segs.clear()
            self.last_seen.clear()
        if len(det) == 0:
            return speeds
        world = self.T.to_world(anchors_px)
        valid = self.T.inside(anchors_px)
        if skip is not None:
            valid = valid & ~skip
        for i, tid in enumerate(det.tracker_id):
            tid = int(tid)
            self.world[tid] = world[i]
            if not valid[i]:
                continue                                    # outside the calibrated area / truncated
            last = self.last_seen.get(tid)
            if last is not None and self.max_gap_s is not None and ts - last > self.max_gap_s:
                self._split(tid)                            # never fit across a time hole
            h = self.hist[tid]
            if h:
                jump = float(np.hypot(*(world[i] - h[-1][1:])))
                dt = ts - h[-1][0]
                if dt <= 0:
                    continue
                if jump > self.max_jump * max(1.0, dt * 30):  # occlusion / ID-switch spike
                    h.clear()
                    self.track[tid].clear()
            self.last_seen[tid] = ts
            h.append((ts, float(world[i][0]), float(world[i][1])))
            self.track[tid].append((ts, float(world[i][0]), float(world[i][1])))
            if len(h) < self.min_pts:
                continue
            a = np.asarray(h)
            t = a[:, 0] - a[0, 0]
            vx = np.polyfit(t, a[:, 1], 1)[0]
            vy = np.polyfit(t, a[:, 2], 1)[0]
            kmh = 3.6 * float(np.hypot(vx, vy))
            prev = self.smooth.get(tid, kmh)
            kmh = self.ema * kmh + (1 - self.ema) * prev
            self.smooth[tid] = kmh
            self.samples[tid].append(kmh)
            speeds[i] = kmh
        return speeds

    def heading(self, tid: int) -> np.ndarray | None:
        """Unit velocity vector in world coordinates over the window, if known."""
        h = self.hist.get(tid)
        if not h or len(h) < self.min_pts:
            return None
        a = np.asarray(h)
        v = a[-1, 1:] - a[0, 1:]
        n = np.hypot(*v)
        return v / n if n > 0.5 else None

    @staticmethod
    def track_speed(track: list[tuple[float, float, float]], min_duration: float = 0.8) -> float | None:
        """Robust whole-track speed (km/h), or None if the track is too short."""
        if len(track) < 8:
            return None
        a = np.asarray(track)
        t = a[:, 0] - a[0, 0]
        if t[-1] < min_duration:
            return None
        cx, cy = np.polyfit(t, a[:, 1], 1), np.polyfit(t, a[:, 2], 1)
        resid = np.hypot(a[:, 1] - np.polyval(cx, t), a[:, 2] - np.polyval(cy, t))
        net = np.hypot(cx[0], cy[0])
        if np.sqrt(np.mean(resid ** 2)) <= max(0.5, 0.05 * net * t[-1]):
            return 3.6 * float(net)                          # straight: constant-velocity fit
        # curved: path length of a ~0.5 s moving-average trajectory / elapsed time
        k = max(3, int(len(a) * 0.5 / max(t[-1], 1e-6)) | 1)
        ker = np.ones(k) / k
        xs = np.convolve(a[:, 1], ker, mode="valid")
        ys = np.convolve(a[:, 2], ker, mode="valid")
        ts = np.convolve(t, ker, mode="valid")
        if len(xs) < 3 or ts[-1] - ts[0] < min_duration / 2:
            return None
        return 3.6 * float(np.hypot(np.diff(xs), np.diff(ys)).sum() / (ts[-1] - ts[0]))

    def finalize(self, tid: int) -> tuple[float | None, float | None]:
        """(speed for the record, p95 of live speed) of a finished track; frees its state."""
        s = self.samples.pop(tid, [])
        tr = self.track.pop(tid, [])
        segs = self.done_segs.pop(tid, [])
        if segs:                                    # split at a gap: use the longest segment
            tr = max([*segs, tr], key=lambda g: (g[-1][0] - g[0][0]) if g else -1.0)
        self.hist.pop(tid, None)
        self.smooth.pop(tid, None)
        self.world.pop(tid, None)
        self.last_seen.pop(tid, None)
        fit = self.track_speed(tr)
        if fit is not None:
            return fit, (float(np.percentile(s, 95)) if s else fit)
        if len(s) < 3:
            return None, None
        return float(np.median(s)), float(np.percentile(s, 95))
