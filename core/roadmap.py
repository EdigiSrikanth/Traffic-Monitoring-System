"""What the camera has learned about its own view, without any drawing:

TrackHistory  recent positions of every track: speed in body lengths per second (works without
              speed calibration), and whether a vehicle has ever moved (parked or not)
RoadMap       where vehicles actually drive (a grid of cells that several MOVING vehicles
              crossed) and the main traffic direction in each cell. Pavements, shop fronts and
              rows of parked vehicles never get on it.
CameraMotion  the view itself moved (drone drifting or re-aimed): every image position learned so
              far is wrong, so the caller resets.
"""
from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np


class TrackHistory:
    """Last `keep_s` seconds of anchor points and box sizes per track."""

    def __init__(self, keep_s: float = 8.0, moved_lengths: float = 0.5):
        self.keep_s, self.moved_lengths = keep_s, moved_lengths
        self.h: dict[int, deque] = {}
        self.first: dict[int, tuple[float, float]] = {}
        self.moved: set[int] = set()

    def update(self, ts: float, tids, anchors, sizes):
        for tid, (x, y), s in zip(tids, anchors, sizes):
            tid = int(tid)
            d = self.h.get(tid)
            if d is None:
                d = self.h[tid] = deque()
                self.first[tid] = (float(x), float(y))
            d.append((ts, float(x), float(y), float(s)))
            while d and ts - d[0][0] > self.keep_s:
                d.popleft()
            if tid not in self.moved:
                fx, fy = self.first[tid]
                if math.hypot(x - fx, y - fy) > self.moved_lengths * max(1.0, float(s)):
                    self.moved.add(tid)

    def window(self, tid: int, seconds: float, now: float):
        """(dx, dy, dt, median size) over the last `seconds`, or None if too little history."""
        d = self.h.get(int(tid))
        if not d or len(d) < 2:
            return None
        i = len(d) - 1
        while i > 0 and now - d[i - 1][0] <= seconds:
            i -= 1
        a, b = d[i], d[-1]
        dt = b[0] - a[0]
        if dt <= 0:
            return None
        size = float(np.median([p[3] for p in list(d)[i:]]))
        return b[1] - a[1], b[2] - a[2], dt, size

    def rel_speed(self, tid: int, now: float, seconds: float = 2.0) -> float:
        """Body lengths per second over the last `seconds` (nan if unknown)."""
        w = self.window(tid, seconds, now)
        if w is None or w[2] < 0.5:
            return float("nan")
        dx, dy, dt, size = w
        return math.hypot(dx, dy) / dt / max(1.0, size)

    def keep_only(self, open_ids: set[int]):
        for tid in [t for t in self.h if t not in open_ids]:
            self.h.pop(tid, None)
            self.first.pop(tid, None)
            self.moved.discard(tid)

    def reset(self):
        self.h.clear()
        self.first.clear()
        self.moved.clear()


class RoadMap:
    """Cells that at least `min_tracks` different moving vehicles drove over = road."""

    def __init__(self, width: int, height: int, min_tracks: int = 3, cells_across: int = 96):
        self.w, self.h = int(width), int(height)
        self.cell = max(8, self.w // cells_across)
        gh, gw = self.h // self.cell + 1, self.w // self.cell + 1
        self.min_tracks = min_tracks
        self.count = np.zeros((gh, gw), np.int32)
        self.last_tid = np.full((gh, gw), -1, np.int64)
        self.axis = np.zeros((gh, gw), np.complex128)      # sum of exp(2i*angle): direction axis
        self.n_tracks: set[int] = set()
        self._mask = None

    def add(self, tid: int, xyxy, vx: float, vy: float):
        """A moving vehicle: mark the cells under the lower half of its box (its footprint)."""
        x1, y1, x2, y2 = map(float, xyxy)
        c = self.cell
        cx1, cx2 = int(max(0, x1) // c), int(min(self.w - 1, x2) // c)
        cy1, cy2 = int(max(0, (y1 + y2) / 2) // c), int(min(self.h - 1, y2) // c)
        if cx2 < cx1 or cy2 < cy1:
            return
        sl = (slice(cy1, cy2 + 1), slice(cx1, cx2 + 1))
        new = self.last_tid[sl] != tid
        self.count[sl] += new
        self.last_tid[sl][new] = tid
        if vx or vy:
            self.axis[sl] += np.exp(2j * math.atan2(vy, vx))
        self.n_tracks.add(int(tid))
        self._mask = None

    @property
    def ready(self) -> bool:
        return len(self.n_tracks) >= 10

    def mask(self) -> np.ndarray:
        if self._mask is None:
            m = (self.count >= self.min_tracks).astype(np.uint8)
            k = np.ones((3, 3), np.uint8)
            m = cv2.dilate(cv2.morphologyEx(m, cv2.MORPH_CLOSE, k), k)
            self._mask = m.astype(bool)
        return self._mask

    def _cells(self, pts):
        pts = np.asarray(pts, float).reshape(-1, 2)
        gx = np.clip((pts[:, 0] // self.cell).astype(int), 0, self.count.shape[1] - 1)
        gy = np.clip((pts[:, 1] // self.cell).astype(int), 0, self.count.shape[0] - 1)
        return gy, gx

    def on_road(self, pts) -> np.ndarray:
        if not self.ready:
            return np.zeros(len(np.asarray(pts).reshape(-1, 2)), bool)
        gy, gx = self._cells(pts)
        return self.mask()[gy, gx]

    def axis_at(self, pt, min_coherence: float = 0.35) -> float | None:
        """Main traffic direction (radians, mod pi) near `pt`; None if traffic there goes
        every way (a junction centre) or nothing was learned."""
        gy, gx = self._cells([pt])
        y, x = int(gy[0]), int(gx[0])
        a = self.axis[max(0, y - 1):y + 2, max(0, x - 1):x + 2]
        n = self.count[max(0, y - 1):y + 2, max(0, x - 1):x + 2].sum()
        s = a.sum()
        if n < self.min_tracks or abs(s) < min_coherence * max(1.0, float(np.abs(a).sum())):
            return None
        return float(np.angle(s) / 2)

    def reset(self):
        self.count[:] = 0
        self.last_tid[:] = -1
        self.axis[:] = 0
        self.n_tracks.clear()
        self._mask = None


class CameraMotion:
    """Has the view moved since the last reset? ORB features of a 960-px grey frame are matched
    against a reference frame every `every`-th frame and a similarity transform is fitted with
    RANSAC. The view counts as moved when a frame corner moved more than `limit` of the width on
    two checks in a row; a hovering drone's slow drift (< 1 % per minute on the test footage)
    stays below that.

    Pass the detected boxes to update(): features on vehicles are dropped. Without that, on a
    busy (zoomed-in) road the traffic outnumbers the background and RANSAC fits the TRAFFIC
    motion: on 2026-11-25 15:17 (hover, telemetry unchanged) every check read a 6-18 % "shift"
    (0.0-0.3 % with vehicles masked) and the view was reset every second."""

    def __init__(self, every: int = 15, limit: float = 0.03, width: int = 960, min_inliers: int = 15):
        self.every, self.limit, self.tw, self.min_inliers = every, limit, width, min_inliers
        self.orb = cv2.ORB_create(800)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.ref = None
        self.n = 0
        self.over = 0
        self.last_shift = 0.0

    def _features(self, img, boxes=None):
        h, w = img.shape[:2]
        g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (self.tw, max(16, int(round(self.tw * h / w)))),
                       interpolation=cv2.INTER_AREA)
        mask = None
        b = np.asarray(boxes if boxes is not None else [], float).reshape(-1, 4)
        if len(b):
            s = self.tw / w
            mask = np.full(g.shape, 255, np.uint8)
            for x1, y1, x2, y2 in b * s:
                cv2.rectangle(mask, (int(x1) - 4, int(y1) - 4), (int(x2) + 4, int(y2) + 4), 0, -1)
        kp, des = self.orb.detectAndCompute(g, mask)
        return kp, des, g.shape

    def shift(self, ref, cur) -> float | None:
        """Largest corner displacement as a share of the width; None if it cannot be told."""
        if ref[1] is None or cur[1] is None:
            return None
        m = self.bf.match(ref[1], cur[1])
        if len(m) < self.min_inliers:
            return None
        src = np.float32([ref[0][x.queryIdx].pt for x in m])
        dst = np.float32([cur[0][x.trainIdx].pt for x in m])
        A, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if A is None or inl is None or int(inl.sum()) < self.min_inliers:
            return None
        h, w = cur[2]
        c = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        return float(np.abs(c @ A[:, :2].T + A[:, 2] - c).max() / w)

    def update(self, img, boxes=None) -> bool:
        """boxes: (N,4) x1,y1,x2,y2 of the detections in `img` (vehicles are not background)."""
        self.n += 1
        if self.ref is not None and self.n % self.every:
            return False
        cur = self._features(img, boxes)
        if self.ref is None:
            self.ref = cur
            return False
        s = self.shift(self.ref, cur)
        if s is None:
            return False
        self.last_shift = s
        self.over = self.over + 1 if s > self.limit else 0
        if self.over >= 2:
            self.ref, self.over = cur, 0
            return True
        return False

    def reset(self):
        self.ref = None
        self.over = 0
