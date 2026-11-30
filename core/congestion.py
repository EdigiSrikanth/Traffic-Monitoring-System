"""Area congestion: packed, stuck vehicles anywhere on the road, with LOW / MEDIUM / HIGH levels.

Once per second:
  1. counted vehicles: not people, not inside a stop_allowed zone (signal queue, parking, bus
     stop), and either moved at some point or standing on the road learned from traffic
     (core/roadmap.py), so parked rows at shop fronts never count;
  2. slow: speed below `congestion_speed_kmh` (calibrated km/h) or, without a speed, below
     0.3 body lengths per second;
  3. clusters: slow vehicles closer than 1.5 vehicle lengths to a neighbour are one group; its
     area is the padded convex hull of their boxes;
  4. congested: >= `congestion_min_vehicles` slow vehicles in the area and >= `congestion_min_share`
     of all counted vehicles in it are slow;
  5. a jam = the same area congested second after second (same vehicles or overlapping area);
     gaps up to `congestion_grace_s` do not break it.

A jam starts the second it is found, except for a queue that was already standing when the
video / stream / view started: tracking and speeds need a few seconds to settle, so vehicles
there from the start that never moved count as slow since they were first seen. When most of
a new jam's vehicles (60 %) are such vehicles, the jam starts at their median first-seen time
(never earlier than the end of a previous jam in the same area). `finish()` closes jams still
going at the end with their real length.

Level = how long the jam has lasted: LOW from congestion_low_s, MEDIUM from congestion_medium_s,
HIGH from congestion_high_s. One `congestion` event when a jam first reaches each level (from
`congestion_min_level` up), one `congestion_cleared` when it ends.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from core.events import Event

LEVELS = ("LOW", "MEDIUM", "HIGH")
SEVERITY = {"LOW": "info", "MEDIUM": "warning", "HIGH": "critical"}
SLOW_REL = 0.3                 # body lengths per second when there is no calibrated speed
GAP_LENGTHS = 1.5              # neighbours closer than this (in vehicle lengths) are one queue


@dataclass
class Jam:
    id: int
    start: float
    last_seen: float
    polygon: np.ndarray
    tids: set = field(default_factory=set)
    vehicles: int = 0
    share: float = 0.0
    median_kmh: float | None = None
    level: int = -1                       # highest level reached (index into LEVELS)
    alerted: bool = False                 # an event was raised for it
    peak_vehicles: int = 0
    _members: np.ndarray | None = None   # detection indices this second


def _clusters(centres: np.ndarray, sizes: np.ndarray) -> list[list[int]]:
    """Connected groups: i~j when the gap between them is < GAP_LENGTHS vehicle lengths."""
    n = len(centres)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        d = np.hypot(*(centres[i + 1:] - centres[i]).T)
        L = (sizes[i + 1:] + sizes[i]) / 2
        for j in np.nonzero(d - L < GAP_LENGTHS * L)[0]:
            a, b = find(i), find(i + 1 + int(j))
            if a != b:
                parent[a] = b
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _hull(boxes: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    pad = (0.25 * sizes)[:, None]
    x1, y1 = boxes[:, :1] - pad, boxes[:, 1:2] - pad
    x2, y2 = boxes[:, 2:3] + pad, boxes[:, 3:4] + pad
    pts = np.concatenate([np.hstack([x1, y1]), np.hstack([x2, y1]), np.hstack([x2, y2]),
                          np.hstack([x1, y2])]).astype(np.float32)
    return cv2.convexHull(pts).reshape(-1, 2)


def _inside(poly: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = poly.astype(np.float32).reshape(-1, 1, 2)
    return np.array([cv2.pointPolygonTest(p, (float(x), float(y)), False) >= 0 for x, y in pts], bool)


def _overlap(a: np.ndarray, b: np.ndarray) -> bool:
    ax1, ay1 = a.min(0)
    ax2, ay2 = a.max(0)
    bx1, by1 = b.min(0)
    bx2, by2 = b.max(0)
    return not (ax2 < bx1 or bx2 < ax1 or ay2 < by1 or by2 < ay1)


class AreaCongestion:
    def __init__(self, cfg):
        self.cfg = cfg
        self.jams: list[Jam] = []
        self.next_id = 1
        self.next_eval = 0.0
        self.t_begin: float | None = None          # first update (video / stream / view start)
        self.first_seen: dict[int, float] = {}
        self.slow_since: dict[int, float] = {}
        self.went: set[int] = set()                       # seen moving after the warm-up
        self.ended: list[tuple[np.ndarray, float]] = []   # (area, last congested) of past jams

    WARMUP_S = 2.0          # a speed needs this long to measure after a vehicle appears

    def _track_slow(self, ts: float, tids, slow, known, first_seen=None):
        """Vehicles standing there since we started looking: slow since first seen."""
        live = set()
        for i, (tid, sl, kn) in enumerate(zip(tids, slow, known)):
            tid = int(tid)
            live.add(tid)
            given = ts if first_seen is None else max(self.t_begin, float(first_seen[i]))
            first = self.first_seen.setdefault(tid, min(given, ts))
            if sl:
                if (tid not in self.slow_since and tid not in self.went
                        and first - self.t_begin <= self.WARMUP_S):
                    self.slow_since[tid] = first
            elif kn and ts - first > self.WARMUP_S:     # first readings are noisy: ignored
                self.slow_since.pop(tid, None)
                self.went.add(tid)                   # it moved: never backdated again
        for d in (self.first_seen, self.slow_since):
            for tid in [t for t in d if t not in live]:
                d.pop(tid, None)
        self.went &= live

    def _start_of(self, members_tids, ts: float, poly) -> float:
        since = [self.slow_since[int(t)] for t in members_tids if int(t) in self.slow_since]
        start = ts
        if since and len(since) >= 0.6 * len(members_tids):
            start = min(ts, float(np.median(since)))
        for area, last in self.ended:                       # never overlap a previous jam
            if last > start and _overlap(poly, area):
                start = last
        return min(start, ts)

    @property
    def thresholds(self) -> tuple[float, float, float]:
        c = self.cfg
        return c.congestion_low_s, c.congestion_medium_s, c.congestion_high_s

    def update(self, ts: float, tids, xyxy, classes, speeds_kmh, rel_speeds, counted,
               first_seen=None) -> list[Event]:
        """All arrays are per detection. `counted`: vehicle, outside stop_allowed, moved or on
        the road. `first_seen`: when each track first appeared (default: first time seen here).
        Evaluated at most once per second; returns events."""
        if self.t_begin is None:
            self.t_begin = ts
        if ts < self.next_eval:
            return []
        self.next_eval = ts + 1.0
        c = self.cfg
        n = len(tids)
        xyxy = np.asarray(xyxy, float).reshape(-1, 4)
        counted = np.asarray(counted, bool) if n else np.zeros(0, bool)
        kmh = np.asarray(speeds_kmh, float) if n else np.zeros(0)
        rel = np.asarray(rel_speeds, float) if n else np.zeros(0)
        slow = counted & np.where(np.isfinite(kmh), kmh < c.congestion_speed_kmh,
                                  np.isfinite(rel) & (rel < SLOW_REL))
        sizes = np.maximum(xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]) if n else np.zeros(0)
        centres = np.column_stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2]) \
            if n else np.zeros((0, 2))
        known = counted & (np.isfinite(kmh) | np.isfinite(rel))
        self._track_slow(ts, tids, slow, known, first_seen)

        found = []                                   # (polygon, member indices, share)
        idx = np.nonzero(slow)[0]
        if len(idx) >= c.congestion_min_vehicles:
            for grp in _clusters(centres[idx], sizes[idx]):
                if len(grp) < c.congestion_min_vehicles:
                    continue
                members = idx[grp]
                poly = _hull(xyxy[members], sizes[members])
                inside = _inside(poly, centres[counted]) if counted.any() else np.zeros(0, bool)
                share = len(members) / max(len(members), int(inside.sum()))
                if share >= c.congestion_min_share:
                    found.append((poly, members, share))

        seen: dict[int, Jam] = {}
        for poly, members, share in found:
            ids = {int(tids[i]) for i in members}
            best, score = None, 0
            for j in self.jams:
                s = len(ids & j.tids) + (0.5 if _overlap(poly, j.polygon) else 0)
                if s > score:
                    best, score = j, s
            if best is None:
                best = Jam(self.next_id, self._start_of(ids, ts, poly), ts, poly)
                self.next_id += 1
                self.jams.append(best)
            if best.id in seen:                      # two parts of one jam this second: merge
                poly = cv2.convexHull(np.vstack([best.polygon, poly]).astype(np.float32)).reshape(-1, 2)
                ids |= best.tids
                members = np.unique(np.concatenate([members, best._members]))
            best.polygon, best.tids, best.last_seen = poly, ids, ts
            best._members = members
            best.vehicles = len(ids)
            best.share = float(share)
            v = kmh[members]
            best.median_kmh = float(np.median(v[np.isfinite(v)])) if np.isfinite(v).any() else None
            best.peak_vehicles = max(best.peak_vehicles, best.vehicles)
            seen[best.id] = best

        out: list[Event] = []
        for j in list(self.jams):
            if j.id not in seen and ts - j.last_seen > c.congestion_grace_s:
                self.jams.remove(j)
                self.ended = [e for e in self.ended if ts - e[1] < 300] + [(j.polygon, j.last_seen)]
                if j.alerted:
                    out.append(self._cleared(j, j.last_seen))
                continue
            dur = j.last_seen - j.start
            reached = max((i for i, t in enumerate(self.thresholds) if dur >= t), default=-1)
            min_lvl = LEVELS.index(c.congestion_min_level)
            while j.level < reached:
                j.level += 1
                if j.level >= min_lvl:
                    j.alerted = True
                    out.append(self._event(j, ts))
        return out

    def _event(self, j: Jam, ts: float) -> Event:
        lvl = LEVELS[j.level]
        return Event(ts, "congestion", None, SEVERITY[lvl], {
            "jam_id": j.id, "level": lvl, "vehicles": j.vehicles, "share": round(j.share, 2),
            "duration_s": round(j.last_seen - j.start, 1),
            "median_kmh": None if j.median_kmh is None else round(j.median_kmh, 1),
            "polygon": [[int(x), int(y)] for x, y in j.polygon]})

    def _cleared(self, j: Jam, ts: float, reason: str = "") -> Event:
        p = {"jam_id": j.id, "duration_s": round(j.last_seen - j.start, 1),
             "peak_level": LEVELS[max(0, j.level)], "peak_vehicles": j.peak_vehicles,
             "polygon": [[int(x), int(y)] for x, y in j.polygon]}
        if reason:
            p["reason"] = reason
        return Event(ts, "congestion_cleared", None, "info", p)

    def reset(self, ts: float, reason: str) -> list[Event]:
        """The view changed or the stream broke: positions are no longer comparable."""
        out = [self._cleared(j, ts, reason) for j in self.jams if j.alerted]
        self.jams.clear()
        self.next_eval = 0.0
        self.t_begin = None
        self.first_seen.clear()
        self.slow_since.clear()
        self.went.clear()
        self.ended.clear()
        return out

    def finish(self, ts: float, reason: str = "still jammed at the end") -> list[Event]:
        """End of the video (or processing stopped): close the jams still going, with their real
        length so far."""
        out = [self._cleared(j, j.last_seen, reason) for j in self.jams if j.alerted]
        self.jams.clear()
        return out
