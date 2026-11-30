"""Directional line counting, zone occupancy and turning movements (spec section 9)."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np
import supervision as sv

ANCHOR = sv.Position.BOTTOM_CENTER   # tyre contact point; matches the speed calibration plane


@dataclass
class CrossingEvent:
    line_id: str
    track_id: int
    cls: str
    direction: str          # "in" | "out"
    ts: float
    speed_kmh: float | None = None


class LineCounter:
    """sv.LineZone + a (track, direction) guard so a vehicle counts once per direction.

    Counts are keyed by the track's *stable* class (see ClassVoter).

    A crossing must be a real one: sv.LineZone flips as soon as the anchor is a few pixels over
    the line for `min_crossing_threshold` frames, so anything standing ON a line (a parked bike
    at the line's end, a waiting scooter whose box is cut by the frame edge) wobbles "across"
    it. A crossing reported by the zone is therefore held until the track has travelled at
    least `min_cross_lengths` of its own size across the line: its furthest point before the
    line plus its furthest point after it. A vehicle that drove up to the line already has that
    on the first frame; a vehicle that only wobbles never gets it. 0 = the zone alone (old).
    """

    HISTORY_S = 10.0          # how far back "furthest point before the line" looks
    PENDING_S = 30.0          # an unconfirmed crossing older than this is dropped

    def __init__(self, line_id: str, p1, p2, min_crossing_threshold: int = 2,
                 in_label: str = "in", out_label: str = "out", min_cross_lengths: float = 0.8):
        self.id, self.in_label, self.out_label = line_id, in_label, out_label
        self.zone = sv.LineZone(start=sv.Point(*p1), end=sv.Point(*p2),
                                triggering_anchors=[ANCHOR],
                                minimum_crossing_threshold=min_crossing_threshold)
        self.p1, self.p2 = np.asarray(p1, float), np.asarray(p2, float)
        d = self.p2 - self.p1
        self._dir = d / max(1e-9, float(np.hypot(*d)))
        self.min_cross_lengths = float(min_cross_lengths)
        self.seen: set[tuple[int, str]] = set()
        self.totals: dict[str, dict[str, int]] = {"in": defaultdict(int), "out": defaultdict(int)}
        self.hist: dict[int, deque] = {}          # tid -> (ts, signed distance px, size px)
        self.pending: dict[int, dict] = {}        # tid -> crossing waiting for confirmation

    @classmethod
    def from_cfg(cls, l) -> "LineCounter":
        return cls(l.id, l.points[0], l.points[1], l.min_crossing_threshold,
                   l.in_direction_label, l.out_direction_label,
                   getattr(l, "min_cross_lengths", 0.8))

    def signed_distance(self, pts) -> np.ndarray:
        """Distance of each point from the line (px), positive on one side, negative on the other."""
        v = np.asarray(pts, float).reshape(-1, 2) - self.p1
        return self._dir[0] * v[:, 1] - self._dir[1] * v[:, 0]

    def update(self, det: sv.Detections, ts: float,
               speeds: np.ndarray | None = None) -> list[CrossingEvent]:
        if len(det) == 0:
            return []
        crossed_in, crossed_out = self.zone.trigger(det)
        check = self.min_cross_lengths > 0
        if check:
            sd = self.signed_distance(det.get_anchors_coordinates(ANCHOR))
            wh = det.xyxy[:, 2:4] - det.xyxy[:, 0:2]
            size = np.maximum(wh[:, 0], wh[:, 1])
        events = []
        for i, tid in enumerate(det.tracker_id):
            tid = int(tid)
            cls = str(det.data["stable_class"][i])
            kmh = None
            if speeds is not None and np.isfinite(speeds[i]):
                kmh = float(speeds[i])
            if not check:
                for flag, d in ((crossed_in[i], "in"), (crossed_out[i], "out")):
                    if flag and (tid, d) not in self.seen:
                        events.append(self._count(tid, d, cls, ts, kmh))
                continue
            s = float(sd[i])
            h = self.hist.get(tid)
            if h is None:
                h = self.hist[tid] = deque()
            for flag, d in ((crossed_in[i], "in"), (crossed_out[i], "out")):
                if not flag:
                    continue
                p = self.pending.get(tid)
                if p is not None and p["dir"] != d:
                    del self.pending[tid]                      # back over the line: a wobble
                if (tid, d) in self.seen or tid in self.pending:
                    continue
                dest = 1.0 if s > 0 else -1.0 if s < 0 else -float(np.sign(h[-1][1])) if h else 1.0
                before = max([-dest * q[1] for q in h] + [0.0])
                self.pending[tid] = dict(dir=d, ts=ts, kmh=kmh, dest=dest, before=before, after=0.0)
            h.append((ts, s, float(size[i])))
            while h and ts - h[0][0] > self.HISTORY_S:
                h.popleft()
            p = self.pending.get(tid)
            if p is None:
                continue
            p["after"] = max(p["after"], p["dest"] * s)
            need = self.min_cross_lengths * float(np.median([q[2] for q in list(h)[-30:]]))
            if p["before"] + p["after"] >= need:
                del self.pending[tid]
                if (tid, p["dir"]) not in self.seen:
                    events.append(self._count(tid, p["dir"], cls, p["ts"], p["kmh"]))
            elif ts - p["ts"] > self.PENDING_S:
                del self.pending[tid]
        return events

    def _count(self, tid: int, d: str, cls: str, ts: float, kmh) -> CrossingEvent:
        self.seen.add((tid, d))
        self.totals[d][cls] += 1
        return CrossingEvent(self.id, tid, cls, d, ts, kmh)

    def forget(self, tid: int):
        self.seen.discard((tid, "in"))
        self.seen.discard((tid, "out"))
        self.hist.pop(tid, None)
        self.pending.pop(tid, None)          # ended before really crossing: not a crossing
        # sv.LineZone keeps a per-ID side history for ever: drop it (memory, and a reused
        # ID must never inherit another vehicle's side of the line)
        getattr(self.zone, "crossing_state_history", {}).pop(tid, None)

    def keep_only(self, open_ids: set[int]):
        """Drop per-track state of tracks that are gone (bounded memory for 24/7 runs)."""
        hist = getattr(self.zone, "crossing_state_history", {})
        for d in (hist, self.hist, self.pending):
            for tid in [t for t in d if t not in open_ids]:
                d.pop(tid, None)
        self.seen = {k for k in self.seen if k[0] in open_ids}

    def reset_tracks(self):
        """Stream discontinuity: forget every track's crossing state, keep the totals."""
        self.seen.clear()
        self.hist.clear()
        self.pending.clear()
        hist = getattr(self.zone, "crossing_state_history", None)
        if hist is not None:
            hist.clear()


class ZoneMonitor:
    def __init__(self, zone_id: str, polygon, kind: str = "generic", kinds=None):
        self.id, self.kind = zone_id, kind            # kind: the main one (colour)
        self.kinds = list(kinds) if kinds else [kind]
        self.polygon = np.asarray(polygon, dtype=np.int64)
        self.zone = sv.PolygonZone(polygon=self.polygon, triggering_anchors=[ANCHOR])

    @classmethod
    def from_cfg(cls, z) -> "ZoneMonitor":
        return cls(z.id, z.polygon, z.kind, z.kinds)

    def update(self, det: sv.Detections) -> np.ndarray:
        """Boolean mask: which detections have their anchor inside the zone."""
        if len(det) == 0:
            return np.zeros(0, bool)
        return self.zone.trigger(det)


class ODTracker:
    """Origin-destination (turning movement) counts from arm zones.

    origin = first arm a track was seen in, destination = last arm. Recorded
    when the track is finalised. Tracks that touch only one arm are not counted.
    """

    def __init__(self):
        self.first: dict[int, str] = {}
        self.last: dict[int, str] = {}
        self.od: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))

    def update(self, det: sv.Detections, arm_masks: dict[str, np.ndarray]):
        for zid, mask in arm_masks.items():
            for tid in det.tracker_id[mask]:
                t = int(tid)
                self.first.setdefault(t, zid)
                self.last[t] = zid

    def reset_tracks(self):
        self.first.clear()
        self.last.clear()

    def finalize(self, tid: int, cls: str | None) -> tuple[str | None, str | None]:
        """cls=None records nothing (e.g. a track that ended up voted 'person')."""
        o, d = self.first.pop(tid, None), self.last.pop(tid, None)
        if cls is not None and o is not None and d is not None and o != d:
            self.od[(o, d)][cls] += 1
        return o, d
