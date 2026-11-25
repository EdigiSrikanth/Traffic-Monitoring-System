"""Directional line counting, zone occupancy and turning movements (spec section 9)."""
from __future__ import annotations

from collections import defaultdict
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
    """

    def __init__(self, line_id: str, p1, p2, min_crossing_threshold: int = 2,
                 in_label: str = "in", out_label: str = "out"):
        self.id, self.in_label, self.out_label = line_id, in_label, out_label
        self.zone = sv.LineZone(start=sv.Point(*p1), end=sv.Point(*p2),
                                triggering_anchors=[ANCHOR],
                                minimum_crossing_threshold=min_crossing_threshold)
        self.p1, self.p2 = np.asarray(p1, float), np.asarray(p2, float)
        self.seen: set[tuple[int, str]] = set()
        self.totals: dict[str, dict[str, int]] = {"in": defaultdict(int), "out": defaultdict(int)}

    @classmethod
    def from_cfg(cls, l) -> "LineCounter":
        return cls(l.id, l.points[0], l.points[1], l.min_crossing_threshold,
                   l.in_direction_label, l.out_direction_label)

    def update(self, det: sv.Detections, ts: float,
               speeds: np.ndarray | None = None) -> list[CrossingEvent]:
        if len(det) == 0:
            return []
        crossed_in, crossed_out = self.zone.trigger(det)
        events = []
        for i, tid in enumerate(det.tracker_id):
            for flag, d in ((crossed_in[i], "in"), (crossed_out[i], "out")):
                if flag and (int(tid), d) not in self.seen:
                    self.seen.add((int(tid), d))
                    cls = str(det.data["stable_class"][i])
                    self.totals[d][cls] += 1
                    kmh = None
                    if speeds is not None and np.isfinite(speeds[i]):
                        kmh = float(speeds[i])
                    events.append(CrossingEvent(self.id, int(tid), cls, d, ts, kmh))
        return events

    def forget(self, tid: int):
        self.seen.discard((tid, "in"))
        self.seen.discard((tid, "out"))
        # sv.LineZone keeps a per-ID side history for ever: drop it (memory, and a reused
        # ID must never inherit another vehicle's side of the line)
        getattr(self.zone, "crossing_state_history", {}).pop(tid, None)

    def reset_tracks(self):
        """Stream discontinuity: forget every track's crossing state, keep the totals."""
        self.seen.clear()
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
