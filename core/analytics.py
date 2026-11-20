"""Bin aggregation keyed by source time (spec section 12).

The worker feeds crossings, per-frame zone samples and queue lengths; `flush`
returns rows for flow_1m (per class), line_1m (per line+direction) and zone_1m.
15-minute / hourly views are TimescaleDB continuous aggregates, not computed here.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime

import numpy as np

LOS_LETTERS = "ABCDEF"


def los_from_vc(vc: float | None, bounds: list[float]) -> str | None:
    if vc is None:
        return None
    for letter, ub in zip(LOS_LETTERS, bounds):
        if vc <= ub:
            return letter
    return "F"


def space_mean_speed(v) -> float | None:
    v = np.asarray([x for x in v if x and x > 0.5], float)   # ignore ~stationary
    return float(len(v) / np.sum(1.0 / v)) if len(v) else None


class MinuteAggregator:
    def __init__(self, camera_id: str, pcu: dict[str, float], bin_s: int = 60,
                 line_capacity: dict[str, float] | None = None,
                 zone_length_m: dict[str, float] | None = None,
                 free_flow_kmh: float = 50.0, los_bounds: list[float] | None = None):
        self.cam, self.pcu, self.bin_s = camera_id, pcu, bin_s
        self.capacity = line_capacity or {}
        self.zone_len = zone_length_m or {}
        self.free_flow = free_flow_kmh
        self.los_bounds = los_bounds or [0.6, 0.7, 0.8, 0.9, 1.0]
        self.last_cross_ts: dict[tuple[str, str], float] = {}   # persists across bins
        self.reset()

    def reset(self):
        self.counts = defaultdict(int)          # (line, dir, cls) -> n
        self.cls_speeds = defaultdict(list)     # (line, dir, cls) -> [kmh]
        self.speeds = defaultdict(list)         # (line, dir) -> [kmh]
        self.headways = defaultdict(list)       # (line, dir) -> [s]
        self.occ = defaultdict(list)            # zone -> [n inside per frame]
        self.queue = defaultdict(list)          # zone -> [m per frame]

    def add_crossing(self, ev):
        key = (ev.line_id, ev.direction)
        self.counts[(ev.line_id, ev.direction, ev.cls)] += 1
        if ev.speed_kmh is not None and ev.speed_kmh > 0:
            self.speeds[key].append(ev.speed_kmh)
            self.cls_speeds[(ev.line_id, ev.direction, ev.cls)].append(ev.speed_kmh)
        prev = self.last_cross_ts.get(key)
        if prev is not None and ev.ts > prev:
            self.headways[key].append(ev.ts - prev)
        self.last_cross_ts[key] = ev.ts

    def add_occupancy(self, zone_id: str, n: int):
        self.occ[zone_id].append(n)

    def add_queue(self, zone_id: str, metres: float):
        self.queue[zone_id].append(metres)

    def flush(self, bucket: datetime, line_ids=(), zone_ids=()):
        """Close the bin starting at `bucket`. Lines/zones with no traffic still get rows."""
        hours = self.bin_s / 3600.0
        flow_rows, line_rows, zone_rows = [], [], []
        for (line, d, cls), n in sorted(self.counts.items()):
            v = self.cls_speeds.get((line, d, cls), [])
            flow_rows.append(dict(
                bucket=bucket, camera_id=self.cam, line_id=line, direction=d, cls=cls,
                volume=n, pcu=n * self.pcu.get(cls, 1.0),
                tms_kmh=float(np.mean(v)) if v else None,
                sms_kmh=space_mean_speed(v),
                p85_kmh=float(np.percentile(v, 85)) if v else None))
        for line in line_ids:
            for d in ("in", "out"):
                vol = sum(n for (l, dd, _), n in self.counts.items() if l == line and dd == d)
                pcu = sum(n * self.pcu.get(c, 1.0) for (l, dd, c), n in self.counts.items()
                          if l == line and dd == d)
                v, hw = self.speeds.get((line, d), []), self.headways.get((line, d), [])
                sms = space_mean_speed(v)
                cap = self.capacity.get(line)
                vc = (pcu / hours) / cap if cap else None
                line_rows.append(dict(
                    bucket=bucket, camera_id=self.cam, line_id=line, direction=d,
                    volume=vol, pcu=pcu, flow_vph=vol / hours, pcu_vph=pcu / hours,
                    sms_kmh=sms, p85_kmh=float(np.percentile(v, 85)) if v else None,
                    mean_headway_s=float(np.mean(hw)) if hw else None,
                    vc_ratio=vc, los=los_from_vc(vc, self.los_bounds),
                    congestion_index=(max(0.0, 1 - sms / self.free_flow)
                                      if sms is not None and vol > 0 else None)))
        for z in zone_ids:
            o, q = self.occ.get(z, []), self.queue.get(z, [])
            mean_occ = float(np.mean(o)) if o else 0.0
            L = self.zone_len.get(z)
            zone_rows.append(dict(
                bucket=bucket, camera_id=self.cam, zone_id=z, mean_occ=mean_occ,
                max_occ=int(max(o)) if o else 0,
                density_vpkm=mean_occ / (L / 1000.0) if L else None,
                queue_m=float(np.mean(q)) if q else None,
                queue_max_m=float(np.max(q)) if q else None))
        self.reset()
        return flow_rows, line_rows, zone_rows
