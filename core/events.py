"""Event rules with snapshot evidence (spec section 12).

overspeed      track median > limit + tolerance (decided when the track ends;
               the crop is captured at the moment of its highest live speed)
wrong_way      crossing a line in its forbidden direction
stopped        speed < stopped_speed for > stopped_seconds outside stop_allowed zones
congestion     area-based with LOW/MEDIUM/HIGH levels (core/congestion.py); the old rule
               (line congestion index > threshold for N bins) only if congestion_lines_alert
pedestrian     person anchor in a carriageway zone and not in a crossing zone (drawn zones), or
               automatically: standing in / walking along the road learned from traffic
health         frozen image
daynight       state change (emitted by the worker)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import math

import cv2
import numpy as np


@dataclass
class Event:
    ts: float
    type: str
    track_id: int | None = None
    severity: str = "info"
    payload: dict = field(default_factory=dict)


def crop(img: np.ndarray, xyxy, pad: float = 0.25) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = map(float, xyxy)
    px, py = (x2 - x1) * pad + 8, (y2 - y1) * pad + 8
    x1, y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
    x2, y2 = int(min(w, x2 + px)), int(min(h, y2 + py))
    return img[y1:y2, x1:x2].copy()


class EventEngine:
    def __init__(self, cfg, camera_id: str, lines_cfg, zone_kinds: dict[str, set[str] | str]):
        self.cfg, self.cam = cfg, camera_id
        self.limit = None
        self.forbidden = {l.id: l.forbidden_direction for l in lines_cfg if l.forbidden_direction}
        # zone id -> its kinds (a zone can be e.g. an arm AND a carriageway)
        self.zone_kinds = {z: {k} if isinstance(k, str) else set(k) for z, k in zone_kinds.items()}
        self.snap_dir = Path(cfg.snapshot_dir) / camera_id
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        self.best_crop: dict[int, tuple[float, np.ndarray]] = {}   # overspeed evidence
        self.slow_since: dict[int, float] = {}
        self.stopped_fired: set[int] = set()
        self.ped_fired: set[int] = set()
        self.cong_run: dict[str, int] = {}
        self.cong_active: set[str] = set()
        self._prev_small = None
        self._frozen_since: float | None = None
        self._frozen_fired = False

    def reset_tracks(self):
        """Stream discontinuity: per-track state (call after the open tracks were finalised)."""
        self.best_crop.clear()
        self.slow_since.clear()
        self.stopped_fired.clear()
        self.ped_fired.clear()
        self._prev_small = None
        self._frozen_since, self._frozen_fired = None, False

    def set_speed_limit(self, limit_kmh: float, tolerance_kmh: float):
        self.limit = limit_kmh + tolerance_kmh
        self.limit_kmh = limit_kmh

    def _snap(self, img, name: str) -> str:
        p = self.snap_dir / f"{name}.jpg"
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return str(p)

    # ---- per frame -------------------------------------------------------
    def on_frame(self, img, det, ts: float, speeds: np.ndarray,
                 zone_masks: dict[str, np.ndarray]) -> list[Event]:
        if not self.cfg.enabled:
            return []
        out: list[Event] = []
        n = len(det)
        cls = det.data.get("stable_class", np.array([], dtype=object)) if n else []
        stop_ok = np.zeros(n, bool)
        carriage = np.zeros(n, bool)
        crossing = np.zeros(n, bool)
        for zid, m in zone_masks.items():
            ks = self.zone_kinds.get(zid, ())
            if "stop_allowed" in ks:
                stop_ok |= m
            if "carriageway" in ks:
                carriage |= m
            if "crossing" in ks:
                crossing |= m
        for i in range(n):
            tid, c, s = int(det.tracker_id[i]), str(cls[i]), speeds[i]
            if c == "person":
                if carriage[i] and not crossing[i] and tid not in self.ped_fired:
                    self.ped_fired.add(tid)
                    out.append(Event(ts, "pedestrian_on_carriageway", tid, "warning", {
                        "snapshot": self._snap(crop(img, det.xyxy[i]), f"ped_{tid}_{ts:.1f}")}))
                continue
            if not np.isfinite(s):
                continue
            # overspeed evidence: keep the crop at the highest live speed above the limit
            if self.limit is not None and s > self.limit:
                best = self.best_crop.get(tid)
                if best is None or s > best[0]:
                    self.best_crop[tid] = (float(s), crop(img, det.xyxy[i]))
            # stopped vehicle
            if s < self.cfg.stopped_speed_kmh and not stop_ok[i]:
                t0 = self.slow_since.setdefault(tid, ts)
                if ts - t0 >= self.cfg.stopped_seconds and tid not in self.stopped_fired:
                    self.stopped_fired.add(tid)
                    out.append(Event(ts, "stopped", tid, "warning", {
                        "cls": c, "stopped_s": round(ts - t0, 1),
                        "snapshot": self._snap(crop(img, det.xyxy[i]), f"stopped_{tid}_{ts:.1f}")}))
            else:
                self.slow_since.pop(tid, None)
        out += self._health(img, ts)
        return out

    # mean thumbnail change below which the image counts as frozen. Dark scenes have little
    # sensor noise left after the camera's noise reduction, so a static night view looked
    # "frozen"; there only (near) identical frames count, i.e. a repeating decoder.
    FROZEN_DIFF, FROZEN_DIFF_DARK, DARK_LEVEL = 0.3, 0.02, 40.0

    def _health(self, img, ts) -> list[Event]:
        small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (64, 36))
        limit = self.FROZEN_DIFF if float(small.mean()) >= self.DARK_LEVEL else self.FROZEN_DIFF_DARK
        frozen = self._prev_small is not None and \
            float(np.mean(cv2.absdiff(small, self._prev_small))) < limit
        self._prev_small = small
        if not frozen:
            self._frozen_since, self._frozen_fired = None, False
            return []
        self._frozen_since = self._frozen_since if self._frozen_since is not None else ts
        if ts - self._frozen_since >= self.cfg.health_frozen_s and not self._frozen_fired:
            self._frozen_fired = True
            return [Event(ts, "health", None, "critical", {"reason": "frozen_image"})]
        return []

    # ---- crossings, track end, bins ----------------------------------------
    def on_crossing(self, ev, img, xyxy) -> list[Event]:
        if not self.cfg.enabled or self.forbidden.get(ev.line_id) != ev.direction:
            return []
        return [Event(ev.ts, "wrong_way", ev.track_id, "critical", {
            "line_id": ev.line_id, "direction": ev.direction, "cls": ev.cls,
            "kmh": ev.speed_kmh,
            "snapshot": self._snap(crop(img, xyxy), f"wrongway_{ev.track_id}_{ev.ts:.1f}")})]

    def on_track_end(self, tid: int, cls: str, median_kmh: float | None, ts: float) -> list[Event]:
        best = self.best_crop.pop(tid, None)
        self.slow_since.pop(tid, None)
        self.stopped_fired.discard(tid)
        self.ped_fired.discard(tid)
        if (self.cfg.enabled and self.limit is not None and median_kmh is not None
                and median_kmh > self.limit):
            payload = {"cls": cls, "kmh": round(median_kmh, 1), "limit_kmh": self.limit_kmh}
            if best is not None:
                payload["peak_kmh"] = round(best[0], 1)
                payload["snapshot"] = self._snap(best[1], f"overspeed_{tid}_{ts:.1f}")
            return [Event(ts, "overspeed", tid, "warning", payload)]
        return []

    def on_bin(self, line_rows, ts: float) -> list[Event]:
        out = []
        if not getattr(self.cfg, "congestion_lines_alert", True):
            return out
        per_line: dict[str, float] = {}
        sms: dict[str, float | None] = {}             # average speed of the worse direction
        for r in line_rows:
            ci = r.get("congestion_index")
            if ci is not None and ci >= per_line.get(r["line_id"], -1.0):
                per_line[r["line_id"]] = ci
                sms[r["line_id"]] = r.get("sms_kmh")
        for line, ci in per_line.items():
            if ci > self.cfg.congestion_index:
                self.cong_run[line] = self.cong_run.get(line, 0) + 1
                if self.cong_run[line] >= self.cfg.congestion_bins and line not in self.cong_active:
                    self.cong_active.add(line)
                    s = sms.get(line)
                    out.append(Event(ts, "congestion", None, "warning",
                                     {"line_id": line, "congestion_index": round(ci, 2),
                                      "sms_kmh": None if s is None else round(float(s), 1)}))
            else:
                self.cong_run[line] = 0
                self.cong_active.discard(line)
        return out


class AutoPedestrians:
    """Pedestrian alerts without drawn zones. A person whose feet are on the road learned from
    traffic (core/roadmap.RoadMap) for `ped_auto_s` seconds raises one alert if, over that time,
    they were standing (moved < 0.5 body heights) or walking along the traffic (within 30 deg of
    the road's direction there). People crossing the road raise nothing. One alert per person:
    per track, and a new track where a person was just alerted (ID switch) is the same person."""

    ALONG_DEG, STAND_HEIGHTS, SAME_PLACE_S = 30.0, 0.5, 30.0

    def __init__(self, cfg, engine: EventEngine):
        self.cfg, self.engine = cfg, engine
        self.on_since: dict[int, float] = {}
        self.recent: list[tuple[float, float, float, float]] = []     # ts, x, y, height

    def reset(self):
        self.on_since.clear()
        self.recent.clear()

    def update(self, img, det, ts: float, persons: np.ndarray, anchors, road, hist,
               excluded: np.ndarray) -> list[Event]:
        if not (self.cfg.enabled and self.cfg.ped_auto) or road is None or not road.ready:
            return []
        out = []
        win = self.cfg.ped_auto_s
        idx = np.nonzero(persons & ~excluded)[0]
        on = road.on_road(anchors[idx]) if len(idx) else np.zeros(0, bool)
        here = set()
        for i, ok in zip(idx, on):
            tid = int(det.tracker_id[i])
            if not ok or tid in self.engine.ped_fired:
                continue
            here.add(tid)
            t0 = self.on_since.setdefault(tid, ts)
            if ts - t0 < win:
                continue
            w = hist.window(tid, win, ts)
            if w is None:
                continue
            dx, dy, dt, _ = w
            x1, y1, x2, y2 = det.xyxy[i]
            hgt = max(1.0, float(y2 - y1))
            how = None
            if math.hypot(dx, dy) < self.STAND_HEIGHTS * hgt:
                how = "standing on the road"
            else:
                axis = road.axis_at(anchors[i])
                if axis is not None:
                    d = abs((math.atan2(dy, dx) - axis + math.pi / 2) % math.pi - math.pi / 2)
                    if math.degrees(d) <= self.ALONG_DEG:
                        how = "walking along the road"
            if how is None:
                continue
            ax, ay = anchors[i]
            self.recent = [r for r in self.recent if ts - r[0] < self.SAME_PLACE_S]
            self.engine.ped_fired.add(tid)
            if any(math.hypot(ax - r[1], ay - r[2]) < 1.5 * max(hgt, r[3]) for r in self.recent):
                continue                                  # same person, new ID
            self.recent.append((ts, float(ax), float(ay), hgt))
            out.append(Event(ts, "pedestrian_on_carriageway", tid, "warning", {
                "how": how, "source": "auto", "seconds": round(ts - t0, 1),
                "snapshot": self.engine._snap(crop(img, det.xyxy[i]), f"ped_{tid}_{ts:.1f}")}))
        for tid in [t for t in self.on_since if t not in here]:
            self.on_since.pop(tid, None)                  # left the road: the clock restarts
        return out
