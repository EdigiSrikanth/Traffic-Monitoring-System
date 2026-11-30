"""One camera, end to end (spec section 13).

read -> day/night -> detect -> track -> vote class -> speed -> zones/OD/queue
-> line crossings -> events -> finalise lost tracks -> minute bins -> sinks + overlay data

The worker only does AI and analytics. It never draws: boxes, labels and the info card
are drawn by the dashboard over the original video from out/<cam>/overlay/ (see
services/overlay.py). `--burn-in` writes an annotated MP4 for offline QA only (CPU encode).

    ./run.sh -m services.worker configs/cameras/<cam>.yaml [--sink csv|db|both] [--burn-in]
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import signal
import subprocess
import threading
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from core.analytics import MinuteAggregator
from core.calibration import ViewTransformer
from core.config import CameraCfg, load_camera
from core.counting import ANCHOR, LineCounter, ODTracker, ZoneMonitor
from core.daynight import DayNightClassifier, enhance_night
from core.detector import Detector
from core.congestion import AreaCongestion
from core.events import AutoPedestrians, Event, EventEngine
from core.roadmap import CameraMotion, RoadMap, TrackHistory
from core.source import open_source
from core.speed import SpeedEstimator
from core.tracker import ClassVoter, make_tracker
from services.overlay import OverlayWriter
from services.sink import Sink, build_sink

log = logging.getLogger("worker")


# --------------------------------------------------------------------------- helpers
def file_creation_time(uri: str) -> datetime | None:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags=creation_time",
                              "-of", "default=nw=1:nk=1", uri],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return datetime.fromisoformat(out.replace("Z", "+00:00")) if out else None
    except Exception:
        return None


# CPU encoder: the GPU is reserved for AI. Only used by the --burn-in QA option.
CPU_ENCODER = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"]


class VideoOut:
    """Burned-in QA MP4 through an ffmpeg pipe (CPU x264; never used by the dashboard)."""

    def __init__(self, path: Path, fps: float, w: int, h: int):
        enc = CPU_ENCODER
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{w}x{h}", "-r", f"{fps:.5f}", "-i", "-", *enc,
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        log.info("video out: %s via %s", path, enc[1])

    def write(self, img):
        self.proc.stdin.write(img.tobytes())

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=300)


@dataclass
class TrackInfo:
    first_ts: float
    last_ts: float
    last_xyxy: np.ndarray = field(default_factory=lambda: np.zeros(4))


class StageTimer:
    def __init__(self):
        self.t = defaultdict(list)

    def add(self, name, dt):
        self.t[name].append(dt * 1000)

    def summary(self):
        return {k: {"p50_ms": round(float(np.percentile(v, 50)), 2),
                    "p95_ms": round(float(np.percentile(v, 95)), 2)} for k, v in self.t.items()}


def _dist_point_line(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = b - a
    return np.abs(d[0] * (pts[:, 1] - a[1]) - d[1] * (pts[:, 0] - a[0])) / (np.hypot(*d) + 1e-9)


# --------------------------------------------------------------------------- pipeline
class Pipeline:
    def __init__(self, cfg: CameraCfg, sink: Sink, fps: float, frame_w: int, frame_h: int,
                 base_time: datetime, detector: Detector | None = None):
        self.cfg, self.sink, self.fps, self.base = cfg, sink, fps, base_time
        self.frame_w, self.frame_h = frame_w, frame_h
        self.det_model = detector or Detector.from_cfg(cfg.model)
        self.tracker = make_tracker(cfg.tracker, fps)
        self.voter = ClassVoter()
        self.lines = [LineCounter.from_cfg(l) for l in cfg.lines]
        self.zones = [ZoneMonitor.from_cfg(z) for z in cfg.zones]
        self.zone_cfg = {z.id: z for z in cfg.zones}
        self.od = ODTracker()
        self.vt = self._make_transformer(cfg, frame_w, frame_h)
        if getattr(self.vt, "report", {}).get("size_check_needed") and cfg.source.type == "file":
            from core.selfcal import vehicle_size_scale
            try:
                size = vehicle_size_scale(cfg.source.uri, self.vt, self.det_model, cfg.source.start_s or 0.0,
                                          cfg.source.end_s)
                log.info("speed: vehicle-size scale check %s", size)
            except Exception as exc:          # a failed check keeps the barometric height
                log.warning("speed: vehicle-size scale check failed: %s", exc)
            self.vt = self._make_transformer(cfg, frame_w, frame_h)
        # a track re-matched after longer than the tracker can keep a lost track is a
        # discontinuity (reconnect or resurrected ID): never fit a speed across it
        max_gap = max(cfg.tracker.lost_track_seconds, cfg.daynight.night.lost_track_seconds) + 0.5
        self.speed = (SpeedEstimator(self.vt, fps, cfg.speed.window_s, cfg.speed.min_track_s,
                                     cfg.speed.ema, cfg.speed.max_jump_m, max_gap_s=max_gap)
                      if self.vt else None)
        dn = cfg.daynight
        roi = self.zone_cfg[dn.roi].polygon if dn.roi else None
        self.dn = DayNightClassifier(roi, dn.night_below, dn.day_above, dn.hold_s,
                                     dn.headlight_share) if dn.enabled else None
        self.state, self.next_dn = "day", 0.0
        a = cfg.analytics
        self.count_classes = set(a.count_classes) if a.count_classes else None
        self.agg = MinuteAggregator(cfg.id, a.pcu, a.bin_s,
                                    {l.id: l.capacity_vph for l in cfg.lines if l.capacity_vph},
                                    {z.id: z.length_m for z in cfg.zones if z.length_m},
                                    a.free_flow_kmh, a.los_vc_bounds)
        self.events = EventEngine(cfg.events, cfg.id, cfg.lines,
                                  {z.id: set(z.kinds) for z in cfg.zones})
        if self.speed:
            self.events.set_speed_limit(cfg.speed.limit_kmh, cfg.speed.tolerance_kmh)
        # learned without drawing: where vehicles drive, how each track moves, drone movement
        ev = cfg.events
        self.hist = TrackHistory()
        self.road = RoadMap(frame_w, frame_h)
        self.cam_motion = CameraMotion()
        self.view_resets: list[float] = []         # video times the view moved (road density epochs)
        self.ground_h: list[dict] = []             # image -> ground homography per epoch (hexagons)
        self._ground_try = -1e9
        self.area_cong = AreaCongestion(ev) if ev.enabled and ev.congestion_area else None
        self.auto_ped = AutoPedestrians(ev, self.events)
        self.stop_zone_ids = [z.id for z in cfg.zones if z.has("stop_allowed")]
        self.ped_excl_zone_ids = [z.id for z in cfg.zones if z.has("stop_allowed") or z.has("crossing")]
        self._road_tick = 0
        # queue length: stop line endpoints (pixels) per zone, mapped to metres each frame
        self.stop_lines_px = {}
        if self.vt:
            for z in cfg.zones:
                if z.stop_line:
                    l = next(l for l in cfg.lines if l.id == z.stop_line)
                    self.stop_lines_px[z.id] = np.array(l.points, float)
        self.annot = None                       # only built for --burn-in
        self.tracks: dict[int, TrackInfo] = {}
        self.finalized: OrderedDict[int, None] = OrderedDict()   # bounded: finished IDs
        self.n_resurrected = 0          # detections of an already-finished ID (dropped)
        self.n_gaps = 0
        self.next_sweep = 0.0
        self.cur_bucket: datetime | None = None
        self.timer = StageTimer()
        self.n_events = defaultdict(int)
        self.n_vehicles = 0
        self.next_live = 0.0
        self.last_events: list[dict] = []
        self.last_det = None
        self.last_speeds = np.zeros(0)
        self.last_img = None
        self.evidence = None                    # services.evidence.EvidenceRecorder (set by run)

    @staticmethod
    def _make_transformer(cfg: CameraCfg, w: int, h: int):
        """Manual calibration if given; else automatic (DJI telemetry, then car size)."""
        if cfg.calibration:
            return ViewTransformer.from_cfg(cfg.calibration)
        if not cfg.speed.auto:
            return None
        if cfg.source.type == "file":
            from core.telemetry import parse_dji_srt
            tele = parse_dji_srt(cfg.source.uri)
            if tele is not None:
                return Pipeline._telemetry_transformer(cfg, tele, w, h)
        from core.telemetry import VehicleSizeTransformer
        log.info("speed: no calibration or telemetry; approximating scale from car sizes")
        return VehicleSizeTransformer(w, h)

    @staticmethod
    def _telemetry_transformer(cfg: CameraCfg, tele: dict, w: int, h: int):
        """Telemetry geometry with MEASURED camera intrinsics and a verified height above road."""
        from core.selfcal import measure_height, reference_scale
        from core.telemetry import TelemetryTransformer, read_camera_model
        s = cfg.speed
        model = read_camera_model(cfg.source.uri)
        mk = lambda off, note: TelemetryTransformer(tele, w, h, s.hfov_deg, off, s.min_elevation_deg,
                                                    s.max_range_m, model, note)
        T = mk(0.0, "barometric")
        t0 = cfg.source.start_s or 0.0
        T.set_time(t0)
        report = {"camera_model": model, "f_px": round(T.f, 1), "k1": T.k1, "intrinsics": T.intrinsics_note}
        seg = (tele["t"] >= t0) & (tele["t"] <= (cfg.source.end_s or tele["t"][-1]))
        seg = seg if seg.any() else np.ones(len(tele["t"]), bool)
        site = None
        if s.height_source == "auto":                  # a take-off height entered for this place before
            from services import sites
            site = sites.lookup(float(np.median(tele["lat"][seg])), float(np.median(tele["lon"][seg])))
        if s.height_source == "takeoff" or site:
            th = s.takeoff_height_m if s.height_source == "takeoff" else float(site["takeoff_height_m"])
            off = -th
            note = (f"manual: take-off point {th:g} m above the road" if s.height_source == "takeoff"
                    else f"manual: take-off point {th:g} m above the road (saved for this place from {site.get('name') or site.get('camera_id')})")
        elif s.height_source == "height" and s.height_m:
            off = float(np.median(tele["rel_alt"][seg])) - s.height_m
            note = f"manual: {s.height_m:g} m above the road"
        elif s.height_source == "manual":
            off, note = s.ground_offset_m, f"manual offset {s.ground_offset_m:+.1f} m"
        elif s.height_source == "reference" and s.reference is not None:
            r = s.reference
            scale = reference_scale(T, r.points, r.length_m, r.t)
            T.set_time(r.t)
            off = float(T.alt) * (1 - scale)
            note = f"from {r.length_m:g} m reference"
            report["reference_scale"] = round(scale, 4)
        else:
            cal = measure_height(cfg.source.uri, tele, w, h, model)
            off, note = 0.0, "barometric, not verifiable (no drone movement)"
            if cal:
                # only trust it for the same stretch of road: within 300 m of where it was measured
                seg = (tele["t"] >= t0) & (tele["t"] <= (cfg.source.end_s or tele["t"][-1]))
                e, n = float(np.median(tele["east"][seg])), float(np.median(tele["north"][seg]))
                dist = float(np.hypot(e - cal["east"], n - cal["north"]))
                report["self_calibration"] = {k: cal[k] for k in ("offset_m", "offset_iqr_m", "n_pairs")}
                report["self_calibration"]["distance_to_segment_m"] = round(dist, 1)
                if dist <= 300:
                    off = cal["offset_m"]
                    note = f"measured by motion parallax, {cal['n_pairs']} frame pairs"
                else:
                    note = "barometric (parallax measured too far from this segment)"
            if note.startswith("barometric"):
                # height not verifiable (hovering drone): check the scale against vehicle sizes.
                # rel_alt is height above the TAKE-OFF point; from a rooftop it can be far off.
                from core.selfcal import vehicle_size_scale
                size = vehicle_size_scale(cfg.source.uri, T, None)     # cached result only
                if size is None:
                    report["size_check_needed"] = True
                else:
                    report["vehicle_size_check"] = size
                    # outside the check's own spread, and enough vehicles to trust it
                    if not 0.88 <= size["ratio"] <= 1.12 and size["n"] >= 30:
                        baro = float(T.alt)
                        off = baro * (1 - size["ratio"])
                        note = (f"corrected from vehicle sizes, {size['n']} vehicles "
                                f"(barometric {baro:.0f} m was off)")
        T = mk(off, note)
        T.set_time(t0)
        report.update({"height_source": note, "ground_offset_m": round(off, 2),
                       "height_above_road_m": round(T.alt, 2), "rel_alt_m": round(T.alt + off, 2)})
        T.report = report
        log.info("speed geometry: %s", report)
        return T

    def speed_note(self) -> str:
        return self.vt.describe() if self.vt else "off (no calibration)"

    # ---- time
    def abs_time(self, ts: float) -> datetime:
        return self.base + timedelta(seconds=ts)

    def bucket_of(self, ts: float) -> datetime:
        t = self.abs_time(ts).timestamp()
        return datetime.fromtimestamp(math.floor(t / self.agg.bin_s) * self.agg.bin_s,
                                      tz=self.base.tzinfo)

    # ---- events
    def _emit(self, evs: list[Event]):
        for e in evs:
            self.n_events[e.type] += 1
            row = dict(ts=self.abs_time(e.ts), camera_id=self.cfg.id, type=e.type,
                       track_id=e.track_id, severity=e.severity, payload=e.payload)
            self.sink.event(row)
            self.last_events.append({"type": e.type, "track_id": e.track_id, **{
                k: v for k, v in e.payload.items() if k not in ("snapshot", "clip")}})
            log.info("event %s track=%s %s", e.type, e.track_id,
                     {k: v for k, v in e.payload.items() if k != "snapshot"})

    def _set_state(self, state: str, ts: float, initial: bool):
        self.state = state
        m, n = self.cfg.model, self.cfg.daynight.night
        if state == "night":
            self.det_model.set_profile(n.conf_default, n.conf_per_class if n.conf_per_class
                                       is not None else m.conf_per_class)
            self.tracker.set_lost_seconds(n.lost_track_seconds)
        else:
            self.det_model.set_profile(m.conf_default, m.conf_per_class)
            self.tracker.set_lost_seconds(self.cfg.tracker.lost_track_seconds)
        self._emit([Event(ts, "daynight", None, "info", {
            "state": state, "initial": initial, "brightness": round(self.dn.level, 1),
            "headlight_share": round(self.dn.sat_share, 4)})])

    # ---- track lifecycle
    def _finalize(self, tid: int, info: TrackInfo):
        cls = self.voter.get(tid)
        med, mx = self.speed.finalize(tid) if self.speed else (None, None)
        origin, dest = self.od.finalize(tid, cls if cls != "person" else None)
        for lc in self.lines:
            lc.forget(tid)
        self._emit(self.events.on_track_end(tid, cls, med, info.last_ts))
        self.voter.forget(tid)
        self.finalized[tid] = None
        if len(self.finalized) > 50000:
            self.finalized.popitem(last=False)
        dur = info.last_ts - info.first_ts
        if dur >= 0.3:
            self.n_vehicles += cls != "person"
            self.sink.vehicle(dict(end_ts=self.abs_time(info.last_ts), camera_id=self.cfg.id,
                                   track_id=tid, cls=cls, median_kmh=med, max_kmh=mx,
                                   origin_zone=origin, dest_zone=dest, duration_s=dur))

    def _finalize_lost(self, ts: float, force: bool = False):
        """A vehicle is finished when the TRACKER has dropped its ID (one clock, so an ID can
        never come back after its row was written). Trackers that cannot report their IDs
        fall back to the time rule. A hard cap guards against a tracker that never lets go."""
        lost_s = self.tracker.lost_s + 0.5
        active = None if force else self.tracker.active_ids()
        for tid, info in list(self.tracks.items()):
            idle = ts - info.last_ts
            if force:
                gone = True
            elif active is not None:
                gone = (tid not in active and idle > 0) or idle > 4 * lost_s + 2.0
            else:
                gone = idle > lost_s
            if gone:
                self._finalize(tid, info)
                del self.tracks[tid]

    def on_discontinuity(self, last_ts: float, ts: float, epoch: int):
        """Live stream break (reconnect, timestamp jump). Positions and IDs before it are not
        comparable with those after it: record every open vehicle with what was measured
        BEFORE the break, then start tracking, speed and crossing state from scratch. Line
        totals, bins and the OD matrix are kept."""
        self._finalize_lost(last_ts, force=True)
        self.tracker.reset()                 # IDs stay unique (adapter offsets them)
        if self.speed:
            self.speed.reset()
        for lc in self.lines:
            lc.reset_tracks()
        self.od.reset_tracks()
        self.voter.votes.clear()
        self.events.reset_tracks()
        self._emit(self._view_reset(ts, "stream gap"))
        self.n_gaps += 1
        log.warning("stream discontinuity #%d (epoch %d): %.2f s gap at ts=%.2f; tracks reset",
                    self.n_gaps, epoch, ts - last_ts, ts)
        self._emit([Event(ts, "stream_gap", None, "warning",
                          {"gap_s": round(ts - last_ts, 2), "epoch": epoch})])

    def _sweep(self):
        """Drop per-track state of IDs that are no longer open (state a track can leave
        behind without being finalised: never-confirmed IDs, edge cases). Bounded memory
        for 24/7 runs."""
        open_ids = set(self.tracks)
        if self.speed:
            for d in (self.speed.hist, self.speed.smooth, self.speed.samples, self.speed.track,
                      self.speed.done_segs, self.speed.last_seen, self.speed.world):
                for tid in [t for t in d if t not in open_ids]:
                    d.pop(tid, None)
        for tid in [t for t in self.voter.votes if t not in open_ids]:
            self.voter.forget(tid)
        for d in (self.od.first, self.od.last):
            for tid in [t for t in d if t not in open_ids]:
                d.pop(tid, None)
        for lc in self.lines:
            lc.keep_only(open_ids)
        ev = self.events
        for d in (ev.best_crop, ev.slow_since):
            for tid in [t for t in d if t not in open_ids]:
                d.pop(tid, None)
        ev.stopped_fired &= open_ids
        ev.ped_fired &= open_ids
        self.hist.keep_only(open_ids)

    # ---- area congestion and automatic pedestrian alerts (no drawn zones needed)
    def _union(self, masks: dict, ids: list[str], n: int) -> np.ndarray:
        m = np.zeros(n, bool)
        for zid in ids:
            m |= masks.get(zid, False)
        return m

    def _scene(self, img, det, ts, speeds, anchors, masks, is_veh) -> list[Event]:
        out: list[Event] = []
        if not self.ground_h and ts - self._ground_try > 5.0:      # until a ground scale is known
            self._ground_try = ts
            self._record_ground(ts)
        if self.cam_motion.update(img, det.xyxy if len(det) else None):
            self.view_resets.append(round(float(ts), 3))
            self._record_ground(ts)
            out += self._view_reset(ts, "camera moved")
        n = len(det)
        if n == 0:
            return out + (self.area_cong.update(ts, [], np.zeros((0, 4)), [], [], [], [])
                          if self.area_cong else [])
        tids = det.tracker_id
        xyxy = det.xyxy
        sizes = np.maximum(xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1])
        self.hist.update(ts, tids, anchors, sizes)
        rel = np.array([self.hist.rel_speed(int(t), ts) for t in tids])
        self._road_tick += 1
        if self._road_tick % 3 == 0:                 # learn the road from moving vehicles
            for i in np.nonzero(is_veh & np.nan_to_num(rel > 0.3))[0]:
                w = self.hist.window(int(tids[i]), 1.0, ts)
                if w is not None:
                    self.road.add(int(tids[i]), xyxy[i], w[0], w[1])
        if self.area_cong is not None:
            stop = self._union(masks, self.stop_zone_ids, n)
            moved = np.array([int(t) in self.hist.moved for t in tids], bool)
            counted = is_veh & ~stop & (moved | self.road.on_road(anchors))
            first = np.array([self.tracks[int(t)].first_ts if int(t) in self.tracks else ts for t in tids])
            evs = self.area_cong.update(ts, tids, xyxy, det.data["stable_class"], speeds, rel, counted, first)
            for e in evs:
                if e.type == "congestion":
                    self._congestion_evidence(e)
            out += evs
        out += self.auto_ped.update(img, det, ts, ~is_veh, anchors, self.road, self.hist,
                                    self._union(masks, self.ped_excl_zone_ids, n))
        return out

    def _record_ground(self, ts: float):
        """Image -> ground homography of the current view (hexagon heatmap, core/hexgrid.py)."""
        if self.vt is None:
            return
        try:
            from core.hexgrid import fit_ground_h
            Hm = fit_ground_h(self.vt.to_world, self.frame_w, self.frame_h)
        except Exception as exc:
            log.debug("ground transform not recorded: %s", exc)
            return
        if Hm is not None:
            self.ground_h.append({"t": round(float(ts), 3), "H": Hm.tolist()})

    def _view_reset(self, ts: float, reason: str) -> list[Event]:
        """Image positions learned so far are no longer valid (drone moved, stream broke)."""
        self.road.reset()
        self.hist.reset()
        self.auto_ped.reset()
        self.cam_motion.reset()
        log.info("view reset at %.1f s: %s", ts, reason)
        return self.area_cong.reset(ts, reason) if self.area_cong else []

    def _flush_bins(self, upto_ts: float, force: bool = False):
        b = self.bucket_of(upto_ts)
        if self.cur_bucket is None:
            self.cur_bucket = b
            return
        if b == self.cur_bucket and not force:
            return
        flow, lines, zones = self.agg.flush(self.cur_bucket, [l.id for l in self.cfg.lines],
                                            [z.id for z in self.cfg.zones])
        self.sink.bins(flow, lines, zones)
        evs = self.events.on_bin(lines, upto_ts)
        for e in evs:
            if e.type == "congestion":
                self._congestion_evidence(e)
        self._emit(evs)
        self.cur_bucket = b

    def _congestion_evidence(self, e: Event):
        """A jam is a whole road, not one vehicle: attach a full-frame photo (boxes, lines,
        header) and a clip of the last seconds, both cut from what was already analysed."""
        ev, cfg = self.evidence, self.cfg.events
        if ev is None or self.last_img is None:
            return
        from services.evidence import stamp
        p = e.payload
        lines = [(l.points[0], l.points[1]) for l in self.cfg.lines]
        polys, clip_ok = [], True
        if "level" in p:                     # area congestion
            kmh = f"   median {p['median_kmh']:.0f} km/h" if p.get("median_kmh") is not None else ""
            header = [f"CONGESTION {p['level']}   {p['vehicles']} vehicles stuck   {p['duration_s']:.0f} s{kmh}",
                      f"{self.cfg.name or self.cfg.id}   {stamp(self.abs_time(e.ts))}"]
            name = f"congestion_jam{p['jam_id']}_{p['level'].lower()}_{e.ts:.1f}"
            polys = [p["polygon"]]
            clip_ok = p["level"] != "LOW"    # a clip for MEDIUM / HIGH; LOW gets the photo
        else:                                # old count-line rule
            avg = f"avg {p['sms_kmh']:.0f} km/h" if p.get("sms_kmh") is not None else "avg speed n/a"
            header = [f"CONGESTION   line {p['line_id']}   index {p['congestion_index']:.2f}   {avg}",
                      f"{self.cfg.name or self.cfg.id}   {stamp(self.abs_time(e.ts))}"]
            name = f"congestion_{p['line_id']}_{e.ts:.1f}"
        base = ev.out_dir / self.cfg.id
        try:
            if cfg.congestion_photo:
                p["snapshot"] = ev.photo(self.last_img, self.last_det, self.last_speeds, self.limit_kmh,
                                         lines, header, base / f"{name}.jpg", polys)
            if cfg.congestion_clip_s > 0 and clip_ok:
                clip = ev.request_clip(e.ts - cfg.congestion_clip_s, e.ts, base / f"{name}.mp4", header, lines,
                                       polys)
                if clip:
                    p["clip"] = clip
                    p["clip_s"] = cfg.congestion_clip_s
        except Exception as exc:              # evidence must never stop the analysis
            log.warning("congestion evidence failed: %s", exc)

    # ---- one frame
    @property
    def limit_kmh(self) -> float | None:
        return self.cfg.speed.limit_kmh + self.cfg.speed.tolerance_kmh if self.speed else None

    def process(self, img: np.ndarray, ts: float, burn_in: bool = False) -> np.ndarray | None:
        """AI + analytics for one frame. Returns a drawn frame only for the --burn-in QA video."""
        T = time.perf_counter
        cfg = self.cfg
        # day/night, once per sample period
        if self.dn and ts >= self.next_dn:
            state, changed = self.dn.update(img, ts)
            if changed:
                self._set_state(state, ts, initial=self.next_dn == 0.0)
            self.next_dn = ts + cfg.daynight.sample_every_s
        inp = enhance_night(img) if (self.state == "night" and cfg.daynight.night.enhance) else img

        t0 = T(); det = self.det_model([inp])[0]; self.timer.add("detect", T() - t0)
        t0 = T(); det = self.tracker.update(det, ts, frame=inp); self.timer.add("track", T() - t0)
        t0 = T()
        if len(det) and self.finalized:
            back = np.array([int(t) in self.finalized for t in det.tracker_id], bool)
            if back.any():               # an ID whose vehicle row is already written: never recount
                self.n_resurrected += int(back.sum())
                det = det[~back]
        if len(det):
            det = self.voter.update(det)
        else:
            det.data["stable_class"] = np.array([], dtype=object)
        anchors = det.get_anchors_coordinates(ANCHOR) if len(det) else np.zeros((0, 2))
        if self.vt is not None and self.vt.dynamic:
            self.vt.set_time(ts)                 # camera pose of this frame
        if hasattr(self.vt, "observe"):
            self.vt.observe(det)                 # car-size scale learning
        if self.speed and len(det):
            x1, y1, x2, y2 = det.xyxy.T          # boxes cut by the frame edge have a wrong anchor
            border = (x1 <= 2) | (y1 <= 2) | (x2 >= self.frame_w - 3) | (y2 >= self.frame_h - 3)
            speeds = self.speed.update(det, ts, anchors, skip=border)
        else:
            speeds = np.full(len(det), np.nan)

        for i, tid in enumerate(det.tracker_id if len(det) else []):
            tid = int(tid)
            info = self.tracks.get(tid)
            if info is None:
                info = self.tracks[tid] = TrackInfo(ts, ts)
            info.last_ts, info.last_xyxy = ts, det.xyxy[i]

        cls = det.data["stable_class"]
        is_veh = np.array([c != "person" for c in cls], bool)
        counted = (np.array([c in self.count_classes for c in cls], bool)
                   if self.count_classes else is_veh)

        # zones: occupancy, OD, queue
        masks = {zm.id: zm.update(det) for zm in self.zones}
        for zid, m in masks.items():
            self.agg.add_occupancy(zid, int((m & is_veh).sum()))
        arms = {zid: m & is_veh for zid, m in masks.items() if self.zone_cfg[zid].has("arm")}
        if arms and len(det):
            self.od.update(det, arms)
        for zid, line_px in self.stop_lines_px.items():
            a, b = self.vt.to_world(line_px)
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                continue
            m = masks[zid] & is_veh & (np.nan_to_num(speeds, nan=99) < cfg.analytics.queue_speed_kmh)
            q = 0.0
            if m.any():
                d = _dist_point_line(self.vt.to_world(anchors[m]), a, b)
                q = float(np.nanmax(d)) if np.isfinite(d).any() else 0.0
            self.agg.add_queue(zid, q)

        # line crossings
        if self.lines:
            cdet = det[counted] if len(det) else det
            cspeeds = speeds[counted] if len(det) else speeds
            for lc in self.lines:
                for ev in lc.update(cdet, ts, cspeeds):
                    self.agg.add_crossing(ev)
                    self.sink.crossing(dict(ts=self.abs_time(ev.ts), camera_id=cfg.id,
                                            line_id=ev.line_id, track_id=ev.track_id, cls=ev.cls,
                                            direction=ev.direction, speed_kmh=ev.speed_kmh))
                    j = int(np.where(cdet.tracker_id == ev.track_id)[0][0])
                    self._emit(self.events.on_crossing(ev, img, cdet.xyxy[j]))

        self.last_det, self.last_speeds, self.last_img = det, speeds, img
        self._emit(self.events.on_frame(img, det, ts, speeds, masks))
        self._emit(self._scene(img, det, ts, speeds, anchors, masks, is_veh))
        self._finalize_lost(ts)
        self._flush_bins(ts)
        if ts >= self.next_sweep:
            self.next_sweep = ts + 30.0
            self._sweep()
        self.timer.add("analytics", T() - t0)

        if ts >= self.next_live:
            self.next_live = ts + 1.0 / max(0.1, cfg.output.live_publish_hz)
            self.sink.live(self.live_message(det, speeds, ts))
            self.last_events = []
        return self._burn_in(img, det, speeds, ts, is_veh) if burn_in else None

    def _burn_in(self, img, det, speeds, ts, is_veh) -> np.ndarray:
        """Offline QA only (CPU): the same overlay the dashboard draws, burned into pixels."""
        from core.annotate import Annotator, PanelData
        if self.annot is None:
            self.annot = Annotator(self.fps, self.frame_w, list(self.det_model.canon_names))
        veh = is_veh if len(det) else np.zeros(0, bool)
        moving = speeds[veh & np.isfinite(speeds) & (speeds >= 3)] if len(det) else np.array([])
        limit = self.limit_kmh
        note = (self.vt.short_note() if hasattr(self.vt, "short_note") else f"Speed: {self.speed_note()}")
        panel = PanelData(
            state=self.state, clock=self.abs_time(ts).astimezone().strftime("%H:%M:%S"),
            on_screen=int(veh.sum()), avg_kmh=float(moving.mean()) if len(moving) else None,
            over_limit=int((np.nan_to_num(speeds, nan=-1)[veh] > limit).sum()) if limit and len(det) else 0,
            limit_kmh=limit,
            lines=[{"id": lc.id, "in_label": lc.in_label, "out_label": lc.out_label,
                    "in": sum(lc.totals["in"].values()), "out": sum(lc.totals["out"].values()),
                    "by_class_in": dict(lc.totals["in"]), "by_class_out": dict(lc.totals["out"])}
                   for lc in self.lines],
            speed_note=note, t_video=ts)
        return self.annot.draw(img, det, speeds, self.lines, self.zones, panel, limit)

    def line_totals(self) -> dict:
        return {lc.id: {"in": sum(lc.totals["in"].values()), "out": sum(lc.totals["out"].values())}
                for lc in self.lines}

    def live_message(self, det, speeds, ts) -> dict:
        return {
            "ts": self.abs_time(ts).isoformat(), "t_video": round(ts, 3),
            "camera_id": self.cfg.id, "state": self.state,
            "counts": {lc.id: {d: dict(lc.totals[d]) for d in ("in", "out")} for lc in self.lines},
            "active": [{"id": int(t), "cls": str(c), "kmh": round(float(v), 1) if np.isfinite(v) else None}
                       for t, c, v in zip(det.tracker_id if len(det) else [],
                                          det.data["stable_class"], speeds)],
            "events": self.last_events,
        }

    def finish(self, ts: float):
        if self.area_cong is not None:
            self._emit(self.area_cong.finish(ts, "still jammed at the end of the video"
                                             if self.cfg.source.type == "file" else "still jammed when stopped"))
        self._finalize_lost(ts, force=True)
        self._flush_bins(ts, force=True)

    def summary(self) -> dict:
        return {
            "camera_id": self.cfg.id,
            "lines": {lc.id: {"in": dict(lc.totals["in"]), "out": dict(lc.totals["out"]),
                              "in_total": sum(lc.totals["in"].values()),
                              "out_total": sum(lc.totals["out"].values())} for lc in self.lines},
            "od_matrix": {f"{o}->{d}": dict(v) for (o, d), v in self.od.od.items()},
            "vehicles_finalised": self.n_vehicles,
            "stream_gaps": self.n_gaps,
            "resurrected_ids_dropped": self.n_resurrected,
            "events": dict(self.n_events),
            "speed_source": self.vt.source if self.vt else "off",
            "speed_note": self.speed_note(),
            "speed_calibration": getattr(self.vt, "report", None),
            "stage_ms": self.timer.summary(),
        }


# --------------------------------------------------------------------------- CLI
class Progress:
    """Job progress in Redis (progress:<cam>), read by the API."""

    def __init__(self, cam_id: str, total: int | None):
        self.cam, self.total, self.r = cam_id, total, None
        url = os.getenv("REDIS_URL")
        if url:
            try:
                import redis
                self.r = redis.Redis.from_url(url, socket_timeout=1)
            except Exception:
                self.r = None
        self.t0, self.last = time.perf_counter(), 0.0

    def update(self, n: int, ts: float, state: str = "running", force: bool = False, **extra):
        now = time.perf_counter()
        if self.r is None or (not force and now - self.last < 0.5):
            return
        self.last = now
        el = now - self.t0
        fps = n / el if el > 0 else 0.0
        msg = {"state": state, "frames": n, "total": self.total, "video_ts": round(ts, 2),
               "fps": round(fps, 1), "elapsed_s": round(el, 1),
               "eta_s": round((self.total - n) / fps, 1) if self.total and fps > 0 else None, **extra}
        try:
            self.r.set(f"progress:{self.cam}", json.dumps(msg), ex=24 * 3600)
        except Exception:
            pass


ROOT = Path(__file__).resolve().parents[1]


def heat_kw(cfg) -> dict:
    """services/heatmap.py options from a camera config (also used by the API)."""
    h = cfg.heat
    return dict(slow_kmh=cfg.events.congestion_speed_kmh, limit_kmh=cfg.speed.limit_kmh,
                speed_bands=h.speed_bands_kmh, density_bands=h.density_bands,
                default_color_by=h.default_color_by, cols=h.cols, sample_s=h.occupancy_sample_s,
                hex_m=h.hex_m, hex_min_vehicles=h.hex_min_vehicles, default_style=h.style, cell_m=h.cell_m)


class SectionsBuilder:
    """Rebuilds the "Road density" / "Paths" data (overlay/sections.json, services/roadsections.py)
    and the Heatmap (overlay/heat*.json, services/heatmap.py) from the overlay already on disk: in a background thread every `rebuild_s` of video (more rarely
    on long live sessions), and once at the end. Never blocks the frame loop; failures are
    logged once and the layer is skipped."""

    def __init__(self, overlay_dir: Path, cfg, slow_kmh: float = 10.0, heat: dict | None = None,
                 ground: list | None = None):
        self.dir, self.cfg, self.slow_kmh = Path(overlay_dir), cfg, slow_kmh
        self.ground = ground                       # Pipeline.ground_h (written as overlay/ground.json)
        self.heat = heat                           # services/heatmap.py options; None = no heatmap
        self.on = bool(cfg.enabled)
        self.thread: threading.Thread | None = None
        self.t_first: float | None = None
        self.next = 0.0
        self.failed = False

    def _run(self, complete: bool):
        try:
            from services.roadsections import build_file
            build_file(self.dir, complete, self.cfg.bands, self.cfg.slice_m, self.cfg.min_tracks,
                       slow_kmh=self.slow_kmh, min_share=self.cfg.min_share)
            if self.ground:
                tmp = self.dir / "ground.json.tmp"
                tmp.write_text(json.dumps({"epochs": list(self.ground)}))
                os.replace(tmp, self.dir / "ground.json")
            if self.heat is not None:
                from services.heatmap import build_file as build_heat
                build_heat(self.dir, complete, **self.heat)
        except Exception as exc:                   # the layer is optional: never fail the run
            if not self.failed:
                log.warning("road density layer not built: %s", exc)
            self.failed = True

    def tick(self, ts: float):
        if not self.on or self.failed:
            return
        if self.t_first is None:
            self.t_first, self.next = ts, ts + self.cfg.rebuild_s
            return
        if ts < self.next or (self.thread is not None and self.thread.is_alive()):
            return
        self.next = ts + max(self.cfg.rebuild_s, 0.1 * (ts - self.t_first))
        self.thread = threading.Thread(target=self._run, args=(False,), name="sections", daemon=True)
        self.thread.start()

    def finish(self, complete: bool):
        if not self.on:
            return
        if self.thread is not None:
            self.thread.join(timeout=120)
        self.failed = False
        self._run(complete)
        if getattr(self, "lanes", None):
            try:
                from services.lanes import build_file as build_lanes
                build_lanes(self.dir, self.lanes, complete=complete, bands=tuple(self.cfg.bands))
            except Exception as exc:
                log.warning("lane analytics not built: %s", exc)
        if getattr(self, "flight", None) is not None:
            try:
                from services.flightmap import build_file as build_flight, refine_later
                vt, name = self.flight
                # offline now (never wait on the network here: the heartbeat must keep going) ...
                data = build_flight(self.dir, vt=vt, name=name, osm=False)
                # ... then road fit + address from OpenStreetMap in a detached process
                if complete and data and data.get("geo") and data.get("camera_id"):
                    refine_later(self.dir, data["camera_id"])
            except Exception as exc:
                log.warning("flight map not built: %s", exc)


def heartbeat_path(cam_id: str) -> Path:
    return ROOT / "out" / "logs" / f"{cam_id}.hb"


class Heartbeat:
    """out/logs/<cam>.hb, touched every `every_s` while the worker is healthy; the job
    supervisor kills a worker whose heartbeat goes stale (a hang never ends on its own).

    Healthy = the frame loop advanced within `stall_s`, OR it is legitimately waiting: a
    live source with no frame queued (network outage / reconnecting) is not a hang. A loop
    that does not consume frames that ARE available (GPU or decoder hang) is."""

    def __init__(self, path: Path, src=None, every_s: float = 5.0, stall_s: float = 60.0):
        self.path, self.src, self.every, self.stall = Path(path), src, every_s, stall_s
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.last_tick = time.monotonic()
        self.frames = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True, name="heartbeat")

    def start(self):
        self._beat()
        self._t.start()
        return self

    def tick(self, n: int):
        self.last_tick, self.frames = time.monotonic(), n

    def healthy(self) -> bool:
        if time.monotonic() - self.last_tick < self.stall:
            return True
        if getattr(self.src, "waiting", False):          # recorded live: no new segment yet
            return True
        buf = getattr(self.src, "buf", None)
        return buf is not None and len(buf) == 0          # live and waiting for the network

    def _beat(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"pid": os.getpid(), "t": time.time(), "frames": self.frames}))
        os.replace(tmp, self.path)

    def _run(self):
        while not self._stop.wait(self.every):
            if self.healthy():
                try:
                    self._beat()
                except OSError:
                    pass
            else:
                log.error("frame loop stalled for %.0f s with frames available: heartbeat stopped",
                          time.monotonic() - self.last_tick)

    def stop(self):
        self._stop.set()
        try:
            self.path.unlink()
        except OSError:
            pass


def _live_stats(src) -> dict:
    """Live-source health for the progress record (empty for files)."""
    st = getattr(src, "stats", None)
    return {"stream": st()} if st else {}


class MotWriter:
    """MOTChallenge txt: frame,id,x,y,w,h,conf,-1,-1,-1 (frame is 1-based)."""

    def __init__(self, path: str):
        self.f = open(path, "w")

    def write(self, frame_no: int, det):
        for (x1, y1, x2, y2), tid, c in zip(det.xyxy, det.tracker_id, det.confidence):
            self.f.write(f"{frame_no},{int(tid) + 1},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{c:.3f},-1,-1,-1\n")

    def close(self):
        self.f.close()


_STOP = False
_SOURCE = None            # the open source, so a stop also ends a live wait for frames


def _on_term(signum, frame):
    global _STOP
    _STOP = True          # finish the current frame, then flush and exit cleanly
    if _SOURCE is None:   # still waiting for the stream / session: nothing to flush yet
        raise SystemExit(143)
    # a live source blocks while the stream is down (reconnecting): closing it ends the
    # frame loop, otherwise a Stop would never take effect during an outage
    if _SOURCE is not None and hasattr(_SOURCE, "stats"):
        _SOURCE.close()


def _live_session(cfg: CameraCfg, out: Path, session: str | None):
    """(session dir, overlay base dir, resume_from_s) of a recorded live session.

    A worker that (re)starts on a session that is still being processed continues after
    the last complete overlay chunk instead of starting over (no double counting, no lost
    overlay); a session processed to the end is processed again from the start."""
    from core.source import live_dir
    from services.ingest import read_json
    base = live_dir(cfg.id)
    if session is None:
        t_end = time.monotonic() + 60
        while (cur := read_json(base / "current.json")) is None:
            if time.monotonic() > t_end:
                raise IOError(f"no live session for {cfg.id}: is the ingest running?")
            time.sleep(0.5)
        session = cur["session"]
    sdir = base / session
    ov_base = out / "sessions" / session
    idx = read_json(ov_base / "overlay" / "index.json")
    resume = None
    if idx and not idx.get("done") and idx.get("processed_until_s", 0) > 0:
        resume = float(idx["processed_until_s"])
        log.info("resuming session %s at %.2f s", session, resume)
    return sdir, ov_base, resume


def run(cfg: CameraCfg, sink_mode: str = "csv", burn_in: bool = False,
        max_frames: int | None = None, out_dir: str | None = None,
        replace: bool = False, mot_path: str | None = None, session: str | None = None) -> dict:
    global _SOURCE
    signal.signal(signal.SIGTERM, _on_term)
    out = Path(out_dir or cfg.output.dir) / cfg.id
    out.mkdir(parents=True, exist_ok=True)
    from services.ingest import single_instance
    _lock = single_instance(out / "worker.lock", "worker")  # noqa: F841  (one worker per camera)
    hb = Heartbeat(heartbeat_path(cfg.id)).start()
    live_rec = cfg.source.type == "stream"
    ov_base, resume = out, None
    if live_rec:
        sdir, ov_base, resume = _live_session(cfg, out, session)
        src = open_source(cfg, resume_from_s=resume, session_dir=sdir)
    else:
        src = open_source(cfg)
    _SOURCE = src
    hb.src = src
    if cfg.source.type == "file":
        base = cfg.start_time or file_creation_time(cfg.source.uri) or datetime.now(timezone.utc)
    elif live_rec:         # wall-clock time of session time 0 (first frame the ingest wrote)
        base = datetime.fromtimestamp(src.wall_start, tz=timezone.utc)
    else:                  # direct live read: frame 0 is now (start_time is for files only)
        base = datetime.now(timezone.utc)
    if base.tzinfo is None:
        base = base.astimezone()
    if replace and sink_mode in ("db", "both"):
        from services.store import clear_camera_data
        clear_camera_data(cfg.id)
        log.info("cleared previous rows for %s", cfg.id)
    w, h = (src.width, src.height) if src.width else (1920, 1080)
    overlay = (OverlayWriter(ov_base, cfg, src.fps, w, h, base, None, "", chunk_s=2.0,
                             resume=resume is not None, session=src.session_id)
               if live_rec else OverlayWriter(out, cfg, src.fps, w, h, base, None, ""))
    sink = build_sink(sink_mode, cfg, out, overlay)
    pipe = Pipeline(cfg, sink, src.fps, w, h, base)
    # congestion evidence: frames are re-read from the source (the file, or the recorded live
    # session) only when a clip is needed; a direct live read has nothing to re-read
    from services.evidence import EvidenceRecorder
    clip_src = (("file", cfg.source.uri) if cfg.source.type == "file"
                else ("session", sdir) if live_rec else None)
    evidence = EvidenceRecorder(clip_src, src.fps, keep_s=cfg.events.congestion_clip_s + 2.0,
                                out_dir=Path(cfg.events.snapshot_dir))
    pipe.evidence = evidence
    overlay.limit = pipe.limit_kmh
    overlay.meta.update(limit_kmh=pipe.limit_kmh, speed_note=pipe.speed_note(),
                        speed_short=(pipe.vt.short_note() if hasattr(pipe.vt, "short_note")
                                     else f"Speed: {pipe.speed_note()}"),
                        speed_source=pipe.vt.source if pipe.vt else "off",
                        view_resets=pipe.view_resets)
    sections = SectionsBuilder(overlay.dir, cfg.paths, cfg.events.congestion_speed_kmh, heat_kw(cfg), pipe.ground_h)
    sections.flight = (pipe.vt, cfg.name)            # the Flight map is built once, at the end
    sections.lanes = list(cfg.lanes)                 # and the drawn lanes are measured
    writer = VideoOut(out / "annotated.mp4", src.fps, w, h) if burn_in else None
    total = getattr(src, "n_frames", None)
    if max_frames:
        total = min(total or max_frames, max_frames)
    prog = Progress(cfg.id, total)
    mot = MotWriter(mot_path) if mot_path else None
    log.info("camera=%s fps=%.3f size=%dx%d frames=%s base=%s",
             cfg.id, src.fps, w, h, total or "live", base.isoformat())

    n, ts, t_start, state = 0, 0.0, time.perf_counter(), "done"
    epoch = None
    lost_seen, next_loss_check = 0, 0.0
    down_since: float | None = None          # monotonic time the live stream stopped delivering
    down_fired = False
    frames = src.iter_with_idle() if hasattr(src, "iter_with_idle") else iter(src)
    try:
        for fr in frames:
            if fr is None:                   # live source idle: no frame for a second
                if _STOP:
                    break
                now = time.monotonic()
                down_since = down_since or (getattr(src, "last_frame_wall", None) or now)
                if not down_fired and now - down_since >= cfg.events.health_no_frame_s:
                    down_fired = True
                    pipe._emit([Event(ts, "stream_down", None, "critical",
                                      {"no_frames_s": round(now - down_since, 1),
                                       "reason": getattr(src, "last_error", None)})])
                    sink.bins([], [], [])    # flush CSV writers so the event is on disk
                prog.update(n, ts, totals=pipe.line_totals(), sink=sink.stats(), **_live_stats(src))
                continue
            if down_fired:
                pipe._emit([Event(fr.ts, "stream_up", None, "info",
                                  {"down_s": round(time.monotonic() - down_since, 1)})])
            down_since, down_fired = None, False
            if epoch is not None and fr.epoch != epoch:
                pipe.on_discontinuity(ts, fr.ts, fr.epoch)
            epoch = fr.epoch
            ts = fr.ts
            hb.tick(n)
            annotated = pipe.process(fr.image, fr.ts, burn_in=writer is not None)
            overlay.add_frame(fr.index, pipe.last_det, pipe.last_speeds)
            sections.tick(ts)
            evidence.add(fr.index, fr.ts, pipe.last_det, pipe.last_speeds, pipe.limit_kmh)
            if writer is not None:
                writer.write(annotated)
            n += 1
            if mot:
                mot.write(n, pipe.last_det)
            prog.update(n, ts, totals=pipe.line_totals(), sink=sink.stats(), **_live_stats(src))
            if ts >= next_loss_check:         # rows that will never reach the DB: say so
                next_loss_check = ts + 10.0
                st = sink.stats()
                lost = st.get("db_queue_dropped", 0) + st.get("fallback_dropped", 0)
                if lost > lost_seen:
                    pipe._emit([Event(ts, "data_loss", None, "critical",
                                      {"rows_lost": lost - lost_seen, **st})])
                    lost_seen = lost
            if n % 300 == 0:
                el = time.perf_counter() - t_start
                log.info("frame %d ts=%.1fs  %.1f FPS  tracks=%d", n, ts, n / el, len(pipe.tracks))
            if (max_frames and n >= max_frames) or _STOP:
                state = "stopped" if _STOP else "done"
                break
        if _STOP:
            state = "stopped"           # a live source closed by the stop signal
    except Exception:
        state = "failed"
        raise
    finally:
        hb.tick(n)
        prog.update(n, ts, state="finalizing", force=True)
        pipe.finish(ts)
        evidence.close()                  # finish congestion clips still being written
        if writer:
            writer.close()
        sink.close()
        sections.finish(complete=state == "done")
        src.close()
        if mot:
            mot.close()
        el = time.perf_counter() - t_start
        summary = pipe.summary() | {
            "state": state, "frames": n, "source_fps": src.fps, "sink": sink.stats(),
            "processing_fps": round(n / el, 2) if el else None, "outputs": str(out),
            "overlay": str(out / "overlay"),
            "burn_in_video": str(out / "annotated.mp4") if writer else None,
            "start_time": pipe.abs_time(getattr(src, "start_idx", 0) / src.fps).isoformat(),
            "end_time": pipe.abs_time(ts).isoformat(),
            "finished_at": datetime.now(timezone.utc).isoformat()}
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        if live_rec:
            summary["session"] = src.session_id
            (ov_base / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        if sink_mode in ("db", "both") and n:
            try:
                from services.store import refresh_aggregates
                t0 = pipe.abs_time(getattr(src, "start_idx", 0) / src.fps)
                refresh_aggregates(t0 - timedelta(hours=2), pipe.abs_time(ts) + timedelta(hours=2))
            except Exception as exc:
                log.warning("aggregate refresh failed: %s", exc)
        prog.update(n, ts, state=state, force=True, totals=pipe.line_totals())
        hb.stop()
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", help="camera YAML (or use --camera-id)")
    ap.add_argument("--camera-id", help="load the camera config from the database")
    ap.add_argument("--sink", choices=["csv", "db", "both"], default="csv")
    ap.add_argument("--replace", action="store_true", help="delete this camera's previous DB rows first")
    ap.add_argument("--burn-in", action="store_true",
                    help="also write a burned-in annotated MP4 for offline QA (CPU encode)")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--start", type=float, help="override source.start_s")
    ap.add_argument("--end", type=float, help="override source.end_s")
    ap.add_argument("--weights", help="override model.weights (e.g. an .engine)")
    ap.add_argument("--out", help="override output.dir")
    ap.add_argument("--mot", help="also write MOTChallenge predictions to this file")
    ap.add_argument("--session", help="live camera: process this recorded session (default: current)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from services.store import load_env
    load_env()
    if a.camera_id:
        from services.store import load_camera_cfg
        cfg = load_camera_cfg(a.camera_id)
    elif a.config:
        cfg = load_camera(a.config)
    else:
        ap.error("give a config file or --camera-id")
    if a.start is not None:
        cfg.source.start_s = a.start
    if a.end is not None:
        cfg.source.end_s = a.end
    if a.weights:
        cfg.model.weights = a.weights
    s = run(cfg, a.sink, a.burn_in, a.max_frames, a.out, a.replace, a.mot, a.session)
    print(json.dumps(s, indent=2, default=str))


if __name__ == "__main__":
    main()
