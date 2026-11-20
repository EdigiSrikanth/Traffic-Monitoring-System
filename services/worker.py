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
import time
from collections import defaultdict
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
from core.events import Event, EventEngine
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
        self.speed = (SpeedEstimator(self.vt, fps, cfg.speed.window_s, cfg.speed.min_track_s,
                                     cfg.speed.ema, cfg.speed.max_jump_m) if self.vt else None)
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
                                  {z.id: z.kind for z in cfg.zones})
        if self.speed:
            self.events.set_speed_limit(cfg.speed.limit_kmh, cfg.speed.tolerance_kmh)
        # queue length: stop line endpoints (pixels) per zone, mapped to metres each frame
        self.stop_lines_px = {}
        if self.vt:
            for z in cfg.zones:
                if z.stop_line:
                    l = next(l for l in cfg.lines if l.id == z.stop_line)
                    self.stop_lines_px[z.id] = np.array(l.points, float)
        self.annot = None                       # only built for --burn-in
        self.tracks: dict[int, TrackInfo] = {}
        self.cur_bucket: datetime | None = None
        self.timer = StageTimer()
        self.n_events = defaultdict(int)
        self.n_vehicles = 0
        self.next_live = 0.0
        self.last_events: list[dict] = []
        self.last_det = None
        self.last_speeds = np.zeros(0)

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
        if s.height_source == "manual":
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
                k: v for k, v in e.payload.items() if k != "snapshot"}})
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
        dur = info.last_ts - info.first_ts
        if dur >= 0.3:
            self.n_vehicles += cls != "person"
            self.sink.vehicle(dict(end_ts=self.abs_time(info.last_ts), camera_id=self.cfg.id,
                                   track_id=tid, cls=cls, median_kmh=med, max_kmh=mx,
                                   origin_zone=origin, dest_zone=dest, duration_s=dur))

    def _finalize_lost(self, ts: float, force: bool = False):
        lost_s = self.tracker.lost_s + 0.5
        for tid, info in list(self.tracks.items()):
            if force or ts - info.last_ts > lost_s:
                self._finalize(tid, info)
                del self.tracks[tid]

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
        self._emit(self.events.on_bin(lines, upto_ts))
        self.cur_bucket = b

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
        arms = {zid: m & is_veh for zid, m in masks.items() if self.zone_cfg[zid].kind == "arm"}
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

        self.last_det, self.last_speeds = det, speeds
        self._emit(self.events.on_frame(img, det, ts, speeds, masks))
        self._finalize_lost(ts)
        self._flush_bins(ts)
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


def _on_term(signum, frame):
    global _STOP
    _STOP = True          # finish the current frame, then flush and exit cleanly


def run(cfg: CameraCfg, sink_mode: str = "csv", burn_in: bool = False,
        max_frames: int | None = None, out_dir: str | None = None,
        replace: bool = False, mot_path: str | None = None) -> dict:
    signal.signal(signal.SIGTERM, _on_term)
    src = open_source(cfg)
    base = cfg.start_time or (file_creation_time(cfg.source.uri) if cfg.source.type == "file" else None) \
        or datetime.now(timezone.utc)
    if base.tzinfo is None:
        base = base.astimezone()
    out = Path(out_dir or cfg.output.dir) / cfg.id
    out.mkdir(parents=True, exist_ok=True)
    if replace and sink_mode in ("db", "both"):
        from services.store import clear_camera_data
        clear_camera_data(cfg.id)
        log.info("cleared previous rows for %s", cfg.id)
    w, h = (src.width, src.height) if src.width else (1920, 1080)
    overlay = OverlayWriter(out, cfg, src.fps, w, h, base, None, "")
    sink = build_sink(sink_mode, cfg, out, overlay)
    pipe = Pipeline(cfg, sink, src.fps, w, h, base)
    overlay.limit = pipe.limit_kmh
    overlay.meta.update(limit_kmh=pipe.limit_kmh, speed_note=pipe.speed_note(),
                        speed_short=(pipe.vt.short_note() if hasattr(pipe.vt, "short_note")
                                     else f"Speed: {pipe.speed_note()}"),
                        speed_source=pipe.vt.source if pipe.vt else "off")
    writer = VideoOut(out / "annotated.mp4", src.fps, w, h) if burn_in else None
    total = getattr(src, "n_frames", None)
    if max_frames:
        total = min(total or max_frames, max_frames)
    prog = Progress(cfg.id, total)
    mot = MotWriter(mot_path) if mot_path else None
    log.info("camera=%s fps=%.3f size=%dx%d frames=%s base=%s",
             cfg.id, src.fps, w, h, total or "live", base.isoformat())

    n, ts, t_start, state = 0, 0.0, time.perf_counter(), "done"
    try:
        for fr in src:
            ts = fr.ts
            annotated = pipe.process(fr.image, fr.ts, burn_in=writer is not None)
            overlay.add_frame(fr.index, pipe.last_det, pipe.last_speeds)
            if writer is not None:
                writer.write(annotated)
            n += 1
            if mot:
                mot.write(n, pipe.last_det)
            prog.update(n, ts, totals=pipe.line_totals())
            if n % 300 == 0:
                el = time.perf_counter() - t_start
                log.info("frame %d ts=%.1fs  %.1f FPS  tracks=%d", n, ts, n / el, len(pipe.tracks))
            if (max_frames and n >= max_frames) or _STOP:
                state = "stopped" if _STOP else "done"
                break
    except Exception:
        state = "failed"
        raise
    finally:
        prog.update(n, ts, state="finalizing", force=True)
        pipe.finish(ts)
        if writer:
            writer.close()
        sink.close()
        src.close()
        if mot:
            mot.close()
        el = time.perf_counter() - t_start
        summary = pipe.summary() | {
            "state": state, "frames": n, "source_fps": src.fps,
            "processing_fps": round(n / el, 2) if el else None, "outputs": str(out),
            "overlay": str(out / "overlay"),
            "burn_in_video": str(out / "annotated.mp4") if writer else None,
            "start_time": pipe.abs_time(getattr(src, "start_idx", 0) / src.fps).isoformat(),
            "end_time": pipe.abs_time(ts).isoformat(),
            "finished_at": datetime.now(timezone.utc).isoformat()}
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        if sink_mode in ("db", "both") and n:
            try:
                from services.store import refresh_aggregates
                t0 = pipe.abs_time(getattr(src, "start_idx", 0) / src.fps)
                refresh_aggregates(t0 - timedelta(hours=2), pipe.abs_time(ts) + timedelta(hours=2))
            except Exception as exc:
                log.warning("aggregate refresh failed: %s", exc)
        prog.update(n, ts, state=state, force=True, totals=pipe.line_totals())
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
    s = run(cfg, a.sink, a.burn_in, a.max_frames, a.out, a.replace, a.mot)
    print(json.dumps(s, indent=2, default=str))


if __name__ == "__main__":
    main()
