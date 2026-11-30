"""
Photogrammetric geolocation for DJI drone video ("direct georeferencing").

Turns a video pixel into a ground latitude/longitude using only the DJI
per-frame telemetry (embedded SRT subtitle track) and a pinhole camera model:

    pixel -> (undistort) -> camera ray -> rotate by gimbal yaw/pitch/roll
          -> intersect flat ground plane -> local east/north metres -> lat/lon

Standalone on purpose (numpy only; OpenCV only when a lens-distortion
calibration is configured) so that the FastAPI app, the offline validation
tool (tools/geoloc_validate.py) and the unit tests all run the exact same
math.

What this module fixes compared with the previous in-app version
----------------------------------------------------------------
1. Field of view comes from the telemetry (`focal_len`, 35 mm-equivalent and
   already including `dzoom_ratio` on DJI enterprise drones) instead of a
   hard-coded 77.8 deg. A zoomed shot (e.g. focal_len 672 = 168 mm tele x4)
   has a ~3 deg FOV; using 77.8 deg spread the frame over a ground area ~16x
   too wide. Optional per-camera calibration (fx, fy, cx, cy, distortion)
   overrides the nominal value.
2. Objects are placed at their estimated ground-contact point (footprint
   centre), not the bounding-box centre, which floats ~0.75 m above the road
   and lands ~1.5 m behind a car at a 26 deg gimbal pitch.
3. A constant-velocity Kalman filter in local metric coordinates replaces the
   still/move lock + 8 px grid snap, which lagged moving objects by metres
   and froze anything faster than ~0.35 m/frame at its first position.
4. Telemetry is interpolated to the exact frame time and smoothed with a
   centred (zero-lag) window, so the 1e-6 deg / 0.1 deg quantisation steps
   do not shake every object on the map.
5. Ground height is configurable (take-off point height above the road), and
   lat/lon conversion uses the WGS84 ellipsoid radii at the origin.
6. Boresight / time-offset corrections (yaw, pitch, roll bias, focal scale,
   telemetry offset) can be fitted from ground control points with
   tools/geoloc_validate.py --fit and applied via environment variables.

Conventions (DJI SRT): gb_yaw is compass heading (0 = north, clockwise),
gb_pitch 0 = horizontal / -90 = nadir, gb_roll 0 = level, rel_alt = height
above the take-off point.
"""
from __future__ import annotations

import bisect
import functools
import json
import logging
import math
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, replace
from typing import Callable, Iterable, Optional, Sequence

import numpy as np

log = logging.getLogger(__name__)

WGS84_A = 6378137.0
WGS84_E2 = 6.69437999014e-3

LEGACY_HFOV_DEG = 77.8  # the old hard-coded wide-camera value; used as a fallback only

REQUIRED_TEL_FIELDS = ("latitude", "longitude", "rel_alt", "gb_yaw", "gb_pitch", "gb_roll")
_CONTINUOUS_FIELDS = ("latitude", "longitude", "rel_alt", "abs_alt", "gb_yaw", "gb_pitch", "gb_roll")
_STEP_FIELDS = ("focal_len", "dzoom_ratio")


def _env_float(name: str, default: float) -> float:
    v = os.getenv(name)
    if v is None or v.strip() == "":
        return default
    return float(v)


def _env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None or v.strip() == "":
        return default
    return v.strip().lower() in ("1", "yes", "true", "on")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GeolocConfig:
    # Camera
    equiv_sensor_width_mm: float = 36.0     # 35 mm-equivalent frame width used with focal_len
    focal_includes_dzoom: bool = True       # DJI M3E/M30/M4 report focal_len already x dzoom_ratio
    default_hfov_deg: float = LEGACY_HFOV_DEG  # only when telemetry has no focal_len
    focal_scale: float = 1.0                # multiplies fx/fy (fit from GCPs)
    calib_file: Optional[str] = None        # JSON with per-camera fx/fy/cx/cy/dist
    # Boresight / mounting corrections (fit from GCPs)
    yaw_bias_deg: float = 0.0
    pitch_bias_deg: float = 0.0
    roll_bias_deg: float = 0.0
    # Ground model
    takeoff_above_ground_m: float = 0.0     # take-off point height above the road surface
    # Telemetry
    telemetry_offset_ms: float = 0.0        # telemetry time = video time + offset
    telemetry_smooth_ms: float = 500.0      # centred moving-average window (0 = off)
    # Safety nets
    min_elevation_deg: float = 8.0          # reject rays flatter than this below the horizon
    max_range_m: float = 800.0              # reject ground hits farther than this (slant range)

    @classmethod
    def from_env(cls, **overrides) -> "GeolocConfig":
        cfg = cls(
            equiv_sensor_width_mm=_env_float("GEOLOC_EQUIV_SENSOR_WIDTH_MM", 36.0),
            focal_includes_dzoom=_env_bool("GEOLOC_FOCAL_INCLUDES_DZOOM", True),
            default_hfov_deg=_env_float("GEOLOC_DEFAULT_HFOV_DEG", LEGACY_HFOV_DEG),
            focal_scale=_env_float("GEOLOC_FOCAL_SCALE", 1.0),
            calib_file=(os.getenv("GEOLOC_CAMERA_CALIB_FILE") or None),
            yaw_bias_deg=_env_float("GEOLOC_YAW_BIAS_DEG", 0.0),
            pitch_bias_deg=_env_float("GEOLOC_PITCH_BIAS_DEG", 0.0),
            roll_bias_deg=_env_float("GEOLOC_ROLL_BIAS_DEG", 0.0),
            takeoff_above_ground_m=_env_float("GEOLOC_TAKEOFF_ABOVE_GROUND_M", 0.0),
            telemetry_offset_ms=_env_float("GEOLOC_TELEMETRY_OFFSET_MS", 0.0),
            telemetry_smooth_ms=_env_float("GEOLOC_TELEMETRY_SMOOTH_MS", 500.0),
            min_elevation_deg=_env_float("GEOLOC_MIN_ELEVATION_DEG", 8.0),
            max_range_m=_env_float("GEOLOC_MAX_RANGE_M", 800.0),
        )
        overrides = {k: v for k, v in overrides.items() if v is not None}
        return replace(cfg, **overrides) if overrides else cfg


# ---------------------------------------------------------------------------
# WGS84 <-> local east/north metres
# ---------------------------------------------------------------------------

class LocalENU:
    """Local tangent-plane east/north metres around a fixed origin, using the
    WGS84 meridional (M) and prime-vertical (N) radii at the origin latitude.
    Sub-centimetre over the few-km extent of a drone video."""

    def __init__(self, lat0: float, lon0: float):
        self.lat0, self.lon0 = float(lat0), float(lon0)
        phi = math.radians(self.lat0)
        w = math.sqrt(1.0 - WGS84_E2 * math.sin(phi) ** 2)
        self.m_per_deg_lat = math.radians(1.0) * WGS84_A * (1.0 - WGS84_E2) / w ** 3
        self.m_per_deg_lon = math.radians(1.0) * WGS84_A / w * math.cos(phi)

    def to_enu(self, lat, lon):
        e = (np.asarray(lon, float) - self.lon0) * self.m_per_deg_lon
        n = (np.asarray(lat, float) - self.lat0) * self.m_per_deg_lat
        return e, n

    def to_latlon(self, e, n):
        lat = self.lat0 + np.asarray(n, float) / self.m_per_deg_lat
        lon = self.lon0 + np.asarray(e, float) / self.m_per_deg_lon
        return lat, lon

    def distance_m(self, lat1, lon1, lat2, lon2) -> float:
        e1, n1 = self.to_enu(lat1, lon1)
        e2, n2 = self.to_enu(lat2, lon2)
        return float(math.hypot(e2 - e1, n2 - n1))


# ---------------------------------------------------------------------------
# DJI SRT telemetry
# ---------------------------------------------------------------------------

_SRT_TIME = re.compile(
    r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")
_KV = re.compile(r"(\b\w+):\s+([^\s\]\[,]+)")
_TAG = re.compile(r"<[^>]+>")


def _ms(h, m, s, ms) -> int:
    return int(h) * 3600000 + int(m) * 60000 + int(s) * 1000 + int(ms)


def parse_dji_srt_text(text: str) -> list:
    """Parse DJI SRT text into per-frame dicts (same shape the app always
    produced): frame_index, start_time_ms, end_time_ms, FrameCnt, DateTime
    and every `key: value` pair as strings."""
    out = []
    for block in re.split(r"\r?\n\s*\r?\n", text.replace("﻿", "")):
        tm = _SRT_TIME.search(block)
        if not tm:
            continue
        body = _TAG.sub("", block[tm.end():]).replace("\r", " ").replace("\n", " ")
        g = tm.groups()
        entry = {
            "frame_index": len(out),
            "start_time_ms": _ms(*g[:4]),
            "end_time_ms": _ms(*g[4:]),
        }
        fc = re.search(r"FrameCnt:\s*(\d+)", body)
        if fc:
            entry["FrameCnt"] = fc.group(1)
        dt = re.search(r"(\d{4}-\d{2}-\d{2}\s+\d+:\d+:\d+\.\d+)", body)
        if dt:
            entry["DateTime"] = dt.group(1)
        for key, value in _KV.findall(body):
            if key != "FrameCnt":
                entry[key] = value
        # Some DJI firmwares spell it "longtitude".
        if "longitude" not in entry and "longtitude" in entry:
            entry["longitude"] = entry["longtitude"]
        out.append(entry)
    return out


def extract_dji_telemetry(video_path: str) -> list:
    """Extract the embedded SRT telemetry track of a DJI video with ffmpeg.
    Returns [] when the video has no subtitle track (non-DJI video)."""
    fd, srt_path = tempfile.mkstemp(suffix=".srt")
    os.close(fd)
    try:
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video_path, "-map", "0:s:0", srt_path],
                       check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        with open(srt_path, encoding="utf-8", errors="replace") as f:
            return parse_dji_srt_text(f.read())
    except Exception:
        return []
    finally:
        try:
            os.unlink(srt_path)
        except OSError:
            pass


def _to_float(v) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _centred_window_mean(t: np.ndarray, x: np.ndarray, window_ms: float) -> np.ndarray:
    """Zero-lag moving average: each sample is averaged over a window centred
    on it, shrunk symmetrically near the ends (so a linear ramp is preserved
    exactly everywhere, including the first/last samples)."""
    if window_ms <= 0 or len(t) < 3:
        return x.copy()
    half = np.minimum(window_ms / 2.0, np.minimum(t - t[0], t[-1] - t))
    lo = np.searchsorted(t, t - half, side="left")
    hi = np.searchsorted(t, t + half, side="right")
    base = x[0]
    cs = np.concatenate([[0.0], np.cumsum(x - base)])
    return base + (cs[hi] - cs[lo]) / (hi - lo)


class TelemetrySeries:
    """Per-frame DJI telemetry as time series, with zero-lag smoothing and
    interpolation to arbitrary video timestamps."""

    def __init__(self, entries: Sequence[dict], smooth_ms: float = 500.0, offset_ms: float = 0.0):
        rows = []
        for e in entries or []:
            vals = {k: _to_float(e.get(k)) for k in REQUIRED_TEL_FIELDS}
            t = _to_float(e.get("start_time_ms"))
            if t is None or any(v is None for v in vals.values()):
                continue
            rows.append((t, e, vals))
        rows.sort(key=lambda r: r[0])
        self.offset_ms = float(offset_ms)
        self.entries = [r[1] for r in rows]
        self.t = np.array([r[0] for r in rows], float)
        self.raw = {}
        for k in _CONTINUOUS_FIELDS + _STEP_FIELDS:
            self.raw[k] = np.array([_to_float(r[1].get(k)) if _to_float(r[1].get(k)) is not None
                                    else np.nan for r in rows], float)
        self.smoothed = {}
        for k in _CONTINUOUS_FIELDS:
            x = self.raw[k]
            if k in ("gb_yaw", "gb_roll"):
                x = np.degrees(np.unwrap(np.radians(x))) if len(x) else x
            if len(x) and not np.isnan(x).any():
                x = _centred_window_mean(self.t, x, smooth_ms)
            self.smoothed[k] = x

    @property
    def valid(self) -> bool:
        return len(self.t) > 0

    def __len__(self):
        return len(self.t)

    def nearest_index(self, t_video_ms: float, offset_ms: Optional[float] = None) -> int:
        t = t_video_ms + (self.offset_ms if offset_ms is None else offset_ms)
        i = bisect.bisect_left(self.t, t)
        if i <= 0:
            return 0
        if i >= len(self.t):
            return len(self.t) - 1
        return i if (self.t[i] - t) < (t - self.t[i - 1]) else i - 1

    def raw_at(self, t_video_ms: float) -> Optional[dict]:
        """The untouched SRT entry nearest in time (for logging)."""
        if not self.valid:
            return None
        return self.entries[self.nearest_index(t_video_ms)]

    def at(self, t_video_ms: float, offset_ms: Optional[float] = None,
           interpolate: bool = True, smoothed: bool = True) -> Optional[dict]:
        """Telemetry at a video timestamp: a copy of the nearest raw entry with
        the numeric pose fields replaced by interpolated (and smoothed) floats.
        Lens fields (focal_len, dzoom_ratio) are step values, never blended."""
        if not self.valid:
            return None
        t = t_video_ms + (self.offset_ms if offset_ms is None else offset_ms)
        n = len(self.t)
        src = self.smoothed if smoothed else self.raw
        j = self.nearest_index(t, offset_ms=0.0)
        out = dict(self.entries[j])
        if interpolate and n > 1:
            i = int(np.clip(np.searchsorted(self.t, t, side="right"), 1, n - 1))
            t0, t1 = self.t[i - 1], self.t[i]
            a = 0.0 if t1 <= t0 else float(np.clip((t - t0) / (t1 - t0), 0.0, 1.0))
            for k in _CONTINUOUS_FIELDS:
                x = src[k]
                if k in ("gb_yaw", "gb_roll") and not smoothed:
                    x = np.degrees(np.unwrap(np.radians(x[i - 1:i + 1])))
                    v = x[0] + (x[1] - x[0]) * a
                else:
                    v = x[i - 1] + (x[i] - x[i - 1]) * a
                if not math.isnan(v):
                    out[k] = float(v)
            jstep = i - 1 if a < 1.0 else i
        else:
            for k in _CONTINUOUS_FIELDS:
                v = src[k][j]
                if not math.isnan(v):
                    out[k] = float(v)
            jstep = j
        for k in _STEP_FIELDS:
            v = self.raw[k][jstep]
            if not math.isnan(v):
                out[k] = float(v)
        for k in ("gb_yaw", "gb_roll"):
            if k in out:
                out[k] = (float(out[k]) + 180.0) % 360.0 - 180.0
        return out


# ---------------------------------------------------------------------------
# Camera model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    dist: Optional[tuple] = None   # OpenCV (k1, k2, p1, p2[, k3...]) or None
    source: str = ""

    @property
    def hfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan(self.cx / self.fx))

    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], float)

    def normalized(self, uv: np.ndarray) -> np.ndarray:
        """(N,2) pixels -> (N,2) normalised, undistorted image coordinates."""
        uv = np.asarray(uv, float).reshape(-1, 2)
        if self.dist:
            import cv2
            pts = cv2.undistortPoints(uv.reshape(-1, 1, 2), self.K(), np.asarray(self.dist, float))
            return pts.reshape(-1, 2)
        return np.column_stack([(uv[:, 0] - self.cx) / self.fx, (uv[:, 1] - self.cy) / self.fy])

    def project(self, xy_norm: np.ndarray) -> np.ndarray:
        """(N,2) normalised coordinates -> (N,2) pixels (applies distortion)."""
        xy = np.asarray(xy_norm, float).reshape(-1, 2)
        if self.dist:
            import cv2
            obj = np.column_stack([xy, np.ones(len(xy))]).reshape(-1, 1, 3)
            px, _ = cv2.projectPoints(obj, np.zeros(3), np.zeros(3), self.K(), np.asarray(self.dist, float))
            return px.reshape(-1, 2)
        return np.column_stack([xy[:, 0] * self.fx + self.cx, xy[:, 1] * self.fy + self.cy])


@functools.lru_cache(maxsize=8)
def _load_calibration(path: str) -> tuple:
    with open(path) as f:
        data = json.load(f)
    cams = data.get("cameras", data if isinstance(data, list) else [])
    return tuple(cams)


def effective_focal_equiv(tel: dict, cfg: GeolocConfig) -> Optional[float]:
    f = _to_float(tel.get("focal_len")) if tel else None
    if f is None or f <= 0:
        return None
    if not cfg.focal_includes_dzoom:
        z = _to_float(tel.get("dzoom_ratio"))
        if z and z > 0:
            f *= z
    return f


def camera_for(tel: dict, frame_w: int, frame_h: int, cfg: GeolocConfig,
               hfov_override_deg: Optional[float] = None) -> CameraIntrinsics:
    """Intrinsics for this frame: explicit override > calibration file entry
    (matched by aspect ratio and focal_len within 3%) > nominal pinhole from
    telemetry focal_len > cfg.default_hfov_deg."""
    w, h = float(frame_w), float(frame_h)
    if hfov_override_deg is not None:
        fx = (w / 2.0) / math.tan(math.radians(hfov_override_deg) / 2.0)
        return CameraIntrinsics(fx, fx, w / 2.0, h / 2.0, None, f"override {hfov_override_deg:.2f} deg")

    feq = effective_focal_equiv(tel, cfg)
    if cfg.calib_file and os.path.exists(cfg.calib_file):
        best = None
        for c in _load_calibration(cfg.calib_file):
            cw, ch = float(c["width"]), float(c["height"])
            if abs(cw / ch - w / h) > 0.01:
                continue
            cf = _to_float(c.get("focal_len"))
            if feq is not None and cf is not None and abs(cf - feq) / feq > 0.03:
                continue
            score = 0.0 if (feq is None or cf is None) else abs(cf - feq)
            if best is None or score < best[0]:
                best = (score, c)
        if best is not None:
            c = best[1]
            s = w / float(c["width"])
            dist = tuple(float(d) for d in c.get("dist") or []) or None
            return CameraIntrinsics(float(c["fx"]) * s * cfg.focal_scale, float(c["fy"]) * s * cfg.focal_scale,
                                    float(c["cx"]) * s, float(c["cy"]) * s, dist,
                                    f"calibration {os.path.basename(cfg.calib_file)}")

    if feq is not None:
        fx = feq / cfg.equiv_sensor_width_mm * w * cfg.focal_scale
        return CameraIntrinsics(fx, fx, w / 2.0, h / 2.0, None, f"focal_len {feq:g}mm-eq")
    fx = (w / 2.0) / math.tan(math.radians(cfg.default_hfov_deg) / 2.0) * cfg.focal_scale
    return CameraIntrinsics(fx, fx, w / 2.0, h / 2.0, None, f"default {cfg.default_hfov_deg:.2f} deg")


def rotation_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Camera body (forward, right, down) -> world (north, east, down), Z-Y-X."""
    y, p, r = (math.radians(a) for a in (yaw_deg, pitch_deg, roll_deg))
    cy, sy, cp, sp, cr, sr = math.cos(y), math.sin(y), math.cos(p), math.sin(p), math.cos(r), math.sin(r)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


# ---------------------------------------------------------------------------
# Pixel <-> ground projection for one frame
# ---------------------------------------------------------------------------

class GroundProjector:
    """Pixel <-> ground mapping for one frame's camera pose."""

    def __init__(self, tel: dict, frame_w: int, frame_h: int, cfg: Optional[GeolocConfig] = None,
                 enu: Optional[LocalENU] = None, hfov_override_deg: Optional[float] = None):
        self.cfg = cfg or GeolocConfig()
        self.w, self.h = int(frame_w), int(frame_h)
        lat, lon = float(tel["latitude"]), float(tel["longitude"])
        self.enu = enu or LocalENU(lat, lon)
        de, dn = self.enu.to_enu(lat, lon)
        self.drone_en = (float(de), float(dn))
        self.height = float(tel["rel_alt"]) + self.cfg.takeoff_above_ground_m
        self.R = rotation_matrix(float(tel["gb_yaw"]) + self.cfg.yaw_bias_deg,
                                 float(tel["gb_pitch"]) + self.cfg.pitch_bias_deg,
                                 float(tel["gb_roll"]) + self.cfg.roll_bias_deg)
        self.cam = camera_for(tel, frame_w, frame_h, self.cfg, hfov_override_deg)
        self._min_vd = math.sin(math.radians(self.cfg.min_elevation_deg))

    @property
    def valid(self) -> bool:
        return self.height > 0.5

    def rays(self, uv) -> np.ndarray:
        xy = self.cam.normalized(uv)
        body = np.column_stack([np.ones(len(xy)), xy[:, 0], xy[:, 1]])  # forward, right, down
        world = body @ self.R.T
        return world / np.linalg.norm(world, axis=1, keepdims=True)

    def project_enu(self, uv) -> np.ndarray:
        """(N,2) pixels -> (N,2) ground east/north metres; NaN rows for rays
        that miss / are too shallow / land beyond max_range_m."""
        uv = np.asarray(uv, float).reshape(-1, 2)
        out = np.full((len(uv), 2), np.nan)
        if not self.valid or len(uv) == 0:
            return out
        v = self.rays(uv)
        ok = v[:, 2] >= self._min_vd
        t = np.where(ok, self.height / np.where(ok, v[:, 2], 1.0), np.inf)
        ok &= t <= self.cfg.max_range_m
        out[ok, 0] = self.drone_en[0] + t[ok] * v[ok, 1]
        out[ok, 1] = self.drone_en[1] + t[ok] * v[ok, 0]
        return out

    def project_latlon(self, uv) -> np.ndarray:
        en = self.project_enu(uv)
        lat, lon = self.enu.to_latlon(en[:, 0], en[:, 1])
        return np.column_stack([lat, lon])

    def pixel_to_latlon(self, u: float, v: float):
        p = self.project_latlon([[u, v]])[0]
        return None if np.isnan(p).any() else (float(p[0]), float(p[1]))

    def footprint(self):
        """Ground corners [TL, TR, BR, BL] as (lat, lon) or None each."""
        pts = self.project_latlon([[0, 0], [self.w, 0], [self.w, self.h], [0, self.h]])
        return [None if np.isnan(p).any() else (float(p[0]), float(p[1])) for p in pts]

    def look_down_deg(self, u: float, v: float) -> float:
        return math.degrees(math.asin(float(np.clip(self.rays([[u, v]])[0, 2], -1.0, 1.0))))

    def jacobian(self, u: float, v: float, d: float = 1.0) -> Optional[np.ndarray]:
        """2x2 d(east,north)/d(u,v) in metres per pixel, by central differences."""
        p = self.project_enu([[u + d, v], [u - d, v], [u, v + d], [u, v - d]])
        if np.isnan(p).any():
            return None
        return np.column_stack([(p[0] - p[1]) / (2 * d), (p[2] - p[3]) / (2 * d)])

    def enu_to_pixel(self, en, height_m: float = 0.0) -> np.ndarray:
        """(N,2) ground east/north -> (N,2) pixels; NaN for points behind the camera."""
        en = np.asarray(en, float).reshape(-1, 2)
        ned = np.column_stack([en[:, 1] - self.drone_en[1], en[:, 0] - self.drone_en[0],
                               np.full(len(en), self.height - height_m)])
        body = ned @ self.R  # R^T applied to row vectors
        out = np.full((len(en), 2), np.nan)
        front = body[:, 0] > 1e-6
        if front.any():
            xy = np.column_stack([body[front, 1] / body[front, 0], body[front, 2] / body[front, 0]])
            out[front] = self.cam.project(xy)
        return out


# ---------------------------------------------------------------------------
# Where on the box does the object touch the ground?
# ---------------------------------------------------------------------------

# (ground extent along the viewing direction, height) in metres. Ground extent
# is roughly the mean of length and width since vehicle heading is unknown.
OBJECT_GROUND_DIMS = {
    "person": (0.5, 1.7),
    "two_wheeler": (1.4, 1.4),
    "three_wheeler": (2.1, 1.8),
    "four_wheeler": (3.1, 1.5),
    "six_plus_wheeler": (6.0, 3.2),
}
DEFAULT_GROUND_DIMS = (2.0, 1.5)


def contact_fraction(look_down_deg: float, depth_m: float, height_m: float) -> float:
    """Fraction of the box height, measured up from the bottom edge, at which
    the centre of the object's ground footprint appears.

    Viewed at elevation angle theta, an object of ground depth D and height H
    spans  H*cos(theta) + D*sin(theta)  vertically in the image; its lowest
    image point is the near ground edge and the footprint centre sits
    D*sin(theta)/2 above it. Nadir -> 0.5 (box centre); shallow -> ~0 (bottom).
    """
    th = math.radians(max(0.0, min(90.0, look_down_deg)))
    s, c = math.sin(th), math.cos(th)
    denom = height_m * c + depth_m * s
    return 0.0 if denom <= 1e-9 else 0.5 * depth_m * s / denom


def ground_contact_pixel(box, group: Optional[str], projector: GroundProjector):
    x1, y1, x2, y2 = (float(b) for b in box)
    u = 0.5 * (x1 + x2)
    depth, height = OBJECT_GROUND_DIMS.get(group or "", DEFAULT_GROUND_DIMS)
    f = contact_fraction(projector.look_down_deg(u, y2), depth, height)
    return u, y2 - f * (y2 - y1)


# ---------------------------------------------------------------------------
# Per-object ground tracking (constant-velocity Kalman filter, metric)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrackerConfig:
    pixel_sigma_px: float = 2.0         # detector jitter of the contact point
    pixel_sigma_box_frac: float = 0.04  # + model error proportional to box height
    meas_floor_m: float = 0.05
    accel_sigma: float = 3.0            # m/s^2, vehicles
    accel_sigma_person: float = 1.0
    init_vel_sigma: float = 8.0         # m/s
    init_vel_sigma_person: float = 2.0
    gate_chi2: float = 13.8             # 99.9% for 2 dof
    max_gate_failures: int = 3          # consecutive rejections -> re-initialise
    max_coast_s: float = 1.0            # stop extrapolating after this long without a measurement
    timeout_s: float = 2.0              # drop tracks unseen this long
    edge_enter_px: float = 15.0
    edge_exit_px: float = 30.0

    @classmethod
    def from_env(cls) -> "TrackerConfig":
        return cls(
            pixel_sigma_px=_env_float("GEOLOC_PIXEL_SIGMA_PX", 2.0),
            pixel_sigma_box_frac=_env_float("GEOLOC_PIXEL_SIGMA_BOX_FRAC", 0.04),
            accel_sigma=_env_float("GEOLOC_ACCEL_SIGMA", 3.0),
            accel_sigma_person=_env_float("GEOLOC_ACCEL_SIGMA_PERSON", 1.0),
            max_coast_s=_env_float("GEOLOC_MAX_COAST_S", 1.0),
            timeout_s=_env_float("GEOLOC_TRACK_TIMEOUT_S", 2.0),
        )


class _KFTrack:
    __slots__ = ("x", "P", "t", "t_meas", "group", "near_edge", "gate_failures", "initialized")

    def __init__(self, group):
        self.x = np.zeros(4)  # east, north, v_east, v_north
        self.P = np.eye(4)
        self.t = None
        self.t_meas = None
        self.group = group
        self.near_edge = False
        self.gate_failures = 0
        self.initialized = False


class GeoKalmanTracker:
    """Ground position per upstream track id, filtered in local metres.

    update_with_tracker() keeps the same input/output contract as the old
    GeoObjectTracker:  [(x1,y1,x2,y2,cls_id,conf,track_id)] ->
    [(x1,y1,x2,y2,cls_id,conf,lat,lon,track_id)], but positions are the
    Kalman posterior of the ground-contact point (no lag at constant
    velocity, no freezing), and objects whose contact point is cut off by the
    frame edge coast on their velocity instead of freezing.
    """

    def __init__(self, cfg: Optional[TrackerConfig] = None):
        self.cfg = cfg or TrackerConfig()
        self._tracks = {}

    def reset(self):
        self._tracks.clear()

    def _q(self, person: bool) -> float:
        return self.cfg.accel_sigma_person if person else self.cfg.accel_sigma

    def _predict(self, trk: _KFTrack, t: float):
        dt = t - trk.t
        if dt <= 0:
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q2 = self._q(trk.group == "person") ** 2
        a, b, c = dt ** 4 / 4.0, dt ** 3 / 2.0, dt ** 2
        Q = q2 * np.array([[a, 0, b, 0], [0, a, 0, b], [b, 0, c, 0], [0, b, 0, c]])
        trk.x = F @ trk.x
        trk.P = F @ trk.P @ F.T + Q
        trk.t = t

    def _meas_cov(self, projector: GroundProjector, u, v, box_h) -> np.ndarray:
        sig_px = max(self.cfg.pixel_sigma_px, self.cfg.pixel_sigma_box_frac * box_h)
        J = projector.jacobian(u, v)
        floor = self.cfg.meas_floor_m ** 2 * np.eye(2)
        if J is None:
            return floor + np.eye(2)
        return sig_px ** 2 * (J @ J.T) + floor

    def _edge(self, trk, x1, y1, x2, y2, w, h):
        # Only edges that move the ground-contact point matter: bottom (the
        # contact edge itself) and left/right (shift the box centre).
        margin = min(x1, w - x2, h - y2)
        if trk.near_edge:
            if margin >= self.cfg.edge_exit_px:
                trk.near_edge = False
        elif margin <= self.cfg.edge_enter_px:
            trk.near_edge = True

    def update_with_tracker(self, detections_with_id: Iterable, projector: Optional[GroundProjector],
                            frame_w: int, frame_h: int, t_s: float,
                            group_of: Callable[[int], Optional[str]] = lambda c: None):
        results = []
        seen = set()
        for x1, y1, x2, y2, cls_id, conf, tid in detections_with_id:
            seen.add(tid)
            trk = self._tracks.get(tid)
            if trk is None:
                trk = self._tracks[tid] = _KFTrack(group_of(cls_id))
            self._edge(trk, x1, y1, x2, y2, frame_w, frame_h)
            if trk.initialized:
                self._predict(trk, t_s)

            z = R = None
            if projector is not None and projector.valid and not trk.near_edge:
                u, v = ground_contact_pixel((x1, y1, x2, y2), trk.group, projector)
                zz = projector.project_enu([[u, v]])[0]
                if not np.isnan(zz).any():
                    z, R = zz, self._meas_cov(projector, u, v, y2 - y1)

            if z is not None:
                if not trk.initialized:
                    self._init(trk, z, R, t_s)
                else:
                    self._correct(trk, z, R, t_s)
            elif trk.initialized and trk.t_meas is not None and t_s - trk.t_meas > self.cfg.max_coast_s:
                trk.x[2:] = 0.0  # stop extrapolating an object we have not measured for a while

            if trk.initialized and projector is not None:
                lat, lon = projector.enu.to_latlon(trk.x[0], trk.x[1])
                results.append((x1, y1, x2, y2, cls_id, conf, float(lat), float(lon), tid))

        for tid in list(self._tracks):
            trk = self._tracks[tid]
            last = trk.t_meas if trk.t_meas is not None else trk.t
            if tid not in seen and (last is None or t_s - last > self.cfg.timeout_s):
                del self._tracks[tid]
        return results

    def _init(self, trk, z, R, t):
        vs = self.cfg.init_vel_sigma_person if trk.group == "person" else self.cfg.init_vel_sigma
        trk.x = np.array([z[0], z[1], 0.0, 0.0])
        trk.P = np.zeros((4, 4))
        trk.P[:2, :2] = R
        trk.P[2, 2] = trk.P[3, 3] = vs ** 2
        trk.t = trk.t_meas = t
        trk.gate_failures = 0
        trk.initialized = True

    def _correct(self, trk, z, R, t):
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 1] = 1.0
        y = z - H @ trk.x
        S = H @ trk.P @ H.T + R
        Sinv = np.linalg.inv(S)
        if float(y @ Sinv @ y) > self.cfg.gate_chi2:
            trk.gate_failures += 1
            if trk.gate_failures >= self.cfg.max_gate_failures:
                self._init(trk, z, R, t)  # persistent disagreement: the object really is elsewhere
            return
        K = trk.P @ H.T @ Sinv
        trk.x = trk.x + K @ y
        trk.P = (np.eye(4) - K @ H) @ trk.P
        trk.t_meas = t
        trk.gate_failures = 0


# ---------------------------------------------------------------------------
# Convenience wrappers (dict telemetry in, lat/lon out)
# ---------------------------------------------------------------------------

def pixel_to_latlon(u, v, tel, frame_w, frame_h, cfg: Optional[GeolocConfig] = None,
                    hfov_deg: Optional[float] = None):
    return GroundProjector(tel, frame_w, frame_h, cfg, hfov_override_deg=hfov_deg).pixel_to_latlon(u, v)


def compute_fov_footprint(tel, frame_w, frame_h, cfg: Optional[GeolocConfig] = None,
                          hfov_deg: Optional[float] = None):
    return GroundProjector(tel, frame_w, frame_h, cfg, hfov_override_deg=hfov_deg).footprint()
