"""Automatic pixel -> ground-metres transforms, so speed works without manual calibration.

TelemetryTransformer  DJI drones write per-frame telemetry into the MP4 subtitle track
                      (altitude, gimbal pitch/yaw, GPS, focal length). Each image point is
                      ray-cast onto flat ground from the camera pose of that frame, then
                      placed in absolute east/north metres using the drone's GPS track, so
                      speeds stay correct for oblique views and a moving drone (spec 10.6).
VehicleSizeTransformer  fallback for videos without telemetry: scale estimated from the
                      apparent length of cars (~4.5 m) as a function of image row (spec 10.8).
                      Approximate; label it so.
"""
from __future__ import annotations

import math
import re
import subprocess

import numpy as np

_SRT_RE = re.compile(
    r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->.*?"
    r"focal_len:\s*([\d.]+)\].*?dzoom_ratio:\s*([\d.]+)\].*?"
    r"latitude:\s*([-\d.]+)\]\s*\[longitude:\s*([-\d.]+)\]\s*"
    r"\[rel_alt:\s*([-\d.]+)\s+abs_alt:\s*([-\d.]+)\]\s*"
    r"\[gb_yaw:\s*([-\d.]+)\s+gb_pitch:\s*([-\d.]+)\s+gb_roll:\s*([-\d.]+)\]", re.S)

FULL_FRAME_DIAG_MM = 43.267   # 35 mm "equivalent" focal lengths refer to this diagonal

# Cameras whose intrinsics were MEASURED from footage (tools/drone_selfcal.py rotation):
# static drone + known gimbal tilt -> K. f is in pixels per pixel of video width, so it
# holds for any resolution with the same (full-width) crop. Add models as they are measured.
CAMERA_DB = {
    # DJI Matrice 4T wide camera, 24 mm eq. Two clips (2026-07-14 20:03 / 20:10):
    # f = 1355.8 / 1368.4 px at 1920 wide, k1 = 0.027 / 0.038, reprojection ~1.2 px.
    # (The old 16:9-diagonal assumption gave 1222 px: distances +11 %.)
    "DJI Matrice 4T": {"focal35": 24.0, "f_per_width": 1362.0 / 1920.0, "k1": 0.033,
                       "source": "measured (gimbal-rotation self-calibration)"},
}


def read_camera_model(uri: str) -> str | None:
    """Camera model from the MP4 'encoder' tag, e.g. 'DJI Matrice 4T'."""
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags=encoder",
                              "-of", "default=nw=1:nk=1", uri], capture_output=True, text=True,
                             timeout=20).stdout.strip()
    except Exception:
        return None
    if not out:
        return None
    name = out
    while name.upper().startswith("DJI "):        # tag is e.g. "DJI DJI Matrice 4T"
        name = name[4:].strip()
    return f"DJI {name}"


def camera_intrinsics(model: str | None, focal35: float, zoom: float, width: int) -> tuple[float, float, str]:
    """(f_px, k1, note). Measured values when the camera is known; otherwise the
    35 mm-equivalent rule on a 4:3 sensor (DJI quotes focal length for the 4:3 photo
    frame; 16:9 video keeps the full sensor width). The 4:3 rule is within ~2 % of the
    measured M4T value; the 16:9-diagonal rule was 11 % off."""
    zoom = effective_zoom(focal35, zoom)
    cam = CAMERA_DB.get(model or "")
    if cam and abs(cam["focal35"] - focal35) < 0.5:
        return cam["f_per_width"] * width * zoom, cam["k1"], cam["source"]
    sensor_width_eq = FULL_FRAME_DIAG_MM * 4 / 5          # 34.61 mm: width of a 4:3 frame
    return focal35 * zoom * width / sensor_width_eq, 0.0, "from focal length (4:3 rule, not measured)"


# 35 mm-equivalent focal lengths of DJI lenses (wide / medium tele / tele)
DJI_LENSES_MM = (24.0, 70.0, 168.0)


def effective_zoom(focal35: float, zoom: float) -> float:
    """DJI writes the focal length WITH the digital zoom already applied (Matrice 4T medium tele
    at 1.16x: focal_len 81.2 = 70 x 1.16). Multiplying by dzoom_ratio again would narrow the view
    a second time, so the zoom is dropped when focal / zoom is one of the lenses."""
    if zoom > 1.01 and any(abs(focal35 / zoom - L) < 0.6 for L in DJI_LENSES_MM):
        return 1.0
    return zoom


def undistort_norm(xy: np.ndarray, k1: float) -> np.ndarray:
    """Distorted normalised image coords -> ideal pinhole coords (radial k1)."""
    if k1 == 0.0:
        return xy
    u = xy.copy()
    for _ in range(5):
        r2 = (u ** 2).sum(1, keepdims=True)
        u = xy / np.maximum(1 + k1 * r2, 0.2)
    return u


def distort_norm(xy: np.ndarray, k1: float) -> np.ndarray:
    if k1 == 0.0:
        return xy
    r2 = (xy ** 2).sum(1, keepdims=True)
    return xy * (1 + k1 * r2)


def parse_dji_srt(uri: str, timeout: int = 120) -> dict[str, np.ndarray] | None:
    """Per-frame DJI telemetry from the subtitle track, or None if the file has none."""
    try:
        out = subprocess.run(["ffmpeg", "-v", "error", "-i", uri, "-map", "0:s:0", "-f", "srt", "-"],
                             capture_output=True, text=True, timeout=timeout).stdout
    except Exception:
        return None
    rows = _SRT_RE.findall(out)
    if len(rows) < 10:
        return None
    # groups: h, m, s, ms, focal, zoom, lat, lon, rel_alt, abs_alt, yaw, pitch, roll
    a = np.array([[int(r[0]) * 3600 + int(r[1]) * 60 + int(r[2]) + int(r[3]) / 1000.0,
                   *map(float, r[4:])] for r in rows], dtype=float)
    cols = ["t", "focal", "zoom", "lat", "lon", "rel_alt", "abs_alt", "yaw", "pitch", "roll"]
    d = {c: a[:, i] for i, c in enumerate(cols)}
    if np.all(d["lat"] == 0):            # no GPS fix: positions unusable, keep the pose only
        d["lat"][:] = d["lat"][0]; d["lon"][:] = d["lon"][0]
    # drone position in local east/north metres (equirectangular, fine at this scale)
    lat0 = math.radians(float(np.median(d["lat"])))
    d["east"] = (d["lon"] - d["lon"][0]) * 111_320.0 * math.cos(lat0)
    d["north"] = (d["lat"] - d["lat"][0]) * 110_540.0
    d["yaw"] = np.degrees(np.unwrap(np.radians(d["yaw"])))     # no jump at +-180 before smoothing
    # GPS is quantised to ~0.1 m and noisy: centred ~1 s moving average; pose lightly smoothed
    fps = 1.0 / max(1e-3, float(np.median(np.diff(d["t"])))) if len(d["t"]) > 1 else 30.0
    for k, win_s in (("east", 1.0), ("north", 1.0), ("rel_alt", 1.0), ("pitch", 0.2), ("yaw", 0.2)):
        d[k] = _smooth(d[k], max(1, int(round(win_s * fps))))
    return d


def _smooth(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1 or len(x) < 3:
        return x
    w = min(w, len(x) | 1)
    pad = w // 2
    xp = np.pad(x, pad, mode="edge")
    return np.convolve(xp, np.ones(w) / w, mode="valid")[: len(x)]


class TelemetryTransformer:
    """Per-frame flat-ground ray casting. Call set_time(ts) before each frame."""

    dynamic = True
    source = "telemetry"

    def __init__(self, tele: dict[str, np.ndarray], width: int, height: int,
                 hfov_deg: float | None = None, ground_offset_m: float = 0.0,
                 min_elevation_deg: float = 10.0, max_range_m: float = 400.0,
                 camera_model: str | None = None, height_note: str = "barometric, relative to take-off"):
        self.T, self.w, self.h = tele, width, height
        self.cx, self.cy = width / 2.0, height / 2.0
        self.hfov = hfov_deg
        self.camera_model = camera_model
        self.ground_offset = ground_offset_m
        self.height_note = height_note
        self.k1 = 0.0
        self.intrinsics_note = ""
        self.min_sin = math.sin(math.radians(min_elevation_deg))
        self.max_range = max_range_m
        self.version = 0
        # camera correction: gimbal pitch / yaw bias (deg), height scale, GPS shift (m);
        # `plane_m`: cast onto a plane that high above the road (a flyover deck, core/groundheat)
        self.bias = {"pitch": 0.0, "yaw": 0.0, "scale": 1.0, "de": 0.0, "dn": 0.0}
        self.plane_m = 0.0
        self.set_time(0.0)

    def set_time(self, ts: float):
        i = int(np.clip(np.searchsorted(self.T["t"], ts + 1e-6) - 1, 0, len(self.T["t"]) - 1))
        T = self.T
        if self.hfov:
            self.f = (self.w / 2) / math.tan(math.radians(self.hfov) / 2)
            self.k1, self.intrinsics_note = 0.0, f"HFOV {self.hfov:g} deg (manual)"
        else:
            self.f, self.k1, self.intrinsics_note = camera_intrinsics(
                self.camera_model, float(T["focal"][i]), float(T["zoom"][i]), self.w)
        b = self.bias
        self.alt = (float(T["rel_alt"][i]) - self.ground_offset) * b["scale"] - self.plane_m
        self.alpha = math.radians(-float(T["pitch"][i]) + b["pitch"])   # depression angle of the optical axis
        self.yaw = math.radians(float(T["yaw"][i]) + b["yaw"])          # heading, clockwise from north
        self.e0, self.n0 = float(T["east"][i]) + b["de"], float(T["north"][i]) + b["dn"]
        self.i = i
        self.ts = ts

    def corrected(self, bias: dict | None = None, plane_m: float = 0.0) -> "TelemetryTransformer":
        """A copy with a camera correction and/or a raised ground plane (shares the telemetry)."""
        import copy
        c = copy.copy(self)
        c.bias = {**self.bias, **(bias or {})}
        c.plane_m = float(plane_m)
        c.set_time(getattr(self, "ts", 0.0))
        return c

    def _cast(self, pts) -> tuple[np.ndarray, np.ndarray]:
        p = np.asarray(pts, float).reshape(-1, 2)
        xy = undistort_norm(np.stack([(p[:, 0] - self.cx) / self.f, (p[:, 1] - self.cy) / self.f], 1), self.k1)
        x, y = xy[:, 0], xy[:, 1]
        sa, ca = math.sin(self.alpha), math.cos(self.alpha)
        F = ca - y * sa                  # forward (horizontal, along the heading)
        R = x                            # right
        D = y * ca + sa                  # down
        norm = np.sqrt(F * F + R * R + D * D)
        valid = (D / norm >= self.min_sin) & (self.alt > 1.0)
        t = np.where(valid, self.alt / np.where(D > 1e-9, D, 1.0), np.nan)
        fg, rg = t * F, t * R
        valid &= np.hypot(fg, rg) <= self.max_range
        sy, cy_ = math.sin(self.yaw), math.cos(self.yaw)
        east = self.e0 + fg * sy + rg * cy_
        north = self.n0 + fg * cy_ - rg * sy
        world = np.stack([east, north], axis=1)
        world[~valid] = np.nan
        return world, valid

    def to_world(self, pts) -> np.ndarray:
        return self._cast(pts)[0]

    def inside(self, pts) -> np.ndarray:
        return self._cast(pts)[1]

    def to_image(self, pts_m) -> np.ndarray:
        """Ground east/north (m) -> pixels for the current frame (used for overlays)."""
        p = np.asarray(pts_m, float).reshape(-1, 2)
        de, dn = p[:, 0] - self.e0, p[:, 1] - self.n0
        sy, cy_ = math.sin(self.yaw), math.cos(self.yaw)
        fg = de * sy + dn * cy_
        rg = de * cy_ - dn * sy
        sa, ca = math.sin(self.alpha), math.cos(self.alpha)
        # point relative to camera in (F, R, D) with D = alt; back to camera axes
        Fv, Rv, Dv = fg, rg, np.full_like(fg, self.alt)
        zc = Fv * ca + Dv * sa
        yc = -Fv * sa + Dv * ca
        xy = distort_norm(np.stack([Rv / zc, yc / zc], axis=1), self.k1)
        return np.stack([self.cx + self.f * xy[:, 0], self.cy + self.f * xy[:, 1]], axis=1)

    def to_image3(self, pts_enu) -> np.ndarray:
        """3D points (east, north, up above the ground plane, m) -> pixels; NaN behind the camera."""
        p = np.asarray(pts_enu, float).reshape(-1, 3)
        de, dn = p[:, 0] - self.e0, p[:, 1] - self.n0
        sy, cy_ = math.sin(self.yaw), math.cos(self.yaw)
        fg = de * sy + dn * cy_
        rg = de * cy_ - dn * sy
        sa, ca = math.sin(self.alpha), math.cos(self.alpha)
        Dv = self.alt - p[:, 2]
        zc = fg * ca + Dv * sa
        yc = -fg * sa + Dv * ca
        zc = np.where(zc > 1e-6, zc, np.nan)
        xy = distort_norm(np.stack([rg / zc, yc / zc], axis=1), self.k1)
        return np.stack([self.cx + self.f * xy[:, 0], self.cy + self.f * xy[:, 1]], axis=1)

    def unit_ground_offsets(self, pts) -> tuple[np.ndarray, np.ndarray]:
        """Ground offset (east, north) of each pixel's ray PER METRE of height, and validity.
        For a static ground point: drone_pos + H * g = constant -> H follows from GPS motion."""
        w, v = self._cast(np.asarray(pts, float).reshape(-1, 2))
        return (w - [self.e0, self.n0]) / self.alt, v      # ground offsets scale linearly with height

    def short_note(self) -> str:
        """Concise source line for the video overlay."""
        src = self.height_note
        tag = ("height measured" if src.startswith("measured") else "height from reference" if src.startswith("from")
               else "height from vehicle sizes" if src.startswith("corrected")
               else "height manual" if src.startswith("manual") else "height barometric")
        deg = round(math.degrees(self.alpha)) + 0
        return f"Speed: DJI telemetry · {self.alt:.0f} m above road ({tag}) · camera {deg}° down"

    def describe(self) -> str:
        # plain ASCII: OpenCV cannot draw the degree sign on the video
        deg = round(math.degrees(self.alpha)) + 0      # "+ 0" turns -0 into 0
        return f"DJI telemetry: {self.alt:.0f} m above road ({self.height_note}), camera {deg} deg down"


class VehicleSizeTransformer:
    """Rough scale from car size: metres-per-pixel s(y) = 4.5 m / L(y), where L(y) is the
    apparent car length (longer box side) fitted linearly against image row. Fits after
    `min_samples` car boxes; refits once more at `refit_samples` (speed history resets then)."""

    dynamic = False
    source = "vehicle_size"
    CAR_LENGTH_M = 4.5

    def __init__(self, width: int, height: int, min_samples: int = 60, refit_samples: int = 400):
        self.w, self.h, self.cx = width, height, width / 2.0
        self.samples: list[tuple[float, float]] = []
        self.min_samples, self.refit_samples = min_samples, refit_samples
        self.ready, self.version, self._fits = False, 0, 0
        self.ys = np.arange(height + 1, dtype=float)

    def observe(self, det):
        if self._fits >= 2 or len(det) == 0:
            return
        cls = det.data.get("stable_class")
        if cls is None:
            return
        for (x1, y1, x2, y2), c in zip(det.xyxy, cls):
            if c == "car" and 0 < x1 and x2 < self.w - 1 and 0 < y1 and y2 < self.h - 1:  # whole car visible
                self.samples.append((y2, max(x2 - x1, y2 - y1)))
        n = len(self.samples)
        if (self._fits == 0 and n >= self.min_samples) or (self._fits == 1 and n >= self.refit_samples):
            self._fit()

    def _fit(self):
        a = np.asarray(self.samples)
        y, L = a[:, 0], a[:, 1]
        # robust: drop the largest/smallest 10 % (merged boxes, partial cars)
        keep = (L >= np.percentile(L, 10)) & (L <= np.percentile(L, 90))
        y, L = y[keep], L[keep]
        if len(y) < 10:
            return
        b, a0 = (np.polyfit(y, L, 1) if np.ptp(y) > 0.15 * self.h else (0.0, float(np.median(L))))
        Ly = np.clip(a0 + b * self.ys, 8.0, None)
        self.s = self.CAR_LENGTH_M / Ly                             # m/px at each row
        self.Y = np.concatenate([[0.0], np.cumsum(self.s[:-1])])   # metres from the top row
        self.valid_row = (a0 + b * self.ys) >= 8.0
        self.ready = True
        self._fits += 1
        self.version += 1

    def to_world(self, pts) -> np.ndarray:
        p = np.asarray(pts, float).reshape(-1, 2)
        if not self.ready:
            return np.full((len(p), 2), np.nan)
        r = np.clip(p[:, 1], 0, self.h).astype(int)
        return np.stack([(p[:, 0] - self.cx) * self.s[r], self.Y[r]], axis=1)

    def inside(self, pts) -> np.ndarray:
        p = np.asarray(pts, float).reshape(-1, 2)
        if not self.ready:
            return np.zeros(len(p), bool)
        r = np.clip(p[:, 1], 0, self.h).astype(int)
        return self.valid_row[r]

    def describe(self) -> str:
        return "approx. from car size" if self.ready else "learning scale from car sizes…"
