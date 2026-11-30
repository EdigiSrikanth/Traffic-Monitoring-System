"""Heat grid: where moving vehicles drove, how fast, and how much of the time the road was
occupied, on a fine grid (480 columns: 8 px cells at 4K, 4 px at 1080p). Drawn by the dashboard
as a smooth lane-shaped Heatmap coloured by Speed or Density (core/heatscale.py).

Per cell, per epoch (stable camera view):
  passes    uint16   vehicles that drove over the cell (each track adds at most 1)
  speed_sum float32  sum over those vehicles of their LOCAL speed there (km/h)
  speed_n   uint16   how many of those passes had a speed (a vehicle's first frames have none)
  occ_s     float32  seconds during which AT LEAST ONE vehicle was on the cell (never counted
                     twice for two vehicles at the same time), so occ_s <= observed_s always
Speed = speed_sum / speed_n; Density = occ_s / observed_s. The painted shape comes from passes
(moving vehicles only), so parking rows that traffic never uses stay transparent.
"""
from __future__ import annotations

import gzip
import logging
import math

import cv2
import numpy as np
from scipy import ndimage

log = logging.getLogger("heatgrid")
VERSION = 1


class HeatGrid:
    def __init__(self, frame_w: int, frame_h: int, cols: int = 480, min_path_frac: float = 0.06,
                 sample_s: float = 0.2, t_start: float = 0.0):
        self.W, self.H = int(frame_w), int(frame_h)
        self.cols = int(cols)
        self.cell = self.W / self.cols
        self.rows = int(math.ceil(self.H / self.cell))
        self.min_len = min_path_frac * math.hypot(self.W, self.H)
        self.sample_s = float(sample_s)
        self.has_speed = False
        self.epochs: list[dict] = []
        self._warned = False
        self._last: float | None = None
        self.epochs = [self._empty(0, t_start)]

    # ------------------------------------------------------------------ epochs
    def _empty(self, eid: int, t: float) -> dict:
        shape = (self.rows, self.cols)
        return {"id": eid, "t_start": float(t), "t_end": None, "observed_s": 0.0,
                "passes": np.zeros(shape, np.uint16), "speed_sum": np.zeros(shape, np.float32),
                "speed_n": np.zeros(shape, np.uint16), "occ_s": np.zeros(shape, np.float32)}

    def new_epoch(self, t_s: float) -> None:
        """The camera moved: a new, empty grid; the previous one ends at t_s."""
        self.epochs[-1]["t_end"] = float(t_s)
        self.epochs.append(self._empty(len(self.epochs), t_s))
        self._last = None

    @property
    def cur(self) -> dict:
        return self.epochs[-1]

    # ------------------------------------------------------------------ passes + speed
    def add_track(self, pts_px, times_s, speeds_kmh, box_w_px, class_name: str) -> bool:
        """A finished track (edge-cut points already dropped). Returns whether it painted."""
        if class_name == "person":
            return False
        p = np.asarray(pts_px, float).reshape(-1, 2)
        if len(p) < 2:
            return False
        v = np.asarray(speeds_kmh, float).reshape(-1) if speeds_kmh is not None else np.full(len(p), np.nan)
        k = min(5, len(p))
        p = np.column_stack([ndimage.uniform_filter1d(p[:, 0], k, mode="nearest"),
                             ndimage.uniform_filter1d(p[:, 1], k, mode="nearest")])
        if np.hypot(*np.diff(p, axis=0).T).sum() < self.min_len:
            return False                                   # parked / barely moved: paints nothing
        ok = np.isfinite(v)
        if ok.any():                                       # fill the first frames (no speed yet)
            idx = np.arange(len(v))
            v = np.interp(idx, idx[ok], v[ok])
            self.has_speed = True
        g = p / self.cell
        # keep a point only after it moved >= 1 cell (fewer, longer segments)
        keep = [0]
        for i in range(1, len(g)):
            if np.hypot(*(g[i] - g[keep[-1]])) >= 1.0 or i == len(g) - 1:
                keep.append(i)
        g, v = g[keep], v[keep]
        bw = float(np.median(box_w_px))
        th = max(1, int(round(0.8 * bw / self.cell)))
        jump = max(3.0, 2.5 * bw / self.cell)          # an ID switch jumps across the road: not a path
        x0 = max(0, int(np.floor(g[:, 0].min())) - th - 2)
        y0 = max(0, int(np.floor(g[:, 1].min())) - th - 2)
        x1 = min(self.cols, int(np.ceil(g[:, 0].max())) + th + 3)
        y1 = min(self.rows, int(np.ceil(g[:, 1].max())) + th + 3)
        if x1 <= x0 or y1 <= y0:
            return False
        h, w = y1 - y0, x1 - x0
        mask = np.zeros((h, w), np.uint8)
        ssum = np.zeros((h, w), np.float32)
        scnt = np.zeros((h, w), np.float32)
        q = np.round(g - [x0, y0]).astype(int)
        pad = th + 1
        for i in range(len(q) - 1):
            a, b = q[i], q[i + 1]
            if np.hypot(*(b - a)) > jump:
                continue
            bx0, by0 = max(0, min(a[0], b[0]) - pad), max(0, min(a[1], b[1]) - pad)
            bx1, by1 = min(w, max(a[0], b[0]) + pad + 1), min(h, max(a[1], b[1]) + pad + 1)
            if bx1 <= bx0 or by1 <= by0:
                continue
            seg = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
            cv2.line(seg, (int(a[0] - bx0), int(a[1] - by0)), (int(b[0] - bx0), int(b[1] - by0)), 1, th)
            mask[by0:by1, bx0:bx1] |= seg
            sp = 0.5 * (v[i] + v[i + 1])
            if math.isfinite(sp):
                ssum[by0:by1, bx0:bx1] += seg * sp
                scnt[by0:by1, bx0:bx1] += seg
        m = mask > 0
        e = self.cur
        roi = (slice(y0, y1), slice(x0, x1))
        e["passes"][roi][m] += 1                            # one mask per track: at most +1
        s = m & (scnt > 0)
        if s.any():
            e["speed_sum"][roi][s] += ssum[s] / scnt[s]       # overlap of segments in a cell: mean
            e["speed_n"][roi][s] += 1
        return True

    # ------------------------------------------------------------------ occupied time
    def add_frame(self, t_s: float, ground_pts_px, box_w_px, class_names, boxes=None) -> None:
        """Every frame (or as often as you like); sampled every `sample_s` of capture time. The
        footprints of all vehicles go into ONE binary mask, so a cell covered by two vehicles
        still gets dt only once. With `boxes` (x1, y1, x2, y2) the footprint is the lower half of
        the box (the part on the road, as services/lanes.py measures lanes); without, a small
        disc at the ground point (older callers)."""
        if self._last is None:
            self._last = float(t_s)
            return
        dt = float(t_s) - self._last
        if dt < self.sample_s - 1e-6:
            return
        self._last = float(t_s)
        if dt > 1.0:                                       # gap (stream break, skipped segment)
            return
        mask = np.zeros((self.rows, self.cols), np.uint8)
        if boxes is not None:
            for (x1, y1, x2, y2), c in zip(np.asarray(boxes, float).reshape(-1, 4), class_names):
                if c == "person" or not np.isfinite([x1, y1, x2, y2]).all():
                    continue
                m = 0.1 * (x2 - x1)
                cx1, cx2 = int(math.floor((x1 + m) / self.cell)), int(math.ceil((x2 - m) / self.cell))
                cy1, cy2 = int(math.floor((y1 + y2) / 2 / self.cell)), int(math.ceil(y2 / self.cell))
                mask[max(0, cy1):max(0, cy2), max(0, cx1):max(0, cx2)] = 1
        for (x, y), bw, c in zip([] if boxes is not None else np.asarray(ground_pts_px, float).reshape(-1, 2),
                                 np.asarray(box_w_px, float).reshape(-1), class_names):
            if c == "person" or not (math.isfinite(x) and math.isfinite(y)):
                continue
            r = max(1, int(round(0.4 * bw / self.cell)))
            cv2.circle(mask, (int(round(x / self.cell)), int(round(y / self.cell))), r, 1, -1)
        e = self.cur
        e["occ_s"][mask > 0] += dt
        e["observed_s"] += dt
        over = e["occ_s"] > e["observed_s"] + 1e-3
        if over.any():                                     # cannot happen; guard + say so once
            np.minimum(e["occ_s"], e["observed_s"], out=e["occ_s"])
            if not self._warned:
                log.warning("heat grid: occupied time above observed time was clipped")
                self._warned = True

    # ------------------------------------------------------------------ files
    def snapshot(self) -> tuple[dict, dict[int, bytes]]:
        """(header epochs, {epoch id: gzip of passes u16 | speed_sum f32 | occ_s f32 | speed_n u16})."""
        eps, blobs = [], {}
        for e in self.epochs:
            raw = b"".join([e["passes"].astype("<u2").tobytes(), e["speed_sum"].astype("<f4").tobytes(),
                            e["occ_s"].astype("<f4").tobytes(), e["speed_n"].astype("<u2").tobytes()])
            blobs[e["id"]] = gzip.compress(raw, 6)
            eps.append({"id": e["id"], "t_start": round(e["t_start"], 3),
                        "t_end": None if e["t_end"] is None else round(e["t_end"], 3),
                        "file": f"heat_e{e['id']}.bin.gz", "observed_s": round(e["observed_s"], 3),
                        "painted": bool(e["passes"].any())})
        return {"version": VERSION, "cols": self.cols, "rows": self.rows, "cell_px": self.cell,
                "speed": self.has_speed, "epochs": eps}, blobs


def load_arrays(blob: bytes, rows: int, cols: int) -> dict[str, np.ndarray]:
    raw = gzip.decompress(blob)
    n = rows * cols
    out, o = {}, 0
    for name, dt, size in (("passes", "<u2", 2), ("speed_sum", "<f4", 4), ("occ_s", "<f4", 4), ("speed_n", "<u2", 2)):
        out[name] = np.frombuffer(raw, dt, n, o).reshape(rows, cols)
        o += n * size
    return out


# --------------------------------------------------------------------------- drawing maths
# Shared by services/render.py; mirrored in web/src/overlay/heat.ts. Blur the numerators and the
# weights separately on the grid, then divide (never blur colours): soft lane-shaped edges, and
# crisp 3-colour bands.
GAUSS5 = np.exp(-0.5 * np.arange(-2, 3) ** 2)
GAUSS5 = (GAUSS5 / GAUSS5.sum()).astype(np.float32)
MIN_P = 0.3                  # (kept for older callers)
SHAPE_P = 1.5                # blurred passes: a spot is shown only where at least 2 vehicles drove

def gauss(a: np.ndarray) -> np.ndarray:
    return cv2.sepFilter2D(np.asarray(a, np.float32), -1, GAUSS5, GAUSS5, borderType=cv2.BORDER_CONSTANT)


def up_factor(cell_px: float) -> int:
    """Fields are upsampled to ~2 px before banding, so band edges are smooth curves."""
    return max(1, int(round(cell_px / 2)))


def heat_fields(arr: dict, observed_s: float, mode: str, f: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """(value: km/h or share of time, nan = none; P = blurred passes = the shape), blurred on the
    grid, then bilinearly upsampled by `f` (numerators and weights separately, then divided)."""
    def up(a):
        a = gauss(a)
        if f > 1:
            a = cv2.resize(a, (a.shape[1] * f, a.shape[0] * f), interpolation=cv2.INTER_LINEAR)
        return a
    P = up(arr["passes"])
    if mode == "speed":
        S, N = up(arr["speed_sum"]), up(arr["speed_n"])
        with np.errstate(invalid="ignore", divide="ignore"):
            v = np.where(N > 0.05, S / np.maximum(N, 1e-6), np.nan)
    else:
        v = up(arr["occ_s"]) / observed_s if observed_s > 0 else np.full(P.shape, np.nan, np.float32)
    v = np.where(P >= SHAPE_P, v, np.nan)
    return v.astype(np.float32), P


def heat_rgba(arr: dict, observed_s: float, mode: str, scale: dict, opacity: float = 0.85, f: int = 1):
    """Colour (uint8 RGB) and alpha (float 0..1) at grid resolution x f. Three crisp colours;
    alpha = coverage (busier lanes more solid), feathered at the lane edges."""
    from core.heatscale import RGB, band_array
    v, P = heat_fields(arr, observed_s, mode, f)
    b = band_array(mode, v, scale)
    shape = b >= 0
    p90 = float(np.percentile(P[shape], 90)) if shape.any() else 1.0
    alpha = (0.25 + 0.5 * np.minimum(1.0, np.log1p(P) / math.log1p(max(p90, 1e-6)))) * opacity
    alpha *= np.clip((P - SHAPE_P) / (0.5 * SHAPE_P) + 0.35, 0.0, 1.0)   # soft edge
    alpha = np.where(shape, alpha, 0.0).astype(np.float32)
    lut = np.array(RGB + ((0, 0, 0),), np.uint8)
    rgb = lut[np.where(shape, b, 3)]
    return rgb, alpha
