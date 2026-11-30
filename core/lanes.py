"""Hand-drawn lanes / paths (Setup → Draw lane): geometry and per-frame assignment.

A lane = the area between its left and right edge, both clicked in the direction of travel.
The edges are resampled to the same number of points by arc length, so the centre line, the
local direction and the width follow curves, U-turns and roundabout arcs. If one edge was clicked
the other way round, it is turned so both run the same way (the lane direction is the left
edge's). Lanes may overlap (merges, diversions); a vehicle in an overlap goes to the lane whose
direction matches its heading best.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

LANE_PALETTE = ("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#22b8cf",
                "#9085e9", "#e66767", "#7048e8", "#a3be8c", "#f08c00", "#0ca30c")
N_POINTS = 40
MIN_COS = 0.3                   # heading must roughly follow the lane (stationary vehicles: any)


def lane_color(cfg, i: int) -> str:
    c = (getattr(cfg, "color", "") or "").strip()
    return c if c.startswith("#") and len(c) in (4, 7) else LANE_PALETTE[i % len(LANE_PALETTE)]


def resample(pts, n: int = N_POINTS) -> np.ndarray:
    a = np.asarray(pts, float).reshape(-1, 2)
    seg = np.hypot(*np.diff(a, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] <= 0:
        return np.repeat(a[:1], n, axis=0)
    s = np.linspace(0, cum[-1], n)
    return np.column_stack([np.interp(s, cum, a[:, 0]), np.interp(s, cum, a[:, 1])])


class Lane:
    def __init__(self, cfg, i: int):
        self.id = cfg.id
        self.name = cfg.name or cfg.id
        self.color = lane_color(cfg, i)
        L, R = resample(cfg.left), resample(cfg.right)
        same = np.hypot(*(L[0] - R[0])) + np.hypot(*(L[-1] - R[-1]))
        crossed = np.hypot(*(L[0] - R[-1])) + np.hypot(*(L[-1] - R[0]))
        if crossed < same:                    # right edge clicked the other way round
            R = R[::-1]
        self.left, self.right = L, R
        self.centre = (L + R) / 2
        self.polygon = np.vstack([L, R[::-1]])
        d = np.diff(self.centre, axis=0)
        seg = np.hypot(*d.T)
        self.cum = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(self.cum[-1])
        self.dirs = d / np.maximum(seg, 1e-9)[:, None]
        self.width = float(np.median(np.hypot(*(L - R).T)))

    def locate(self, pts):
        """For each point: (station 0..1 along the lane, unit lane direction there)."""
        p = np.asarray(pts, float).reshape(-1, 2)
        a, b = self.centre[:-1], self.centre[1:]
        ab = b - a
        L2 = np.maximum((ab ** 2).sum(1), 1e-9)
        t = np.clip(((p[:, None, :] - a[None]) * ab[None]).sum(2) / L2[None], 0, 1)
        proj = a[None] + t[..., None] * ab[None]
        dist = np.hypot(*(p[:, None, :] - proj).transpose(2, 0, 1))
        k = dist.argmin(1)
        st = (self.cum[k] + t[np.arange(len(p)), k] * np.hypot(*ab[k].T)) / max(self.length, 1e-9)
        return st, self.dirs[k]

    def mask(self, rows: int, cols: int, cell: float) -> np.ndarray:
        m = np.zeros((rows, cols), np.uint8)
        poly = (self.polygon / cell).round().astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(m, [poly], 1)
        return m.astype(bool)

    def arrows(self, every: float = 0.2) -> list:
        """Direction marks along the centre line: [x, y, angle deg] every `every` of the length."""
        out = []
        for f in np.arange(every / 2, 1.0, every):
            s = f * self.length
            k = int(np.clip(np.searchsorted(self.cum, s) - 1, 0, len(self.dirs) - 1))
            u = (s - self.cum[k]) / max(self.cum[k + 1] - self.cum[k], 1e-9)
            x, y = self.centre[k] + u * (self.centre[k + 1] - self.centre[k])
            out.append([round(float(x), 1), round(float(y), 1),
                        round(math.degrees(math.atan2(self.dirs[k][1], self.dirs[k][0])), 1)])
        return out

    def geometry(self) -> dict:
        r = lambda a: [[round(float(x), 1), round(float(y), 1)] for x, y in a]
        mid = len(self.centre) // 2
        return {"id": self.id, "name": self.name, "color": self.color, "polygon": r(self.polygon),
                "centre": r(self.centre), "arrows": self.arrows(), "label": r([self.centre[mid]])[0],
                "length_px": round(self.length, 1), "width_px": round(self.width, 1)}


def assign(lanes: list[Lane], masks: list[np.ndarray], cell: float, pts: np.ndarray,
           headings: np.ndarray, moving: np.ndarray) -> np.ndarray:
    """Best lane index per point (-1 = none): inside the lane, and heading along it (cos >=
    MIN_COS) unless stationary; in overlaps the best-matching direction wins."""
    n = len(pts)
    best = np.full(n, -1)
    score = np.full(n, -np.inf)
    if not n:
        return best
    rows, cols = masks[0].shape if masks else (0, 0)
    gx = np.clip((pts[:, 0] / cell).astype(int), 0, cols - 1)
    gy = np.clip((pts[:, 1] / cell).astype(int), 0, rows - 1)
    for li, (lane, m) in enumerate(zip(lanes, masks)):
        inside = m[gy, gx]
        if not inside.any():
            continue
        idx = np.nonzero(inside)[0]
        _, dirs = lane.locate(pts[idx])
        cos = (dirs * headings[idx]).sum(1)
        sc = np.where(moving[idx], cos, 0.5)
        ok = (~moving[idx]) | (cos >= MIN_COS)
        better = ok & (sc > score[idx])
        best[idx[better]] = li
        score[idx[better]] = sc[better]
    return best
