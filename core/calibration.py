"""Image -> road-plane metres (spec section 10.3).

Homography from >=4 road-plane points (RANSAC for >4), or a flat ground
sample distance for a nadir drone (spec 10.6).
"""
from __future__ import annotations

import cv2
import numpy as np


class ViewTransformer:
    dynamic = False
    source = "calibrated"
    version = 0

    def __init__(self, image_points=None, world_size_m=None, world_points=None,
                 gsd_m_per_px: float | None = None):
        self.gsd = gsd_m_per_px
        if gsd_m_per_px is not None:
            self.H = np.diag([gsd_m_per_px, gsd_m_per_px, 1.0])
            self.roi = None                       # whole frame is valid
        else:
            src = np.float32(image_points)
            if world_points is None:
                w, l = world_size_m
                dst = np.float32([[0, 0], [w, 0], [w, l], [0, l]])   # TL, TR, BR, BL
            else:
                dst = np.float32(world_points)
            if len(src) == 4:
                self.H = cv2.getPerspectiveTransform(src, dst)
            else:
                self.H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 0.5)
                if self.H is None:
                    raise ValueError("homography failed; check calibration points")
            self.roi = cv2.convexHull(src).astype(np.float32)   # calibrated area
        self.Hinv = np.linalg.inv(self.H)

    @classmethod
    def from_cfg(cls, c) -> "ViewTransformer":
        return cls(c.image_points, c.world_size_m, c.world_points, c.gsd_m_per_px)

    @staticmethod
    def _apply(H, pts):
        pts = np.asarray(pts, dtype=np.float32)
        if pts.size == 0:
            return pts.reshape(0, 2)
        return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(-1, 2)

    def to_world(self, pts_px) -> np.ndarray:
        return self._apply(self.H, pts_px)

    def to_image(self, pts_m) -> np.ndarray:
        return self._apply(self.Hinv, pts_m)

    def inside(self, pts_px) -> np.ndarray:
        """Vectorised: True where a pixel point lies in the calibrated area."""
        pts = np.asarray(pts_px, dtype=np.float32).reshape(-1, 2)
        if self.roi is None:
            return np.ones(len(pts), bool)
        return np.array([cv2.pointPolygonTest(self.roi, (float(x), float(y)), False) >= 0
                         for x, y in pts], dtype=bool)

    def describe(self) -> str:
        return f"calibrated ({self.gsd:g} m/px)" if self.gsd is not None else "calibrated (road rectangle)"

    def birdseye(self, img: np.ndarray, px_per_m: float = 20.0, margin_m: float = 2.0):
        """Warp to a top-down view, for visually checking a calibration."""
        h, w = img.shape[:2]
        corners = self.to_world([[0, 0], [w, 0], [w, h], [0, h]]) if self.roi is None \
            else self.to_world(self.roi.reshape(-1, 2))
        lo = corners.min(0) - margin_m
        hi = corners.max(0) + margin_m
        S = np.array([[px_per_m, 0, -lo[0] * px_per_m],
                      [0, px_per_m, -lo[1] * px_per_m], [0, 0, 1]])
        size = tuple(int(v) for v in np.minimum((hi - lo) * px_per_m, 4000))
        return cv2.warpPerspective(img, S @ self.H, size)
