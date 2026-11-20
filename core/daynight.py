"""Day/night state from road-ROI brightness with hysteresis + hold (spec section 11)."""
from __future__ import annotations

import cv2
import numpy as np


class DayNightClassifier:
    def __init__(self, roi_polygon=None, night_below: float = 60, day_above: float = 80,
                 hold_s: float = 30, headlight_share: float = 0.02):
        self.roi = None if roi_polygon is None else np.array(roi_polygon, np.int32)
        self.lo, self.hi, self.hold, self.hl = night_below, day_above, hold_s, headlight_share
        self.state: str | None = None          # decided by the first sample, no hold
        self.pending: str | None = None
        self.since = 0.0
        self.mask = None
        self.level = self.sat_share = float("nan")

    def measure(self, img: np.ndarray) -> tuple[float, float]:
        if self.mask is None or self.mask.shape != img.shape[:2]:
            self.mask = np.full(img.shape[:2], 255, np.uint8)
            if self.roi is not None:
                self.mask[:] = 0
                cv2.fillPoly(self.mask, [self.roi], 255)
        small = img[::4, ::4]                    # brightness needs no full resolution
        m = self.mask[::4, ::4] > 0
        v = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 2][m]
        if v.size == 0:
            return float("nan"), 0.0
        return float(np.median(v)), float(np.mean(v > 240))

    def update(self, img: np.ndarray, ts: float) -> tuple[str, bool]:
        """Returns (state, changed). Call about once per second."""
        self.level, self.sat_share = self.measure(img)
        if not np.isfinite(self.level):
            return self.state or "day", False
        if self.level < self.lo:
            want = "night"
        elif self.level > self.hi:
            want = "day"
        elif self.sat_share >= self.hl and self.level < (self.lo + self.hi) / 2:
            want = "night"                       # dark-ish scene full of headlights
        else:
            want = self.state or ("night" if self.level < (self.lo + self.hi) / 2 else "day")
        if self.state is None:
            self.state = want
            return want, True
        if want != self.state:
            if self.pending != want:
                self.pending, self.since = want, ts
            elif ts - self.since >= self.hold:
                self.state, self.pending = want, None
                return self.state, True
        else:
            self.pending = None
        return self.state, False


_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def enhance_night(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    return cv2.cvtColor(cv2.merge((_CLAHE.apply(l), a, b)), cv2.COLOR_LAB2BGR)
