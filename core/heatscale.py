"""The one colour scale of the Heatmap, the trails and the legend: exactly three colours.

    green = free / light, yellow = medium, red = congested / heavy (red always means bad).

Speed (km/h, low = congestion):  red < s0 <= yellow < s1 <= green
Density (share of time occupied): green < d0 <= yellow < d1 <= red

s0 defaults to the camera's congestion "slow below" limit, s1 to half the speed limit. There is
never an in-between hue. Mirror: web/src/overlay/heatScale.ts.
"""
from __future__ import annotations

import math

import numpy as np

GREEN, YELLOW, RED = 0, 1, 2
HEX = ("#0ca30c", "#fab219", "#d03b3b")              # dashboard STATUS good / warning / critical
RGB = ((12, 163, 12), (250, 178, 25), (208, 59, 59))
DENSITY_BANDS = (0.15, 0.40)


def speed_bands(slow_kmh: float = 10.0, limit_kmh: float | None = 60.0, override=None) -> list[float]:
    if override:
        return [float(override[0]), float(override[1])]
    s0 = float(slow_kmh)
    s1 = float(round(0.5 * (limit_kmh or 60.0)))
    return [s0, max(s1, s0 + 1.0)]


def make_scale(slow_kmh: float = 10.0, limit_kmh: float | None = 60.0, speed_override=None,
               density=DENSITY_BANDS) -> dict:
    """What heat.json carries; both renderers read their band edges from it."""
    return {"colors": {"green": HEX[0], "yellow": HEX[1], "red": HEX[2]},
            "speed_kmh": speed_bands(slow_kmh, limit_kmh, speed_override),
            "density": [float(density[0]), float(density[1])]}


def band(mode: str, value: float, scale: dict) -> int:
    """0 green / 1 yellow / 2 red; -1 when there is no value."""
    if value is None or not math.isfinite(value):
        return -1
    if mode == "speed":
        s0, s1 = scale["speed_kmh"]
        return RED if value < s0 else (YELLOW if value < s1 else GREEN)
    d0, d1 = scale["density"]
    return GREEN if value < d0 else (YELLOW if value < d1 else RED)


def band_array(mode: str, values: np.ndarray, scale: dict) -> np.ndarray:
    v = np.asarray(values, float)
    out = np.full(v.shape, -1, np.int8)
    ok = np.isfinite(v)
    if mode == "speed":
        s0, s1 = scale["speed_kmh"]
        out[ok] = np.where(v[ok] < s0, RED, np.where(v[ok] < s1, YELLOW, GREEN))
    else:
        d0, d1 = scale["density"]
        out[ok] = np.where(v[ok] < d0, GREEN, np.where(v[ok] < d1, YELLOW, RED))
    return out
