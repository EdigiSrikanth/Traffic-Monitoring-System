"""Ground metres <-> latitude / longitude, and what the camera sees on the ground.

The DJI telemetry (core/telemetry.parse_dji_srt) puts the drone and every ray-cast pixel in local
east / north metres: origin = the first GPS fix, equirectangular with cos(median latitude). GeoFrame
inverts exactly that, so a point from TelemetryTransformer.to_world lands on the map where the
video shows it (accuracy = the drone's GPS, about 1-3 m).
"""
from __future__ import annotations

import math

import numpy as np

M_PER_DEG_LAT = 110_540.0
M_PER_DEG_LON = 111_320.0


class GeoFrame:
    def __init__(self, lat_ref: float, lon_ref: float, lat_mid: float):
        self.lat_ref, self.lon_ref = float(lat_ref), float(lon_ref)
        self.coslat = math.cos(math.radians(float(lat_mid)))

    @classmethod
    def from_tele(cls, tele: dict) -> "GeoFrame":
        lat, lon = np.asarray(tele["lat"], float), np.asarray(tele["lon"], float)
        return cls(lat[0], lon[0], float(np.median(lat)))

    def to_latlon(self, en) -> np.ndarray:
        """(N, 2) east/north metres -> (N, 2) lat/lon degrees (NaN stays NaN)."""
        a = np.asarray(en, float).reshape(-1, 2)
        lat = self.lat_ref + a[:, 1] / M_PER_DEG_LAT
        lon = self.lon_ref + a[:, 0] / (M_PER_DEG_LON * self.coslat)
        return np.column_stack([lat, lon])

    def to_enu(self, latlon) -> np.ndarray:
        a = np.asarray(latlon, float).reshape(-1, 2)
        north = (a[:, 0] - self.lat_ref) * M_PER_DEG_LAT
        east = (a[:, 1] - self.lon_ref) * M_PER_DEG_LON * self.coslat
        return np.column_stack([east, north])


def footprint(to_world, W: int, H: int, n: int = 12) -> np.ndarray | None:
    """Ground polygon (east/north metres) of the area in view. Rows above the horizon (or beyond
    the transformer's maximum range) are cut where the ground becomes valid, per column."""
    xs = np.linspace(0, W - 1, n)
    ys = np.linspace(0, H - 1, 4 * n)
    top, bottom = [], []
    for x in xs:
        col = np.column_stack([np.full(len(ys), x), ys])
        g = np.asarray(to_world(col), float)
        ok = np.nonzero(np.isfinite(g).all(1))[0]
        if not len(ok):
            continue
        top.append(g[ok[0]])
        bottom.append(g[ok[-1]])
    if len(top) < 2:
        return None
    return np.vstack([np.asarray(top), np.asarray(bottom)[::-1]])
