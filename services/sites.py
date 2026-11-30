"""Per-place flight settings remembered across daily flights (out/sites.json).

Police patrols fly the same places every day, usually from the same take-off spot. DJI `rel_alt`
is the height above that TAKE-OFF point, not above the road: from a rooftop 40 m above the road
every distance and speed would be 2x too small at 40 m. Once the take-off height is entered for
one video (Setup -> Height above the road -> take-off point), later flights within `RADIUS_M`
use it automatically.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

FILE = Path(__file__).resolve().parent.parent / "out" / "sites.json"
RADIUS_M = 300.0


def _load() -> list[dict]:
    try:
        return json.loads(FILE.read_text())
    except (OSError, ValueError):
        return []


def _dist_m(a_lat, a_lon, b_lat, b_lon) -> float:
    k = 111_320.0
    return math.hypot((a_lat - b_lat) * k, (a_lon - b_lon) * k * math.cos(math.radians(a_lat)))


def remember(lat: float, lon: float, takeoff_height_m: float, camera_id: str, name: str = "") -> None:
    """Store (or replace) the take-off height for the place around (lat, lon)."""
    sites = [s for s in _load() if _dist_m(lat, lon, s["lat"], s["lon"]) > RADIUS_M]
    sites.append({"lat": round(lat, 6), "lon": round(lon, 6), "takeoff_height_m": float(takeoff_height_m),
                  "camera_id": camera_id, "name": name, "saved": time.strftime("%Y-%m-%dT%H:%M:%S")})
    FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(sites, indent=1))
    os.replace(tmp, FILE)


def lookup(lat: float, lon: float) -> dict | None:
    """The remembered setting of the nearest place within RADIUS_M, or None."""
    best = None
    for s in _load():
        d = _dist_m(lat, lon, s["lat"], s["lon"])
        if d <= RADIUS_M and (best is None or d < best[0]):
            best = (d, s)
    return best[1] if best else None
