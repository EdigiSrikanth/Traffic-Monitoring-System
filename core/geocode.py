"""Approximate address of a map point (OpenStreetMap Nominatim reverse geocoding), cached on disk.

Nominatim's usage policy: at most 1 request per second, an identifying User-Agent, cache the
results. Only the coordinates are sent. The road name, when known, comes from the OSM road network
already fetched for the flight (core/roadalign.py), which names the road the traffic was on more
reliably than Nominatim's nearest object.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

log = logging.getLogger("geocode")
CACHE = Path(__file__).resolve().parent.parent / "out" / "osm_cache" / "geocode.json"
URL = "https://nominatim.openstreetmap.org/reverse"
USER_AGENT = "traffic-ai-flightmap/1.0"
_lock = threading.Lock()
_last = [0.0]

AREA_KEYS = ("neighbourhood", "suburb", "quarter", "city_district", "village", "town")
CITY_KEYS = ("city", "town", "state_district", "county")


def _load() -> dict:
    try:
        return json.loads(CACHE.read_text())
    except (OSError, ValueError):
        return {}


def reverse(lat: float, lon: float, zoom: int = 17, timeout: int = 20) -> dict | None:
    """Nominatim reverse result ({display_name, address{...}}) or None (offline / error)."""
    key = f"{lat:.5f},{lon:.5f},{zoom}"
    with _lock:
        cache = _load()
        if key in cache:
            return cache[key]
        wait = 1.1 - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        q = urllib.parse.urlencode({"format": "jsonv2", "lat": f"{lat:.6f}", "lon": f"{lon:.6f}", "zoom": zoom,
                                    "addressdetails": 1, "accept-language": "en"})
        try:
            req = urllib.request.Request(f"{URL}?{q}", headers={"User-Agent": USER_AGENT})
            data = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
        except Exception as exc:
            log.info("reverse geocoding failed (%s)", exc)
            return None
        res = {"display_name": data.get("display_name"), "address": data.get("address") or {}}
        cache[key] = res
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        tmp = CACHE.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache))
        tmp.replace(CACHE)
        return res


def place(lat: float, lon: float, road: str | None = None) -> dict | None:
    """{"road", "area", "city", "postcode", "state", "short", "full", "lat", "lon"} for display.
    `road`: the road name if already known (nearest named OSM road under the traffic)."""
    r = reverse(lat, lon)
    if r is None and not road:
        return None
    a = (r or {}).get("address", {})
    road = road or a.get("road")
    area = next((a[k] for k in AREA_KEYS if a.get(k)), None)
    city = next((a[k] for k in CITY_KEYS if a.get(k)), None)
    parts = [x for x in (road, area, city) if x]
    seen, short = set(), []
    for x in parts:                                       # "Hyderabad, Hyderabad" -> once
        if x not in seen:
            seen.add(x)
            short.append(x)
    full = ", ".join(short + [x for x in (a.get("postcode"), a.get("state"), a.get("country")) if x and x not in seen])
    return {"road": road, "area": area, "city": city, "postcode": a.get("postcode"), "state": a.get("state"),
            "short": ", ".join(short) or (r or {}).get("display_name"), "full": full or (r or {}).get("display_name"),
            "lat": round(float(lat), 6), "lon": round(float(lon), 6)}
