"""Daily / weekly / monthly traffic reports from the processed drone flights.

The intended use: traffic police fly the same places every day (e.g. one hour every evening);
the report compares a period with the one before it, per place, so they can see where things
improve or get worse. Everything comes from results already on disk (no AI again):

    out/<cam>/overlay/flight.json   place (address), hexagons, traffic routes, pins, summary
    out/<cam>/overlay/timeline.json every vehicle (class, median / max speed), events

Totals depend on how long each flight was, so comparisons use RATES (incidents per hour, share
of the time congested) and averages weighted by flight time. Volume = vehicles IN VIEW (average
and peak over the flight, from the per-0.2 s ground positions): a hovering drone has no counting
line, and track counts are inflated by ID switches (occlusions), so they are shown as detail only.
Compare volumes of the same place flown the same way (height / zoom), as the patrols do.

Traffic health score (0-100, higher is better), per flight, then flight-time weighted:
    35 % speed        median vehicle speed / (0.6 x speed limit), capped at 1
    25 % density      1 - road occupancy / 40 %
    25 % congestion   1 - (minutes congested / minutes flown) / 50 %
    15 % safety       1 - vehicle incidents per hour / 30   (overspeed, wrong way, stopped; pedestrian
                      alerts are reported separately: one crowded crossing can raise hundreds)
(each part clipped to 0..1). It is a summary for comparing days and places, not a standard.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

log = logging.getLogger("reports")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
LEVEL = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}
INCIDENTS = ("overspeed", "wrong_way", "stopped", "pedestrian_on_carriageway")
VEHICLE_INCIDENTS = ("overspeed", "wrong_way", "stopped")
SAME_PLACE_M = 300.0                         # flights whose centres are this close: one location
_cache: dict[str, tuple[float, dict]] = {}


def report_tz() -> ZoneInfo:
    return ZoneInfo(os.getenv("REPORT_TZ", "Asia/Kolkata"))


# --------------------------------------------------------------------------- one flight
def _local_time(cam: str, name: str, base_time: str | None) -> datetime | None:
    """The pilot's local clock: DJI file names carry it (DJI_YYYYMMDDHHMMSS_...); the MP4
    creation tag (base_time) is written in another zone by DJI, so it is only the fallback."""
    for s in (name or "", cam):
        m = re.search(r"(20\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})", s)
        if m:
            try:
                return datetime(*map(int, m.groups()), tzinfo=report_tz())
            except ValueError:
                pass
    if base_time:
        try:
            return datetime.fromisoformat(base_time).astimezone(report_tz())
        except ValueError:
            pass
    return None


def _health(speed, limit, density, cong_share, inc_per_h) -> float | None:
    parts, weights = [], []
    if speed is not None:
        parts.append(min(1.0, speed / (0.6 * (limit or 50.0)))); weights.append(0.35)
    if density is not None:
        parts.append(1 - min(1.0, density / 0.4)); weights.append(0.25)
    parts.append(1 - min(1.0, cong_share / 0.5)); weights.append(0.25)
    parts.append(1 - min(1.0, inc_per_h / 30.0)); weights.append(0.15)
    return round(100 * float(np.dot(parts, weights) / sum(weights)), 1)


def load_flight(cam: str) -> dict | None:
    d = OUT / cam / "overlay"
    fp = d / "flight.json"
    try:
        mt = max(fp.stat().st_mtime, (d / "timeline.json").stat().st_mtime)
    except OSError:
        return None
    hit = _cache.get(cam)
    if hit and hit[0] == mt:
        return hit[1]
    try:
        fl = json.loads(fp.read_bytes())
        tl = json.loads((d / "timeline.json").read_bytes())
        idx = json.loads((d / "index.json").read_bytes())
    except (OSError, ValueError):
        return None
    s = fl.get("summary") or {}
    dur = float(fl.get("end_s", 0) - fl.get("start_s", 0)) or float(idx.get("processed_until_s") or 0)
    if dur <= 1:
        return None
    hours = dur / 3600.0
    veh = [v for v in tl.get("vehicles", []) if v[1] != "person"]
    persons = sum(1 for v in tl.get("vehicles", []) if v[1] == "person")
    classes: dict[str, int] = {}
    for v in veh:
        classes[v[1]] = classes.get(v[1], 0) + 1
    med = [v[2] for v in veh if v[2] is not None]
    mx = [v[3] for v in veh if v[3] is not None]
    limit = idx.get("limit_kmh") or 50.0
    pins = fl.get("pins", [])
    jams = [p for p in pins if p.get("type") == "congestion"]
    cong_min = sum((p.get("duration_s") or 0) for p in jams) / 60.0
    inc = {k: sum(1 for p in pins if p.get("type") == k) for k in INCIDENTS}
    n_inc = sum(inc[k] for k in VEHICLE_INCIDENTS)
    speed = float(np.median(med)) if med else s.get("speed_kmh")
    density = s.get("density")
    addr = fl.get("address") or s.get("address") or {}
    centre = s.get("centre") or ([addr["lat"], addr["lon"]] if addr.get("lat") is not None else None)
    lt = _local_time(cam, fl.get("name") or "", fl.get("base_time"))
    live = fl.get("live") or {}
    lcls = live.get("classes") or []
    per_sample: dict[int, list] = {}
    for r in live.get("v", []):
        c = lcls[r[2]] if 0 <= r[2] < len(lcls) else ""
        x = per_sample.setdefault(r[0], [0, 0])
        x[1 if c == "person" else 0] += 1
    n_samples = max(1, len(live.get("t", [])))
    in_view = [per_sample.get(k, [0, 0])[0] for k in range(n_samples)]
    rec = {
        "id": cam,
        "in_view_avg": round(float(np.mean(in_view)), 1) if per_sample else None,
        "in_view_peak": int(max(in_view)) if per_sample else None,
        "persons_in_view_avg": round(float(np.mean([per_sample.get(k, [0, 0])[1] for k in range(n_samples)])), 1) if per_sample else None, "name": fl.get("name") or cam, "geo": bool(fl.get("geo")),
        "local_time": lt.isoformat() if lt else None, "date": lt.date().isoformat() if lt else None,
        "hour": round(lt.hour + lt.minute / 60, 2) if lt else None,
        "duration_s": round(dur, 1), "address": addr or None,
        "lat": centre[0] if centre else None, "lon": centre[1] if centre else None,
        "vehicles": len(veh), "persons": persons, "classes": classes,
        "veh_per_hour": round(len(veh) / hours, 1),
        "speed_kmh": round(speed, 1) if speed is not None else None,
        "speed_p85": round(float(np.percentile(mx, 85)), 1) if mx else None,
        "overspeed_share": round(float(np.mean(np.asarray(mx) > limit)), 3) if mx else None,
        "limit_kmh": limit, "density": density,
        "jams": len(jams), "congestion_min": round(cong_min, 2),
        "worst_level": max((p.get("level") for p in jams), key=lambda l: LEVEL.get(l, 0), default=None),
        "incidents": inc, "incidents_per_hour": round(n_inc / hours, 1),
        "ped_alerts_per_hour": round(inc["pedestrian_on_carriageway"] / hours, 1),
        "hexes": s.get("hexes") or [],
        "flows": [{"line": f.get("line"), "vehicles": f.get("vehicles"), "kmh": f.get("kmh")}
                  for f in fl.get("flows", []) if f.get("line")],
        "route": [[p[1], p[2], p[3]] for p in fl.get("route", []) if p[1] is not None][:: max(1, len(fl.get("route", [])) // 120)],
        "hotspots": [{k: p.get(k) for k in ("t", "level", "vehicles", "duration_s", "lat", "lon", "snapshot", "road")}
                     for p in sorted(jams, key=lambda p: (-LEVEL.get(p.get("level"), 0), -(p.get("duration_s") or 0)))[:5]],
    }
    rec["health"] = _health(rec["speed_kmh"], limit, density, cong_min / (dur / 60.0), rec["incidents_per_hour"])
    _cache[cam] = (mt, rec)
    return rec


def all_flights() -> list[dict]:
    out = []
    if not OUT.exists():
        return out
    for d in sorted(OUT.iterdir()):
        if (d / "overlay" / "flight.json").exists():
            r = load_flight(d.name)
            if r and r["date"]:
                out.append(r)
    return out


# --------------------------------------------------------------------------- places
def _dist_m(a, b) -> float:
    dl = (a[0] - b[0]) * 110_574.0
    dn = (a[1] - b[1]) * 111_320.0 * math.cos(math.radians(a[0]))
    return math.hypot(dl, dn)


def locations(flights: list[dict]) -> dict[str, dict]:
    """Group flights by place (centres within SAME_PLACE_M). Key: stable slug of the first name."""
    locs: list[dict] = []
    for f in sorted(flights, key=lambda f: f["local_time"] or ""):
        if f["lat"] is None:
            f["location"] = "unknown"
            continue
        for L in locs:
            if _dist_m((L["lat"], L["lon"]), (f["lat"], f["lon"])) <= SAME_PLACE_M:
                f["location"] = L["key"]
                L["flights"] += 1
                break
        else:
            a = f.get("address") or {}
            name = ", ".join(x for x in (a.get("road"), a.get("area")) if x) or a.get("short") or f["name"]
            key = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:48] or f["id"]
            twins = [L for L in locs if L["base"] == name]
            if twins:                                 # another stretch of the same named road: (A), (B), ...
                twins[0]["name"] = f"{name} (A)"
                key, name = f"{key}-{len(twins) + 1}", f"{name} ({chr(65 + len(twins))})"
            locs.append({"key": key, "name": name, "base": name.rsplit(" (", 1)[0], "city": a.get("city"), "lat": f["lat"], "lon": f["lon"], "flights": 1})
            f["location"] = key
    out = {L["key"]: L for L in locs}
    if any(f.get("location") == "unknown" for f in flights):
        out["unknown"] = {"key": "unknown", "name": "No GPS", "city": None, "lat": None, "lon": None,
                          "flights": sum(1 for f in flights if f.get("location") == "unknown")}
    return out


# --------------------------------------------------------------------------- periods
def period_bounds(period: str, anchor: date) -> tuple[date, date]:
    if period == "day":
        return anchor, anchor
    if period == "week":
        s = anchor - timedelta(days=anchor.weekday())
        return s, s + timedelta(days=6)
    if period == "month":
        s = anchor.replace(day=1)
        e = (s.replace(year=s.year + 1, month=1) if s.month == 12 else s.replace(month=s.month + 1)) - timedelta(days=1)
        return s, e
    raise ValueError("period must be day, week or month")


def previous_anchor(period: str, start: date) -> date:
    if period == "day":
        return start - timedelta(days=1)
    if period == "week":
        return start - timedelta(days=7)
    return (start - timedelta(days=1)).replace(day=1)


def aggregate(flights: list[dict]) -> dict:
    """Period KPIs: rates and flight-time weighted averages."""
    if not flights:
        return {"flights": 0}
    w = np.array([f["duration_s"] for f in flights], float)
    hours = w.sum() / 3600.0

    def wavg(key):
        v = np.array([np.nan if f[key] is None else f[key] for f in flights], float)
        ok = np.isfinite(v)
        return round(float((v[ok] * w[ok]).sum() / w[ok].sum()), 3) if ok.any() else None

    classes: dict[str, int] = {}
    inc = {k: 0 for k in INCIDENTS}
    for f in flights:
        for k, n in f["classes"].items():
            classes[k] = classes.get(k, 0) + n
        for k, n in f["incidents"].items():
            inc[k] += n
    veh = sum(f["vehicles"] for f in flights)
    cong = sum(f["congestion_min"] for f in flights)
    return {
        "flights": len(flights), "hours": round(hours, 2), "minutes": round(hours * 60, 1),
        "vehicles": veh, "persons": sum(f["persons"] for f in flights),
        "veh_per_hour": round(veh / hours, 1) if hours else None,
        "speed_kmh": None if wavg("speed_kmh") is None else round(wavg("speed_kmh"), 1),
        "in_view_avg": None if wavg("in_view_avg") is None else round(wavg("in_view_avg"), 1),
        "in_view_peak": max((f["in_view_peak"] for f in flights if f["in_view_peak"] is not None), default=None),
        "persons_in_view_avg": None if wavg("persons_in_view_avg") is None else round(wavg("persons_in_view_avg"), 1),
        "density": wavg("density"), "overspeed_share": wavg("overspeed_share"),
        "jams": sum(f["jams"] for f in flights), "congestion_min": round(cong, 1),
        "congestion_share": round(cong / (hours * 60), 3) if hours else None,
        "worst_level": max((f["worst_level"] for f in flights if f["worst_level"]), key=lambda l: LEVEL.get(l, 0), default=None),
        "incidents": inc, "incidents_total": sum(inc[k] for k in VEHICLE_INCIDENTS),
        "incidents_per_hour": round(sum(inc[k] for k in VEHICLE_INCIDENTS) / hours, 1) if hours else None,
        "ped_alerts_per_hour": round(inc["pedestrian_on_carriageway"] / hours, 1) if hours else None,
        "classes": dict(sorted(classes.items(), key=lambda kv: -kv[1])),
        "health": None if wavg("health") is None else round(wavg("health"), 1),
        "avg_start_hour": round(float(np.mean([f["hour"] for f in flights if f["hour"] is not None])), 2),
    }


def _delta(cur, prev) -> float | None:
    if cur is None or prev in (None, 0):
        return None
    return round((cur - prev) / abs(prev) * 100.0, 1)


def compare(cur: dict, prev: dict) -> dict:
    keys = ("in_view_avg", "in_view_peak", "veh_per_hour", "speed_kmh", "density", "jams", "congestion_min", "congestion_share",
            "incidents_per_hour", "ped_alerts_per_hour", "health", "overspeed_share", "flights", "hours")
    return {k: _delta(cur.get(k), prev.get(k)) for k in keys}


# --------------------------------------------------------------------------- 3D scene data
def scene(flights: list[dict], hex_m: float = 8.0) -> dict | None:
    """Columns (re-binned on one lattice: each flight has its own), traffic routes and drone routes
    of the flights at ONE place, for the 3D landscape slide. Coordinates: lat/lon."""
    pts = [(f, h) for f in flights for h in f["hexes"]]
    if not pts:
        return None
    lat0 = float(np.mean([f["lat"] for f in flights if f["lat"] is not None]))
    lon0 = float(np.mean([f["lon"] for f in flights if f["lon"] is not None]))
    kx, ky = 111_320.0 * math.cos(math.radians(lat0)), 110_574.0
    from core.hexgrid import SQ3, hex_center, hex_of
    R = hex_m / SQ3
    bins: dict[tuple, dict] = {}
    for f, (ring, kmh, dens, veh) in pts:
        c = np.mean(np.asarray(ring, float), axis=0)
        e, n = (c[1] - lon0) * kx, (c[0] - lat0) * ky
        q, r = hex_of(np.array([[e, n]]), R)
        b = bins.setdefault((int(q[0]), int(r[0])), {"veh": 0.0, "dw": 0.0, "d": 0.0, "kw": 0.0, "k": 0.0, "flights": set()})
        b["veh"] += veh or 0
        if dens is not None:
            b["d"] += dens * (veh or 1); b["dw"] += veh or 1
        if kmh is not None:
            b["k"] += kmh * (veh or 1); b["kw"] += veh or 1
        b["flights"].add(f["id"])
    cols = []
    for (q, r), b in bins.items():
        ce = hex_center([q], [r], R)[0]
        cols.append([round(lat0 + ce[1] / ky, 7), round(lon0 + ce[0] / kx, 7), round(b["veh"] / len(b["flights"]), 1),
                     round(b["d"] / b["dw"], 4) if b["dw"] else None, round(b["k"] / b["kw"], 1) if b["kw"] else None])
    return {"centre": [lat0, lon0], "hex_m": hex_m, "columns": cols,
            "flows": [fl for f in flights for fl in f["flows"]],
            "routes": [f["route"] for f in flights if f["route"]]}


# --------------------------------------------------------------------------- insights
def insights(period: str, cur: dict, prev: dict, delta: dict, flights: list[dict], days: list[dict],
             locs_table: list[dict], same_places: bool = True) -> list[dict]:
    """Plain-language findings, worst first; level: bad / warn / good / info. `same_places`: both
    periods flew the same places (else the overall changes mix places: said so, volume skipped)."""
    out = []
    label = {"day": "the day before", "week": "last week", "month": "last month"}[period]
    if not cur.get("flights"):
        return [{"level": "warn", "text": "No flights in this period: nothing was recorded."}]
    if not prev.get("flights"):
        out.append({"level": "info", "text": f"No flights {label}: this period becomes the baseline for the next comparison."})
    elif not same_places:
        out.append({"level": "info", "text": f"Different places were flown {label}, so the overall changes below mix places. "
                                             "Pick one place (top right) for a like-for-like comparison."})
    d = delta
    if d.get("health") is not None and abs(d["health"]) >= 5:
        out.append({"level": "good" if d["health"] > 0 else "bad",
                    "text": f"Traffic health {'improved' if d['health'] > 0 else 'worsened'} {abs(d['health']):.0f} % vs {label} "
                            f"({prev.get('health')} → {cur.get('health')})."})
    if d.get("speed_kmh") is not None and abs(d["speed_kmh"]) >= 10:
        out.append({"level": "good" if d["speed_kmh"] > 0 else "bad",
                    "text": f"Average speed {'up' if d['speed_kmh'] > 0 else 'down'} {abs(d['speed_kmh']):.0f} % "
                            f"({prev.get('speed_kmh')} → {cur.get('speed_kmh')} km/h)."})
    if cur.get("congestion_min", 0) > 0 or prev.get("congestion_min", 0) > 0:
        pc, cc = prev.get("congestion_share") or 0, cur.get("congestion_share") or 0
        if cc > pc * 1.2 + 0.01:
            out.append({"level": "bad", "text": f"Congestion more frequent: {cc * 100:.0f} % of the flown time (was {pc * 100:.0f} %), "
                                                f"{cur['jams']} jam(s), worst {cur.get('worst_level') or '—'}."})
        elif cc < pc * 0.8 - 0.01:
            out.append({"level": "good", "text": f"Congestion less frequent: {cc * 100:.0f} % of the flown time (was {pc * 100:.0f} %)."})
    inc_c, inc_p = cur.get("incidents") or {}, prev.get("incidents") or {}
    names = {"overspeed": "Overspeeding", "wrong_way": "Wrong-way driving", "stopped": "Stopped vehicles",
             "pedestrian_on_carriageway": "Pedestrians on the carriageway"}
    hc, hp = cur.get("hours") or 1, prev.get("hours") or 1
    for k in INCIDENTS:
        rc, rp = inc_c.get(k, 0) / hc, inc_p.get(k, 0) / hp
        if inc_c.get(k, 0) >= 3 and rc > rp * 1.3:
            out.append({"level": "bad" if k in ("wrong_way", "pedestrian_on_carriageway") else "warn",
                        "text": f"{names[k]} up: {rc:.1f}/hour (was {rp:.1f}/hour). Consider enforcement at the hotspots shown."})
        elif inc_p.get(k, 0) >= 3 and rc < rp * 0.7:
            out.append({"level": "good", "text": f"{names[k]} down: {rc:.1f}/hour (was {rp:.1f}/hour)."})
    if cur.get("overspeed_share") and cur["overspeed_share"] > 0.1:
        out.append({"level": "warn", "text": f"{cur['overspeed_share'] * 100:.0f} % of vehicles exceeded the speed limit at some point."})
    ranked = [l for l in locs_table if l["current"].get("health") is not None]
    if len(ranked) > 1:
        worst = min(ranked, key=lambda l: l["current"]["health"])
        out.append({"level": "warn", "text": f"Lowest traffic health: {worst['name']} ({worst['current']['health']}). Prioritise it."})
    improved = [l for l in ranked if (l["delta"].get("health") or 0) >= 5]
    if improved:
        best = max(improved, key=lambda l: l["delta"]["health"])
        out.append({"level": "good", "text": f"Most improved: {best['name']} (+{best['delta']['health']:.0f} %)."})
    if period != "day":
        missed = [x["date"] for x in days if not x["flights"]]
        if missed:
            out.append({"level": "warn", "text": f"No patrol flight on {len(missed)} of {len(days)} days "
                                                 f"({', '.join(m[5:] for m in missed[:6])}{'…' if len(missed) > 6 else ''}): "
                                                 "daily flights make the comparison reliable."})
        hrs = [f["hour"] for f in flights if f["hour"] is not None]
        if len(hrs) >= 3 and float(np.std(hrs)) > 1.0:
            out.append({"level": "info", "text": f"Flight start times vary by ±{np.std(hrs):.1f} h: flying at the same time each day "
                                                 "makes days comparable."})
        busiest = max((x for x in days if x["flights"]), key=lambda x: x["kpi"].get("in_view_avg") or 0, default=None)
        if busiest and busiest["kpi"].get("in_view_avg") is not None:
            out.append({"level": "info", "text": f"Busiest day: {busiest['date']} ({busiest['kpi']['in_view_avg']:.0f} vehicles in view "
                                                 f"on average, peak {busiest['kpi']['in_view_peak']})."})
    if same_places and d.get("in_view_avg") is not None and abs(d["in_view_avg"]) >= 15:
        out.append({"level": "info", "text": f"Traffic volume {'up' if d['in_view_avg'] > 0 else 'down'} {abs(d['in_view_avg']):.0f} % "
                                             f"({prev.get('in_view_avg')} → {cur.get('in_view_avg')} vehicles in view on average)."})
    order = {"bad": 0, "warn": 1, "good": 2, "info": 3}
    return sorted(out, key=lambda x: order[x["level"]])


# --------------------------------------------------------------------------- the report
def build_report(period: str = "week", anchor: str | None = None, location: str | None = None) -> dict:
    flights = all_flights()
    locs = locations(flights)
    dates = sorted({f["date"] for f in flights})
    a = date.fromisoformat(anchor) if anchor else (date.fromisoformat(dates[-1]) if dates else datetime.now(report_tz()).date())
    s, e = period_bounds(period, a)
    ps, pe = period_bounds(period, previous_anchor(period, s))
    sel = [f for f in flights if not location or location == "all" or f["location"] == location]
    inper = lambda f, x, y: x.isoformat() <= f["date"] <= y.isoformat()
    cur_f = [f for f in sel if inper(f, s, e)]
    prev_f = [f for f in sel if inper(f, ps, pe)]
    cur, prev = aggregate(cur_f), aggregate(prev_f)
    delta = compare(cur, prev)
    same = {f["location"] for f in cur_f} == {f["location"] for f in prev_f}

    days = []
    dd = s
    while dd <= e:
        fl = [f for f in cur_f if f["date"] == dd.isoformat()]
        days.append({"date": dd.isoformat(), "flights": len(fl), "kpi": aggregate(fl)})
        dd += timedelta(days=1)

    table = []
    for k, L in locs.items():
        cf = [f for f in cur_f if f["location"] == k]
        if not cf:
            continue
        pf = [f for f in prev_f if f["location"] == k]
        c, p = aggregate(cf), aggregate(pf)
        table.append({**L, "current": c, "previous": p, "delta": compare(c, p)})
    table.sort(key=lambda l: -(l["current"].get("health") or 0))

    # 3D: the chosen place, else the most flown place of the period
    scene_loc = location if location and location != "all" else (
        max(table, key=lambda l: l["current"]["flights"])["key"] if table else None)
    sc = scene([f for f in cur_f if f["location"] == scene_loc]) if scene_loc else None

    hot = sorted((dict(h, flight=f["id"], flight_name=f["name"], place=locs.get(f["location"], {}).get("name"))
                  for f in cur_f for h in f["hotspots"]),
                 key=lambda h: (-LEVEL.get(h.get("level"), 0), -(h.get("duration_s") or 0)))[:8]
    strip = lambda f: {k: v for k, v in f.items() if k not in ("hexes", "flows", "route", "hotspots")}
    cal_from = (a.replace(day=1) - timedelta(days=62)).isoformat()
    calendar = {}
    for f in sel:
        if f["date"] >= cal_from:
            c = calendar.setdefault(f["date"], {"flights": 0, "health": []})
            c["flights"] += 1
            if f["health"] is not None:
                c["health"].append(f["health"])
    return {
        "period": period, "tz": str(report_tz()), "anchor": a.isoformat(),
        "start": s.isoformat(), "end": e.isoformat(), "prev_start": ps.isoformat(), "prev_end": pe.isoformat(),
        "location": location or "all", "locations": list(locs.values()), "available_dates": dates,
        "current": cur, "previous": prev, "delta": delta, "days": days, "table": table,
        "flights": [strip(f) for f in sorted(cur_f, key=lambda f: f["local_time"])],
        "hotspots": hot, "scene_location": scene_loc, "scene": sc,
        "calendar": {k: {"flights": v["flights"], "health": round(float(np.mean(v["health"])), 1) if v["health"] else None}
                     for k, v in sorted(calendar.items())},
        "same_places": same,
        "insights": insights(period, cur, prev, delta, cur_f, days, table, same),
        "generated": datetime.now(timezone.utc).isoformat(),
    }
