"""Daily / weekly / monthly reports (services/reports.py) from flight results on disk."""
import json
from datetime import date

import pytest

from services import reports as rp


def write_flight(out, cam, *, lat, lon, minutes=60.0, vehicles=120, speed=30.0, density=0.1, jams=(), incidents=(),
                 road="MG Road", area="Ramgopalpet", in_view=20, persons=0):
    d = out / cam / "overlay"
    d.mkdir(parents=True)
    dur = minutes * 60
    pins = [{"type": "congestion", "level": lvl, "duration_s": s, "vehicles": 10, "lat": lat, "lon": lon, "t": 5.0,
             "snapshot": None, "road": road} for lvl, s in jams]
    pins += [{"type": t, "lat": lat, "lon": lon, "t": 1.0} for t in incidents]
    n = 5                                                   # live samples: `in_view` vehicles + `persons` each
    live = {"t": [i * 0.2 for i in range(n)], "classes": ["car", "person"],
            "v": [[k, i, 0, lat, lon, 90] for k in range(n) for i in range(in_view)]
                 + [[k, 900 + i, 1, lat, lon, None] for k in range(n) for i in range(persons)]}
    (d / "flight.json").write_text(json.dumps({
        "name": cam.upper(), "geo": True, "start_s": 0.0, "end_s": dur, "base_time": None,
        "address": {"road": road, "area": area, "city": "Hyderabad", "short": f"{road}, {area}, Hyderabad", "lat": lat, "lon": lon},
        "summary": {"centre": [lat, lon], "density": density, "hexes": [[[[lat, lon], [lat + 1e-5, lon], [lat, lon + 1e-5]], speed, density, 5]]},
        "pins": pins, "flows": [{"line": [[lat, lon], [lat + 1e-4, lon]], "vehicles": 5, "kmh": speed}],
        "route": [[0, lat, lon, 80.0, 0.0]], "live": live}))
    (d / "timeline.json").write_text(json.dumps({"vehicles": [[i, "car", speed, speed + 5, 0, 5, None, None] for i in range(vehicles)]
                                                 + [[9000, "person", 4, 5, 0, 5, None, None]], "events": []}))
    (d / "index.json").write_text(json.dumps({"processed_until_s": dur, "limit_kmh": 50.0}))


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "OUT", tmp_path)
    rp._cache.clear()
    return tmp_path


def test_period_bounds():
    assert rp.period_bounds("week", date(2026, 11, 26)) == (date(2026, 11, 23), date(2026, 11, 29))
    assert rp.period_bounds("month", date(2026, 12, 9)) == (date(2026, 12, 1), date(2026, 12, 31))
    assert rp.period_bounds("day", date(2026, 2, 3)) == (date(2026, 2, 3), date(2026, 2, 3))
    assert rp.previous_anchor("month", date(2026, 3, 1)) == date(2026, 2, 1)
    assert rp.previous_anchor("week", date(2026, 11, 23)) == date(2026, 11, 16)


def test_local_time_from_dji_name_wins_over_creation_tag():
    t = rp._local_time("dji_20261125151727_0004_v_e7cc", "DJI_20261125151727_0004_V", "2026-11-25T10:17:27+00:00")
    assert t.strftime("%Y-%m-%d %H:%M") == "2026-11-25 15:17"
    t2 = rp._local_time("upload_7", "", "2026-11-25T10:17:27+00:00")
    assert t2.strftime("%H:%M") == "15:47", "else the creation tag, in the report time zone"


def test_flight_rates_volume_and_health(out):
    write_flight(out, "dji_20261124180000_0001_v_a", lat=17.40, lon=78.47, minutes=30, vehicles=300, jams=[("MEDIUM", 180)],
                 incidents=["overspeed"] * 6, in_view=24, persons=3)
    f = rp.load_flight("dji_20261124180000_0001_v_a")
    assert f["date"] == "2026-11-24" and f["hour"] == 18.0
    assert f["veh_per_hour"] == 600.0 and f["in_view_avg"] == 24.0 and f["in_view_peak"] == 24 and f["persons_in_view_avg"] == 3.0
    assert f["incidents_per_hour"] == 12.0 and f["congestion_min"] == 3.0 and f["worst_level"] == "MEDIUM"
    assert f["vehicles"] == 300 and f["persons"] == 1
    assert 0 <= f["health"] <= 100


def test_weekly_report_compares_with_last_week_and_groups_places(out):
    # last week: one calm evening on MG Road
    write_flight(out, "dji_20261117180000_0001_v_a", lat=17.400, lon=78.470, speed=35, density=0.08, in_view=15)
    # this week: MG Road twice (slower, congested, more wrong-way) and a second place
    write_flight(out, "dji_20261124180000_0001_v_b", lat=17.4005, lon=78.4702, speed=18, density=0.3, in_view=30,
                 jams=[("HIGH", 900)], incidents=["wrong_way"] * 5)
    write_flight(out, "dji_20261126181000_0001_v_c", lat=17.4001, lon=78.4699, speed=20, density=0.25, in_view=28,
                 jams=[("MEDIUM", 600)], incidents=["wrong_way"] * 4)
    write_flight(out, "dji_20261125180500_0001_v_d", lat=17.450, lon=78.500, road="Tank Bund Road", area="Kavadiguda",
                 speed=40, density=0.05)
    r = rp.build_report("week", "2026-11-25")
    assert (r["start"], r["end"]) == ("2026-11-23", "2026-11-29")
    assert r["current"]["flights"] == 3 and r["previous"]["flights"] == 1
    assert len(r["locations"]) == 2, "flights within 300 m are one place"
    mg = next(l for l in r["table"] if l["name"].startswith("MG Road"))
    assert mg["current"]["flights"] == 2 and mg["delta"]["speed_kmh"] < 0 and mg["delta"]["health"] < 0
    assert r["table"][0]["name"].startswith("Tank Bund"), "ranked by health"
    assert [d["flights"] for d in r["days"]] == [0, 1, 1, 1, 0, 0, 0]
    texts = " ".join(i["text"] for i in r["insights"])
    assert "Wrong-way driving up" in texts and "No patrol flight on 4 of 7 days" in texts
    assert r["insights"][0]["level"] == "bad"
    assert not r["same_places"] and "Different places were flown last week" in texts, "Tank Bund only flown this week"
    assert "Traffic volume" not in texts, "no volume claim across different places"
    assert r["current"]["incidents_per_hour"] == pytest.approx(9 / 3, abs=0.01), "vehicle incidents only (pedestrians apart)"
    assert r["scene"]["columns"] and r["scene_location"] == mg["key"], "3D: the most flown place"
    only = rp.build_report("week", "2026-11-25", location=mg["key"])
    assert only["current"]["flights"] == 2
    json.dumps(r)


def test_two_stretches_of_one_road_get_letters(out):
    write_flight(out, "dji_20261124180000_0001_v_a", lat=17.400, lon=78.470)
    write_flight(out, "dji_20261125180000_0001_v_b", lat=17.410, lon=78.470)        # 1.1 km away, same road name
    names = sorted(l["name"] for l in rp.build_report("week", "2026-11-25")["locations"])
    assert names == ["MG Road, Ramgopalpet (A)", "MG Road, Ramgopalpet (B)"]


def test_empty_period_and_bad_period(out):
    write_flight(out, "dji_20261124180000_0001_v_a", lat=17.4, lon=78.47)
    r = rp.build_report("day", "2026-12-01")
    assert r["current"] == {"flights": 0} and r["insights"][0]["level"] == "warn"
    with pytest.raises(ValueError):
        rp.build_report("year", "2026-12-01")
