"""Snapping the telemetry placement onto the road network (core/roadalign.py) and the address
helper (core/geocode.py), without any network."""
import math

import numpy as np
import pytest

from core import geocode
from core import roadalign as ra
from core.telemetry import TelemetryTransformer


def cross_roads():
    """An east-west road (n = 0) and a north-south road (e = 40), 300 m long each."""
    ew = np.column_stack([np.linspace(-150, 150, 31), np.zeros(31)])
    ns = np.column_stack([np.full(31, 40.0), np.linspace(-150, 150, 31)])
    return [(ew, {"name": "Main Road", "highway": "primary"}), (ns, {"name": "Cross Street", "highway": "secondary"})]


def traffic(rng, n=1500):
    """Vehicle samples on both roads (spread over 2 lanes each side), with headings."""
    pts, hd = [], []
    for _ in range(n):
        if rng.random() < 0.6:
            e = rng.uniform(-60, 90)
            lane = rng.choice([-5.0, -1.8, 1.8, 5.0])
            pts.append((e, lane)); hd.append(90.0 if lane < 0 else 270.0)
        else:
            nn = rng.uniform(-60, 60)
            lane = rng.choice([-4.0, 4.0])
            pts.append((40 + lane, nn)); hd.append(180.0 if lane < 0 else 0.0)
    return np.array(pts), np.array(hd)


def test_fit_recovers_a_known_misplacement():
    rng = np.random.default_rng(3)
    roads = cross_roads()
    true_pts, true_hd = traffic(rng)
    centre = [10.0, -70.0]                                 # the drone, south of the junction
    # what telemetry would give: the truth turned by a -4 deg compass error, shifted by GPS (5, -6) m
    bad = {"center_en": centre, "theta_deg": -4.0, "scale": 1.0, "shift_en": [5.0, -6.0]}
    seen = ra.apply(bad, true_pts)
    seen_hd = true_hd - 4.0
    before = ra.on_road_share(seen, roads)
    corr = ra.fit(seen, seen_hd, roads, centre)
    fixed = ra.apply(corr, seen)
    after = ra.on_road_share(fixed, roads)
    assert after > 0.95 and before < 0.8
    assert ra.accept({**corr}, before, after)
    assert corr["theta_deg"] == pytest.approx(4.0, abs=1.01)
    assert corr["scale"] == 1.0, "the height is not refitted from roads"
    assert np.hypot(*(fixed - true_pts).T).mean() < 2.0, "back within ~2 m of the truth"


def test_no_correction_needed_stays_put():
    rng = np.random.default_rng(4)
    roads = cross_roads()
    pts, hd = traffic(rng)
    corr = ra.fit(pts, hd, roads, [10.0, -70.0])
    assert abs(corr["theta_deg"]) <= 1.0 and abs(corr["scale"] - 1) <= 0.03 and np.hypot(*corr["shift_en"]) <= 1.5


def test_too_little_traffic_or_no_roads_gives_nothing():
    assert ra.fit(np.zeros((5, 2)), np.zeros(5), cross_roads(), [0, 0]) is None
    assert ra.fit(np.zeros((100, 2)), np.zeros(100), [], [0, 0]) is None
    assert not ra.accept(None, 0.2, 0.9)
    assert not ra.accept({"score": 0.5, "score_before": 0.4}, 0.6, 0.62), "too small a gain"


def test_apply_and_invert_round_trip_and_aligned_transformer():
    corr = {"center_en": [3.0, -2.0], "theta_deg": 7.0, "scale": 0.9, "shift_en": [4.0, 1.0]}
    p = np.array([[10.0, 5.0], [-30.0, 22.0]])
    assert ra.invert(corr, ra.apply(corr, p)) == pytest.approx(p)
    # positive theta turns clockwise (compass): north (0, 10) about the origin -> towards east
    q = ra.apply({"center_en": [0, 0], "theta_deg": 90.0, "scale": 1.0, "shift_en": [0, 0]}, [[0.0, 10.0]])[0]
    assert q == pytest.approx([10.0, 0.0], abs=1e-9)
    t = np.arange(0, 5, 0.1)
    d = {"t": t, "focal": np.full_like(t, 24.0), "zoom": np.ones_like(t), "lat": np.full_like(t, 17.4),
         "lon": np.full_like(t, 78.4), "rel_alt": np.full_like(t, 80.0), "abs_alt": np.full_like(t, 80.0),
         "yaw": np.full_like(t, 30.0), "pitch": np.full_like(t, -50.0), "roll": np.zeros_like(t),
         "east": np.zeros_like(t), "north": np.zeros_like(t)}
    vt = TelemetryTransformer(d, 1920, 1080, hfov_deg=60.0)
    at = ra.AlignedTransformer(vt, corr)
    at.set_time(1.0)
    px = np.array([[900.0, 600.0], [200.0, 900.0]])
    assert at.to_world(px) == pytest.approx(ra.apply(corr, vt.to_world(px)))
    assert at.to_image(at.to_world(px)) == pytest.approx(px, abs=1e-6)
    assert (at.e0, at.n0) == pytest.approx(tuple(ra.apply(corr, [[0.0, 0.0]])[0]))
    assert at.alpha == vt.alpha and at.f == vt.f


def test_nearest_road_name():
    roads = cross_roads()
    assert ra.nearest_road_name(roads, [0.0, 3.0]) == "Main Road"
    assert ra.nearest_road_name(roads, [43.0, 60.0]) == "Cross Street"
    assert ra.nearest_road_name(roads, [-100.0, 100.0]) is None, "too far from any named road"


def test_address_short_and_full(monkeypatch):
    monkeypatch.setattr(geocode, "reverse", lambda lat, lon, zoom=17, timeout=20: {
        "display_name": "x", "address": {"road": "Old Road", "suburb": "Rasoolpura", "city": "Hyderabad",
                                         "postcode": "500003", "state": "Telangana", "country": "India"}})
    a = geocode.place(17.4449, 78.4755, road="SP Road")
    assert a["road"] == "SP Road", "the road under the traffic wins over Nominatim's guess"
    assert a["short"] == "SP Road, Rasoolpura, Hyderabad"
    assert a["full"] == "SP Road, Rasoolpura, Hyderabad, 500003, Telangana, India"
    monkeypatch.setattr(geocode, "reverse", lambda *a, **k: None)
    assert geocode.place(17.4, 78.4) is None
    assert geocode.place(17.4, 78.4, road="SP Road")["short"] == "SP Road"
