"""Photogrammetry / geolocation (drone_geoloc.py) and the GCP validation tool."""
import csv
import json
import math

import numpy as np
import pytest

import drone_geoloc as g
from tools import geoloc_validate as gv

LAT, LON = 17.443868, 78.474985
W, H = 3840, 2160


def tel(**kw):
    t = dict(latitude=LAT, longitude=LON, rel_alt=50.0, gb_yaw=0.0, gb_pitch=-90.0, gb_roll=0.0,
             focal_len=24.0, dzoom_ratio=1.0)
    t.update(kw)
    return t


def srt_entries(n=90, fps=30.0, **fields):
    """Synthetic parsed-SRT entries (strings, like the real parser emits)."""
    out = []
    for i in range(n):
        e = {"frame_index": i, "start_time_ms": int(round(i * 1000 / fps)), "end_time_ms": int(round((i + 1) * 1000 / fps))}
        for k, v in tel(**fields).items():
            e[k] = str(v(i) if callable(v) else v)
        out.append(e)
    return out


# ---------------------------------------------------------------- coordinates

def test_local_enu_roundtrip_and_scale():
    enu = g.LocalENU(LAT, LON)
    e, n = enu.to_enu(LAT + 0.001, LON + 0.001)
    lat, lon = enu.to_latlon(e, n)
    assert lat == pytest.approx(LAT + 0.001, abs=1e-12) and lon == pytest.approx(LON + 0.001, abs=1e-12)
    # WGS84 at 17.44 deg N: ~110.69 km per deg latitude, ~106.24 km per deg longitude
    assert float(n) == pytest.approx(110.69, abs=0.05)
    assert float(e) == pytest.approx(106.24, abs=0.05)


# ---------------------------------------------------------------- camera

def test_fov_from_focal_len():
    assert g.camera_for(tel(focal_len=672.0, dzoom_ratio=4.0), W, H, g.GeolocConfig()).hfov_deg == pytest.approx(3.07, abs=0.01)
    assert g.camera_for(tel(focal_len=24.0), W, H, g.GeolocConfig()).hfov_deg == pytest.approx(73.74, abs=0.01)
    # firmware that reports the optical focal length only: multiply by dzoom
    cfg = g.GeolocConfig(focal_includes_dzoom=False)
    assert g.camera_for(tel(focal_len=168.0, dzoom_ratio=4.0), W, H, cfg).hfov_deg == pytest.approx(3.07, abs=0.01)
    # no focal_len at all -> configured default
    t = tel()
    del t["focal_len"]
    assert g.camera_for(t, W, H, g.GeolocConfig()).hfov_deg == pytest.approx(g.LEGACY_HFOV_DEG)


def test_calibration_file_matched_and_scaled(tmp_path):
    p = tmp_path / "calib.json"
    p.write_text(json.dumps({"cameras": [
        {"focal_len": 24, "width": 1920, "height": 1080, "fx": 1300, "fy": 1302, "cx": 965, "cy": 538, "dist": [0, 0, 0, 0]},
        {"focal_len": 672, "width": 1920, "height": 1080, "fx": 35000, "fy": 35000, "cx": 960, "cy": 540},
    ]}))
    cam = g.camera_for(tel(focal_len=24.0), W, H, g.GeolocConfig(calib_file=str(p)))
    assert (cam.fx, cam.fy, cam.cx, cam.cy) == (2600, 2604, 1930, 1076)
    assert g.camera_for(tel(focal_len=672.0), W, H, g.GeolocConfig(calib_file=str(p))).fx == 70000
    # focal outside 3% of every entry -> nominal model
    assert "focal_len" in g.camera_for(tel(focal_len=70.0), W, H, g.GeolocConfig(calib_file=str(p))).source


# ---------------------------------------------------------------- projection

def test_nadir_centre_is_below_drone():
    p = g.GroundProjector(tel(), W, H)
    lat, lon = p.pixel_to_latlon(W / 2, H / 2)
    assert p.enu.distance_m(lat, lon, LAT, LON) < 1e-6


@pytest.mark.parametrize("yaw,east,north", [(0, 0, 50), (90, 50, 0), (180, 0, -50), (-90, -50, 0)])
def test_oblique_centre_follows_yaw(yaw, east, north):
    p = g.GroundProjector(tel(gb_yaw=yaw, gb_pitch=-45.0), W, H)
    e, n = p.project_enu([[W / 2, H / 2]])[0]
    assert (e, n) == pytest.approx((east, north), abs=1e-6)


def test_takeoff_height_scales_ground_distance():
    base = g.GroundProjector(tel(gb_pitch=-45.0), W, H)
    raised = g.GroundProjector(tel(gb_pitch=-45.0), W, H, g.GeolocConfig(takeoff_above_ground_m=10.0))
    assert base.project_enu([[W / 2, H / 2]])[0][1] == pytest.approx(50.0)
    assert raised.project_enu([[W / 2, H / 2]])[0][1] == pytest.approx(60.0)


def test_rays_above_horizon_or_shallow_are_rejected():
    p = g.GroundProjector(tel(gb_pitch=-5.0), W, H)
    assert p.pixel_to_latlon(W / 2, 0) is None
    fp = p.footprint()
    assert fp[0] is None and fp[1] is None


def test_enu_to_pixel_inverts_projection():
    p = g.GroundProjector(tel(gb_yaw=33.0, gb_pitch=-40.0, gb_roll=2.0, focal_len=50.0), W, H)
    uv = np.array([[100.0, 200.0], [1920.0, 1080.0], [3700.0, 2100.0]])
    back = p.enu_to_pixel(p.project_enu(uv))
    assert back == pytest.approx(uv, abs=1e-6)


def test_jacobian_matches_ground_sampling_at_nadir():
    p = g.GroundProjector(tel(), W, H)
    J = p.jacobian(W / 2, H / 2)
    gsd = 50.0 / p.cam.fx
    assert J == pytest.approx(np.array([[gsd, 0], [0, -gsd]]), abs=1e-9)


def test_contact_point_moves_from_centre_to_bottom_with_obliquity():
    assert g.contact_fraction(90, 3.1, 1.5) == pytest.approx(0.5)
    assert g.contact_fraction(26, 3.1, 1.5) == pytest.approx(0.25, abs=0.01)
    assert g.contact_fraction(10, 0.5, 1.7) < 0.03
    p = g.GroundProjector(tel(gb_pitch=-30.0), W, H)
    u, v = g.ground_contact_pixel((1800, 1000, 2000, 1200), "four_wheeler", p)
    f = g.contact_fraction(p.look_down_deg(1900, 1200), 3.1, 1.5)
    assert 0.2 < f < 0.35
    assert u == 1900 and v == pytest.approx(1200 - f * 200)


# ---------------------------------------------------------------- telemetry

def test_parse_srt_strips_tags_and_fixes_longtitude():
    text = ("1\n00:00:00,000 --> 00:00:00,033\n<font size=\"28\">FrameCnt: 1, DiffTime: 33ms\n"
            "2024-05-01 10:00:00.123\n[iso: 100] [latitude: 17.5] [longtitude: 78.4] [rel_alt: 30.0 abs_alt: 500.0] "
            "[gb_yaw: 10.0 gb_pitch: -60.0 gb_roll: 0.0] </font>\n\n"
            "2\n00:00:00,033 --> 00:00:00,066\nFrameCnt: 2\n[latitude: 17.6]\n")
    e = g.parse_dji_srt_text(text)
    assert len(e) == 2
    assert e[0]["longitude"] == "78.4" and e[0]["rel_alt"] == "30.0" and e[0]["FrameCnt"] == "1"
    assert e[0]["DateTime"] == "2024-05-01 10:00:00.123" and e[1]["start_time_ms"] == 33
    # second entry lacks pose fields -> excluded from the series
    assert len(g.TelemetrySeries(e)) == 1


def test_series_interpolates_and_wraps_yaw():
    entries = srt_entries(n=2, fps=10.0, gb_yaw=lambda i: [179.0, -179.0][i], rel_alt=lambda i: [40.0, 60.0][i])
    s = g.TelemetrySeries(entries, smooth_ms=0)
    t = s.at(50.0)
    assert t["rel_alt"] == pytest.approx(50.0)
    assert abs(abs(t["gb_yaw"]) - 180.0) < 1e-9  # through 180, not through 0


def test_smoothing_is_zero_lag_on_ramps_and_removes_steps():
    ramp = g.TelemetrySeries(srt_entries(gb_yaw=lambda i: 0.5 * i), smooth_ms=500)
    for i in (0, 10, 45, 89):
        # tolerance only for the integer-millisecond SRT timestamps
        assert ramp.at(i * 1000 / 30)["gb_yaw"] == pytest.approx(0.5 * i, abs=0.02)
    # GPS quantised to 1e-6 deg toggling between two values -> smoothed in between
    steps = g.TelemetrySeries(srt_entries(latitude=lambda i: LAT + (1e-6 if (i // 5) % 2 else 0.0)), smooth_ms=500)
    lats = [steps.at(i * 1000 / 30)["latitude"] for i in range(20, 70)]
    assert max(lats) - min(lats) < 0.5e-6


def test_lens_fields_are_not_blended():
    s = g.TelemetrySeries(srt_entries(n=4, fps=10.0, focal_len=lambda i: 24.0 if i < 2 else 168.0), smooth_ms=0)
    assert s.at(140.0)["focal_len"] == 24.0
    assert s.at(200.0)["focal_len"] == 168.0


def test_telemetry_offset_shifts_lookup():
    s = g.TelemetrySeries(srt_entries(rel_alt=lambda i: float(i)), smooth_ms=0, offset_ms=100.0)
    assert s.at(0.0)["rel_alt"] == pytest.approx(3.0)


# ---------------------------------------------------------------- tracker

def _run_tracker(positions_en, proj, box_w=120, box_h=60, group="four_wheeler", noise_px=0.0, seed=0):
    rng = np.random.default_rng(seed)
    tr = g.GeoKalmanTracker()
    out = []
    for f, (e, n) in enumerate(positions_en):
        u, v = proj.enu_to_pixel([[e, n]])[0] + rng.normal(0, noise_px, 2)
        res = tr.update_with_tracker([(u - box_w / 2, v - box_h / 2, u + box_w / 2, v + box_h / 2, 2, 0.9, 7)],
                                     proj, W, H, f / 30.0, lambda c: group)
        if res:
            ee, nn = proj.enu.to_enu(res[0][6], res[0][7])
            out.append((float(ee), float(nn)))
        else:
            out.append(None)
    return out


def test_fast_vehicle_is_neither_frozen_nor_lagging():
    proj = g.GroundProjector(tel(), W, H)
    truth = [(-15 + 0.5 * f, 3.0) for f in range(60)]  # 15 m/s = 54 km/h
    est = _run_tracker(truth, proj)
    err = [math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(est[10:], truth[10:])]
    assert max(err) < 0.3


def test_stationary_object_jitter_is_suppressed():
    proj = g.GroundProjector(tel(), W, H)
    truth = [(4.0, -2.0)] * 90
    est = np.array(_run_tracker(truth, proj, noise_px=3.0)[30:])
    raw_sigma = 3.0 * 50.0 / proj.cam.fx
    assert est.std(axis=0).max() < raw_sigma / 1.5
    assert np.abs(est.mean(axis=0) - truth[0]).max() < 0.05


def test_object_at_bottom_edge_coasts_instead_of_freezing():
    proj = g.GroundProjector(tel(), W, H)
    tr = g.GeoKalmanTracker()
    gsd = 50.0 / proj.cam.fx
    for f in range(40):
        y = 1500 + 20 * f
        y2 = min(H, y + 30)
        res = tr.update_with_tracker([(1860, y - 30, 1980, y2, 2, 0.9, 1)], proj, W, H, f / 30.0, lambda c: "four_wheeler")
    # truth keeps moving 20 px/frame; estimate should be far past where the box first touched the edge
    e, n = proj.enu.to_enu(res[0][6], res[0][7])
    touched_n = -(1500 + 20 * 31 - H / 2) * gsd
    assert float(n) < touched_n - 0.5


def test_unseen_tracks_time_out():
    proj = g.GroundProjector(tel(), W, H)
    tr = g.GeoKalmanTracker(g.TrackerConfig(timeout_s=0.5))
    tr.update_with_tracker([(1900, 1000, 1940, 1040, 0, 0.9, 1)], proj, W, H, 0.0)
    tr.update_with_tracker([], proj, W, H, 0.4)
    assert 1 in tr._tracks
    tr.update_with_tracker([], proj, W, H, 0.6)
    assert 1 not in tr._tracks


# ---------------------------------------------------------------- validation tool

def test_validate_tool_measures_and_fits_boresight(tmp_path):
    entries = srt_entries(n=120, gb_pitch=-35.0, gb_yaw=lambda i: 20.0 + 0.2 * i, rel_alt=60.0, focal_len=24.0)
    truth = gv.Model(entries, W, H, 30.0, g.GeolocConfig(yaw_bias_deg=1.2, pitch_bias_deg=-0.8))
    path = tmp_path / "gcps.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "u", "v", "lat", "lon", "label"])
        for fr in (0, 60, 119):
            p = truth.projector(fr)
            for u, v in [(300, 1200), (3500, 1200), (1920, 1600), (300, 2000), (3500, 2000)]:
                lat, lon = p.pixel_to_latlon(u, v)
                w.writerow([fr / 30.0, u, v, lat, lon, f"{fr}-{u}-{v}"])
    gcps = gv.load_gcps(str(path), 30.0)
    model = gv.Model(entries, W, H, 30.0, g.GeolocConfig())
    before = gv.summarize(gv.evaluate(model, gcps))
    assert before["missed"] == 0 and before["mean"] > 1.0
    cfg, params, _ = gv.fit(model, gcps, ["yaw", "pitch"])
    assert cfg.yaw_bias_deg == pytest.approx(1.2, abs=1e-3)
    assert cfg.pitch_bias_deg == pytest.approx(-0.8, abs=1e-3)
    assert gv.summarize(gv.evaluate(model.with_cfg(cfg), gcps))["max"] < 0.01
