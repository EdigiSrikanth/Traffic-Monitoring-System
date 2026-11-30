"""Accuracy lab (geolab/): telemetry from the binary DJI meta stream, merging with the subtitle
track, the old vs new height checks, and the isolated API. No video, model or network."""
import math
import struct

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from geolab import geometry, telemetry
from core.telemetry import TelemetryTransformer


# ---------------------------------------------------------------- protobuf helpers (writer side)
def _vint(x: int) -> bytes:
    x &= (1 << 64) - 1
    out = b""
    while True:
        b = x & 0x7F
        x >>= 7
        out += bytes([b | (0x80 if x else 0)])
        if not x:
            return out


def V(f, v): return _vint(f << 3 | 0) + _vint(v)
def D(f, v): return _vint(f << 3 | 1) + struct.pack("<d", v)
def F(f, v): return _vint(f << 3 | 5) + struct.pack("<f", v)
def M(f, b): return _vint(f << 3 | 2) + _vint(len(b)) + b


def frame_msg(i, lat, lon, rel_mm, gpitch10, gyaw10, zoom=1.31):
    head = V(1, i) + V(2, 1_000_000 + i * 33_367)
    cam = M(1, V(2, 1)) + M(6, F(1, zoom))
    drone = M(3, V(1, -3) + V(2, -61) + V(3, -1581)) + M(4, M(1, D(2, math.radians(lat)) + D(3, math.radians(lon))) + V(2, 538_576)) \
        + M(5, F(1, rel_mm))
    gim = M(3, V(1, gpitch10) + V(3, gyaw10))
    return M(3, M(1, head) + M(2, cam) + M(3, drone) + M(4, gim))


def test_decode_binary_meta_stream():
    raw = M(1, M(1, M(1, b"dvtm_wa345t.proto"))) + b"".join(
        frame_msg(i, 17.4226 + i * 1e-6, 78.485, 37219.0 + i, -350, -1581) for i in range(20))
    d = telemetry.decode_meta(raw)
    assert len(d["t"]) == 20 and d["t"][1] == pytest.approx(0.033367)
    assert d["lat"][3] == pytest.approx(17.422603, abs=1e-9) and d["lon"][0] == pytest.approx(78.485)
    assert d["rel_alt"][0] == pytest.approx(37.219) and d["abs_alt"][0] == pytest.approx(538.576)
    assert d["pitch"][0] == -35.0 and d["yaw"][0] == -158.1 and d["drone_pitch"][0] == -6.1
    assert d["zoom"][0] == pytest.approx(1.31, abs=1e-6)
    assert telemetry.decode_meta(raw[:-7])["t"].size == 19, "a truncated tail keeps the frames before it"
    assert telemetry.decode_meta(b"") is None


def _srt(n=30):
    t = np.arange(n) / 30.0
    return {"t": t, "focal": np.full(n, 91.6), "zoom": np.full(n, 1.31), "lat": np.full(n, 17.422619),
            "lon": np.full(n, 78.484996), "rel_alt": np.full(n, 37.22), "abs_alt": np.full(n, 538.58),
            "yaw": np.full(n, -158.1), "pitch": np.full(n, -35.0), "roll": np.zeros(n)}


def test_merge_prefers_binary_position_and_keeps_subtitle_focal_length():
    srt = _srt()
    meta = telemetry.decode_meta(b"".join(frame_msg(i, 17.42262 + i * 1e-7, 78.485, 37219.0, -350, -1581) for i in range(30)))
    tele, rep = telemetry.merge(srt, meta)
    assert "binary" in rep["source"] and tele["focal"][0] == 91.6
    assert tele["lat"][5] == pytest.approx(17.42262 + 5e-7)
    c = rep["comparison"]
    assert c["frames_srt"] == c["frames_meta"] == 30 and c["position_m"]["max"] < 1.0 and c["rel_alt_m"]["max"] < 0.01
    assert c["distinct_positions"]["meta"] == 30 and c["distinct_positions"]["srt"] == 1
    only, rep2 = telemetry.merge(srt, None)
    assert rep2["source"] == "subtitle track" and only["lat"][0] == 17.422619
    assert telemetry.merge(None, None)[0] is None


# ---------------------------------------------------------------- heights: old vs new check
def cuboid_box(T, c, heading, dims):
    L, Wd, Hh = dims
    d = np.array([math.sin(math.radians(heading)), math.cos(math.radians(heading))])
    q = np.array([d[1], -d[0]])
    pts = np.array([[*(c + d * a * L / 2 + q * b * Wd / 2), z] for a in (-1, 1) for b in (-1, 1) for z in (0, Hh)])
    px = T.to_image3(pts)
    return [px[:, 0].min(), px[:, 1].min(), px[:, 0].max(), px[:, 1].max()]


def _tele(n=120, alt=40.0, pitch=-30.0):
    t = np.arange(n) / 30.0
    return {"t": t, "focal": np.full(n, 24.0), "zoom": np.ones(n), "rel_alt": np.full(n, alt), "pitch": np.full(n, pitch),
            "yaw": np.zeros(n), "east": np.zeros(n), "north": np.zeros(n), "lat": np.full(n, 17.4), "lon": np.full(n, 78.4)}


def test_new_size_check_is_right_where_the_old_one_is_biased():
    """Rooftop take-off: rel_alt 40 m, true height 100 m, camera 30 deg down, cars driving along
    the view (the usual road-lengthwise shot). New check ~2.5; the old one reads ~18 % high here."""
    W, H, fps = 1920, 1080, 30.0
    true = TelemetryTransformer(_tele(alt=100.0), W, H)
    seen = TelemetryTransformer(_tele(alt=40.0), W, H)
    dims = (4.2, 1.75, 1.55)
    starts = true.to_world([(x, y) for x in (500, 800, 1100, 1400) for y in (500, 700, 900)])
    rows = {}
    for f in range(0, 90):
        rr = []
        for k, g in enumerate(starts):
            h = 0.0 if k % 2 else 180.0
            p = g + np.array([0.0, 1.0 if h == 0 else -1.0]) * 8.0 * f / fps          # 29 km/h
            rr.append([k, 0, *cuboid_box(true, p, h, dims)])
        rows[f] = rr
    new = geometry.new_size_ratio(rows, ["car"], seen, fps, W, H)
    old = geometry.old_size_ratio(rows, ["car"], seen, fps, W, H)
    assert new["ratio"] == pytest.approx(2.5, rel=0.04)
    assert old["ratio"] > 1.1 * new["ratio"], "longest side vs length: biased high when cars drive along the view"


# ---------------------------------------------------------------- the isolated API
@pytest.fixture
def client(tmp_path, monkeypatch):
    from geolab import api as gapi
    monkeypatch.setattr(gapi, "BASE", tmp_path / "geolab")
    monkeypatch.setenv("GEOLAB_RUNNER", "0")
    app = FastAPI()
    app.include_router(gapi.router)
    return TestClient(app), tmp_path / "geolab"


def test_api_upload_list_get_delete(client):
    c, base = client
    r = c.post("/api/geolab/jobs", files={"file": ("DJI_0001_V.MP4", b"\x00" * 100, "video/mp4")},
               data={"name": "Morning", "takeoff_height_m": "42", "start_s": "5", "end_s": "25"})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["state"] == "queued" and j["params"] == {"takeoff_height_m": 42.0, "start_s": 5.0, "end_s": 25.0}
    assert (base / j["id"] / "source.mp4").stat().st_size == 100
    assert [x["id"] for x in c.get("/api/geolab/jobs").json()] == [j["id"]]
    assert c.get(f"/api/geolab/jobs/{j['id']}").json()["name"] == "Morning"
    assert c.get(f"/api/geolab/jobs/{j['id']}/result").status_code == 404, "not ready yet"
    assert c.get(f"/api/geolab/jobs/{j['id']}/video/render").status_code == 404
    assert c.get(f"/api/geolab/jobs/{j['id']}/video/other").status_code == 404
    assert c.delete(f"/api/geolab/jobs/{j['id']}").status_code == 200
    assert not (base / j["id"]).exists() and c.get("/api/geolab/jobs").json() == []


def test_api_rejects_bad_input(client):
    c, _ = client
    up = lambda name="v.mp4", **data: c.post("/api/geolab/jobs", files={"file": (name, b"x", "video/mp4")}, data=data)
    assert up("notes.txt").status_code == 400
    assert up(takeoff_height_m="tall").status_code == 422
    assert up(start_s="30", end_s="10").status_code == 422
    assert c.get("/api/geolab/jobs/..%2F..%2Fetc").status_code == 404
    assert c.get("/api/geolab/jobs/nonexistent_job").status_code == 404
