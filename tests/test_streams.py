"""Stream URL rules (reference-app lessons + security), MediaMTX auth, secrets, stream API."""
import json
import shutil
import socket
import subprocess
import time

import pytest
import yaml

from core import streams
from services import mediamtx, secretbox


# ---------------------------------------------------------------- URL rules
@pytest.mark.parametrize("url", [
    "rtsp://cam.example.com/s1", "rtsps://cam.example.com/s1", "rtmp://drone.example.com/live/k",
    "rtmps://x.example.com/a", "http://srs.example.com:8080/live/a.flv", "https://h.example.com/a.m3u8",
    "srt://h.example.com:9000?mode=caller",
])
def test_network_schemes_accepted(url):
    assert streams.validate_url(url, resolve=False) == url


@pytest.mark.parametrize("url,why", [
    ("file:///etc/passwd", "unsupported"), ("concat:a.ts|b.ts", "unsupported"),
    ("subfile:,,start,0,end,0,,:/etc/passwd", "unsupported"), ("/etc/passwd", "unsupported"),
    ("ftp://h/x", "unsupported"), ("rtsp://", "no host"), ("rtsp://h/a b", "spaces"),
])
def test_bad_schemes_refused(url, why):
    with pytest.raises(streams.StreamURLError, match=why):
        streams.validate_url(url, resolve=False)


def test_ssrf_hosts_refused(monkeypatch):
    monkeypatch.delenv("ALLOW_LOOPBACK_STREAMS", raising=False)
    monkeypatch.delenv("ALLOWED_STREAM_NETS", raising=False)
    for url in ("http://127.0.0.1:6392/", "rtsp://localhost/x", "http://169.254.169.254/latest/meta-data",
                "http://[::1]:8610/api"):
        with pytest.raises(streams.StreamURLError):
            streams.validate_url(url)
    assert streams.validate_url("rtsp://192.168.1.64:554/Streaming/Channels/101")   # LAN camera: fine


def test_loopback_switch_still_protects_own_ports(monkeypatch):
    monkeypatch.setenv("ALLOW_LOOPBACK_STREAMS", "1")
    assert streams.validate_url("rtmp://127.0.0.1:1935/live/x")
    for port in (5442, 6392, 8610, 19997):
        with pytest.raises(streams.StreamURLError, match="own services"):
            streams.validate_url(f"http://127.0.0.1:{port}/")


def test_allowed_nets_override(monkeypatch):
    monkeypatch.delenv("ALLOW_LOOPBACK_STREAMS", raising=False)
    monkeypatch.setenv("ALLOWED_STREAM_NETS", "127.0.0.0/8")
    assert streams.validate_url("rtsp://127.0.0.1:18554/cam_x")


def test_input_args_per_protocol_reference_F1():
    """-reconnect* only for http(s): on rtmp/rtsp FFmpeg aborts with 'Option reconnect not found'."""
    for url in ("rtmp://h/a/b", "rtsp://h/a", "srt://h:1", "udp://h:5000"):
        assert not any(a.startswith("-reconnect") for a in streams.input_args(url)), url
    assert "-reconnect_streamed" in streams.input_args("http://h/a.flv")
    r = streams.input_args("rtsp://h/a")
    assert r[r.index("-rtsp_transport") + 1] == "tcp", "RTSP must not be UDP-first (reference F3)"
    assert "-timeout" not in streams.input_args("rtmp://h/a"), "rtmp 'timeout' is a LISTEN timeout"
    assert streams.input_args("http://h/a.m3u8")[1] == streams.PROTOCOL_WHITELIST["http"]
    assert "file" not in streams.PROTOCOL_WHITELIST["http"], "an HLS playlist must not reach file://"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_rtmp_input_args_accepted_by_ffmpeg():
    """Regression for reference F1: our rtmp options must not make FFmpeg exit with code 8."""
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    url = f"rtmp://127.0.0.1:{port}/live/x"
    srv = subprocess.Popen(["ffmpeg", "-v", "error", "-re", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=25",
                            "-t", "6", "-c:v", "libx264", "-preset", "ultrafast", "-f", "flv", "-listen", "1", url],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.0)
    try:
        r = subprocess.run(["ffmpeg", "-v", "error", *streams.input_args(url), "-i", url, "-t", "1",
                            "-f", "null", "-"], capture_output=True, text=True, timeout=30)
        assert r.returncode == 0, r.stderr
    finally:
        srv.kill()


def test_mask_url():
    assert streams.mask_url("rtsp://admin:pw@10.0.0.5/s") == "rtsp://admin:***@10.0.0.5/s"
    assert streams.mask_url("rtmp://h:11935/cam_a?user=cam&pass=SECRET") == "rtmp://h:11935/cam_a?user=cam&pass=***"
    assert streams.mask_url("srt://h:1?streamid=publish:cam_a:cam:K") == "srt://h:1?streamid=***"
    assert streams.is_masked(streams.mask_url("rtsp://a:b@h/x"))


def test_sane_fps_rejects_dji_bogus_rates():
    assert streams.sane_fps(1000.0, None) is None
    assert streams.sane_fps(0.0, 1000.0, 29.97) == 29.97


def test_encoder_args_normalise_with_keyframe_per_segment():
    a = streams.encoder_args("x264", 25, 2.0)
    assert a[a.index("-r") + 1] == "25" and a[a.index("-g") + 1] == "50"
    assert "-bf" in a and a[a.index("-bf") + 1] == "0"
    assert streams.encoder_args("copy", 25, 2.0) == ["-c:v", "copy"]
    cmd = streams.ingest_command("rtmp://h/a", "/tmp/r", mode="x264", fps=25)
    assert "+igndts" not in " ".join(cmd), "+igndts produced 1000 fps on DJI feeds (reference)"
    assert "temp_file" in cmd[cmd.index("-hls_flags") + 1]


# ---------------------------------------------------------------- MediaMTX auth
KEYS = {"drone1": "K1"}


def decide(**req):
    return mediamtx.authorize(req, KEYS.get)[0]


def test_publish_needs_the_cameras_key():
    assert decide(action="publish", path="cam_drone1", ip="203.0.113.5", password="K1")
    assert decide(action="publish", path="cam_drone1", ip="203.0.113.5", query="user=cam&pass=K1")
    assert decide(action="publish", path="cam_drone1", ip="203.0.113.5", token="K1")      # WHIP bearer
    assert not decide(action="publish", path="cam_drone1", ip="203.0.113.5", password="nope")
    assert not decide(action="publish", path="cam_drone1", ip="203.0.113.5")
    assert not decide(action="publish", path="cam_other", ip="203.0.113.5", password="K1")
    assert not decide(action="publish", path="../cam_drone1", ip="203.0.113.5", password="K1")


def test_read_and_api_only_from_this_machine():
    assert decide(action="read", path="cam_drone1", ip="127.0.0.1")
    assert not decide(action="read", path="cam_drone1", ip="192.168.1.20", password="K1")
    assert decide(action="api", ip="::1") and not decide(action="api", ip="10.0.0.2")
    assert not decide(action="weird", ip="127.0.0.1")


def test_push_urls():
    u = mediamtx.push_urls("drone1", "K1", "10.0.0.9")
    assert u["rtmp"].startswith("rtmp://10.0.0.9:11935/cam_drone1?") and "pass=K1" in u["rtmp"]
    assert u["rtsp"] == "rtsp://cam:K1@10.0.0.9:18554/cam_drone1"
    assert u["srt"].endswith("streamid=publish:cam_drone1:cam:K1")


def test_rendered_config_is_isolated_and_hooked(tmp_path, monkeypatch):
    monkeypatch.setattr(mediamtx, "RUN_DIR", tmp_path)
    monkeypatch.setattr(mediamtx, "CONFIG", tmp_path / "m.yml")
    monkeypatch.setenv("MEDIAMTX_HOOK_SECRET", "S3")
    cfg = yaml.safe_load(mediamtx.render_config(api_port=8610).read_text())
    assert cfg["authMethod"] == "http" and cfg["authHTTPAddress"].endswith("?secret=S3")
    assert cfg["authHTTPExclude"] == [] and cfg["authInternalUsers"] == []
    assert cfg["rtmpAddress"] == ":11935" and cfg["rtspAddress"] == ":18554"
    assert cfg["apiAddress"].startswith("127.0.0.1:") and cfg["hls"] is False
    assert cfg["pathDefaults"]["overridePublisher"] is False
    assert (tmp_path / "m.yml").stat().st_mode & 0o077 == 0, "contains the hook secret"
    taken = {":1935", ":8554", ":8888", ":8889", ":8890"}
    assert not ({v for k, v in cfg.items() if k.endswith("Address")} & taken), "never the other MediaMTX's ports"


# ---------------------------------------------------------------- secrets + API
def test_secretbox_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(secretbox, "KEY_FILE", tmp_path / "k")
    monkeypatch.setattr(secretbox, "_fernet", None)
    monkeypatch.delenv("STREAM_SECRET_KEY", raising=False)
    t = secretbox.encrypt("rtsp://u:pw@h/x")
    assert "pw" not in t and secretbox.decrypt(t) == "rtsp://u:pw@h/x"
    assert (tmp_path / "k").stat().st_mode & 0o077 == 0


def test_put_keeps_stream_secrets_and_never_returns_them(monkeypatch):
    from api import main
    stored = {"id": "c", "source": {"type": "stream", "uri": "rtsp://u:***@h/x",
              "stream": {"mode": "pull", "url": "rtsp://u:***@h/x", "url_enc": "ENC", "push_key_enc": None}}}
    pub = main._public_config(stored)
    assert "url_enc" not in pub["source"]["stream"] and pub["source"]["stream"]["has_push_key"] is False
    body = json.loads(json.dumps(pub))
    merged = main._merge_stream_secrets(stored, body)
    assert merged["source"]["stream"]["url_enc"] == "ENC", "a Setup save keeps the encrypted URL"
    monkeypatch.setattr(main.secretbox, "encrypt", lambda t: "NEW:" + t)
    body["source"]["stream"]["url"] = "rtsp://u:pw2@192.168.1.64/y"
    merged = main._merge_stream_secrets(stored, body)
    assert merged["source"]["stream"]["url_enc"] == "NEW:rtsp://u:pw2@192.168.1.64/y"
    assert merged["source"]["stream"]["url"] == "rtsp://u:***@192.168.1.64/y"


def test_internal_hook_needs_local_and_secret(monkeypatch):
    from fastapi.testclient import TestClient
    from api import main
    monkeypatch.setenv("MEDIAMTX_HOOK_SECRET", "S3")
    c = TestClient(main.app)                      # client host "testclient": not local
    assert c.post("/internal/mediamtx-auth?secret=S3", json={"action": "read", "ip": "127.0.0.1"}).status_code == 403
    monkeypatch.setattr(main.mediamtx, "_local", lambda ip: True)
    assert c.post("/internal/mediamtx-auth?secret=bad", json={"action": "read", "ip": "x"}).status_code == 403
    monkeypatch.setattr(main.mediamtx, "_local", lambda ip: ip in ("testclient", "127.0.0.1"))
    assert c.post("/internal/mediamtx-auth?secret=S3", json={"action": "read", "ip": "127.0.0.1"}).status_code == 200
    assert c.post("/internal/mediamtx-auth?secret=S3", json={"action": "read", "ip": "8.8.8.8"}).status_code == 401
