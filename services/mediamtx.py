"""Push ingest: our own MediaMTX instance (Phase 2).

    ./run.sh -m services.mediamtx start | stop | status        (start.sh calls `start`)

A drone (DJI Pilot / Fly "custom RTMP"), OBS or an encoder PUBLISHES to us:

    RTMP   rtmp://<host>:11935/cam_<id>?user=cam&pass=<key>
    RTSP   rtsp://cam:<key>@<host>:18554/cam_<id>
    SRT    srt://<host>:18890?streamid=publish:cam_<id>:cam:<key>
    WHIP   http://<host>:18889/cam_<id>/whip   (Bearer <key>; phones / browsers)

and the camera's ingest (services/ingest.py) reads rtsp://127.0.0.1:18554/cam_<id>, exactly
like a pulled camera. This is a SEPARATE instance from any MediaMTX already on the box (that
one is left untouched): own ports, own config (out/mediamtx/mediamtx.yml, rendered from the
installed binary's own default config so every key is valid for its version).

Auth (risk B9): every action goes through MediaMTX's HTTP auth hook to the API
(/internal/mediamtx-auth?secret=...), which allows
  * publish  only to cam_<id> of a PUSH camera, with that camera's key (random, per camera,
             rotatable; stored encrypted), one publisher per path (no takeover);
  * read     only from this machine (our ingest), never from outside;
  * api/metrics only from this machine.
"""
from __future__ import annotations

import ipaddress
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "out" / "mediamtx"
CONFIG = RUN_DIR / "mediamtx.yml"
PIDFILE = RUN_DIR / "mediamtx.pid"
LOGFILE = ROOT / "out" / "logs" / "mediamtx.log"
SECRET_FILE = ROOT / "out" / "secrets" / "mediamtx_hook"
PATH_RE = re.compile(r"^cam_([a-z0-9_]{1,80})$")


def _env(name: str, default: str) -> str:
    return os.getenv(name, default).strip() or default


def binary() -> str:
    return _env("MEDIAMTX_BIN", "/opt/ai-projects/mediamtx-server/mediamtx")


def ports() -> dict[str, int]:
    return {"rtmp": int(_env("MEDIAMTX_RTMP_PORT", "11935")),
            "rtsp": int(_env("MEDIAMTX_RTSP_PORT", "18554")),
            "srt": int(_env("MEDIAMTX_SRT_PORT", "18890")),
            "webrtc": int(_env("MEDIAMTX_WEBRTC_PORT", "18889")),
            "webrtc_udp": int(_env("MEDIAMTX_WEBRTC_UDP_PORT", "18189")),
            "api": int(_env("MEDIAMTX_API_PORT", "19997"))}


def hook_secret() -> str:
    env = os.getenv("MEDIAMTX_HOOK_SECRET", "").strip()
    if env:
        return env
    if not SECRET_FILE.exists():
        SECRET_FILE.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(SECRET_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_urlsafe(32))
    return SECRET_FILE.read_text().strip()


def path_for(cam_id: str) -> str:
    return f"cam_{cam_id}"


def new_push_key() -> str:
    return secrets.token_urlsafe(18)


def push_urls(cam_id: str, key: str, host: str) -> dict[str, str]:
    p, path = ports(), path_for(cam_id)
    return {
        "rtmp": f"rtmp://{host}:{p['rtmp']}/{path}?user=cam&pass={key}",
        "rtmp_server": f"rtmp://{host}:{p['rtmp']}/",
        "rtmp_stream_key": f"{path}?user=cam&pass={key}",
        "rtsp": f"rtsp://cam:{key}@{host}:{p['rtsp']}/{path}",
        "srt": f"srt://{host}:{p['srt']}?streamid=publish:{path}:cam:{key}",
        "whip": f"http://{host}:{p['webrtc']}/{path}/whip",
        "whip_token": key,
    }


# ---------------------------------------------------------------- auth decision (the hook)
def _local(ip: str) -> bool:
    try:
        return ipaddress.ip_address((ip or "").split("%")[0]).is_loopback
    except ValueError:
        return False


def _query_value(query: str, name: str) -> str | None:
    for part in (query or "").split("&"):
        k, _, v = part.partition("=")
        if k == name:
            return v
    return None


def authorize(req: dict, key_for_camera) -> tuple[bool, str]:
    """Decide one MediaMTX auth request. `key_for_camera(cam_id)` returns the camera's push
    key, or None if it is not a push camera. Returns (allowed, reason)."""
    action, ip = req.get("action"), req.get("ip") or ""
    if action in ("api", "metrics", "pprof"):
        return _local(ip), "local only"
    if action in ("read", "playback"):
        return _local(ip), "reading is for this server's ingest only"
    if action != "publish":
        return False, f"unknown action {action!r}"
    m = PATH_RE.match(req.get("path") or "")
    if not m:
        return False, "unknown path"
    want = key_for_camera(m.group(1))
    if not want:
        return False, "not a push camera"
    given = [req.get("password"), req.get("token"), _query_value(req.get("query") or "", "pass"),
             _query_value(req.get("query") or "", "key")]
    ok = any(g and secrets.compare_digest(str(g), want) for g in given)
    return ok, "ok" if ok else "wrong key"


# ---------------------------------------------------------------- config + process
def render_config(api_port: int | None = None) -> Path:
    """Our config, derived from the binary's own default config (valid keys for its version)."""
    src = Path(binary()).with_name("mediamtx.yml")
    cfg = yaml.safe_load(src.read_text()) if src.exists() else {}
    p = ports()
    api_port = api_port or int(_env("PORT", "8610"))
    cfg.update({
        "logLevel": "info", "logDestinations": ["file"], "logFile": str(LOGFILE),
        "readTimeout": "10s", "writeTimeout": "10s",
        "authMethod": "http",
        "authHTTPAddress": f"http://127.0.0.1:{api_port}/internal/mediamtx-auth?secret={hook_secret()}",
        "authHTTPExclude": [],
        "authInternalUsers": [],
        "api": True, "apiAddress": f"127.0.0.1:{p['api']}",
        "metrics": False, "pprof": False, "playback": False,
        "metricsAddress": "127.0.0.1:19998", "pprofAddress": "127.0.0.1:19999",
        "playbackAddress": "127.0.0.1:19996",
        "rtsp": True, "rtspTransports": ["tcp"], "rtspEncryption": "no",
        "rtspAddress": f":{p['rtsp']}", "rtspsAddress": "127.0.0.1:18322",
        "rtpAddress": "127.0.0.1:18556", "rtcpAddress": "127.0.0.1:18557",
        "multicastRTPPort": 18002, "multicastRTCPPort": 18003,
        "srtpAddress": "127.0.0.1:18004", "srtcpAddress": "127.0.0.1:18005",
        "multicastSRTPPort": 18006, "multicastSRTCPPort": 18007,
        "rtmp": True, "rtmpEncryption": "no", "rtmpAddress": f":{p['rtmp']}",
        "rtmpsAddress": "127.0.0.1:11936",
        "hls": False, "hlsAddress": "127.0.0.1:18888",
        "webrtc": True, "webrtcAddress": f":{p['webrtc']}",
        "webrtcLocalUDPAddress": f":{p['webrtc_udp']}", "webrtcLocalTCPAddress": "",
        "srt": True, "srtAddress": f":{p['srt']}",
    })
    pd = cfg.setdefault("pathDefaults", {}) or {}
    pd.update({"source": "publisher", "overridePublisher": False, "record": False, "maxReaders": 4})
    cfg["pathDefaults"] = pd
    cfg["paths"] = {"all_others": None}
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    LOGFILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = CONFIG.with_suffix(".tmp")
    tmp.write_text("# generated by services/mediamtx.py — edit that file, not this one\n"
                   + yaml.safe_dump(cfg, sort_keys=False))
    os.chmod(tmp, 0o600)                         # contains the hook secret
    os.replace(tmp, CONFIG)
    return CONFIG


def pid() -> int | None:
    try:
        n = int(PIDFILE.read_text().strip())
        os.kill(n, 0)
        exe = os.readlink(f"/proc/{n}/exe")
        return n if Path(exe).name == "mediamtx" else None
    except (OSError, ValueError):
        return None


def _port_open(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def start(api_port: int | None = None, wait_s: float = 10.0) -> int:
    running = pid()
    if running:
        render_config(api_port)                 # MediaMTX hot-reloads its config file
        return running
    if not Path(binary()).exists():
        raise FileNotFoundError(f"MediaMTX binary not found at {binary()} (set MEDIAMTX_BIN)")
    for name, port in ports().items():
        if name != "webrtc_udp" and _port_open(port):
            raise RuntimeError(f"port {port} ({name}) is already in use; set MEDIAMTX_{name.upper()}_PORT")
    render_config(api_port)
    with open(LOGFILE.with_suffix(".stdout"), "ab") as out:
        proc = subprocess.Popen([binary(), str(CONFIG)], cwd=RUN_DIR, stdout=out, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    PIDFILE.write_text(str(proc.pid))
    t_end = time.monotonic() + wait_s
    while time.monotonic() < t_end:
        if proc.poll() is not None:
            raise RuntimeError(f"MediaMTX exited (code {proc.returncode}); see {LOGFILE}")
        if _port_open(ports()["rtmp"]) and _port_open(ports()["rtsp"]):
            return proc.pid
        time.sleep(0.2)
    raise RuntimeError(f"MediaMTX did not open its ports within {wait_s:.0f} s; see {LOGFILE}")


def stop() -> bool:
    n = pid()
    if not n:
        return False
    os.kill(n, signal.SIGTERM)
    for _ in range(50):
        if pid() is None:
            break
        time.sleep(0.1)
    PIDFILE.unlink(missing_ok=True)
    return True


def status() -> dict:
    n = pid()
    return {"running": n is not None, "pid": n, "ports": ports(), "binary": binary()}


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    from services.store import load_env
    load_env()
    if cmd == "start":
        print(f"MediaMTX (push ingest) running, pid {start()}; ports {ports()}")
    elif cmd == "stop":
        print("stopped" if stop() else "not running")
    else:
        print(status())


if __name__ == "__main__":
    main()
