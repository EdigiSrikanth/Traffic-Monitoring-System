"""Traffic AI API + dashboard host (spec section 15).

    ./run.sh -m uvicorn api.main:app --host 0.0.0.0 --port 8610      (or ./start.sh)

The API never runs inference itself: processing runs as worker subprocesses
(api/jobs.py). History comes from TimescaleDB, live state from Redis.
"""
from __future__ import annotations

import asyncio
import csv
import hashlib
import hmac
import io
import json
import logging
import os
import re
import subprocess
import math
import secrets
import shutil
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import redis.asyncio as aioredis
from fastapi import (Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile,
                     WebSocket, WebSocketDisconnect)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, ValidationError

from api import media
from api.jobs import JobManager
from core.analytics import los_from_vc
from core.calibration import ViewTransformer
from core.config import AnalyticsCfg, CalibrationCfg, CameraCfg, ModelCfg, SourceCfg, StreamCfg
from core import streams
from services import mediamtx, retention, secretbox, store
from services.ingest import LIVE_ROOT, parse_playlist, read_json
from services.overlay import read_timeline

log = logging.getLogger("api")
ROOT = store.ROOT
store.load_env()
API_KEY = os.getenv("API_KEY") or None
UPLOAD_DIR = ROOT / "media" / "uploads"
LIBRARY_ROOTS = [ROOT / "samples", UPLOAD_DIR]
DEFAULT_WEIGHTS = os.getenv("DEFAULT_WEIGHTS", "weights/yolo26x_traffic.pt")
INTERVALS = {"1m": "1 minute", "5m": "5 minutes", "15m": "15 minutes", "1h": "1 hour",
             "all": "100 years"}   # "all" = one bucket over the whole range
EXPORTS = {"crossings": "ts", "vehicles": "end_ts", "flow_1m": "bucket", "line_1m": "bucket",
           "zone_1m": "bucket", "events": "ts"}

jobs: JobManager | None = None
rds: aioredis.Redis | None = None
janitor: retention.Janitor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global jobs, rds, janitor
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    store.migrate()
    with store.connect() as c:
        retention.apply_db_retention(c)          # only what .env asks for; default: nothing
    janitor = retention.Janitor(ROOT).start()
    jobs = JobManager(max_parallel=int(os.getenv("MAX_PARALLEL_JOBS", "1")))
    _resume_after_restart()
    rds = aioredis.Redis.from_url(os.getenv("REDIS_URL", "redis://127.0.0.1:6392/0"))
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    yield
    janitor.stop()
    jobs.shutdown()
    await rds.aclose()


ACTIVE_STATES = ("running", "queued", "preparing", "restarting")


def _resume_after_restart():
    """Runs do not survive an API restart. Live cameras with `source.autostart` start again
    (keeping their data); everything else that was running is marked 'interrupted'."""
    with store.connect() as c:
        rows = c.execute("SELECT id, config FROM cameras WHERE status = ANY(%s)",
                         (list(ACTIVE_STATES),)).fetchall()
    for r in rows:
        src = (r["config"] or {}).get("source") or {}
        if src.get("type", "file") != "file" and src.get("autostart"):
            try:
                if src.get("type") == "stream":
                    jobs.submit_ingest(r["id"])
                jobs.submit_process(r["id"], restart=True, replace=False)
                log.info("autostart: resumed live camera %s", r["id"])
                continue
            except Exception as exc:
                log.error("autostart of %s failed: %s", r["id"], exc)
        store.set_status(r["id"], "interrupted")


app = FastAPI(title="Traffic AI", version="1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173").split(","),
                   allow_methods=["*"], allow_headers=["*"])


# --------------------------------------------------------------------------- auth
# --- media tokens: <img>/<video>/WebSocket cannot send a header, and the API key in a URL
# leaks into access logs, browser history and Referer headers with FULL rights. A media token
# is HMAC-signed, expires, and is only accepted for GET requests and the live WebSocket:
# a leaked URL gives temporary read-only access, never control.
TOKEN_TTL_S = int(os.getenv("MEDIA_TOKEN_TTL_S", str(8 * 3600)))   # outlasts a viewing session
ALLOW_KEY_IN_URL = os.getenv("ALLOW_KEY_IN_URL", "1") == "1"         # transition for open tabs


def make_media_token(now: float | None = None, ttl: int = TOKEN_TTL_S) -> tuple[str, int]:
    exp = int((now or time.time()) + ttl)
    sig = hmac.new((API_KEY or "").encode(), f"media|{exp}".encode(), hashlib.sha256).hexdigest()[:32]
    return f"{exp}.{sig}", exp


def check_media_token(token: str, now: float | None = None) -> bool:
    try:
        exp_s, sig = token.split(".", 1)
        exp = int(exp_s)
    except ValueError:
        return False
    if exp < (now or time.time()):
        return False
    good = hmac.new((API_KEY or "").encode(), f"media|{exp}".encode(), hashlib.sha256).hexdigest()[:32]
    return secrets.compare_digest(sig, good)


def _authorized(headers, query, method: str) -> bool:
    if API_KEY is None:
        return True
    got = headers.get("x-api-key")
    if got and secrets.compare_digest(got, API_KEY):
        return True
    read_only = method in ("GET", "HEAD", "WEBSOCKET")
    tok = query.get("token")
    if tok and read_only and check_media_token(tok):
        return True
    k = query.get("key")
    return bool(k and ALLOW_KEY_IN_URL and secrets.compare_digest(k, API_KEY))


def require_key(request: Request):
    if not _authorized(request.headers, request.query_params, request.method):
        raise HTTPException(401, "missing or wrong API key")


class _RedactSecrets(logging.Filter):
    """Access logs must never contain the key or a token."""
    _re = re.compile(r"((?:key|token|secret|pass|password)=)[^&\s\"]+")

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self._re.sub(r"\1***", record.msg)
        if record.args:
            record.args = tuple(self._re.sub(r"\1***", a) if isinstance(a, str) else a
                                for a in record.args)
        return True


# HTTP requests are logged by uvicorn.access, WebSocket handshakes by uvicorn.error
for _name in ("uvicorn.access", "uvicorn.error"):
    logging.getLogger(_name).addFilter(_RedactSecrets())


auth = [Depends(require_key)]
# Accuracy lab (geolab/): self-contained, own folder and runner; only mounted here
from geolab.api import router as geolab_router, runner as geolab_runner  # noqa: E402
app.include_router(geolab_router, dependencies=auth); geolab_runner.start()


@app.get("/health")
def health():
    ok_db = True
    try:
        with store.connect() as c:
            c.execute("SELECT 1")
    except Exception:
        ok_db = False
    return {"ok": ok_db, "db": ok_db, "auth": API_KEY is not None,
            "disk_pct": round(retention.disk_pct(ROOT), 1)}


@app.get("/api/auth/check", dependencies=auth)
def auth_check():
    return {"ok": True}


@app.post("/api/media-token", dependencies=auth)
def media_token():
    """Short-lived, read-only token for URLs that cannot carry a header (img, video, ws)."""
    if API_KEY is None:
        return {"token": None, "expires_in": None}
    tok, exp = make_media_token()
    return {"token": tok, "expires_in": TOKEN_TTL_S, "expires_at": exp}


# --------------------------------------------------------------------------- helpers
def _cam_or_404(cam: str) -> dict:
    row = store.get_camera_row(cam)
    if row is None:
        raise HTTPException(404, f"camera {cam} not found")
    return row


def _video_path(row: dict) -> Path:
    p = Path(row["source_uri"])
    return p if p.is_absolute() else ROOT / p


def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", Path(name).stem.lower()).strip("_")[:40] or "video"
    return f"{s}_{secrets.token_hex(2)}"


def _rel(p: Path) -> str:
    """Path relative to the project root when it lies under it (symlinks kept as given)."""
    p = Path(os.path.normpath(p))
    for base in (ROOT, ROOT.resolve()):
        try:
            return str(p.relative_to(base))
        except ValueError:
            pass
    return str(p)


def _range(frm: str | None, to: str | None) -> dict:
    return {"s": frm, "e": to}


TIME_FILTER = "(%(s)s::timestamptz IS NULL OR {col} >= %(s)s) AND (%(e)s::timestamptz IS NULL OR {col} <= %(e)s)"


async def _progress(cam: str) -> dict | None:
    try:
        raw = await rds.get(f"progress:{cam}")
        return json.loads(raw) if raw else None
    except Exception:
        return None


def _fill_meta(row: dict) -> dict:
    """Probe what an older or CLI-created camera row is missing (video info, telemetry flag)."""
    meta = dict(row.get("meta") or {})
    try:
        if "width" not in meta:
            meta |= media.probe(_video_path(row))
        if "dji_telemetry" not in meta:
            src = meta.get("original") or row["source_uri"]
            p = Path(src) if Path(src).is_absolute() else ROOT / src
            meta["dji_telemetry"] = media.has_dji_telemetry(p)
    except Exception:
        return meta
    with store.connect() as c:
        c.execute("UPDATE cameras SET meta=%s::jsonb WHERE id=%s", (json.dumps(meta), row["id"]))
    return meta


def _default_config(cam_id: str, name: str, uri: str) -> CameraCfg:
    return CameraCfg(id=cam_id, name=name, source=SourceCfg(uri=uri),
                     model=ModelCfg(weights=DEFAULT_WEIGHTS))


def _create_camera(path: Path, name: str, cam_id: str | None = None) -> dict:
    try:
        meta = media.probe(path)
    except Exception as exc:
        raise HTTPException(400, str(exc))
    cam_id = cam_id or _slug(name)
    cfg = _default_config(cam_id, name, _rel(path))
    meta["original"] = _rel(path)
    meta["dji_telemetry"] = media.has_dji_telemetry(path)
    store.save_camera(cfg, meta=meta, status="idle")
    if meta["vfr"]:
        # speed needs a constant clock: transcode first, then point the camera at the CFR file
        dst = UPLOAD_DIR / f"{cam_id}_cfr.mp4"

        def done(job):
            if job.state != "done":
                return
            m = media.probe(dst) | {"original": meta["original"], "vfr_converted": True}
            c = store.load_camera_cfg(cam_id)
            c.source.uri = _rel(dst)
            store.save_camera(c, meta=m)
            _auto_process(cam_id)

        jobs.submit_prepare(cam_id, media.transcode_cfr_cmd(path, dst, meta["fps"]), done)
        return {"id": cam_id, "meta": meta, "auto_process": AUTO_PROCESS}
    return {"id": cam_id, "meta": meta, "auto_process": _auto_process(cam_id)}


AUTO_PROCESS = os.getenv("AUTO_PROCESS", "1") != "0"


def _auto_process(cam_id: str) -> bool:
    """Every new video is processed straight away (AUTO_PROCESS=0: wait for Start), with the default
    settings: counts per line need lines drawn in Setup (then Start again), but the Flight map,
    heatmap, flow and events need nothing. Skipped, never failing the upload, when the disk is
    nearly full or the job cannot be queued."""
    if not AUTO_PROCESS:
        return False
    try:
        pct, (_, crit) = retention.disk_pct(ROOT), retention.disk_limits()
        if pct >= crit:
            log.warning("not processing %s automatically: disk %.0f %% full", cam_id, pct)
            return False
        jobs.submit_process(cam_id, None, None, restart=False, replace=True)
        log.info("processing %s automatically after upload", cam_id)
        return True
    except Exception as exc:
        log.warning("not processing %s automatically: %s", cam_id, exc)
        return False


# --------------------------------------------------------------------------- meta & library
_model_names: dict | None = None


@app.get("/api/meta", dependencies=auth)
def api_meta():
    global _model_names
    if _model_names is None:
        try:
            import torch  # noqa: F401
            ck = __import__("torch").load(ROOT / DEFAULT_WEIGHTS, map_location="cpu", weights_only=False)
            m = ck.get("model") or ck.get("ema")
            _model_names = dict(m.names)
        except Exception as exc:
            log.warning("could not read class names: %s", exc)
            _model_names = {}
    cmap = ModelCfg(weights="x").class_map
    canonical = sorted({cmap.get(n, n) for n in _model_names.values()})
    weights = sorted(_rel(p) for p in (ROOT / "weights").iterdir()
                     if p.suffix in (".pt", ".engine"))
    return {"model_classes": _model_names, "canonical_classes": canonical,
            "zone_kinds": ["generic", "arm", "carriageway", "crossing", "stop_allowed"],
            "tracker_types": ["bytetrack", "botsort"], "weights": weights,
            "default_weights": DEFAULT_WEIGHTS, "analytics_defaults": AnalyticsCfg().model_dump(),
            # Flight map tiles (.env): OpenStreetMap by default; MapTiler / self-hosted can be set later
            "map_tiles": {
                "url": os.getenv("MAP_TILE_URL", "https://tile.openstreetmap.org/{z}/{x}/{y}.png"),
                "attribution": os.getenv("MAP_TILE_ATTRIBUTION",
                                         '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'),
                "max_zoom": int(os.getenv("MAP_TILE_MAX_ZOOM", "19")),
                "satellite_url": os.getenv("MAP_SATELLITE_URL") or None,
                "satellite_attribution": os.getenv("MAP_SATELLITE_ATTRIBUTION") or None}}


@app.get("/api/library", dependencies=auth)
def api_library():
    return media.list_library(LIBRARY_ROOTS, ROOT)


# --------------------------------------------------------------------------- cameras
@app.get("/api/cameras", dependencies=auth)
async def list_cameras():
    with store.connect() as c:
        rows = c.execute("SELECT id, name, source_uri, status, meta, last_run, updated_at, created_at "
                         "FROM cameras ORDER BY created_at DESC NULLS LAST, id").fetchall()
    for r in rows:
        r["source_uri"] = streams.mask_url(r.get("source_uri") or "")
        if not r.get("meta") or "dji_telemetry" not in r["meta"]:   # older / CLI-created rows
            r["meta"] = await asyncio.to_thread(_fill_meta, r)
        if r["status"] in ACTIVE_STATES:
            r["progress"] = await _progress(r["id"])
        lr = r.get("last_run") or {}
        r["last_run"] = {k: lr.get(k) for k in ("state", "frames", "processing_fps", "vehicles_finalised",
                                               "events", "finished_at", "error", "lines",
                                               "speed_source", "speed_note")} if lr else None
    return rows


def _public_config(cfg: dict | None) -> dict | None:
    """A camera config as the dashboard sees it: no encrypted secrets, URL masked."""
    if not cfg:
        return cfg
    cfg = json.loads(json.dumps(cfg))
    src = cfg.get("source") or {}
    st = src.get("stream")
    if st:
        st.pop("url_enc", None)
        st["has_push_key"] = bool(st.pop("push_key_enc", None))
        src["uri"] = streams.mask_url(src.get("uri") or "")
    return cfg


def _is_live(row: dict) -> bool:
    return ((row.get("config") or {}).get("source") or {}).get("type") == "stream"


@app.get("/api/cameras/{cam}", dependencies=auth)
async def get_camera(cam: str):
    row = _cam_or_404(cam)
    row["config"] = _public_config(row.get("config"))
    if not row.get("meta") or "dji_telemetry" not in row["meta"]:
        row["meta"] = await asyncio.to_thread(_fill_meta, row)
    row["progress"] = await _progress(cam)
    j = jobs.get(cam)
    row["job"] = j.info() if j else None
    return row


@app.put("/api/cameras/{cam}", dependencies=auth)
def put_camera(cam: str, body: dict):
    row = _cam_or_404(cam)
    if row["status"] in ("running", "queued", "restarting"):
        raise HTTPException(409, "stop the running job before editing the configuration")
    body = {**body, "id": cam}
    body = _merge_stream_secrets(row.get("config") or {}, body)
    try:
        cfg = CameraCfg.model_validate(body)
    except ValidationError as exc:
        raise HTTPException(422, [{"loc": ".".join(map(str, e["loc"])), "msg": e["msg"]}
                                  for e in exc.errors()])
    old_lanes = ((row.get("config") or {}).get("lanes")) or []
    store.save_camera(cfg)
    if cfg.speed.height_source == "takeoff":
        _remember_site(cfg)
    new_lanes = json.loads(cfg.model_dump_json()).get("lanes") or []
    if new_lanes != old_lanes:                     # lanes changed: measure them on the saved results
        _rebuild_lanes(cam)
    return _public_config(json.loads(cfg.model_dump_json()))


def _remember_site(cfg: CameraCfg) -> None:
    """The take-off height entered for this video: remembered for its place, so the next daily
    flight there gets it without asking (services/sites.py)."""
    try:
        from core.telemetry import parse_dji_srt
        from services import sites
        tele = parse_dji_srt(cfg.source.uri) if cfg.source.type == "file" else None
        if tele is not None and np.any(tele["lat"]):
            sites.remember(float(np.median(tele["lat"])), float(np.median(tele["lon"])),
                           cfg.speed.takeoff_height_m, cfg.id, cfg.name)
    except Exception as exc:                       # never fail the save over this
        log.warning("could not remember the take-off height for %s: %s", cfg.id, exc)


_LANE_BUILDS: dict[str, subprocess.Popen] = {}


def _rebuild_lanes(cam: str):
    """Lane analytics (services/lanes.py) from the overlay already on disk: seconds, no AI."""
    ov = ROOT / "out" / cam / "overlay"
    if not (ov / "index.json").exists():
        return
    proc = _LANE_BUILDS.get(cam)
    if proc is not None and proc.poll() is None:
        proc.terminate()
    log_f = open(ROOT / "out" / "logs" / f"{cam}_lanes.log", "wb")
    _LANE_BUILDS[cam] = subprocess.Popen([sys.executable, "-m", "services.lanes", str(ov), "--camera-id", cam],
                                         cwd=ROOT, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    log_f.close()


@app.get("/api/cameras/{cam}/overlay/lanes", dependencies=auth)
def overlay_lanes(cam: str, session: str | None = None):
    p = _overlay_dir(cam, session) / "lanes.json"
    if not p.exists():
        proc = _LANE_BUILDS.get(cam)
        raise HTTPException(404, "lanes are being measured" if proc is not None and proc.poll() is None
                            else "no lanes drawn for this video")
    return Response(p.read_bytes(), media_type="application/json", headers={"Cache-Control": "no-store"})


@app.get("/api/cameras/{cam}/overlay/lane-suggestions", dependencies=auth)
def overlay_lane_suggestions(cam: str):
    """Setup -> Lanes -> "Detect lanes automatically": the main movements found by clustering the
    vehicles' trajectories (core/lanedetect.py), as lanes with a centre line and both edges.
    Computed on request from the overlay (well under a second for a few minutes of video)."""
    from core.lanedetect import detect
    from services.roadsections import _frames
    d = _overlay_dir(cam, None)
    try:
        index = json.loads((d / "index.json").read_bytes())
    except (OSError, ValueError):
        raise HTTPException(404, "process the video first")
    return detect(index, _frames(d, index.get("chunks", [])))


def _merge_stream_secrets(stored: dict, body: dict) -> dict:
    """The dashboard never sees the encrypted URL / push key, so a Setup save must keep them.
    A NEW url (not the masked one we sent) is validated and encrypted."""
    old = ((stored.get("source") or {}).get("stream")) or {}
    src = body.get("source") or {}
    st = src.get("stream")
    if st is None or (stored.get("source") or {}).get("type") != "stream":
        if src.get("type") == "stream" and (stored.get("source") or {}).get("type") != "stream":
            raise HTTPException(422, "create live cameras with POST /api/streams")
        return body
    st = dict(st)
    st.pop("has_push_key", None)
    st["push_key_enc"] = old.get("push_key_enc")
    new_url = st.get("url")
    if st.get("mode", "pull") == "pull" and new_url and not streams.is_masked(new_url) \
            and new_url != old.get("url"):
        try:
            streams.validate_url(new_url)
        except streams.StreamURLError as exc:
            raise HTTPException(422, str(exc))
        st["url_enc"] = secretbox.encrypt(new_url)
        st["url"] = streams.mask_url(new_url)
        st["protocol"] = streams.protocol_label(new_url)
        src["uri"] = st["url"]
    else:
        st["url_enc"] = old.get("url_enc")
        st["url"] = old.get("url")
        src["uri"] = (stored.get("source") or {}).get("uri", src.get("uri"))
    src["stream"] = st
    body["source"] = src
    return body


@app.delete("/api/cameras/{cam}", dependencies=auth)
def delete_camera(cam: str):
    row = _cam_or_404(cam)
    jobs.stop(cam)
    cancel_export(cam)
    store.clear_camera_data(cam)
    with store.connect() as c:
        c.execute("DELETE FROM cameras WHERE id=%s", (cam,))
    shutil.rmtree(ROOT / "out" / cam, ignore_errors=True)
    shutil.rmtree(ROOT / "media" / "snapshots" / cam, ignore_errors=True)
    shutil.rmtree(LIVE_ROOT / cam, ignore_errors=True)             # live recordings
    for p in {_video_path(row), ROOT / (row.get("meta") or {}).get("original", "__none__")}:
        if p.exists() and UPLOAD_DIR.resolve() in p.resolve().parents:
            p.unlink()                      # only files we uploaded, never library files
    return {"deleted": cam}


@app.post("/api/videos", dependencies=auth)
async def upload_video(file: UploadFile = File(...), name: str = Form("")):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in media.VIDEO_EXT:
        raise HTTPException(400, f"unsupported file type {ext or '?'}")
    cam_id = _slug(name or file.filename)
    dst = UPLOAD_DIR / f"{cam_id}{ext}"
    with open(dst, "wb") as f:
        while chunk := await file.read(8 * 1024 * 1024):
            f.write(chunk)
    try:
        return await asyncio.to_thread(_create_camera, dst, name or Path(file.filename).stem, cam_id)
    except HTTPException:
        dst.unlink(missing_ok=True)
        raise


class RegisterBody(BaseModel):
    path: str
    name: str = ""


@app.post("/api/videos/register", dependencies=auth)
def register_video(b: RegisterBody):
    # library folders may contain symlinks (samples/drone_videos), so check the
    # normalised path without resolving links, and refuse any '..'
    if ".." in Path(b.path).parts or Path(b.path).is_absolute():
        raise HTTPException(400, "path must be relative to the project")
    p = Path(os.path.normpath(ROOT / b.path))
    if not any(str(p).startswith(str(r) + os.sep) for r in LIBRARY_ROOTS) or not p.is_file() \
            or p.suffix.lower() not in media.VIDEO_EXT:
        raise HTTPException(400, "path must be a video inside the library folders")
    return _create_camera(p, b.name or p.stem)


@app.get("/api/cameras/{cam}/snapshot", dependencies=auth)
def snapshot(cam: str, t: float = 0.0):
    row = _cam_or_404(cam)
    if _is_live(row):
        return _live_snapshot(cam, row)
    try:
        img = media.grab_frame(_video_path(row), t)
    except Exception as exc:
        raise HTTPException(400, str(exc))
    return Response(media.jpeg(img), media_type="image/jpeg",
                    headers={"Cache-Control": "max-age=300"})


class PreviewBody(BaseModel):
    calibration: dict
    t: float = 0.0
    px_per_m: float = 20.0


@app.post("/api/cameras/{cam}/calibration/preview", dependencies=auth)
def calibration_preview(cam: str, b: PreviewBody):
    row = _cam_or_404(cam)
    try:
        cal = CalibrationCfg.model_validate(b.calibration)
        vt = ViewTransformer.from_cfg(cal)
        img = media.grab_frame(_video_path(row), b.t)
        bird = vt.birdseye(img, b.px_per_m)
    except (ValidationError, ValueError) as exc:
        raise HTTPException(422, str(exc))
    return Response(media.jpeg(bird), media_type="image/jpeg")


_geom_cache: dict[str, tuple[str, object]] = {}


def _geometry(cam: str, cfg: CameraCfg):
    """The exact pixel->ground transform the worker will use (cached per config)."""
    from services.worker import Pipeline
    key = cfg.model_dump_json(include={"source", "calibration", "speed"})
    hit = _geom_cache.get(cam)
    if hit and hit[0] == key:
        return hit[1]
    row = _cam_or_404(cam)
    m = row.get("meta") or {}
    vt = Pipeline._make_transformer(cfg, int(m.get("width") or 1920), int(m.get("height") or 1080))
    _geom_cache[cam] = (key, vt)
    return vt


@app.post("/api/cameras/{cam}/geometry", dependencies=auth)
def geometry(cam: str, body: dict):
    """Speed geometry for the (possibly unsaved) config in the editor: camera intrinsics,
    height above the road and where it comes from."""
    try:
        cfg = CameraCfg.model_validate({**body, "id": cam})
    except ValidationError as exc:
        raise HTTPException(422, str(exc))
    vt = _geometry(cam, cfg)
    if vt is None:
        return {"mode": "off"}
    out = {"mode": vt.source, "note": vt.describe()}
    if getattr(vt, "report", None):
        out["report"] = vt.report
    try:                                   # scale at the picture centre: default lane width (3.5 m)
        meta = _cam_or_404(cam).get("meta") or {}
        W, H = float(meta.get("width") or 1920), float(meta.get("height") or 1080)
        if getattr(vt, "dynamic", False):
            vt.set_time(float(cfg.source.start_s or 0.0) + 0.5)
        g = vt.to_world([[W / 2 - 50, H / 2], [W / 2 + 50, H / 2]])
        d = float(((g[0] - g[1]) ** 2).sum() ** 0.5)
        if d == d and d > 0:
            out["px_per_m"] = round(100.0 / d, 3)
    except Exception:
        pass
    return out


class MeasureBody(BaseModel):
    config: dict
    points: list[tuple[float, float]]
    t: float = 0.0


@app.post("/api/cameras/{cam}/measure", dependencies=auth)
def measure(cam: str, b: MeasureBody):
    """Ground distance between two pixels, with the geometry the worker will use."""
    try:
        cfg = CameraCfg.model_validate({**b.config, "id": cam})
    except ValidationError as exc:
        raise HTTPException(422, str(exc))
    vt = _geometry(cam, cfg)
    if vt is None:
        raise HTTPException(400, "speed is off for this video")
    if len(b.points) != 2:
        raise HTTPException(400, "give two points")
    if getattr(vt, "dynamic", False):
        vt.set_time(b.t)
    w = vt.to_world(np.asarray(b.points, float))
    d = float(np.hypot(*(w[1] - w[0])))
    if not np.isfinite(d):
        raise HTTPException(422, "a point is not on visible ground (above the horizon or too far)")
    return {"distance_m": round(d, 3), "height_above_road_m": round(float(getattr(vt, "alt", float("nan"))), 2)
            if getattr(vt, "alt", None) is not None else None}


class StartBody(BaseModel):
    start_s: float | None = None
    end_s: float | None = None


@app.post("/api/cameras/{cam}/start", dependencies=auth)
async def start(cam: str, b: StartBody | None = None):
    row = _cam_or_404(cam)
    if row["status"] == "preparing":
        raise HTTPException(409, "the video is still being converted to constant frame rate")
    pct, (_, crit) = retention.disk_pct(ROOT), retention.disk_limits()
    if pct >= crit:
        raise HTTPException(507, f"disk is {pct:.0f} % full (limit {crit:.0f} %): free space first")
    try:
        cfg = store.load_camera_cfg(cam)
    except Exception as exc:
        raise HTTPException(422, f"configuration invalid: {exc}")
    live = cfg.source.type != "file"
    try:
        if cfg.source.type == "stream":       # record (ingest) + analyse (worker)
            ing = jobs.get(cam, "ingest")
            if not (ing and ing.state in ("queued", "running")):
                jobs.submit_ingest(cam)
        # live: restart after crashes/hangs, and never wipe the camera's history on a start
        job = jobs.submit_process(cam, None if live or not b else b.start_s,
                                  None if live or not b else b.end_s,
                                  restart=live, replace=not live)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    await rds.delete(f"progress:{cam}")
    return job.info()


@app.post("/api/cameras/{cam}/stop", dependencies=auth)
def stop(cam: str):
    _cam_or_404(cam)
    return {"stopped": jobs.stop(cam)}


@app.get("/api/cameras/{cam}/log", dependencies=auth)
def job_log(cam: str, lines: int = 200):
    j = jobs.get(cam)
    p = j.log_path if j else ROOT / "out" / "logs" / f"{cam}_process.log"
    if not p or not p.exists():
        return PlainTextResponse("")
    txt = [l for l in p.read_text(errors="replace").splitlines()
           if "Axes3D" not in l and "warnings.warn" not in l]
    return PlainTextResponse("\n".join(txt[-lines:]))


@app.get("/api/jobs", dependencies=auth)
def list_jobs():
    return [j.info() for j in jobs.jobs.values()]


# --------------------------------------------------------------------------- video & files
# Display is the browser's job: it plays the ORIGINAL video and draws the overlay from these
# data files (services/overlay.py). Nothing here renders or re-encodes video.
_CHUNK_RE = re.compile(r"^c\d{5}\.json\.gz$")


_SID_RE = re.compile(r"^\d{8}-\d{6}$")


def _overlay_dir(cam: str, session: str | None = None) -> Path:
    """Files: out/<cam>/overlay. Live: out/<cam>/sessions/<sid>/overlay (default: latest)."""
    if session is None:
        cur = read_json(LIVE_ROOT / cam / "current.json")
        if cur is None:
            return ROOT / "out" / cam / "overlay"
        session = cur["session"]
    if not _SID_RE.match(session):
        raise HTTPException(400, "bad session id")
    return ROOT / "out" / cam / "sessions" / session / "overlay"


@app.get("/api/cameras/{cam}/overlay/index", dependencies=auth)
def overlay_index(cam: str, session: str | None = None):
    p = _overlay_dir(cam, session) / "index.json"
    if not p.exists():
        raise HTTPException(404, "no overlay yet: process the video first")
    return Response(p.read_bytes(), media_type="application/json", headers={"Cache-Control": "no-store"})


@app.get("/api/cameras/{cam}/overlay/timeline", dependencies=auth)
def overlay_timeline(cam: str, session: str | None = None):
    tl = read_timeline(_overlay_dir(cam, session))
    if tl is None:
        raise HTTPException(404, "no overlay yet")
    return Response(json.dumps(tl, separators=(",", ":"), default=str), media_type="application/json",
                    headers={"Cache-Control": "no-store"})


@app.get("/api/cameras/{cam}/overlay/chunk/{name}", dependencies=auth)
def overlay_chunk(cam: str, name: str, session: str | None = None):
    if not _CHUNK_RE.match(name):
        raise HTTPException(400, "bad chunk name")
    p = _overlay_dir(cam, session) / name
    if not p.exists():
        raise HTTPException(404, "chunk not ready")
    # stored gzipped; the browser inflates it (no CPU spent re-compressing on the server)
    return Response(p.read_bytes(), media_type="application/json",
                    headers={"Content-Encoding": "gzip", "Cache-Control": "no-cache"})


# "Road density" layer (services/roadsections.py): written by the worker; built on request for
# runs processed before this feature (from their overlay data: nothing is detected again)
_SECTION_BUILDS: dict[str, subprocess.Popen] = {}


@app.get("/api/cameras/{cam}/overlay/sections", dependencies=auth)
def overlay_sections(cam: str, session: str | None = None):
    p = _overlay_dir(cam, session) / "sections.json"
    if not p.exists():
        proc = _SECTION_BUILDS.get(f"{cam}/{session}")
        building = proc is not None and proc.poll() is None
        raise HTTPException(404, "road density is being built" if building else "no road density yet")
    return Response(p.read_bytes(), media_type="application/json", headers={"Cache-Control": "no-store"})


_HEAT_RE = re.compile(r"^heat_e\d+\.bin\.gz$")


@app.get("/api/cameras/{cam}/overlay/heat", dependencies=auth)
def overlay_heat(cam: str, session: str | None = None):
    p = _overlay_dir(cam, session) / "heat.json"
    if not p.exists():
        raise HTTPException(404, "no heatmap yet")
    return Response(p.read_bytes(), media_type="application/json", headers={"Cache-Control": "no-store"})


@app.get("/api/cameras/{cam}/overlay/heat/{name}", dependencies=auth)
def overlay_heat_file(cam: str, name: str, session: str | None = None):
    if not _HEAT_RE.match(name):
        raise HTTPException(400, "bad heatmap file name")
    p = _overlay_dir(cam, session) / name
    if not p.exists():
        raise HTTPException(404, "heatmap not ready")
    return Response(p.read_bytes(), media_type="application/octet-stream",
                    headers={"Content-Encoding": "gzip", "Cache-Control": "no-cache"})


@app.get("/api/cameras/{cam}/overlay/flight", dependencies=auth)
def overlay_flight(cam: str, session: str | None = None):
    p = _overlay_dir(cam, session) / "flight.json"
    if not p.exists():
        raise HTTPException(404, "no flight map yet")
    return Response(p.read_bytes(), media_type="application/json", headers={"Cache-Control": "no-store"})


@app.get("/api/flights", dependencies=auth)
def flights():
    """Every processed video with a flight map: the overview page's data (summaries only)."""
    out = []
    with store.connect() as conn:
        rows = conn.execute("SELECT id, name FROM cameras ORDER BY id").fetchall()
    for r in rows:
        cam, name = r["id"], r["name"]
        p = ROOT / "out" / cam / "overlay" / "flight.json"
        if not p.exists():
            continue
        try:
            s = json.loads(p.read_bytes()).get("summary") or {}
        except ValueError:
            continue
        out.append({"camera_id": cam, **s, "name": name or s.get("name") or cam})
    return out


@app.get("/api/reports", dependencies=auth)
def reports(period: str = "week", date: str | None = None, location: str | None = None):
    """Daily / weekly / monthly traffic report of the drone flights, compared with the period
    before (services/reports.py). date: any day of the period (YYYY-MM-DD; default: the latest
    flight); location: a place key from the response's "locations" (default: all places)."""
    from services.reports import build_report
    if period not in ("day", "week", "month"):
        raise HTTPException(400, "period must be day, week or month")
    try:
        return build_report(period, date, location)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/cameras/{cam}/overlay/sections/build", dependencies=auth, status_code=202)
def build_sections(cam: str, session: str | None = None):
    row = _cam_or_404(cam)
    ov = _overlay_dir(cam, session)
    if not (ov / "index.json").exists():
        raise HTTPException(404, "no results yet: process the video first")
    key = f"{cam}/{session}"
    proc = _SECTION_BUILDS.get(key)
    if proc is not None and proc.poll() is None:
        return {"state": "running"}
    from services.worker import heat_kw
    try:
        cc = CameraCfg.model_validate(row["config"])
        pc, slow, hk = cc.paths, cc.events.congestion_speed_kmh, {**heat_kw(cc), "camera_id": cam}
    except Exception:
        from core.config import PathsCfg
        pc, slow, hk = PathsCfg(), 10.0, {}
    log_f = open(ROOT / "out" / "logs" / f"{cam}_sections.log", "wb")
    _SECTION_BUILDS[key] = subprocess.Popen(
        [sys.executable, "-m", "services.roadsections", str(ov), "--bands", *(f"{b:g}" for b in pc.bands),
         "--slice-m", f"{pc.slice_m:g}", "--min-tracks", str(pc.min_tracks), "--slow-kmh", f"{slow:g}",
         "--min-share", f"{getattr(pc, 'min_share', 0.05):g}", "--flight", cam,
         "--heat", json.dumps(hk)],
        cwd=ROOT, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    log_f.close()
    return {"state": "running"}


@app.get("/api/cameras/{cam}/video", dependencies=auth)
def burned_in_video(cam: str):
    """Offline QA video, only present if the worker ran with --burn-in."""
    p = ROOT / "out" / cam / "annotated.mp4"
    if not p.exists():
        raise HTTPException(404, "no burned-in QA video (run the worker with --burn-in)")
    return FileResponse(p, media_type="video/mp4")


@app.get("/api/cameras/{cam}/source", dependencies=auth)
def source_video(cam: str):
    row = _cam_or_404(cam)
    if _is_live(row):
        raise HTTPException(404, "live camera: play /api/cameras/{cam}/live/<session>/index.m3u8")
    p = _video_path(row)
    if not p.exists():
        raise HTTPException(404, "source video missing")
    return FileResponse(p, media_type="video/mp4")


# --------------------------------------------------------------------------- server-side export
# The dashboard builds annotated downloads in the browser (WebCodecs), which browsers only
# allow on https:// or localhost. Opened as http://<lan-ip>:8610 it asks for this instead:
# services/render.py draws the stored overlay onto the original video in a separate process.
_EXPORTS: dict[str, subprocess.Popen] = {}
EXPORT_MAX = int(os.getenv("EXPORT_MAX_PARALLEL", "2"))
_LAYER_KEYS = ("boxes", "labels", "speed", "traces", "lines", "zones", "panel", "jams", "overOnly", "sections",
               "heat", "paths", "pedTrails", "banner", "lanes", "laneFill")


class ExportBody(BaseModel):
    speed: float = 1.0
    layers: dict = {}


def _export_dir(cam: str) -> Path:
    return ROOT / "out" / cam / "exports"


def _export_status(cam: str) -> dict:
    st = read_json(_export_dir(cam) / "status.json")
    if st is None:
        return {"state": "none"}
    if st.get("state") == "running":
        proc = _EXPORTS.get(cam)
        alive = proc.poll() is None if proc is not None else _pid_alive(st.get("pid"))
        if not alive:
            st = {**st, "state": "failed", "error": st.get("error") or "the export stopped unexpectedly"}
    return st


def _pid_alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (TypeError, ValueError, OSError):
        return False


@app.post("/api/cameras/{cam}/export", dependencies=auth)
def start_export(cam: str, b: ExportBody):
    row = _cam_or_404(cam)
    if _is_live(row):
        raise HTTPException(400, "downloads of live recordings are not available yet")
    if not 0.1 <= b.speed <= 16:
        raise HTTPException(422, "speed must be between 0.1 and 16")
    ov = _overlay_dir(cam)
    if not (ov / "index.json").exists():
        raise HTTPException(404, "no results yet: process the video first")
    src = _video_path(row)
    if not src.exists():
        raise HTTPException(404, "source video missing")
    if _export_status(cam).get("state") == "running":
        raise HTTPException(409, "a download is already being prepared for this video")
    if sum(1 for p in _EXPORTS.values() if p.poll() is None) >= EXPORT_MAX:
        raise HTTPException(429, "the server is busy preparing other downloads: try again in a minute")
    pct, (_, crit) = retention.disk_pct(ROOT), retention.disk_limits()
    if pct >= crit:
        raise HTTPException(507, f"disk is {pct:.0f} % full (limit {crit:.0f} %): free space first")
    layers = {k: bool(b.layers[k]) for k in _LAYER_KEYS if k in b.layers}
    layers["hidden"] = [str(c) for c in (b.layers.get("hidden") or [])][:50]
    so = b.layers.get("sectionsOpts") if isinstance(b.layers.get("sectionsOpts"), dict) else {}
    try:
        layers["sectionsOpts"] = {
            "badge": so.get("badge") if so.get("badge") in ("total", "now", "both", "off") else "total",
            "window": min(10.0, max(0.0, float(so.get("window", 2.0)))),
            "opacity": min(1.0, max(0.1, float(so.get("opacity", 0.3))))}
        layers["colorBy"] = "density"
        layers["trailS"] = min(10.0, max(0.5, float(b.layers.get("trailS", 3.0))))
        layers["heatStyle"] = "smooth" if b.layers.get("heatStyle") == "smooth" else "cells"
        layers["heatOpacity"] = min(1.0, max(0.1, float(b.layers.get("heatOpacity", 0.85))))
    except (TypeError, ValueError):
        raise HTTPException(422, "bad road density options")
    d = _export_dir(cam)
    d.mkdir(parents=True, exist_ok=True)
    for old in d.glob("*.mp4"):                       # keep only the latest download per video
        old.unlink(missing_ok=True)
    out, status = d / f"annotated_{b.speed:g}x.mp4", d / "status.json"
    status.write_text(json.dumps({"state": "running", "frac": 0.0, "speed": b.speed, "file": out.name}))
    log_f = open(ROOT / "out" / "logs" / f"{cam}_export.log", "wb")
    _EXPORTS[cam] = subprocess.Popen(
        [sys.executable, "-m", "services.render", "--src", str(src), "--overlay", str(ov), "--out", str(out),
         "--status", str(status), "--speed", f"{b.speed:g}", "--layers", json.dumps(layers),
         "--title", str(row.get("name") or cam)],
        cwd=ROOT, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    log_f.close()
    return _export_status(cam)


@app.get("/api/cameras/{cam}/export", dependencies=auth)
def export_status(cam: str):
    _cam_or_404(cam)
    return _export_status(cam)


@app.delete("/api/cameras/{cam}/export", dependencies=auth)
def cancel_export(cam: str):
    _cam_or_404(cam)
    proc = _EXPORTS.pop(cam, None)
    st = read_json(_export_dir(cam) / "status.json") or {}
    if proc is not None and proc.poll() is None:
        proc.terminate()
    elif st.get("state") == "running" and _pid_alive(st.get("pid")):
        os.kill(int(st["pid"]), 15)
    return {"ok": True}


@app.get("/api/cameras/{cam}/export/file", dependencies=auth)
def export_file(cam: str):
    row = _cam_or_404(cam)
    st = _export_status(cam)
    p = _export_dir(cam) / str(st.get("file", ""))
    if st.get("state") != "done" or not p.is_file() or p.parent != _export_dir(cam):
        raise HTTPException(404, "no finished download: prepare it first")
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", row.get("name") or "") or cam
    return FileResponse(p, media_type="video/mp4", filename=f"{stem}_annotated_{st.get('speed', 1):g}x.mp4")


@app.get("/api/files", dependencies=auth)
def get_file(path: str):
    p = (ROOT / path).resolve()
    allowed = [(ROOT / "media" / "snapshots").resolve(), (ROOT / "out").resolve()]
    if not any(a in p.parents for a in allowed) or not p.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(p)


# --------------------------------------------------------------------------- live streams
class StreamTestBody(BaseModel):
    url: str
    transport: str = "tcp"


class StreamCreateBody(BaseModel):
    name: str = ""
    mode: str = "pull"                 # pull | push
    url: str | None = None             # pull only
    transport: str = "tcp"
    transcode: str = "auto"
    autostart: bool = False


def _public_host(request: Request) -> str:
    return os.getenv("PUBLIC_HOST") or request.url.hostname or "localhost"


@app.post("/api/streams/test", dependencies=auth)
async def stream_test(b: StreamTestBody):
    """Probe a live URL before adding it: protocol, codec, size, frame rate, or why not."""
    try:
        return await asyncio.to_thread(streams.probe_stream, b.url.strip(), b.transport)
    except streams.StreamURLError as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/streams", dependencies=auth)
async def stream_create(b: StreamCreateBody, request: Request):
    """Add a live camera. Pull: the URL is validated and probed first (nothing is created for
    a URL that cannot work). Push: a random key is created; the reply carries the publish URLs."""
    if b.mode not in ("pull", "push"):
        raise HTTPException(400, "mode must be pull or push")
    if b.transport not in ("tcp", "udp") or b.transcode not in ("auto", "copy", "x264", "nvenc"):
        raise HTTPException(400, "bad transport or transcode")
    meta: dict = {"live": True, "dji_telemetry": False}
    if b.mode == "pull":
        url = (b.url or "").strip()
        try:
            info = await asyncio.to_thread(streams.probe_stream, url, b.transport)
        except streams.StreamURLError as exc:
            raise HTTPException(400, str(exc))
        meta |= {"width": info["width"], "height": info["height"], "fps": info["fps"] or 25.0,
                 "codec": info["codec"], "fps_bogus": info["fps_bogus"], "protocol": info["protocol"]}
        name = b.name or urlsplit_host(url)
    else:
        name = b.name or "push stream"
    cam_id = _slug(name)
    st = StreamCfg(mode=b.mode, transport=b.transport, transcode=b.transcode)
    key = None
    if b.mode == "pull":
        st.url_enc, st.url = secretbox.encrypt(url), streams.mask_url(url)
        st.protocol = meta["protocol"]
        uri = st.url
    else:
        key = mediamtx.new_push_key()
        st.push_key_enc = secretbox.encrypt(key)
        st.protocol = "PUSH"
        uri = f"push://{mediamtx.path_for(cam_id)}"
        meta["protocol"] = "PUSH"
    cfg = CameraCfg(id=cam_id, name=name, model=ModelCfg(weights=DEFAULT_WEIGHTS),
                    source=SourceCfg(type="stream", uri=uri, stream=st, autostart=b.autostart))
    store.save_camera(cfg, meta=meta, status="idle")
    out = {"id": cam_id, "meta": meta}
    if key:
        out["push"] = mediamtx.push_urls(cam_id, key, _public_host(request))
    return out


def urlsplit_host(url: str) -> str:
    from urllib.parse import urlsplit
    try:
        return f"{streams.protocol_label(url)} {urlsplit(url).hostname}"
    except ValueError:
        return "stream"


def _stream_cfg(cam: str) -> tuple[dict, CameraCfg]:
    row = _cam_or_404(cam)
    if not _is_live(row):
        raise HTTPException(400, "not a live camera")
    return row, CameraCfg.model_validate(row["config"])


@app.get("/api/cameras/{cam}/stream", dependencies=auth)
def stream_status(cam: str, request: Request):
    """Ingest state (connecting / live / reconnecting / waiting / disk_full / stopped), the
    current session, push URLs (push cameras) and MediaMTX state."""
    row, cfg = _stream_cfg(cam)
    st = read_json(LIVE_ROOT / cam / "status.json") or {"state": "stopped"}
    ing = jobs.get(cam, "ingest")
    out = {"status": st, "ingest_job": ing.info() if ing else None,
           "mode": cfg.source.stream.mode, "protocol": cfg.source.stream.protocol,
           "url": cfg.source.stream.url}
    if cfg.source.stream.mode == "push":
        if cfg.source.stream.push_key_enc:
            key = secretbox.decrypt(cfg.source.stream.push_key_enc)
            out["push"] = mediamtx.push_urls(cam, key, _public_host(request))
        out["mediamtx"] = mediamtx.status()
    return out


@app.post("/api/cameras/{cam}/stream/key", dependencies=auth)
def stream_rotate_key(cam: str, request: Request):
    """New publish key for a push camera (the old one stops working for new connections)."""
    row, cfg = _stream_cfg(cam)
    if cfg.source.stream.mode != "push":
        raise HTTPException(400, "only push cameras have a key")
    key = mediamtx.new_push_key()
    cfg.source.stream.push_key_enc = secretbox.encrypt(key)
    store.save_camera(cfg)
    return {"push": mediamtx.push_urls(cam, key, _public_host(request))}


def _sessions(cam: str) -> list[dict]:
    base = LIVE_ROOT / cam
    out = []
    for d in sorted(base.glob("*/session.json"), reverse=True):
        s = read_json(d)
        if not s or not s.get("runs"):
            continue
        last = s["runs"][-1]
        out.append({"session": s["session"], "created": s.get("created"), "ended": s.get("ended", False),
                    "runs": len(s["runs"]), "fps": s.get("fps"),
                    "duration_s": round(last["offset_s"] + last.get("duration_s", 0.0), 1),
                    "recorded_s": round(sum(r.get("duration_s", 0.0) for r in s["runs"]), 1)})
    return out


@app.get("/api/cameras/{cam}/sessions", dependencies=auth)
def stream_sessions(cam: str):
    _stream_cfg(cam)
    return _sessions(cam)


def _session_or_404(cam: str, sid: str) -> tuple[Path, dict]:
    if not _SID_RE.match(sid):
        raise HTTPException(400, "bad session id")
    sdir = LIVE_ROOT / cam / sid
    s = read_json(sdir / "session.json")
    if s is None:
        raise HTTPException(404, "no such session")
    return sdir, s


@app.get("/api/cameras/{cam}/live/{sid}/index.m3u8", dependencies=auth)
def live_playlist(cam: str, sid: str, request: Request):
    """One playlist over every run of the session (EXT-X-DISCONTINUITY between connections).
    The browser plays exactly the segments the AI reads; `timemap` maps its time to session
    time. Segment URLs carry the caller's media token (hls.js fetches them without headers)."""
    _cam_or_404(cam)
    sdir, s = _session_or_404(cam, sid)
    tok = request.query_params.get("token")
    q = f"?token={tok}" if tok else ""
    lines = ["#EXTM3U", "#EXT-X-VERSION:6", "#EXT-X-PLAYLIST-TYPE:EVENT",
             f"#EXT-X-TARGETDURATION:{int(math.ceil(s.get('segment_s', 2.0))) + 1}",
             "#EXT-X-MEDIA-SEQUENCE:0", "#EXT-X-INDEPENDENT-SEGMENTS"]
    all_ended = True
    for i, run in enumerate(s["runs"]):
        pl = parse_playlist(sdir / run["dir"] / "index.m3u8")
        if not pl["segments"]:
            continue
        if i:
            lines.append("#EXT-X-DISCONTINUITY")
        for name, dur, _ in pl["segments"]:
            lines += [f"#EXTINF:{dur:.6f},", f"{run['dir']}/{name}{q}"]
        all_ended = all_ended and (pl["ended"] or run.get("ended", False))
    if s.get("ended") and all_ended:
        lines.append("#EXT-X-ENDLIST")
    return Response("\n".join(lines) + "\n", media_type="application/vnd.apple.mpegurl",
                    headers={"Cache-Control": "no-cache"})


_RUN_RE = re.compile(r"^run_\d{3}$")


@app.get("/api/cameras/{cam}/live/{sid}/{run}/{seg}", dependencies=auth)
def live_segment(cam: str, sid: str, run: str, seg: str):
    sdir, _ = _session_or_404(cam, sid)
    if not _RUN_RE.match(run) or not re.match(r"^seg_\d{6}\.ts$", seg):
        raise HTTPException(400, "bad segment name")
    p = sdir / run / seg
    if not p.exists():
        raise HTTPException(404, "segment not ready")
    return FileResponse(p, media_type="video/mp2t", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/cameras/{cam}/live/{sid}/timemap", dependencies=auth)
def live_timemap(cam: str, sid: str):
    """Player time -> session time. Run i plays from `play_start` (sum of the durations of the
    runs before it in the playlist) and starts at session time `offset_s`; inside a run both
    clocks advance together. Session time is what the overlay frames are keyed by."""
    sdir, s = _session_or_404(cam, sid)
    out, play = [], 0.0
    for run in s["runs"]:
        pl = parse_playlist(sdir / run["dir"] / "index.m3u8")
        dur = sum(d for _, d, _ in pl["segments"])
        if not pl["segments"]:
            continue
        out.append({"run": run["dir"], "play_start": round(play, 6), "offset_s": run["offset_s"],
                    "duration_s": round(dur, 6)})
        play += dur
    return {"session": sid, "fps": s.get("fps"), "ended": s.get("ended", False), "runs": out}


def _live_snapshot(cam: str, row: dict) -> Response:
    """Setup needs a frame to draw on: the newest recorded segment, else one frame grabbed
    from the camera itself (pull) — never a frame from another source."""
    cur = read_json(LIVE_ROOT / cam / "current.json")
    if cur:
        sdir = LIVE_ROOT / cam / cur["session"]
        segs = sorted(sdir.glob("run_*/seg_*.ts"))
        for seg in reversed(segs[-3:]):
            try:
                img = media.grab_frame(seg, 0.0)
                return Response(media.jpeg(img), media_type="image/jpeg", headers={"Cache-Control": "no-cache"})
            except Exception:
                continue
    cfg = CameraCfg.model_validate(row["config"])
    st = cfg.source.stream
    if st.mode == "push":
        raise HTTPException(409, "no video yet: start the camera and publish to it, then try again")
    url = secretbox.decrypt(st.url_enc)
    try:
        streams.validate_url(url)
        r = subprocess.run(["ffmpeg", "-v", "error", *streams.input_args(url, st.transport, 8.0), "-i", url,
                            "-frames:v", "1", "-f", "image2", "-vcodec", "mjpeg", "pipe:1"],
                           capture_output=True, timeout=25)
    except (subprocess.TimeoutExpired, streams.StreamURLError) as exc:
        raise HTTPException(504, f"no frame from the camera: {streams.mask_url(str(exc))}")
    if r.returncode != 0 or not r.stdout:
        raise HTTPException(502, "no frame from the camera: " +
                            streams.mask_url((r.stderr or b"").decode(errors="replace").strip()[-200:]))
    return Response(r.stdout, media_type="image/jpeg", headers={"Cache-Control": "no-cache"})


@app.post("/internal/mediamtx-auth", include_in_schema=False)
async def mediamtx_auth(request: Request):
    """MediaMTX HTTP auth hook (our own instance, see services/mediamtx.py). Only answers this
    machine, and only with the shared secret from the generated config."""
    if not (request.client and mediamtx._local(request.client.host)):
        raise HTTPException(403, "local only")
    got = request.query_params.get("secret", "")
    if not secrets.compare_digest(got, mediamtx.hook_secret()):
        raise HTTPException(403, "bad secret")
    req = await request.json()

    def key_for(cam_id: str) -> str | None:
        row = store.get_camera_row(cam_id)
        st = (((row or {}).get("config") or {}).get("source") or {}).get("stream") or {}
        if st.get("mode") != "push" or not st.get("push_key_enc"):
            return None
        return secretbox.decrypt(st["push_key_enc"])

    ok, why = await asyncio.to_thread(mediamtx.authorize, req, key_for)
    if not ok:
        log.warning("MediaMTX %s on %r from %s refused: %s", req.get("action"), req.get("path"),
                    req.get("ip"), why)
        raise HTTPException(401, why)
    return {"ok": True}


class LiveHub:
    """One Redis subscription per camera, fanned out to every viewer (it used to be one
    subscription per browser tab). Slow viewers lose their oldest messages, never block."""

    def __init__(self):
        self.subs: dict[str, set[asyncio.Queue]] = {}
        self.tasks: dict[str, asyncio.Task] = {}

    def join(self, cam: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=50)
        self.subs.setdefault(cam, set()).add(q)
        if cam not in self.tasks or self.tasks[cam].done():
            self.tasks[cam] = asyncio.create_task(self._pump(cam))
        return q

    def leave(self, cam: str, q: asyncio.Queue):
        qs = self.subs.get(cam)
        if qs is None:
            return
        qs.discard(q)
        if not qs:
            self.subs.pop(cam, None)
            t = self.tasks.pop(cam, None)
            if t:
                t.cancel()

    async def _pump(self, cam: str):
        ps = rds.pubsub()
        await ps.subscribe(f"live:{cam}")
        try:
            while cam in self.subs:
                try:
                    msg = await ps.get_message(ignore_subscribe_messages=True, timeout=1.0)
                except Exception as exc:          # Redis restart: back off, resubscribe
                    log.warning("live hub %s: %s", cam, exc)
                    await asyncio.sleep(2)
                    continue
                if not (msg and msg["type"] == "message"):
                    continue
                text = json.dumps({"kind": "live", **json.loads(msg["data"])})
                for q in list(self.subs.get(cam, ())):
                    if q.full():
                        q.get_nowait()             # drop the oldest for a slow viewer
                    q.put_nowait(text)
        finally:
            try:
                await ps.unsubscribe(f"live:{cam}")
                await ps.aclose()
            except Exception:
                pass


hub = LiveHub()
_state_cache: dict[str, tuple[float, str]] = {}


async def _cam_state(cam: str) -> str:
    """Progress + status for the socket, computed at most once per second per camera
    however many viewers are connected (was one DB query per viewer per second)."""
    hit = _state_cache.get(cam)
    if hit and time.monotonic() - hit[0] < 1.0:
        return hit[1]
    prog = await _progress(cam)
    row = await asyncio.to_thread(store.get_camera_row, cam)
    text = json.dumps({"kind": "progress", "progress": prog,
                       "status": row["status"] if row else None}, default=str)
    _state_cache[cam] = (time.monotonic(), text)
    return text


@app.websocket("/ws/live/{cam}")
async def ws_live(ws: WebSocket, cam: str):
    if not _authorized(ws.headers, ws.query_params, "WEBSOCKET"):
        await ws.close(code=4401)
        return
    await ws.accept()
    q = hub.join(cam)
    last_prog = 0.0
    try:
        while True:
            try:
                await ws.send_text(await asyncio.wait_for(q.get(), timeout=1.0))
            except asyncio.TimeoutError:
                pass
            if time.monotonic() - last_prog >= 1.0:
                last_prog = time.monotonic()
                await ws.send_text(await _cam_state(cam))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        hub.leave(cam, q)


# --------------------------------------------------------------------------- analytics
@app.get("/api/cameras/{cam}/summary", dependencies=auth)
def summary(cam: str):
    row = _cam_or_404(cam)
    with store.connect() as c:
        rng = c.execute("SELECT min(ts) AS start, max(ts) AS end FROM crossings WHERE camera_id=%s",
                        (cam,)).fetchone()
        vr = c.execute("SELECT min(end_ts) AS start, max(end_ts) AS end FROM vehicles WHERE camera_id=%s",
                       (cam,)).fetchone()
        counts = c.execute("SELECT line_id, direction, cls, count(*) AS n FROM crossings "
                           "WHERE camera_id=%s GROUP BY 1,2,3 ORDER BY 1,2,3", (cam,)).fetchall()
        veh = c.execute(
            "SELECT count(*) FILTER (WHERE cls <> 'person') AS vehicles, "
            "count(*) FILTER (WHERE cls = 'person') AS persons, "
            "avg(median_kmh) FILTER (WHERE cls <> 'person') AS avg_kmh, "
            "percentile_cont(0.85) WITHIN GROUP (ORDER BY median_kmh) "
            "  FILTER (WHERE cls <> 'person' AND median_kmh IS NOT NULL) AS p85_kmh, "
            "max(median_kmh) FILTER (WHERE cls <> 'person') AS max_kmh "
            "FROM vehicles WHERE camera_id=%s", (cam,)).fetchone()
        by_cls = c.execute("SELECT cls, count(*) AS n, avg(median_kmh) AS avg_kmh FROM vehicles "
                           "WHERE camera_id=%s GROUP BY 1 ORDER BY 2 DESC", (cam,)).fetchall()
        ev = c.execute("SELECT type, count(*) AS n, count(*) FILTER (WHERE NOT acknowledged) AS open "
                       "FROM events WHERE camera_id=%s GROUP BY 1 ORDER BY 2 DESC", (cam,)).fetchall()
        peak = c.execute("SELECT max(flow_vph) AS peak_flow_vph, max(pcu_vph) AS peak_pcu_vph, "
                         "max(los) AS worst_los FROM line_1m WHERE camera_id=%s", (cam,)).fetchone()
    starts = [x for x in (rng["start"], vr["start"]) if x]
    ends = [x for x in (rng["end"], vr["end"]) if x]
    return {"camera_id": cam, "status": row["status"], "range": {
                "start": min(starts) if starts else None, "end": max(ends) if ends else None},
            "counts": counts, "vehicles": veh, "by_class": by_cls, "events": ev, "peak": peak,
            "od": _od(cam, None, None), "last_run": row.get("last_run")}


@app.get("/api/cameras/{cam}/flow", dependencies=auth)
def flow(cam: str, interval: str = "1m", frm: str | None = Query(None, alias="from"),
         to: str | None = None, line: str | None = None):
    iv = INTERVALS.get(interval)
    if iv is None:
        raise HTTPException(400, f"interval must be one of {list(INTERVALS)}")
    q = f"""SELECT time_bucket(%(iv)s::interval, bucket) AS bucket, line_id, direction, cls,
                   sum(volume)::int AS volume, sum(pcu) AS pcu,
                   sum(tms_kmh * volume) FILTER (WHERE tms_kmh IS NOT NULL)
                     / NULLIF(sum(volume) FILTER (WHERE tms_kmh IS NOT NULL), 0) AS tms_kmh
            FROM flow_1m WHERE camera_id=%(cam)s AND {TIME_FILTER.format(col='bucket')}
              AND (%(line)s::text IS NULL OR line_id = %(line)s)
            GROUP BY 1,2,3,4 ORDER BY 1,2,3,4"""
    with store.connect() as c:
        return c.execute(q, {"iv": iv, "cam": cam, "line": line, **_range(frm, to)}).fetchall()


@app.get("/api/cameras/{cam}/lines", dependencies=auth)
def line_metrics(cam: str, interval: str = "1m", frm: str | None = Query(None, alias="from"),
                 to: str | None = None):
    iv = INTERVALS.get(interval)
    if iv is None:
        raise HTTPException(400, "bad interval")
    cfg = store.load_camera_cfg(cam)
    cap = {l.id: l.capacity_vph for l in cfg.lines}
    q = f"""SELECT time_bucket(%(iv)s::interval, bucket) AS bucket, line_id, direction,
                   sum(volume)::int AS volume, sum(pcu) AS pcu, count(*) AS bins,
                   sum(sms_kmh * volume) / NULLIF(sum(volume) FILTER (WHERE sms_kmh IS NOT NULL), 0) AS sms_kmh,
                   max(p85_kmh) AS p85_kmh,
                   avg(mean_headway_s) AS mean_headway_s,
                   sum(congestion_index * volume) / NULLIF(sum(volume) FILTER (WHERE congestion_index IS NOT NULL), 0)
                     AS congestion_index
            FROM line_1m WHERE camera_id=%(cam)s AND {TIME_FILTER.format(col='bucket')}
            GROUP BY 1,2,3 ORDER BY 1,2,3"""
    with store.connect() as c:
        rows = c.execute(q, {"iv": iv, "cam": cam, **_range(frm, to)}).fetchall()
    for r in rows:
        hours = r.pop("bins") / 60.0
        r["flow_vph"] = r["volume"] / hours if hours else None
        r["pcu_vph"] = r["pcu"] / hours if hours else None
        c_ = cap.get(r["line_id"])
        r["vc_ratio"] = r["pcu_vph"] / c_ if c_ and r["pcu_vph"] is not None else None
        r["los"] = los_from_vc(r["vc_ratio"], cfg.analytics.los_vc_bounds)
    return rows


@app.get("/api/cameras/{cam}/zones", dependencies=auth)
def zone_metrics(cam: str, interval: str = "1m", frm: str | None = Query(None, alias="from"),
                 to: str | None = None):
    iv = INTERVALS.get(interval)
    if iv is None:
        raise HTTPException(400, "bad interval")
    q = f"""SELECT time_bucket(%(iv)s::interval, bucket) AS bucket, zone_id, avg(mean_occ) AS mean_occ,
                   max(max_occ) AS max_occ, avg(density_vpkm) AS density_vpkm, avg(queue_m) AS queue_m,
                   max(queue_max_m) AS queue_max_m
            FROM zone_1m WHERE camera_id=%(cam)s AND {TIME_FILTER.format(col='bucket')}
            GROUP BY 1,2 ORDER BY 1,2"""
    with store.connect() as c:
        return c.execute(q, {"iv": iv, "cam": cam, **_range(frm, to)}).fetchall()


@app.get("/api/cameras/{cam}/vehicles", dependencies=auth)
def vehicles(cam: str, frm: str | None = Query(None, alias="from"), to: str | None = None,
             min_speed: float | None = None, cls: str | None = None, limit: int = 500):
    q = f"""SELECT * FROM vehicles WHERE camera_id=%(cam)s AND {TIME_FILTER.format(col='end_ts')}
              AND (%(ms)s::real IS NULL OR median_kmh >= %(ms)s)
              AND (%(cls)s::text IS NULL OR cls = %(cls)s)
            ORDER BY end_ts DESC LIMIT %(lim)s"""
    with store.connect() as c:
        return c.execute(q, {"cam": cam, "ms": min_speed, "cls": cls, "lim": min(limit, 5000),
                             **_range(frm, to)}).fetchall()


@app.get("/api/cameras/{cam}/speed-hist", dependencies=auth)
def speed_hist(cam: str, bin_kmh: float = 5.0, frm: str | None = Query(None, alias="from"),
               to: str | None = None):
    q = f"""SELECT cls, median_kmh FROM vehicles WHERE camera_id=%(cam)s AND median_kmh IS NOT NULL
              AND cls <> 'person' AND {TIME_FILTER.format(col='end_ts')}"""
    with store.connect() as c:
        rows = c.execute(q, {"cam": cam, **_range(frm, to)}).fetchall()
    if not rows:
        return {"bins": [], "series": {}, "p85": None, "n": 0}
    v = np.array([r["median_kmh"] for r in rows])
    top = max(bin_kmh, float(np.ceil(v.max() / bin_kmh) * bin_kmh))
    edges = np.arange(0, top + bin_kmh, bin_kmh)
    series = {}
    for cls in sorted({r["cls"] for r in rows}):
        vc = np.array([r["median_kmh"] for r in rows if r["cls"] == cls])
        series[cls] = np.histogram(vc, edges)[0].tolist()
    return {"bins": [f"{a:.0f}-{b:.0f}" for a, b in zip(edges[:-1], edges[1:])], "series": series,
            "p85": float(np.percentile(v, 85)), "mean": float(v.mean()), "n": len(v)}


def _od(cam, frm, to):
    q = f"""SELECT origin_zone, dest_zone, cls, count(*)::int AS n FROM vehicles
            WHERE camera_id=%(cam)s AND origin_zone IS NOT NULL AND dest_zone IS NOT NULL
              AND origin_zone <> dest_zone AND cls <> 'person' AND {TIME_FILTER.format(col='end_ts')}
            GROUP BY 1,2,3 ORDER BY 1,2,3"""
    with store.connect() as c:
        return c.execute(q, {"cam": cam, **_range(frm, to)}).fetchall()


@app.get("/api/cameras/{cam}/od", dependencies=auth)
def od(cam: str, frm: str | None = Query(None, alias="from"), to: str | None = None):
    return _od(cam, frm, to)


# --------------------------------------------------------------------------- events
@app.get("/api/events", dependencies=auth)
def events(camera: str | None = None, type: str | None = None, frm: str | None = Query(None, alias="from"),
           to: str | None = None, open_only: bool = False, limit: int = 500):
    q = f"""SELECT id, ts, camera_id, type, track_id, severity, payload, acknowledged FROM events
            WHERE (%(cam)s::text IS NULL OR camera_id = %(cam)s) AND (%(t)s::text IS NULL OR type = %(t)s)
              AND (NOT %(open)s OR NOT acknowledged) AND {TIME_FILTER.format(col='ts')}
            ORDER BY ts DESC LIMIT %(lim)s"""
    with store.connect() as c:
        return c.execute(q, {"cam": camera, "t": type, "open": open_only, "lim": min(limit, 5000),
                             **_range(frm, to)}).fetchall()


@app.post("/api/events/{event_id}/ack", dependencies=auth)
def ack(event_id: int, value: bool = True):
    with store.connect() as c:
        n = c.execute("UPDATE events SET acknowledged=%s WHERE id=%s", (value, event_id)).rowcount
    if not n:
        raise HTTPException(404, "event not found")
    return {"id": event_id, "acknowledged": value}


# --------------------------------------------------------------------------- export
@app.get("/api/export/{cam}.csv", dependencies=auth)
def export_csv(cam: str, kind: str = "crossings", frm: str | None = Query(None, alias="from"),
               to: str | None = None):
    col = EXPORTS.get(kind)
    if col is None:
        raise HTTPException(400, f"kind must be one of {list(EXPORTS)}")
    _cam_or_404(cam)
    with store.connect() as c:
        rows = c.execute(f"SELECT * FROM {kind} WHERE camera_id=%(cam)s AND "
                         f"{TIME_FILTER.format(col=col)} ORDER BY {col}",
                         {"cam": cam, **_range(frm, to)}).fetchall()
    buf = io.StringIO()
    if rows:
        w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else
                            v.isoformat() if isinstance(v, datetime) else v) for k, v in r.items()})
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{cam}_{kind}.csv"'})


# --------------------------------------------------------------------------- metrics
@app.get("/metrics")
async def metrics():
    lines = ["# HELP traffic_jobs Jobs by state", "# TYPE traffic_jobs gauge"]
    states: dict[str, int] = {}
    for j in jobs.jobs.values():
        states[j.state] = states.get(j.state, 0) + 1
    for s in ("queued", "running", "done", "failed", "stopped"):
        lines.append(f'traffic_jobs{{state="{s}"}} {states.get(s, 0)}')
    lines += ["# HELP traffic_runs_total Finished processing runs", "# TYPE traffic_runs_total counter"]
    for s, n in jobs.runs_total.items():
        lines.append(f'traffic_runs_total{{state="{s}"}} {n}')
    lines += ["# HELP traffic_frames_processed_total Frames processed by finished runs",
              "# TYPE traffic_frames_processed_total counter",
              f"traffic_frames_processed_total {jobs.processed_frames_total}",
              "# HELP traffic_job_fps Processing FPS of running jobs", "# TYPE traffic_job_fps gauge"]
    for j in jobs.active():
        p = await _progress(j.camera_id)
        if p:
            lines.append(f'traffic_job_fps{{camera="{j.camera_id}"}} {p.get("fps", 0)}')
    return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")


# --------------------------------------------------------------------------- dashboard (built SPA)
DIST = ROOT / "web" / "dist"


@app.get("/{full_path:path}", include_in_schema=False)
def spa(full_path: str):
    if full_path.startswith(("api/", "ws/")):
        raise HTTPException(404)
    f = (DIST / full_path).resolve()
    if full_path and f.is_file() and DIST.resolve() in f.parents:
        return FileResponse(f)
    index = DIST / "index.html"
    if index.exists():
        return FileResponse(index, headers={"Cache-Control": "no-cache"})
    return JSONResponse({"message": "dashboard not built: cd web && npm install && npm run build"}, 404)
