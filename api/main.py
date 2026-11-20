"""Traffic AI API + dashboard host (spec section 15).

    ./run.sh -m uvicorn api.main:app --host 0.0.0.0 --port 8610      (or ./start.sh)

The API never runs inference itself: processing runs as worker subprocesses
(api/jobs.py). History comes from TimescaleDB, live state from Redis.
"""
from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import os
import re
import secrets
import shutil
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
from core.config import AnalyticsCfg, CalibrationCfg, CameraCfg, ModelCfg, SourceCfg
from services import store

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


@asynccontextmanager
async def lifespan(app: FastAPI):
    global jobs, rds
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    store.migrate()
    with store.connect() as c:   # runs interrupted by an API restart are not running any more
        c.execute("UPDATE cameras SET status='interrupted' WHERE status IN ('running','queued','preparing')")
    jobs = JobManager(max_parallel=int(os.getenv("MAX_PARALLEL_JOBS", "1")))
    rds = aioredis.Redis.from_url(os.getenv("REDIS_URL", "redis://127.0.0.1:6392/0"))
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    yield
    jobs.shutdown()
    await rds.aclose()


app = FastAPI(title="Traffic AI", version="1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173").split(","),
                   allow_methods=["*"], allow_headers=["*"])


# --------------------------------------------------------------------------- auth
def require_key(request: Request):
    if API_KEY is None:
        return
    got = request.headers.get("x-api-key") or request.query_params.get("key")
    if not got or not secrets.compare_digest(got, API_KEY):
        raise HTTPException(401, "missing or wrong API key")


auth = [Depends(require_key)]


@app.get("/health")
def health():
    ok_db = True
    try:
        with store.connect() as c:
            c.execute("SELECT 1")
    except Exception:
        ok_db = False
    return {"ok": ok_db, "db": ok_db, "auth": API_KEY is not None}


@app.get("/api/auth/check", dependencies=auth)
def auth_check():
    return {"ok": True}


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

        jobs.submit_prepare(cam_id, media.transcode_cfr_cmd(path, dst, meta["fps"]), done)
    return {"id": cam_id, "meta": meta}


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
            "default_weights": DEFAULT_WEIGHTS, "analytics_defaults": AnalyticsCfg().model_dump()}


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
        if not r.get("meta") or "dji_telemetry" not in r["meta"]:   # older / CLI-created rows
            r["meta"] = await asyncio.to_thread(_fill_meta, r)
        if r["status"] in ("running", "queued", "preparing"):
            r["progress"] = await _progress(r["id"])
        lr = r.get("last_run") or {}
        r["last_run"] = {k: lr.get(k) for k in ("state", "frames", "processing_fps", "vehicles_finalised",
                                               "events", "finished_at", "error", "lines",
                                               "speed_source", "speed_note")} if lr else None
    return rows


@app.get("/api/cameras/{cam}", dependencies=auth)
async def get_camera(cam: str):
    row = _cam_or_404(cam)
    if not row.get("meta") or "dji_telemetry" not in row["meta"]:
        row["meta"] = await asyncio.to_thread(_fill_meta, row)
    row["progress"] = await _progress(cam)
    j = jobs.get(cam)
    row["job"] = j.info() if j else None
    return row


@app.put("/api/cameras/{cam}", dependencies=auth)
def put_camera(cam: str, body: dict):
    row = _cam_or_404(cam)
    if row["status"] in ("running", "queued"):
        raise HTTPException(409, "stop the running job before editing the configuration")
    body = {**body, "id": cam}
    try:
        cfg = CameraCfg.model_validate(body)
    except ValidationError as exc:
        raise HTTPException(422, [{"loc": ".".join(map(str, e["loc"])), "msg": e["msg"]}
                                  for e in exc.errors()])
    store.save_camera(cfg)
    return json.loads(cfg.model_dump_json())


@app.delete("/api/cameras/{cam}", dependencies=auth)
def delete_camera(cam: str):
    row = _cam_or_404(cam)
    jobs.stop(cam)
    store.clear_camera_data(cam)
    with store.connect() as c:
        c.execute("DELETE FROM cameras WHERE id=%s", (cam,))
    shutil.rmtree(ROOT / "out" / cam, ignore_errors=True)
    shutil.rmtree(ROOT / "media" / "snapshots" / cam, ignore_errors=True)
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
    try:
        store.load_camera_cfg(cam)
    except Exception as exc:
        raise HTTPException(422, f"configuration invalid: {exc}")
    try:
        job = jobs.submit_process(cam, b.start_s if b else None, b.end_s if b else None)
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


def _overlay_dir(cam: str) -> Path:
    return ROOT / "out" / cam / "overlay"


@app.get("/api/cameras/{cam}/overlay/index", dependencies=auth)
def overlay_index(cam: str):
    p = _overlay_dir(cam) / "index.json"
    if not p.exists():
        raise HTTPException(404, "no overlay yet: process the video first")
    return Response(p.read_bytes(), media_type="application/json", headers={"Cache-Control": "no-store"})


@app.get("/api/cameras/{cam}/overlay/timeline", dependencies=auth)
def overlay_timeline(cam: str):
    p = _overlay_dir(cam) / "timeline.json"
    if not p.exists():
        raise HTTPException(404, "no overlay yet")
    return Response(p.read_bytes(), media_type="application/json", headers={"Cache-Control": "no-store"})


@app.get("/api/cameras/{cam}/overlay/chunk/{name}", dependencies=auth)
def overlay_chunk(cam: str, name: str):
    if not _CHUNK_RE.match(name):
        raise HTTPException(400, "bad chunk name")
    p = _overlay_dir(cam) / name
    if not p.exists():
        raise HTTPException(404, "chunk not ready")
    # stored gzipped; the browser inflates it (no CPU spent re-compressing on the server)
    return Response(p.read_bytes(), media_type="application/json",
                    headers={"Content-Encoding": "gzip", "Cache-Control": "no-cache"})


@app.get("/api/cameras/{cam}/video", dependencies=auth)
def burned_in_video(cam: str):
    """Offline QA video, only present if the worker ran with --burn-in."""
    p = ROOT / "out" / cam / "annotated.mp4"
    if not p.exists():
        raise HTTPException(404, "no burned-in QA video (run the worker with --burn-in)")
    return FileResponse(p, media_type="video/mp4")


@app.get("/api/cameras/{cam}/source", dependencies=auth)
def source_video(cam: str):
    p = _video_path(_cam_or_404(cam))
    if not p.exists():
        raise HTTPException(404, "source video missing")
    return FileResponse(p, media_type="video/mp4")


@app.get("/api/files", dependencies=auth)
def get_file(path: str):
    p = (ROOT / path).resolve()
    allowed = [(ROOT / "media" / "snapshots").resolve(), (ROOT / "out").resolve()]
    if not any(a in p.parents for a in allowed) or not p.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(p)


@app.websocket("/ws/live/{cam}")
async def ws_live(ws: WebSocket, cam: str):
    if API_KEY is not None:
        k = ws.query_params.get("key")
        if not k or not secrets.compare_digest(k, API_KEY):
            await ws.close(code=4401)
            return
    await ws.accept()
    ps = rds.pubsub()
    await ps.subscribe(f"live:{cam}")
    last_prog = 0.0
    try:
        while True:
            msg = await ps.get_message(ignore_subscribe_messages=True, timeout=1.0)
            if msg and msg["type"] == "message":
                await ws.send_text(json.dumps({"kind": "live", **json.loads(msg["data"])}))
            if time.monotonic() - last_prog >= 1.0:
                last_prog = time.monotonic()
                prog = await _progress(cam)
                row = await asyncio.to_thread(store.get_camera_row, cam)
                await ws.send_text(json.dumps({"kind": "progress", "progress": prog,
                                               "status": row["status"] if row else None}, default=str))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        await ps.unsubscribe(f"live:{cam}")
        await ps.aclose()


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
