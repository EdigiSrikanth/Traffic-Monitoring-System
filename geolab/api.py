"""Accuracy lab API (/api/geolab): upload a raw DJI video, get old-vs-new placement of every
vehicle on the map. Self-contained: own folder (out/geolab), own one-at-a-time runner, nothing in
the database; the main app only mounts this router (with its API-key check) and starts the runner.

    POST   /api/geolab/jobs                    multipart: file, name?, takeoff_height_m?, start_s?, end_s?
    GET    /api/geolab/jobs                    all jobs (newest first)
    GET    /api/geolab/jobs/{id}               one job (state, stage, progress, summary)
    GET    /api/geolab/jobs/{id}/result        dots (old / new), heights, roads, route  (result.json)
    GET    /api/geolab/jobs/{id}/telemetry     merged telemetry + subtitle-vs-binary comparison
    GET    /api/geolab/jobs/{id}/video/{kind}  kind = proxy (720p original) | render (side by side)
    DELETE /api/geolab/jobs/{id}
"""
from __future__ import annotations

import json
import logging
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

log = logging.getLogger("geolab")
ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "out" / "geolab"
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".m4v"}
router = APIRouter(prefix="/api/geolab", tags=["accuracy lab"])
_ID = re.compile(r"^[a-z0-9_-]{6,80}$")


def _dir(job_id: str) -> Path:
    if not _ID.match(job_id):
        raise HTTPException(404, "no such job")
    d = BASE / job_id
    if not (d / "job.json").exists():
        raise HTTPException(404, "no such job")
    return d


def _read(d: Path) -> dict:
    try:
        return json.loads((d / "job.json").read_text())
    except (OSError, ValueError):
        return {"id": d.name, "state": "failed", "error": "unreadable job file"}


def _write(d: Path, j: dict) -> None:
    tmp = d / "job.tmp"
    tmp.write_text(json.dumps(j, indent=1))
    os.replace(tmp, d / "job.json")


def _alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


# ------------------------------------------------------------------ runner (one job at a time)
class Runner:
    def __init__(self):
        self.wake = threading.Event()
        self.thread: threading.Thread | None = None

    def start(self):
        if os.getenv("GEOLAB_RUNNER", "1") == "0" or (self.thread and self.thread.is_alive()):
            return
        BASE.mkdir(parents=True, exist_ok=True)
        self.thread = threading.Thread(target=self._loop, name="geolab-runner", daemon=True)
        self.thread.start()

    def _next(self) -> Path | None:
        jobs = []
        for d in BASE.iterdir() if BASE.exists() else []:
            if (d / "job.json").exists():
                j = _read(d)
                if j.get("state") == "running" and _alive(j.get("pid")):
                    return d                                   # still running (e.g. after an API restart): wait for it
                if j.get("state") == "running":
                    j.update(state="failed", error="interrupted (the server restarted while it ran)")
                    _write(d, j)
                elif j.get("state") == "queued":
                    jobs.append((j.get("created", ""), d))
        return min(jobs)[1] if jobs else None

    def _loop(self):
        while True:
            try:
                d = self._next()
                if d is None:
                    self.wake.wait(30)
                    self.wake.clear()
                    continue
                j = _read(d)
                if j.get("state") == "queued":
                    env = {**os.environ, "PYTHONPATH": f"{ROOT}{os.pathsep}{ROOT / '.pydeps'}"}
                    with open(d / "process.log", "ab") as lf:
                        p = subprocess.Popen([sys.executable, "-m", "geolab.run", str(d)], cwd=ROOT, env=env,
                                             stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
                    j.update(state="running", pid=p.pid)
                    _write(d, j)
                    p.wait()
                else:                                          # someone else's process: poll it
                    while _alive(j.get("pid")) and _read(d).get("state") == "running":
                        time.sleep(5)
                j = _read(d)
                if j.get("state") == "running":                # the process died without a word
                    j.update(state="failed", error="the processing stopped unexpectedly (see log.txt)")
                    _write(d, j)
            except Exception as exc:                           # never let the runner die
                log.warning("accuracy lab runner: %s", exc)
                time.sleep(10)


runner = Runner()


# ------------------------------------------------------------------ endpoints
def _num(v: str | None, lo: float, hi: float, what: str) -> float | None:
    if v is None or str(v).strip() == "":
        return None
    try:
        x = float(v)
    except ValueError:
        raise HTTPException(422, f"{what} must be a number")
    if not lo <= x <= hi:
        raise HTTPException(422, f"{what} must be between {lo:g} and {hi:g}")
    return x


@router.post("/jobs")
async def create_job(file: UploadFile = File(...), name: str = Form(""), takeoff_height_m: str = Form(""),
                     start_s: str = Form(""), end_s: str = Form("")):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in VIDEO_EXT:
        raise HTTPException(400, f"unsupported file type {ext or '?'}")
    params = {"takeoff_height_m": _num(takeoff_height_m, -50, 500, "take-off height"),
              "start_s": _num(start_s, 0, 86400, "start"), "end_s": _num(end_s, 0, 86400, "end")}
    if params["start_s"] is not None and params["end_s"] is not None and params["end_s"] <= params["start_s"]:
        raise HTTPException(422, "end must be after start")
    stem = re.sub(r"[^a-z0-9]+", "_", (Path(file.filename or "video").stem).lower()).strip("_")[:40] or "video"
    job_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{stem}_{secrets.token_hex(2)}"
    d = BASE / job_id
    d.mkdir(parents=True)
    try:
        with open(d / f"source{ext}", "wb") as f:
            while chunk := await file.read(8 * 1024 * 1024):
                f.write(chunk)
    except Exception:
        shutil.rmtree(d, ignore_errors=True)
        raise
    j = {"id": job_id, "name": name.strip() or Path(file.filename or "video").stem, "source": f"source{ext}",
         "params": params, "state": "queued", "stage": "waiting", "progress": 0.0,
         "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "size_mb": round((d / f"source{ext}").stat().st_size / 1e6, 1)}
    _write(d, j)
    runner.start()
    runner.wake.set()
    return j


@router.get("/jobs")
def list_jobs():
    if not BASE.exists():
        return []
    out = [_read(d) for d in BASE.iterdir() if (d / "job.json").exists()]
    return sorted(out, key=lambda j: j.get("created", ""), reverse=True)


@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    return _read(_dir(job_id))


def _json_file(job_id: str, name: str):
    p = _dir(job_id) / name
    if not p.exists():
        raise HTTPException(404, "not ready yet")
    return FileResponse(p, media_type="application/json")


@router.get("/jobs/{job_id}/result")
def get_result(job_id: str):
    return _json_file(job_id, "result.json")


@router.get("/jobs/{job_id}/telemetry")
def get_telemetry(job_id: str):
    return _json_file(job_id, "telemetry.json")


@router.get("/jobs/{job_id}/video/{kind}")
def get_video(job_id: str, kind: str):
    if kind not in ("proxy", "render"):
        raise HTTPException(404, "no such video")
    d = _dir(job_id)
    p = d / f"{kind}.mp4"
    if not p.exists() or (kind == "render" and _read(d).get("state") != "done"):
        raise HTTPException(404, "not ready yet")
    return FileResponse(p, media_type="video/mp4", filename=f"{_read(d).get('name', job_id)}_{kind}.mp4"
                        if kind == "render" else None)


@router.delete("/jobs/{job_id}")
def delete_job(job_id: str):
    d = _dir(job_id)
    j = _read(d)
    if j.get("state") == "running" and _alive(j.get("pid")):
        try:
            os.killpg(int(j["pid"]), 15)
        except (OSError, ValueError):
            pass
    shutil.rmtree(d, ignore_errors=True)
    return {"deleted": job_id}
