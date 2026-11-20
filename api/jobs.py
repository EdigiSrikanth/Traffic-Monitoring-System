"""Job runner (the file-based part of the Phase 5 supervisor).

Each processing run is a separate worker process (`services.worker --camera-id`),
so a crash or CUDA error never takes the API down. A GPU slot limit queues extra
runs. VFR uploads get a 'prepare' job (transcode to constant frame rate) first.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from services import store

log = logging.getLogger("jobs")
ROOT = store.ROOT


@dataclass
class Job:
    camera_id: str
    kind: str                       # "process" | "prepare"
    args: list[str] = field(default_factory=list)
    state: str = "queued"           # queued | running | done | failed | stopped
    proc: subprocess.Popen | None = None
    started: float | None = None
    ended: float | None = None
    log_path: Path | None = None
    on_done: object = None          # callable(job) for prepare jobs
    error: str | None = None

    def info(self) -> dict:
        return {"camera_id": self.camera_id, "kind": self.kind, "state": self.state,
                "started": self.started, "ended": self.ended, "error": self.error,
                "log": str(self.log_path) if self.log_path else None}


class JobManager:
    def __init__(self, max_parallel: int = 1):
        self.max_parallel = max_parallel
        self.jobs: dict[str, Job] = {}          # latest job per camera
        self.queue: deque[Job] = deque()
        self.lock = threading.RLock()
        self.log_dir = ROOT / "out" / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.processed_frames_total = 0
        self.runs_total = {"done": 0, "failed": 0, "stopped": 0}
        self._stop = False
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    # ---- public
    def submit_process(self, cam_id: str, start_s: float | None = None, end_s: float | None = None) -> Job:
        args = [sys.executable, "-m", "services.worker", "--camera-id", cam_id,
                "--sink", "db", "--replace"]
        if start_s is not None:
            args += ["--start", str(start_s)]
        if end_s is not None:
            args += ["--end", str(end_s)]
        return self._submit(Job(cam_id, "process", args))

    def submit_prepare(self, cam_id: str, cmd: list[str], on_done) -> Job:
        return self._submit(Job(cam_id, "prepare", cmd, on_done=on_done))

    def stop(self, cam_id: str) -> bool:
        with self.lock:
            job = self.jobs.get(cam_id)
            if job is None:
                return False
            if job.state == "queued":
                self.queue.remove(job)
                job.state = "stopped"
                store.set_status(cam_id, "stopped")
                return True
            if job.state == "running" and job.proc:
                job.proc.terminate()            # worker flushes on SIGTERM
                return True
        return False

    def get(self, cam_id: str) -> Job | None:
        return self.jobs.get(cam_id)

    def active(self) -> list[Job]:
        with self.lock:
            return [j for j in self.jobs.values() if j.state in ("queued", "running")]

    def shutdown(self):
        self._stop = True
        for j in self.active():
            if j.proc:
                j.proc.terminate()

    # ---- internals
    def _submit(self, job: Job) -> Job:
        with self.lock:
            cur = self.jobs.get(job.camera_id)
            if cur and cur.state in ("queued", "running"):
                raise RuntimeError(f"camera {job.camera_id} already has a {cur.state} job")
            self.jobs[job.camera_id] = job
            self.queue.append(job)
        store.set_status(job.camera_id, "queued" if job.kind == "process" else "preparing")
        return job

    def _running(self) -> int:
        return sum(1 for j in self.jobs.values() if j.state == "running")

    def _launch(self, job: Job):
        job.log_path = self.log_dir / f"{job.camera_id}_{job.kind}.log"
        env = {**os.environ,
               "PYTHONPATH": f"{ROOT}:{ROOT / '.pydeps'}" + (f":{os.environ['PYTHONPATH']}"
                                                            if os.environ.get("PYTHONPATH") else "")}
        logf = open(job.log_path, "w")
        job.proc = subprocess.Popen(job.args, cwd=ROOT, env=env, stdout=logf, stderr=subprocess.STDOUT)
        job.state, job.started = "running", time.time()
        store.set_status(job.camera_id, "running" if job.kind == "process" else "preparing")
        log.info("started %s job for %s (pid %d)", job.kind, job.camera_id, job.proc.pid)

    def _finish(self, job: Job, rc: int):
        job.ended = time.time()
        if job.kind == "prepare":
            job.state = "done" if rc == 0 else "failed"
            if rc != 0:
                job.error = _tail(job.log_path)
            try:
                job.on_done(job)
            except Exception as exc:
                job.state, job.error = "failed", str(exc)
            store.set_status(job.camera_id, "idle" if job.state == "done" else "failed")
            return
        summary_path = ROOT / "out" / job.camera_id / "summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else None
        if rc == 0 and summary:
            job.state = summary.get("state", "done")
        elif rc in (-15, 143) or (summary and summary.get("state") == "stopped"):
            job.state = "stopped"
        else:
            job.state = "failed"
            job.error = _tail(job.log_path)
        if summary:
            self.processed_frames_total += int(summary.get("frames") or 0)
            if job.error:
                summary["error"] = job.error
        self.runs_total[job.state] = self.runs_total.get(job.state, 0) + 1
        store.set_status(job.camera_id, job.state,
                         summary or {"state": job.state, "error": job.error})
        log.info("%s job for %s ended: %s", job.kind, job.camera_id, job.state)

    def _loop(self):
        while not self._stop:
            with self.lock:
                for job in list(self.jobs.values()):
                    if job.state == "running" and job.proc and job.proc.poll() is not None:
                        rc = job.proc.returncode
                        try:
                            self._finish(job, rc)
                        except Exception as exc:
                            log.exception("finishing job failed: %s", exc)
                            job.state = "failed"
                while self.queue and self._running() < self.max_parallel:
                    job = self.queue.popleft()
                    try:
                        self._launch(job)
                    except Exception as exc:
                        job.state, job.error = "failed", str(exc)
                        store.set_status(job.camera_id, "failed")
            time.sleep(0.5)


def _tail(path: Path | None, n: int = 15) -> str | None:
    if not path or not path.exists():
        return None
    lines = path.read_text(errors="replace").splitlines()
    return "\n".join(l for l in lines[-n:] if "Warning" not in l)
