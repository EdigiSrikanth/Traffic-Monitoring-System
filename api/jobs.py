"""Job runner (the file-based part of the Phase 5 supervisor).

Each processing run is a separate worker process (`services.worker --camera-id`),
so a crash or CUDA error never takes the API down. A GPU slot limit queues extra
runs. VFR uploads get a 'prepare' job (transcode to constant frame rate) first.

Supervision:
  * logs: the worker's output is copied to out/logs/<cam>_<kind>.log by a reader thread,
    size-capped and rotated (<name>.log.1, .2); the file is always closed.
  * hangs: a running worker whose heartbeat file (out/logs/<cam>.hb) is older than
    `hb_stale_s` (after `hb_grace_s` for model loading) is killed: a hang never ends alone.
  * restarts (live sources only): a worker that exits without a user Stop is started again
    after 1, 2, 4 ... 60 s; more than `max_restarts` within 10 min marks it failed. A
    restart never passes --replace (that would delete the camera's stored data).
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import signal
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
    restart: bool = False           # live source: start again after an unexpected exit
    restarts: list = field(default_factory=list)    # times of automatic restarts
    not_before: float = 0.0         # queued restart waits for its backoff
    user_stopped: bool = False
    log_thread: threading.Thread | None = None

    @property
    def key(self) -> str:
        """The AI/prepare job of a camera is keyed by the camera id; its live ingest runs
        next to it under '<cam>:ingest'."""
        return f"{self.camera_id}:ingest" if self.kind == "ingest" else self.camera_id

    def info(self) -> dict:
        return {"camera_id": self.camera_id, "kind": self.kind, "state": self.state,
                "started": self.started, "ended": self.ended, "error": self.error,
                "restarts": len(self.restarts),
                "log": str(self.log_path) if self.log_path else None}


LOG_MAX_BYTES = 20 * 2**20
LOG_BACKUPS = 2


def _pump_log(stream, path: Path, max_bytes: int = LOG_MAX_BYTES, backups: int = LOG_BACKUPS):
    """Copy a worker's output to `path`, rotating at `max_bytes`; always closes the file."""
    f = open(path, "ab")
    try:
        for line in iter(stream.readline, b""):
            if f.tell() + len(line) > max_bytes:
                f.close()
                for i in range(backups, 0, -1):
                    src = path.with_name(path.name + (f".{i - 1}" if i > 1 else ""))
                    if src.exists():
                        os.replace(src, path.with_name(f"{path.name}.{i}"))
                f = open(path, "ab")
            f.write(line)
            f.flush()
    finally:
        f.close()
        stream.close()


class JobManager:
    def __init__(self, max_parallel: int = 1, hb_grace_s: float = 180.0, hb_stale_s: float = 60.0,
                 max_restarts: int = 5, restart_window_s: float = 600.0):
        self.max_parallel = max_parallel
        self.hb_grace_s, self.hb_stale_s = hb_grace_s, hb_stale_s
        self.max_restarts, self.restart_window_s = max_restarts, restart_window_s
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
    def submit_process(self, cam_id: str, start_s: float | None = None, end_s: float | None = None,
                       restart: bool = False, replace: bool = True) -> Job:
        """`restart`: live source, start again after an unexpected exit. `replace`: delete the
        camera's previous rows first (a fresh run of a file; never for a live resume)."""
        args = [sys.executable, "-m", "services.worker", "--camera-id", cam_id, "--sink", "db"]
        if replace:
            args.append("--replace")
        if start_s is not None:
            args += ["--start", str(start_s)]
        if end_s is not None:
            args += ["--end", str(end_s)]
        return self._submit(Job(cam_id, "process", args, restart=restart))

    def submit_prepare(self, cam_id: str, cmd: list[str], on_done) -> Job:
        return self._submit(Job(cam_id, "prepare", cmd, on_done=on_done))

    def submit_ingest(self, cam_id: str, args: list[str] | None = None) -> Job:
        """Live ingest (services.ingest): records the stream into HLS segments. It handles
        reconnects itself; the job runner only restarts it if it crashes. No GPU slot."""
        args = args or [sys.executable, "-m", "services.ingest", "--camera-id", cam_id]
        return self._submit(Job(cam_id, "ingest", args, restart=True))

    def stop(self, cam_id: str) -> bool:
        """Stop everything of a camera: its ingest (ends the session cleanly) and its worker."""
        stopped = False
        with self.lock:
            for key in (f"{cam_id}:ingest", cam_id):
                job = self.jobs.get(key)
                if job is None:
                    continue
                job.user_stopped = True
                if job.state == "queued":
                    if job in self.queue:
                        self.queue.remove(job)
                    job.state = "stopped"
                    if job.kind != "ingest":
                        store.set_status(cam_id, "stopped")
                    stopped = True
                elif job.state == "running" and job.proc:
                    job.proc.terminate()        # worker flushes / ingest ends the session
                    stopped = True
        return stopped

    def get(self, cam_id: str, kind: str = "process") -> Job | None:
        return self.jobs.get(f"{cam_id}:ingest" if kind == "ingest" else cam_id)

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
            cur = self.jobs.get(job.key)
            if cur and cur.state in ("queued", "running"):
                raise RuntimeError(f"camera {job.camera_id} already has a {cur.state} {cur.kind} job")
            self.jobs[job.key] = job
            self.queue.append(job)
        if job.kind != "ingest":
            store.set_status(job.camera_id, "queued" if job.kind == "process" else "preparing")
        return job

    def _running(self) -> int:
        """GPU slots in use: ingest jobs are FFmpeg only and do not count."""
        return sum(1 for j in self.jobs.values() if j.state == "running" and j.kind != "ingest")

    def _launch(self, job: Job):
        job.log_path = self.log_dir / f"{job.camera_id}_{job.kind}.log"
        env = {**os.environ,
               "PYTHONPATH": f"{ROOT}:{ROOT / '.pydeps'}" + (f":{os.environ['PYTHONPATH']}"
                                                            if os.environ.get("PYTHONPATH") else "")}
        if not job.restarts:                    # a fresh run starts a fresh log; restarts append
            job.log_path.write_bytes(b"")
        else:
            with open(job.log_path, "ab") as f:
                f.write(f"\n--- automatic restart #{len(job.restarts)} ---\n".encode())
        hb = self._hb_path(job.camera_id)
        if job.kind == "process" and hb.exists():
            hb.unlink()
        job.proc = subprocess.Popen(job.args, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT)
        job.log_thread = threading.Thread(target=_pump_log, args=(job.proc.stdout, job.log_path),
                                          daemon=True, name=f"log-{job.camera_id}")
        job.log_thread.start()
        job.state, job.started = "running", time.time()
        if job.kind != "ingest":
            store.set_status(job.camera_id, "running" if job.kind == "process" else "preparing")
        log.info("started %s job for %s (pid %d)", job.kind, job.camera_id, job.proc.pid)

    def _hb_path(self, cam_id: str) -> Path:
        return self.log_dir / f"{cam_id}.hb"

    def _check_heartbeat(self, job: Job):
        """Kill a worker whose heartbeat went stale (it will not recover by itself)."""
        if job.kind != "process" or not job.proc or not job.started:
            return
        now = time.time()
        if now - job.started < self.hb_grace_s:
            return
        hb = self._hb_path(job.camera_id)
        age = now - hb.stat().st_mtime if hb.exists() else now - job.started
        if age > self.hb_stale_s:
            log.error("worker for %s: no heartbeat for %.0f s; killing it", job.camera_id, age)
            job.error = f"no heartbeat for {age:.0f} s (hung); killed"
            try:
                job.proc.send_signal(signal.SIGKILL)
            except OSError:
                pass

    def _maybe_restart(self, job: Job) -> bool:
        """Live sources: queue the same job again with backoff, unless the user stopped it or
        it keeps failing. Returns True if a restart was scheduled."""
        if job.kind not in ("process", "ingest") or not job.restart or job.user_stopped or self._stop:
            return False
        if job.state != "failed":     # done / stopped are intentional ends (e.g. the session
            return False              # ended): restarting would process it all over again
        now = time.time()
        recent = [t for t in job.restarts if now - t < self.restart_window_s]
        if len(recent) >= self.max_restarts:
            job.error = (job.error or "") + f" (gave up after {len(recent)} restarts in " \
                f"{self.restart_window_s / 60:.0f} min)"
            return False
        delay = min(60.0, 2.0 ** len(recent))
        args = [a for a in job.args if a != "--replace"]
        nxt = Job(job.camera_id, job.kind, args, restart=True, restarts=recent + [now],
                  not_before=now + delay)
        self.jobs[nxt.key] = nxt
        self.queue.append(nxt)
        if job.kind != "ingest":
            store.set_status(job.camera_id, "restarting")
        log.warning("worker for %s exited (%s); restarting in %.0f s (#%d)",
                    job.camera_id, job.error or job.state, delay, len(nxt.restarts))
        return True

    def _finish(self, job: Job, rc: int):
        job.ended = time.time()
        if job.log_thread is not None:
            job.log_thread.join(timeout=5)       # the log file is complete and closed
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
        if job.kind == "ingest":
            # the camera status follows its AI worker; the ingest state is in status.json
            job.state = "stopped" if (job.user_stopped or rc in (0, -2, -15, 130, 143)) else "failed"
            if job.state == "failed":
                job.error = _tail(job.log_path)
            log.info("ingest job for %s ended: %s", job.camera_id, job.state)
            self._maybe_restart(job)
            return
        summary_path = ROOT / "out" / job.camera_id / "summary.json"
        # only this run's summary counts (a killed worker leaves the previous one behind)
        fresh = summary_path.exists() and summary_path.stat().st_mtime >= (job.started or 0) - 1
        summary = json.loads(summary_path.read_text()) if fresh else None
        if rc == 0 and summary:
            job.state = summary.get("state", "done")
        elif rc in (-15, 143) or (summary and summary.get("state") == "stopped"):
            job.state = "stopped"
        else:
            job.state = "failed"
            tail = _tail(job.log_path)
            job.error = "\n".join(x for x in (job.error, tail) if x) or None
        if job.user_stopped and job.state != "failed":
            job.state = "stopped"
        if summary:
            self.processed_frames_total += int(summary.get("frames") or 0)
            if job.error:
                summary["error"] = job.error
        self.runs_total[job.state] = self.runs_total.get(job.state, 0) + 1
        log.info("%s job for %s ended: %s", job.kind, job.camera_id, job.state)
        if self._maybe_restart(job):
            return
        store.set_status(job.camera_id, job.state,
                         summary or {"state": job.state, "error": job.error})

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
                    elif job.state == "running":
                        try:
                            self._check_heartbeat(job)
                        except Exception as exc:
                            log.warning("heartbeat check failed: %s", exc)
                now = time.time()
                for job in list(self.queue):
                    if self._running() >= self.max_parallel:
                        break
                    if job.not_before > now:         # restart backoff not over yet
                        continue
                    self.queue.remove(job)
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
