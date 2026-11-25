"""Live ingest: one supervised FFmpeg per camera, live URL -> HLS segments on disk.

    ./run.sh -m services.ingest --camera-id <cam>                  (what the job runner starts)
    ./run.sh -m services.ingest --url rtsp://... --out media/live/x (stand-alone, for testing)

Layout (one SESSION per Start ... Stop; one RUN per connection inside it):

    media/live/<cam>/current.json              {"session": "<sid>"}
    media/live/<cam>/status.json               state, last error, counters (for the API)
    media/live/<cam>/<sid>/session.json        fps, segment_s, runs[{n, dir, offset_s, wall_start, ...}], ended
    media/live/<cam>/<sid>/run_000/index.m3u8  EVENT playlist (+ seg_000000.ts ...)

The AI worker (core.source.SegmentSource) and the browser read the SAME segments, so overlay
boxes match the video frame for frame. Session time of a frame = run.offset_s + (pts - first
pts of the run); `offset_s` is the run's wall-clock start relative to run 0, so outages keep
their real length and session time never goes backwards.

Supervision (the reference app_v3_opt.py had none: its F2):
  * the source drops / FFmpeg exits      -> a new run after 1, 2, 4, 5, 5 ... s (never gives up)
  * no new segment for `stall_s`          -> FFmpeg is killed and reconnected (a hung read)
  * first segment not within `open_s`     -> same (readiness is observed, never a blind sleep)
  * disk above DISK_CRITICAL_PCT          -> recording pauses, state 'disk_full'
  * SIGTERM (Stop)                        -> FFmpeg gets SIGINT (writes #EXT-X-ENDLIST), the
                                             session is marked ended
A restarted ingest continues the current session if it was not ended (the worker keeps going).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from core.streams import ingest_command, mask_url, probe_stream, sane_fps

log = logging.getLogger("ingest")
ROOT = Path(__file__).resolve().parents[1]
LIVE_ROOT = ROOT / "media" / "live"


def _atomic_json(path: Path, obj: dict):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


_SEG_RE = re.compile(r"^seg_\d{6}\.ts$")


def parse_playlist(path: Path) -> dict:
    """{'segments': [(name, duration_s, program_date_time|None)], 'ended': bool} of one run."""
    segs, ended, dur, pdt = [], False, None, None
    try:
        text = Path(path).read_text()
    except OSError:
        return {"segments": [], "ended": False}
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#EXTINF:"):
            dur = float(line[8:].split(",", 1)[0])
        elif line.startswith("#EXT-X-PROGRAM-DATE-TIME:"):
            pdt = line.split(":", 1)[1]
        elif line == "#EXT-X-ENDLIST":
            ended = True
        elif line and not line.startswith("#") and _SEG_RE.match(line):
            segs.append((line, dur or 0.0, pdt))
            dur = pdt = None
    return {"segments": segs, "ended": ended}


def parse_pdt(s: str | None) -> float | None:
    """EXT-X-PROGRAM-DATE-TIME ('2026-11-20T15:40:12.824+0530') -> unix time."""
    if not s:
        return None
    s = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", s.strip())
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def disk_pct(path: Path) -> float:
    u = shutil.disk_usage(path)
    return 100.0 * u.used / u.total


class Ingest:
    def __init__(self, cam_id: str, url: str, root: Path | None = None, *, transport: str = "tcp",
                 mode: str = "auto", fps: float | None = None, segment_s: float = 2.0,
                 open_s: float = 30.0, stall_s: float | None = None, backoff_max_s: float = 5.0,
                 disk_critical_pct: float | None = None, trusted: bool = False):
        """`trusted`: the URL is ours (push cameras read our own MediaMTX on localhost), so
        the user-URL checks (no localhost sources) do not apply."""
        self.cam, self.url = cam_id, url
        self.base = Path(root) if root else LIVE_ROOT / cam_id
        self.transport, self.mode, self.fps_cfg = transport, mode, fps
        self.segment_s, self.open_s = segment_s, open_s
        self.stall_s = stall_s or max(3 * segment_s, 10.0)
        self.backoff_max = backoff_max_s
        self.disk_crit = disk_critical_pct if disk_critical_pct is not None else \
            float(os.getenv("DISK_CRITICAL_PCT", "95"))
        self.trusted = trusted
        self.stop_ev = threading.Event()
        self.proc: subprocess.Popen | None = None
        self.session: dict | None = None
        self.sdir: Path | None = None
        self.status = {"camera_id": cam_id, "state": "starting", "since": time.time(),
                       "url": mask_url(url), "last_error": None, "reconnects": 0}

    # ---- status / session files
    def _set_state(self, state: str, error: str | None = None):
        if state != self.status["state"]:
            self.status["since"] = time.time()
            log.info("state: %s%s", state, f" ({error})" if error else "")
        self.status["state"] = state
        if error is not None:
            self.status["last_error"] = mask_url(error)[:300]
        self._write_status()

    def _write_status(self):
        self.base.mkdir(parents=True, exist_ok=True)
        st = dict(self.status, updated=time.time(),
                  session=self.session["session"] if self.session else None,
                  runs=len(self.session["runs"]) if self.session else 0)
        _atomic_json(self.base / "status.json", st)

    def _save_session(self):
        _atomic_json(self.sdir / "session.json", self.session)

    def _open_session(self, fps: float):
        """Continue the current session if it was not ended (ingest restart), else a new one."""
        self.base.mkdir(parents=True, exist_ok=True)
        cur = read_json(self.base / "current.json")
        if cur:
            s = read_json(self.base / cur["session"] / "session.json")
            if s and not s.get("ended"):
                self.session, self.sdir = s, self.base / s["session"]
                log.info("continuing session %s (%d runs)", s["session"], len(s["runs"]))
                return
        sid = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        self.sdir = self.base / sid
        self.sdir.mkdir(parents=True, exist_ok=True)
        self.session = {"session": sid, "camera_id": self.cam, "created": time.time(),
                        "fps": fps, "segment_s": self.segment_s, "mode": self.mode,
                        "url": mask_url(self.url), "runs": [], "ended": False}
        self._save_session()
        _atomic_json(self.base / "current.json", {"session": sid})
        log.info("new session %s at %.3f fps", sid, fps)

    # ---- main loop
    def run(self):
        fps = self.fps_cfg
        backoff = 1.0
        while not self.stop_ev.is_set() and fps is None:          # need a frame rate first
            self._set_state("connecting")
            try:
                info = probe_stream(self.url, self.transport, trusted=self.trusted)
                fps = sane_fps(info.get("fps")) or 25.0
                if info.get("fps_bogus"):
                    log.warning("stream reports %s fps (DJI-style); normalising to %g",
                                info.get("fps_reported"), fps)
                if self.mode == "copy" and info.get("codec") != "h264":
                    log.warning("codec %s cannot be copied for the browser; re-encoding", info.get("codec"))
                    self.mode = "auto"
            except Exception as exc:
                self._set_state("waiting", str(exc))
                self.stop_ev.wait(backoff)
                backoff = min(backoff * 2, self.backoff_max)
        if fps is None:
            self._finish()
            return
        self._open_session(fps)
        backoff = 1.0
        while not self.stop_ev.is_set():
            if disk_pct(self.base) >= self.disk_crit:
                self._set_state("disk_full", f"disk above {self.disk_crit:.0f} %: recording paused")
                self.stop_ev.wait(30)
                continue
            t0 = time.monotonic()
            produced = self._one_run(fps)
            if self.stop_ev.is_set():
                break
            self.status["reconnects"] += 1
            if time.monotonic() - t0 > 30:
                backoff = 1.0                     # it ran for a while: reconnect quickly
            self._set_state("reconnecting" if produced else "waiting")
            self.stop_ev.wait(backoff)
            backoff = min(backoff * 2, self.backoff_max)
        self._finish()

    def _finish(self):
        if self.session:
            self.session["ended"] = True
            self.session["ended_at"] = time.time()
            self._save_session()
        self._set_state("stopped")

    def _one_run(self, fps: float) -> bool:
        """One FFmpeg connection. Returns True if it produced at least one segment."""
        runs = self.session["runs"]
        n = (runs[-1]["n"] + 1) if runs else 0
        rdir = self.sdir / f"run_{n:03d}"
        rdir.mkdir(parents=True, exist_ok=True)
        cmd = ingest_command(self.url, str(rdir), transport=self.transport, mode=self.mode,
                             fps=fps, segment_s=self.segment_s)
        log.info("run %d: %s", n, " ".join(mask_url(c) for c in cmd))
        self._set_state("connecting")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.PIPE)
        last_lines: list[str] = []
        pump = threading.Thread(target=self._pump, args=(self.proc, last_lines), daemon=True)
        pump.start()
        started, last_new, seen, run_rec = time.monotonic(), time.monotonic(), 0, None
        playlist = rdir / "index.m3u8"
        while self.proc.poll() is None:
            if self.stop_ev.wait(0.25):
                self._stop_ffmpeg()
                break
            pl = parse_playlist(playlist)
            k = len(pl["segments"])
            now = time.monotonic()
            if k > seen:
                if run_rec is None:              # first segment: the run is real
                    run_rec = self._register_run(n, rdir, pl["segments"][0][2])
                    self._set_state("live")
                seen, last_new = k, now
                run_rec["segments"] = k
                run_rec["duration_s"] = round(sum(d for _, d, _ in pl["segments"]), 3)
                self._save_session()
                self._write_status()
            limit = self.open_s if run_rec is None else self.stall_s
            if now - last_new > limit:
                why = "no video within %.0f s" % limit if run_rec is None else \
                    "stream stalled: no new segment for %.0f s" % limit
                log.warning(why)
                self.status["last_error"] = why
                self._stop_ffmpeg()
                break
        rc = self.proc.wait()
        pump.join(timeout=2)
        tail = "; ".join(last_lines[-3:])
        if run_rec is not None:
            pl = parse_playlist(playlist)
            run_rec["segments"] = len(pl["segments"])
            run_rec["duration_s"] = round(sum(d for _, d, _ in pl["segments"]), 3)
            run_rec["ended"] = True
            run_rec["exit_code"] = rc
            self._save_session()
        else:
            shutil.rmtree(rdir, ignore_errors=True)
        if not self.stop_ev.is_set():
            self.status["last_error"] = mask_url(tail or f"ffmpeg exit {rc}")[:300]
            log.warning("run %d ended (exit %s): %s", n, rc, mask_url(tail))
        return run_rec is not None

    def _register_run(self, n: int, rdir: Path, pdt: str | None) -> dict:
        """Session offset of a new run = its wall-clock start relative to run 0, and never
        before the end of the previous run (session time must not go backwards)."""
        runs = self.session["runs"]
        wall = parse_pdt(pdt) or time.time()
        if runs:
            first = runs[0]["wall_start"]
            prev = runs[-1]
            min_off = prev["offset_s"] + prev.get("duration_s", 0.0) + 1.0 / self.session["fps"]
            offset = max(wall - first, min_off)
        else:
            offset = 0.0
        rec = {"n": n, "dir": rdir.name, "wall_start": wall, "offset_s": round(offset, 3),
               "segments": 0, "duration_s": 0.0, "ended": False}
        runs.append(rec)
        self._save_session()
        log.info("run %d live at session time %.2f s", n, rec["offset_s"])
        return rec

    def _pump(self, proc: subprocess.Popen, last: list[str]):
        for raw in iter(proc.stderr.readline, b""):
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            line = mask_url(line)
            last.append(line)
            del last[:-20]
            if not line.startswith("frame="):
                log.info("ffmpeg: %s", line[:300])

    def _stop_ffmpeg(self):
        p = self.proc
        if p is None or p.poll() is not None:
            return
        try:
            p.send_signal(signal.SIGINT)         # FFmpeg closes the playlist (#EXT-X-ENDLIST)
            p.wait(timeout=8)
        except subprocess.TimeoutExpired:
            p.kill()
        except OSError:
            pass

    def stop(self):
        self.stop_ev.set()


def camera_ingest(cam_id: str) -> Ingest:
    """Build the ingest of a camera from its stored configuration."""
    from services.store import load_camera_cfg
    from services import secretbox
    cfg = load_camera_cfg(cam_id)
    st = cfg.source.stream
    if st is None:
        raise ValueError(f"camera {cam_id} is not a live stream")
    if st.mode == "push":
        return Ingest(cam_id, push_read_url(cam_id), transport="tcp", mode=st.transcode, fps=st.fps,
                      segment_s=st.segment_s, trusted=True)
    url = secretbox.decrypt(st.url_enc) if st.url_enc else cfg.source.uri
    return Ingest(cam_id, url, transport=st.transport, mode=st.transcode, fps=st.fps,
                  segment_s=st.segment_s)


def single_instance(lock_path: Path, what: str):
    """Hold an exclusive lock for the life of this process: a second ingest / worker for the
    same camera (e.g. an orphan of a crashed API plus a new one) must not run."""
    import fcntl
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    f = open(lock_path, "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.seek(0)
        raise SystemExit(f"another {what} is already running for this camera (pid {f.read().strip() or '?'})")
    f.seek(0)
    f.truncate()
    f.write(str(os.getpid()))
    f.flush()
    return f                      # keep a reference: the lock lives as long as the file object


def push_path(cam_id: str) -> str:
    return f"cam_{cam_id}"


def push_read_url(cam_id: str) -> str:
    port = os.getenv("MEDIAMTX_RTSP_PORT", "18554")
    return f"rtsp://127.0.0.1:{port}/{push_path(cam_id)}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera-id")
    ap.add_argument("--url", help="stand-alone: stream URL")
    ap.add_argument("--out", help="stand-alone: output directory")
    ap.add_argument("--mode", default="auto", choices=["auto", "copy", "x264", "nvenc"])
    ap.add_argument("--fps", type=float)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from services.store import load_env
    load_env()
    if a.camera_id:
        ing = camera_ingest(a.camera_id)
    elif a.url and a.out:
        ing = Ingest(Path(a.out).name, a.url, Path(a.out), mode=a.mode, fps=a.fps)
    else:
        ap.error("give --camera-id, or --url and --out")
    _lock = single_instance(ing.base / "ingest.lock", "ingest")  # noqa: F841
    signal.signal(signal.SIGTERM, lambda *_: ing.stop())
    signal.signal(signal.SIGINT, lambda *_: ing.stop())
    ing.run()


if __name__ == "__main__":
    main()
