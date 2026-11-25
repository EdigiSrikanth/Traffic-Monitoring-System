"""Job supervision with real subprocesses (DB status calls recorded, not sent)."""
import sys
import time
from pathlib import Path

import pytest

from api import jobs as jobs_mod
from api.jobs import Job, JobManager, _pump_log


@pytest.fixture
def statuses(monkeypatch):
    seen = []
    monkeypatch.setattr(jobs_mod.store, "set_status", lambda cam, st, *a, **k: seen.append((cam, st)))
    return seen


@pytest.fixture
def jm(tmp_path, monkeypatch):
    monkeypatch.setattr(JobManager, "__init__", _init_in(tmp_path))
    m = JobManager()
    yield m
    m.shutdown()


def _init_in(tmp_path):
    real = JobManager.__init__

    def init(self, **kw):
        real(self, **{"hb_grace_s": 0.5, "hb_stale_s": 1.0, "max_restarts": 2, **kw})
        self.log_dir = tmp_path
    return init


def wait_for(cond, timeout=15.0):
    t = time.monotonic() + timeout
    while time.monotonic() < t:
        if cond():
            return True
        time.sleep(0.1)
    return False


def py(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def test_pump_log_rotates_and_closes(tmp_path):
    import io
    path = tmp_path / "w.log"
    _pump_log(io.BytesIO(b"x" * 99 + b"\n" * 1 + (b"y" * 99 + b"\n") * 30), path,
              max_bytes=1000, backups=2)
    assert path.exists() and path.stat().st_size <= 1000
    assert (tmp_path / "w.log.1").exists() and (tmp_path / "w.log.2").exists()
    assert not (tmp_path / "w.log.3").exists()


def test_live_job_restarts_with_backoff_without_replace_then_gives_up(jm, statuses):
    job = Job("cam_restart", "process", py("print('boom'); raise SystemExit(3)") + ["--replace"],
              restart=True)
    jm._submit(job)
    assert wait_for(lambda: ("cam_restart", "failed") in statuses, timeout=20)
    restarts = [s for s in statuses if s == ("cam_restart", "restarting")]
    assert len(restarts) == 2                                   # max_restarts=2, then failed
    final = jm.get("cam_restart")
    assert "--replace" not in final.args, "a restart must never delete the camera's data"
    assert "gave up" in (final.error or "")
    assert (jm.log_dir / "cam_restart_process.log").read_text().count("automatic restart") == 2


def test_file_job_is_not_restarted(jm, statuses):
    jm._submit(Job("cam_file", "process", py("raise SystemExit(3)")))
    assert wait_for(lambda: ("cam_file", "failed") in statuses)
    time.sleep(1.5)
    assert ("cam_file", "restarting") not in statuses


def test_user_stop_is_never_restarted(jm, statuses):
    jm._submit(Job("cam_stop", "process", py("import time; time.sleep(30)"), restart=True))
    assert wait_for(lambda: jm.get("cam_stop").state == "running" and jm.get("cam_stop").proc)
    assert jm.stop("cam_stop")
    assert wait_for(lambda: ("cam_stop", "stopped") in statuses)
    time.sleep(1.5)
    assert ("cam_stop", "restarting") not in statuses


def test_hung_worker_without_heartbeat_is_killed(jm, statuses):
    jm._submit(Job("cam_hang", "process", py("import time; time.sleep(60)")))
    assert wait_for(lambda: ("cam_hang", "failed") in statuses, timeout=15)
    assert "no heartbeat" in (jm.get("cam_hang").error or "")


def test_worker_with_fresh_heartbeat_is_left_alone(jm, statuses, tmp_path):
    hb = tmp_path / "cam_ok.hb"
    code = (f"import time, pathlib\np = pathlib.Path({str(hb)!r})\n"
            "for _ in range(12):\n    p.write_text('x'); time.sleep(0.25)\n")
    jm._submit(Job("cam_ok", "process", py(code)))
    assert wait_for(lambda: jm.get("cam_ok").state != "running" and jm.get("cam_ok").ended, timeout=15)
    assert "no heartbeat" not in (jm.get("cam_ok").error or "")


def test_heartbeat_health_rules(tmp_path):
    from collections import deque
    from services.worker import Heartbeat

    class Src:
        buf = deque()
    hb = Heartbeat(tmp_path / "x.hb", src=Src(), stall_s=0.2)
    hb.tick(1)
    assert hb.healthy()
    time.sleep(0.3)
    assert hb.healthy(), "a live source with nothing queued is waiting, not hung"
    Src.buf.append(1)
    assert not hb.healthy(), "frames available but not consumed = hung"
    hb_file = Heartbeat(tmp_path / "y.hb", src=None, stall_s=0.2)
    time.sleep(0.3)
    assert not hb_file.healthy()


def test_ingest_runs_beside_worker_without_a_gpu_slot_and_stops_with_it(jm, statuses):
    assert jm.max_parallel == 1
    jm.submit_ingest("cam_live", args=py("import time; time.sleep(30)"))
    jm._submit(Job("cam_live", "process", py("import time\nfrom pathlib import Path\n"
                                             f"p = Path({str(jm.log_dir)!r}) / 'cam_live.hb'\n"
                                             "for _ in range(120):\n    p.write_text('x'); time.sleep(0.25)\n"),
                   restart=True))
    assert wait_for(lambda: jm.get("cam_live", "ingest").state == "running"
                    and jm.get("cam_live").state == "running"), "ingest must not take the GPU slot"
    assert jm.stop("cam_live")
    assert wait_for(lambda: jm.get("cam_live", "ingest").state == "stopped" and jm.get("cam_live").state == "stopped")
    assert all(cam != "cam_live" or st != "restarting" for cam, st in statuses)


def test_crashed_ingest_is_restarted_and_does_not_touch_camera_status(jm, statuses):
    jm.submit_ingest("cam_ing", args=py("raise SystemExit(5)"))
    assert wait_for(lambda: len(jm.get("cam_ing", "ingest").restarts) >= 1, timeout=10)
    assert not any(cam == "cam_ing" for cam, _ in statuses), "the camera status follows its worker"


def test_worker_that_finished_a_session_is_not_restarted(jm, statuses, tmp_path, monkeypatch):
    """A live worker exits 'done' when its session ended (user Stop): never start it again,
    that would process the whole session a second time (double counts)."""
    monkeypatch.setattr(jobs_mod, "ROOT", tmp_path)
    summ = tmp_path / "out" / "cam_done" / "summary.json"
    code = (f"import json, pathlib\np = pathlib.Path({str(summ)!r})\np.parent.mkdir(parents=True)\n"
            "p.write_text(json.dumps({'state': 'done', 'frames': 10}))\n")
    jm._submit(Job("cam_done", "process", py(code), restart=True))
    assert wait_for(lambda: jm.get("cam_done").state in ("done", "failed", "stopped") and jm.get("cam_done").ended)
    time.sleep(1.5)
    assert ("cam_done", "restarting") not in statuses
