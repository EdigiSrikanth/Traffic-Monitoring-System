"""New videos are processed straight after upload (api.main._auto_process)."""
from api import main


def test_upload_queues_processing_unless_disabled_or_disk_full(monkeypatch):
    calls = []

    class Jobs:                                   # the app's JobManager exists only while it runs
        def submit_process(self, cam, s, e, restart, replace):
            calls.append((cam, s, e, restart, replace))
    monkeypatch.setattr(main, "jobs", Jobs())
    monkeypatch.setattr(main.retention, "disk_pct", lambda root: 50.0)
    monkeypatch.setattr(main.retention, "disk_limits", lambda: (85.0, 95.0))
    monkeypatch.setattr(main, "AUTO_PROCESS", True)
    assert main._auto_process("cam1") is True
    assert calls == [("cam1", None, None, False, True)], "whole video, replacing any old results"
    monkeypatch.setattr(main.retention, "disk_pct", lambda root: 97.0)
    assert main._auto_process("cam2") is False and len(calls) == 1, "disk nearly full: wait for Start"
    monkeypatch.setattr(main.retention, "disk_pct", lambda root: 50.0)

    class Busy:
        def submit_process(self, *a, **k):
            raise RuntimeError("already running")
    monkeypatch.setattr(main, "jobs", Busy())
    assert main._auto_process("cam3") is False, "a job that cannot be queued never fails the upload"
    monkeypatch.setattr(main, "AUTO_PROCESS", False)
    assert main._auto_process("cam4") is False
