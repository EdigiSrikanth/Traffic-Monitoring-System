"""Retention is off unless configured; files are pruned by age; DB policies follow the plan."""
import os
import time

import pytest

from services import retention


def test_plan_is_off_by_default(monkeypatch):
    for k in ("RETENTION_EVENTS_DAYS", "RETENTION_BINS_DAYS"):
        monkeypatch.delenv(k, raising=False)
    assert all(v is None for v in retention.retention_plan().values())


def test_plan_reads_env(monkeypatch):
    monkeypatch.setenv("RETENTION_EVENTS_DAYS", "365")
    monkeypatch.setenv("RETENTION_BINS_DAYS", "0")
    p = retention.retention_plan()
    assert p["events"] == 365 and p["flow_1m"] == 0 and p["zone_1m"] == 0
    monkeypatch.setenv("RETENTION_BINS_DAYS", "-1")
    with pytest.raises(ValueError):
        retention.retention_plan()


def test_prune_files_by_age(tmp_path):
    old, new, other = tmp_path / "a" / "old.jpg", tmp_path / "a" / "new.jpg", tmp_path / "keep.json"
    old.parent.mkdir()
    for p in (old, new, other):
        p.write_text("x")
    t = time.time() - 10 * 86400
    os.utime(old, (t, t))
    os.utime(other, (t, t))
    assert retention.prune_files(tmp_path, days=5) == 1
    assert not old.exists() and new.exists() and other.exists()


def test_janitor_without_config_deletes_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv("SNAPSHOT_RETENTION_DAYS", raising=False)
    snap = tmp_path / "media" / "snapshots" / "cam" / "x.jpg"
    snap.parent.mkdir(parents=True)
    snap.write_text("x")
    t = time.time() - 1000 * 86400
    os.utime(snap, (t, t))
    j = retention.Janitor(tmp_path)
    j.run_once()
    assert snap.exists() and j.last_disk_pct is not None


def _db():
    from services.store import load_env
    load_env()
    url = os.getenv("DATABASE_URL")
    try:
        import psycopg
        psycopg.connect(url, connect_timeout=2).close()
        return url
    except Exception:
        return None


@pytest.mark.skipif(_db() is None, reason="TimescaleDB not reachable")
def test_db_policy_add_change_remove():
    import psycopg
    table = f"pytest_ret_{os.getpid()}"
    with psycopg.connect(_db(), autocommit=True) as c:
        c.execute(f"CREATE TABLE {table} (ts timestamptz NOT NULL, v int)")
        c.execute("SELECT create_hypertable(%s, 'ts')", (table,))
        try:
            def policy():
                r = c.execute("SELECT config->>'drop_after' FROM timescaledb_information.jobs "
                              "WHERE proc_name='policy_retention' AND hypertable_name=%s",
                              (table,)).fetchone()
                return r[0] if r else None
            retention.apply_db_retention(c, {table: 30})
            assert policy() == "30 days"
            retention.apply_db_retention(c, {table: 400})
            assert policy() == "400 days"
            retention.apply_db_retention(c, {table: None})        # untouched
            assert policy() == "400 days"
            retention.apply_db_retention(c, {table: 0})           # removed
            assert policy() is None
        finally:
            c.execute(f"DROP TABLE {table}")
