"""DbSink durability: losses are counted, the fallback is capped and rotated, and it is
replayed into the DB once the DB is reachable again."""
import json
import os
from datetime import datetime, timezone

import pytest

from services.sink import DbSink, MultiSink

BAD_DB = "postgresql://nobody:x@127.0.0.1:1/none"


def _crossing(cam, i):
    return dict(ts=datetime(2026, 1, 1, 0, 0, i % 60, tzinfo=timezone.utc), camera_id=cam,
                line_id="L", track_id=i, cls="car", direction="in", speed_kmh=40.0 + i % 7)


def _fill(sink, cam, n):
    sink._put("cameras", dict(id=cam, name=cam, source_uri="test://", config="{}"))
    for i in range(n):
        sink.crossing(_crossing(cam, i))


def _rows_in(path):
    return sum(len(p.read_text().splitlines()) for p in path.parent.glob(path.stem + "*.jsonl"))


def test_db_down_goes_to_fallback_and_is_counted(tmp_path):
    fb = tmp_path / "db_fallback.jsonl"
    s = DbSink("t_fb", BAD_DB, None, fb, flush_s=0.1, replay_s=3600)
    _fill(s, "t_fb", 50)
    s.close()
    st = s.stats()
    assert st["db_ok"] is False and st["fallback_rows"] == 51 and st["fallback_dropped"] == 0
    assert _rows_in(fb) == 51


def test_fallback_is_capped_and_rotated(tmp_path):
    fb = tmp_path / "db_fallback.jsonl"
    s = DbSink("t_cap", BAD_DB, None, fb, flush_s=0.05, batch=50, replay_s=3600,
               fallback_max_mb=0.02, rotate_mb=0.005)
    _fill(s, "t_cap", 2000)
    s.close()
    st = s.stats()
    files = list(tmp_path.glob("db_fallback*.jsonl"))
    used = sum(p.stat().st_size for p in files)
    assert len(files) > 1, "the fallback must rotate"
    assert used < 0.02 * 2**20 + 50 * 300, "the fallback must stop growing at its cap"
    assert st["fallback_dropped"] > 0, "rows lost to a full fallback must be counted"
    assert st["fallback_rows"] + st["fallback_dropped"] == 2001


def test_multisink_merges_stats(tmp_path):
    s = DbSink("t_ms", BAD_DB, None, tmp_path / "fb.jsonl", replay_s=3600)
    m = MultiSink(None, s)
    s.close()
    assert "fallback_rows" in m.stats()


def _db_url():
    from services.store import load_env
    load_env()
    return os.getenv("DATABASE_URL")


def _db_up(url):
    try:
        import psycopg
        psycopg.connect(url, connect_timeout=2).close()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _db_url() or not _db_up(_db_url() or ""), reason="TimescaleDB not reachable")
def test_fallback_is_replayed_into_db(tmp_path):
    import psycopg
    url, cam = _db_url(), f"pytest_replay_{os.getpid()}"
    fb = tmp_path / "db_fallback.jsonl"
    try:
        down = DbSink(cam, BAD_DB, None, fb, flush_s=0.1, replay_s=3600)
        _fill(down, cam, 30)
        down.close()
        assert _rows_in(fb) == 31
        up = DbSink(cam, url, None, fb, flush_s=0.1, replay_s=3600)   # replays on start
        up.close()
        assert up.stats()["replayed_rows"] == 31
        assert not list(tmp_path.glob("db_fallback*.jsonl")), "replayed files are deleted"
        with psycopg.connect(url) as c:
            n = c.execute("SELECT count(*) FROM crossings WHERE camera_id=%s", (cam,)).fetchone()[0]
        assert n == 30
    finally:
        with psycopg.connect(url, autocommit=True) as c:
            c.execute("DELETE FROM crossings WHERE camera_id=%s", (cam,))
            c.execute("DELETE FROM cameras WHERE id=%s", (cam,))
