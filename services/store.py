"""Small DB helpers shared by the API and the worker (sync psycopg)."""
from __future__ import annotations

import json
import os
import queue
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

ROOT = Path(__file__).resolve().parent.parent
DATA_TABLES = ("crossings", "vehicles", "flow_1m", "line_1m", "zone_1m", "events")


def load_env():
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass


def db_url() -> str:
    load_env()
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set (see .env.example)")
    return url


# A small connection pool for autocommit connections (every API request used to open and
# close its own connection; the live WebSocket did that once per second per viewer).
POOL_MAX = int(os.getenv("DB_POOL_MAX", "8"))
PING_IDLE_S = 30.0                       # check a connection that sat idle longer than this
_pool: queue.LifoQueue = queue.LifoQueue()
_pool_pid = os.getpid()
_pool_lock = threading.Lock()


def _new_conn(autocommit: bool):
    return psycopg.connect(db_url(), autocommit=autocommit, row_factory=dict_row, connect_timeout=5)


def _checkout():
    global _pool, _pool_pid
    with _pool_lock:
        if os.getpid() != _pool_pid:     # never share connections across a fork
            _pool, _pool_pid = queue.LifoQueue(), os.getpid()
    while True:
        try:
            conn, last = _pool.get_nowait()
        except queue.Empty:
            return _new_conn(True)
        if conn.closed or conn.broken:
            continue
        if time.monotonic() - last > PING_IDLE_S:
            try:
                conn.execute("SELECT 1")
            except Exception:
                try:
                    conn.close()
                except Exception:
                    pass
                continue
        return conn


@contextmanager
def connect(autocommit: bool = True):
    if not autocommit:                   # transactions get their own connection
        with _new_conn(False) as conn:
            yield conn
        return
    conn = _checkout()
    ok = False
    try:
        yield conn
        ok = True
    finally:
        reusable = (ok and not conn.closed and not conn.broken
                    and conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE
                    and _pool.qsize() < POOL_MAX)
        if reusable:
            _pool.put((conn, time.monotonic()))
        else:
            try:
                conn.close()
            except Exception:
                pass


def pool_size() -> int:
    return _pool.qsize()


def migrate():
    with connect() as c:
        for f in sorted((ROOT / "db" / "migrations").glob("*.sql")):
            c.execute(f.read_text())


def get_camera_row(cam_id: str) -> dict | None:
    with connect() as c:
        return c.execute("SELECT * FROM cameras WHERE id=%s", (cam_id,)).fetchone()


def load_camera_cfg(cam_id: str):
    from core.config import CameraCfg
    row = get_camera_row(cam_id)
    if row is None:
        raise KeyError(f"camera {cam_id} not found")
    return CameraCfg.model_validate(row["config"])


def save_camera(cfg, meta: dict | None = None, status: str | None = None):
    with connect() as c:
        c.execute(
            "INSERT INTO cameras (id, name, source_uri, config, meta, status) "
            "VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, coalesce(%s, 'idle')) "
            "ON CONFLICT (id) DO UPDATE SET name=EXCLUDED.name, source_uri=EXCLUDED.source_uri, "
            "config=EXCLUDED.config, meta=coalesce(%s::jsonb, cameras.meta), "
            "status=coalesce(%s, cameras.status), updated_at=now()",
            (cfg.id, cfg.name or cfg.id, cfg.source.uri, cfg.model_dump_json(),
             json.dumps(meta or {}), status, json.dumps(meta) if meta is not None else None, status))


def set_status(cam_id: str, status: str, last_run: dict | None = None):
    with connect() as c:
        if last_run is None:
            c.execute("UPDATE cameras SET status=%s, updated_at=now() WHERE id=%s", (status, cam_id))
        else:
            c.execute("UPDATE cameras SET status=%s, last_run=%s::jsonb, updated_at=now() WHERE id=%s",
                      (status, json.dumps(last_run, default=str), cam_id))


def clear_camera_data(cam_id: str):
    with connect() as c:
        for t in DATA_TABLES:
            c.execute(f"DELETE FROM {t} WHERE camera_id=%s", (cam_id,))


def refresh_aggregates(start: datetime, end: datetime):
    """Recorded video has past timestamps, outside the policies' refresh window."""
    with connect() as c:
        for view in ("flow_15m", "zone_15m", "flow_1h"):   # flow_1h is built on flow_15m
            c.execute(f"CALL refresh_continuous_aggregate('{view}', %s, %s)", (start, end))
