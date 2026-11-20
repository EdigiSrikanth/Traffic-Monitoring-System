"""Output sinks. The worker never blocks on them (spec sections 2, 13).

CsvSink     Phase-1 files in out/<camera>/
DbSink      TimescaleDB batches + Redis live state (numbers only, never pixels), on a background thread with a
            bounded queue; on DB failure rows go to a fallback JSONL file.
MultiSink   fan-out.
"""
from __future__ import annotations

import csv
import json
import logging
import os
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)

CROSSING_COLS = ["ts", "camera_id", "line_id", "track_id", "cls", "direction", "speed_kmh"]
VEHICLE_COLS = ["end_ts", "camera_id", "track_id", "cls", "median_kmh", "max_kmh",
                "origin_zone", "dest_zone", "duration_s"]
FLOW_COLS = ["bucket", "camera_id", "line_id", "direction", "cls", "volume", "pcu",
             "tms_kmh", "sms_kmh", "p85_kmh"]
LINE_COLS = ["bucket", "camera_id", "line_id", "direction", "volume", "pcu", "flow_vph",
             "pcu_vph", "sms_kmh", "p85_kmh", "mean_headway_s", "vc_ratio", "los",
             "congestion_index"]
ZONE_COLS = ["bucket", "camera_id", "zone_id", "mean_occ", "max_occ", "density_vpkm",
             "queue_m", "queue_max_m"]
EVENT_COLS = ["ts", "camera_id", "type", "track_id", "severity", "payload"]


def _jsonable(v):
    if isinstance(v, datetime):
        return v.isoformat()
    if isinstance(v, float):
        return round(v, 3)
    return v


class Sink:
    def camera(self, cfg): ...
    def crossing(self, row: dict): ...
    def vehicle(self, row: dict): ...
    def bins(self, flow: list, lines: list, zones: list): ...
    def event(self, row: dict): ...
    def live(self, msg: dict): ...
    def close(self): ...


class CsvSink(Sink):
    def __init__(self, out_dir: str | Path):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._files, self._w = {}, {}
        for name, cols in (("crossings", CROSSING_COLS), ("vehicles", VEHICLE_COLS),
                           ("flow_1m", FLOW_COLS), ("line_1m", LINE_COLS),
                           ("zone_1m", ZONE_COLS), ("events", EVENT_COLS)):
            f = open(self.dir / f"{name}.csv", "w", newline="")
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            self._files[name], self._w[name] = f, w

    def _row(self, name, row):
        self._w[name].writerow({k: _jsonable(v) for k, v in row.items()})

    def crossing(self, row): self._row("crossings", row)
    def vehicle(self, row): self._row("vehicles", row)

    def bins(self, flow, lines, zones):
        for r in flow: self._row("flow_1m", r)
        for r in lines: self._row("line_1m", r)
        for r in zones: self._row("zone_1m", r)
        for f in self._files.values():
            f.flush()

    def event(self, row):
        self._row("events", {**row, "payload": json.dumps(row.get("payload") or {}, default=str)})

    def close(self):
        for f in self._files.values():
            f.close()


class DbSink(Sink):
    """psycopg batches every `flush_s` or `batch` rows; Redis for live state."""

    TABLES = {
        "crossings": CROSSING_COLS, "vehicles": VEHICLE_COLS, "flow_1m": FLOW_COLS,
        "line_1m": LINE_COLS, "zone_1m": ZONE_COLS, "events": EVENT_COLS,
    }
    UPSERT = {   # bin tables have primary keys: re-running a clip overwrites
        "flow_1m": "(camera_id, line_id, direction, cls, bucket)",
        "line_1m": "(camera_id, line_id, direction, bucket)",
        "zone_1m": "(camera_id, zone_id, bucket)",
    }

    def __init__(self, camera_id: str, database_url: str | None, redis_url: str | None,
                 fallback_path: str | Path, flush_s: float = 2.0, batch: int = 500,
                 maxsize: int = 20000):
        self.cam = camera_id
        self.db_url, self.redis_url = database_url, redis_url
        self.fallback = Path(fallback_path)
        self.flush_s, self.batch = flush_s, batch
        self.q: queue.Queue = queue.Queue(maxsize=maxsize)
        self.dropped = 0
        self.redis = None
        if redis_url:
            import redis
            self.redis = redis.Redis.from_url(redis_url, socket_timeout=1)
        self._conn = None
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    # -- producer side (worker thread): never blocks --
    def _put(self, table, row):
        try:
            self.q.put_nowait((table, row))
        except queue.Full:
            self.dropped += 1

    def camera(self, cfg):
        self._put("cameras", dict(id=cfg.id, name=cfg.name or cfg.id, source_uri=cfg.source.uri,
                                  config=cfg.model_dump_json()))

    def crossing(self, row): self._put("crossings", row)
    def vehicle(self, row): self._put("vehicles", row)

    def bins(self, flow, lines, zones):
        for r in flow: self._put("flow_1m", r)
        for r in lines: self._put("line_1m", r)
        for r in zones: self._put("zone_1m", r)

    def event(self, row):
        self._put("events", {**row, "payload": json.dumps(row.get("payload") or {}, default=str)})

    def live(self, msg):
        if self.redis is None:
            return
        try:
            self.redis.publish(f"live:{self.cam}", json.dumps(msg, default=str))
        except Exception as exc:
            log.debug("redis publish failed: %s", exc)

    # -- consumer thread --
    def _connect(self):
        if self._conn is None and self.db_url:
            import psycopg
            self._conn = psycopg.connect(self.db_url, autocommit=False, connect_timeout=5)
        return self._conn

    def _write(self, pending: dict[str, list[dict]]):
        try:
            conn = self._connect()
            if conn is None:
                raise RuntimeError("no DATABASE_URL")
            with conn.cursor() as cur:
                for row in pending.pop("cameras", []):
                    cur.execute(
                        "INSERT INTO cameras (id, name, source_uri, config) VALUES "
                        "(%(id)s, %(name)s, %(source_uri)s, %(config)s::jsonb) ON CONFLICT (id) "
                        "DO UPDATE SET name=EXCLUDED.name, source_uri=EXCLUDED.source_uri, "
                        "config=EXCLUDED.config, updated_at=now()", row)
                for table, rows in pending.items():
                    if not rows:
                        continue
                    cols = self.TABLES[table]
                    sql = (f"INSERT INTO {table} ({', '.join(cols)}) VALUES "
                           f"({', '.join('%(' + c + ')s' for c in cols)})")
                    if table in self.UPSERT:
                        keys = self.UPSERT[table].strip("()").split(", ")
                        upd = ", ".join(f"{c}=EXCLUDED.{c}" for c in cols if c not in keys)
                        sql += f" ON CONFLICT {self.UPSERT[table]} DO UPDATE SET {upd}"
                    cur.executemany(sql, [{c: r.get(c) for c in cols} for r in rows])
            conn.commit()
        except Exception as exc:
            log.error("DB write failed (%s); %d rows -> %s", exc,
                      sum(len(v) for v in pending.values()), self.fallback)
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
            self.fallback.parent.mkdir(parents=True, exist_ok=True)
            with open(self.fallback, "a") as f:
                for table, rows in pending.items():
                    for r in rows:
                        f.write(json.dumps({"table": table, **r}, default=str) + "\n")

    def _run(self):
        pending: dict[str, list[dict]] = {}
        n, last = 0, time.monotonic()
        while True:
            try:
                table, row = self.q.get(timeout=0.2)
                pending.setdefault(table, []).append(row)
                n += 1
            except queue.Empty:
                pass
            stopping = self._stop.is_set() and self.q.empty()
            if n and (n >= self.batch or time.monotonic() - last >= self.flush_s or stopping):
                # cameras row first so foreign keys resolve
                self._write(dict(sorted(pending.items(), key=lambda kv: kv[0] != "cameras")))
                pending, n, last = {}, 0, time.monotonic()
            if stopping:
                break
        if self._conn is not None:
            self._conn.close()

    def close(self):
        self._stop.set()
        self._t.join(timeout=30)
        if self.dropped:
            log.warning("DbSink dropped %d rows (queue full)", self.dropped)


class MultiSink(Sink):
    def __init__(self, *sinks: Sink):
        self.sinks = [s for s in sinks if s is not None]

    def __getattribute__(self, name):
        if name in ("camera", "crossing", "vehicle", "bins", "event", "live", "close"):
            sinks = object.__getattribute__(self, "sinks")
            return lambda *a, **k: [getattr(s, name)(*a, **k) for s in sinks]
        return object.__getattribute__(self, name)


def build_sink(mode: str, cfg, out_dir: Path, *extra: Sink) -> Sink:
    csv_sink = CsvSink(out_dir) if mode in ("csv", "both") else None
    db_sink = None
    if mode in ("db", "both"):
        db_sink = DbSink(cfg.id, os.getenv("DATABASE_URL"), os.getenv("REDIS_URL"),
                         out_dir / "db_fallback.jsonl")
    sink = MultiSink(csv_sink, db_sink, *extra)
    sink.camera(cfg)
    return sink
