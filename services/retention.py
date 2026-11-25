"""Retention and disk protection for long-running (24/7) operation. Everything that DELETES
data is OFF unless configured in .env.

    RETENTION_EVENTS_DAYS   drop `events` rows older than N days      (unset = keep for ever)
    RETENTION_BINS_DAYS     drop flow_1m / line_1m / zone_1m rows     (unset = keep for ever)
    SNAPSHOT_RETENTION_DAYS delete event snapshot JPEGs older than N days by FILE age
    DISK_HIGH_PCT           warn above this disk use                  (default 85)
    DISK_CRITICAL_PCT       refuse to start new runs above this       (default 95)

Caveat: TimescaleDB retention drops rows by their TIMESTAMP, and recorded videos carry their
recording date. A clip filmed 4 months ago is "4 months old" the day it is processed. Pick
the day counts with that in mind (the existing 90-day policy on crossings/vehicles in
001_init.sql has the same property).
"""
from __future__ import annotations

import logging
import os
import shutil
import threading
import time
from pathlib import Path

log = logging.getLogger("retention")

BIN_TABLES = ("flow_1m", "line_1m", "zone_1m")


def _days(name: str) -> int | None:
    v = os.getenv(name, "").strip()
    if not v:
        return None
    n = int(v)
    if n < 0:
        raise ValueError(f"{name} must be >= 0")
    return n


def retention_plan() -> dict[str, int | None]:
    """table -> days (0 = remove our policy, None = leave untouched)."""
    ev, bins = _days("RETENTION_EVENTS_DAYS"), _days("RETENTION_BINS_DAYS")
    return {"events": ev, **{t: bins for t in BIN_TABLES}}


def apply_db_retention(conn, plan: dict[str, int | None] | None = None) -> list[str]:
    """Add / change / remove TimescaleDB retention policies to match the plan."""
    plan = retention_plan() if plan is None else plan
    done = []
    for table, days in plan.items():
        if days is None:
            continue
        conn.execute("SELECT remove_retention_policy(%s, if_exists => true)", (table,))
        if days > 0:
            conn.execute("SELECT add_retention_policy(%s, make_interval(days => %s))", (table, days))
            done.append(f"{table}: {days} d")
        else:
            done.append(f"{table}: kept for ever")
    if done:
        log.info("DB retention: %s", ", ".join(done))
    return done


def prune_files(root: Path, days: float, suffixes=(".jpg", ".jpeg", ".png", ".mp4")) -> int:
    """Delete files under `root` older than `days` (by modification time). Returns count."""
    if not root.exists():
        return 0
    cutoff = time.time() - days * 86400
    n = 0
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in suffixes and p.stat().st_mtime < cutoff:
            try:
                p.unlink()
                n += 1
            except OSError:
                pass
    return n


def disk_pct(path: Path) -> float:
    u = shutil.disk_usage(path)
    return 100.0 * u.used / u.total


def disk_limits() -> tuple[float, float]:
    return float(os.getenv("DISK_HIGH_PCT", "85")), float(os.getenv("DISK_CRITICAL_PCT", "95"))


class Janitor:
    """Background thread: file retention and disk-use warnings."""

    def __init__(self, root: Path, every_s: float = 600.0):
        self.root, self.every = Path(root), every_s
        self.last_disk_pct: float | None = None
        self.pruned_total = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True, name="janitor")

    def start(self):
        self._t.start()
        return self

    def run_once(self):
        days = _days("SNAPSHOT_RETENTION_DAYS")
        if days:
            n = prune_files(self.root / "media" / "snapshots", days)
            if n:
                self.pruned_total += n
                log.info("deleted %d snapshots older than %d days", n, days)
        self.last_disk_pct = pct = disk_pct(self.root)
        high, crit = disk_limits()
        if pct >= crit:
            log.error("disk %.1f %% full (>= %.0f %%): new runs are refused", pct, crit)
        elif pct >= high:
            log.warning("disk %.1f %% full (>= %.0f %%)", pct, high)

    def _run(self):
        while True:
            try:
                self.run_once()
            except Exception as exc:
                log.warning("janitor: %s", exc)
            if self._stop.wait(self.every):
                return

    def stop(self):
        self._stop.set()
