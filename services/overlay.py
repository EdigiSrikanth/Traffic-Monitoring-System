"""Overlay data for the browser: the worker writes numbers, the dashboard draws them.

The AI worker never draws pixels. Per frame it stores the tracked boxes; the React app
plays the ORIGINAL video and paints boxes, labels, traces, lines and the info card on a
<canvas>, synchronised to the exact frame (requestVideoFrameCallback).

out/<camera>/overlay/
    index.json          fps, size, classes, lines, zones, chunk list, processed_until_s, done
    c00012.json.gz      frames of one 10 s chunk: {"k": 12, "f": [[idx, [[tid, cls, x1, y1, x2, y2, kmh10, flags], ...]], ...]}
    timeline.jsonl      append-only while running: one line per chunk flush with only the NEW
                        crossings, events and vehicles ({"c": [...], "e": [...], "v": [...]})
    timeline.json       the merged timeline, written once when the run ends; all with video time t (s)

The timeline used to be kept whole in memory and rewritten on every chunk flush: memory
and write cost grew with the run length (quadratic I/O over a 24/7 stream). Now the
writer holds only what is not yet flushed; `read_timeline` merges for the API, whose
response is unchanged ({"crossings", "events", "vehicles"}).

Box values are integer pixels; kmh10 = speed x 10 (or -1 if unknown).
flags: 1 = over the speed limit, 2 = box cut by the frame edge (speed not measured).
Frame index = round(t * fps), the same clock the worker uses (ts = index / fps).
"""
from __future__ import annotations

import gzip
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np

from services.sink import Sink

CHUNK_S = 10.0
F_OVER, F_EDGE = 1, 2
VERSION = 1


def _atomic_write(path: Path, data: bytes):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def chunk_name(k: int) -> str:
    return f"c{k:05d}.json.gz"


class OverlayWriter(Sink):
    """Also a Sink: crossings, events and finished vehicles become the timeline."""

    def __init__(self, out_dir: Path, cfg, fps: float, width: int, height: int,
                 base_time: datetime, limit_kmh: float | None, speed_note: str,
                 chunk_s: float = CHUNK_S, resume: bool = False, session: str | None = None):
        """`chunk_s`: 10 s for files; live sessions use 2 s (overlay latency). `resume`: keep
        the chunks and timeline already written (a restarted worker continuing a live
        session) instead of replacing the previous overlay."""
        self.dir = Path(out_dir) / "overlay"
        self.dir.mkdir(parents=True, exist_ok=True)
        prev = None
        if resume and (self.dir / "index.json").exists():
            prev = json.loads((self.dir / "index.json").read_text())
            chunk_s = prev["chunk_frames"] / fps
            (self.dir / "timeline.json").unlink(missing_ok=True)   # re-merged at the end
        else:
            for p in self.dir.glob("*"):          # a new run replaces the previous overlay
                p.unlink()
        self.fps, self.w, self.h, self.base = fps, width, height, base_time
        self.chunk_frames = max(1, int(round(fps * chunk_s)))
        self.limit = limit_kmh
        self.classes: list[str] = []
        self._cls_idx: dict[str, int] = {}
        self.cur_k: int | None = None
        self.cur: list = []
        self.chunks: list[int] = []
        self.last_idx = -1
        self.first_idx: int | None = None
        self.crossings: list = []
        self.events: list = []
        self.vehicles: list = []
        self.meta = {
            "version": VERSION, "camera_id": cfg.id, "name": getattr(cfg, "name", None) or cfg.id,
            "fps": fps, "width": width, "height": height,
            "chunk_frames": self.chunk_frames, "base_time": base_time.isoformat(),
            "limit_kmh": limit_kmh, "speed_note": speed_note,
            "lines": [{"id": l.id, "points": [list(map(float, p)) for p in l.points],
                       "in_label": l.in_direction_label, "out_label": l.out_direction_label,
                       "forbidden": l.forbidden_direction} for l in cfg.lines],
            "zones": [{"id": z.id, "polygon": [list(map(float, p)) for p in z.polygon], "kind": z.kind,
                       "kinds": list(z.kinds)}
                      for z in cfg.zones],
        }
        if session is not None:
            self.meta.update(live=True, session=session)
        if prev:                                  # continue where the last whole chunk ended
            self.classes = list(prev.get("classes") or [])
            self._cls_idx = {c: i for i, c in enumerate(self.classes)}
            self.chunks = list(prev.get("chunks") or [])
            self.first_idx = int(round(prev.get("start_s", 0) * fps))
            self.last_idx = int(round(prev.get("processed_until_s", 0) * fps)) - 1

    # ---- time helpers
    def _t(self, ts: datetime) -> float:
        return round((ts - self.base).total_seconds(), 3)

    def _cls(self, name: str) -> int:
        i = self._cls_idx.get(name)
        if i is None:
            i = self._cls_idx[name] = len(self.classes)
            self.classes.append(name)
        return i

    # ---- per frame
    def add_frame(self, idx: int, det, speeds: np.ndarray):
        k = idx // self.chunk_frames
        if self.cur_k is not None and k != self.cur_k:
            self._flush_chunk()
        self.cur_k = k
        if self.first_idx is None:
            self.first_idx = idx
        self.last_idx = idx
        if det is None or len(det) == 0:
            return
        W, H = self.w, self.h
        rows = []
        for (x1, y1, x2, y2), tid, c, v in zip(det.xyxy, det.tracker_id, det.data["stable_class"], speeds):
            flags = 0
            fin = bool(np.isfinite(v))
            if fin and self.limit is not None and v > self.limit:
                flags |= F_OVER
            if x1 <= 2 or y1 <= 2 or x2 >= W - 3 or y2 >= H - 3:
                flags |= F_EDGE
            rows.append([int(tid), self._cls(str(c)), int(round(x1)), int(round(y1)),
                         int(round(x2)), int(round(y2)), int(round(v * 10)) if fin else -1, flags])
        self.cur.append([idx, rows])

    def _flush_chunk(self):
        if self.cur_k is None:
            return
        body = json.dumps({"k": self.cur_k, "f": self.cur}, separators=(",", ":")).encode()
        _atomic_write(self.dir / chunk_name(self.cur_k), gzip.compress(body, 6))
        if self.cur_k not in self.chunks:
            self.chunks.append(self.cur_k)
        self.cur = []
        self._write_index(done=False)

    def _write_index(self, done: bool):
        # self.chunks only holds chunks written whole; the one being filled is not in it yet
        until = (self.last_idx + 1) if done else \
            ((max(self.chunks) + 1) * self.chunk_frames if self.chunks else 0)
        idx = self.meta | {
            "classes": self.classes, "chunks": sorted(self.chunks),
            "start_s": round((self.first_idx or 0) / self.fps, 3),
            "processed_until_s": round(until / self.fps, 3),
            "done": done,
        }
        self._append_timeline()
        _atomic_write(self.dir / "index.json", json.dumps(idx, separators=(",", ":")).encode())
        if done:                       # one merged file for finished runs (and older readers)
            tl = read_timeline(self.dir) or {"crossings": [], "events": [], "vehicles": []}
            _atomic_write(self.dir / "timeline.json",
                          json.dumps(tl, separators=(",", ":"), default=str).encode())

    def _append_timeline(self):
        """Append what is new since the last flush, then forget it (bounded memory)."""
        if not (self.crossings or self.events or self.vehicles):
            return
        line = json.dumps({"c": self.crossings, "e": self.events, "v": self.vehicles},
                          separators=(",", ":"), default=str)
        with open(self.dir / "timeline.jsonl", "a") as f:
            f.write(line + "\n")
            f.flush()
        self.crossings, self.events, self.vehicles = [], [], []

    # ---- Sink interface (timeline)
    def crossing(self, row: dict):
        self.crossings.append([self._t(row["ts"]), row["line_id"], row["direction"], row["cls"],
                               int(row["track_id"]),
                               None if row.get("speed_kmh") is None else round(float(row["speed_kmh"]), 1)])

    def event(self, row: dict):
        p = {k: v for k, v in (row.get("payload") or {}).items()}
        self.events.append([self._t(row["ts"]), row["type"], row.get("track_id"), row.get("severity"), p])

    def vehicle(self, row: dict):
        t_end = self._t(row["end_ts"])
        r = lambda v: None if v is None else round(float(v), 1)
        self.vehicles.append([int(row["track_id"]), row["cls"], r(row.get("median_kmh")), r(row.get("max_kmh")),
                              round(t_end - float(row["duration_s"]), 3), t_end,
                              row.get("origin_zone"), row.get("dest_zone")])

    def close(self):
        if self.cur_k is not None and (self.cur or self.cur_k not in self.chunks):
            self._flush_chunk()
        self.cur_k = None
        self._write_index(done=True)


def read_timeline(overlay_dir: Path) -> dict | None:
    """The whole timeline of a run: the merged file once the run is finished, else the
    append-only lines merged (a line being written right now is skipped, not an error)."""
    d = Path(overlay_dir)
    jl, full = d / "timeline.jsonl", d / "timeline.json"
    if full.exists() and (not jl.exists() or full.stat().st_mtime >= jl.stat().st_mtime):
        return json.loads(full.read_bytes())
    if not jl.exists():
        return None
    tl = {"crossings": [], "events": [], "vehicles": []}
    with open(jl) as f:
        for line in f:
            try:
                part = json.loads(line)
            except ValueError:
                continue                     # partially written last line
            tl["crossings"] += part.get("c", [])
            tl["events"] += part.get("e", [])
            tl["vehicles"] += part.get("v", [])
    return tl


def read_chunk(path: Path) -> dict:
    return json.loads(gzip.decompress(path.read_bytes()))
