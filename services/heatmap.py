"""Build the Heatmap layer files from the overlay data the worker already wrote (no AI again;
also works for videos processed before this layer existed):

    out/<cam>/overlay/heat.json          header: grid size, epochs, colour scale, default mode
    out/<cam>/overlay/heat_e<N>.bin.gz   per epoch: passes u16 | speed_sum f32 | occ_s f32 | speed_n u16

    ./run.sh -m services.heatmap out/<cam>/overlay [--slow-kmh 10] [--limit-kmh 60]

One pass over the chunks: every frame feeds the occupied time (HeatGrid.add_frame), every track
is painted when it ends or when its epoch ends (HeatGrid.add_track). Epochs = camera moves
(index.json view_resets). The worker runs this in its background thread with the road sections.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

from core.heatgrid import HeatGrid
from core.hexgrid import build_hexes
from core.heatscale import DENSITY_BANDS, make_scale
from services.overlay import chunk_name, read_chunk

log = logging.getLogger("heatmap")
HEADER = "heat.json"
GAP_S = 2.0                     # a track hole longer than this (reconnect reusing an ID) splits it


def _frames(d: Path, chunks):
    for k in sorted(chunks):
        try:
            data = read_chunk(d / chunk_name(k))
        except (OSError, ValueError, EOFError):
            continue
        for i, rows in sorted(data["f"], key=lambda f: f[0]):
            yield int(i), rows


def build(index: dict, frames, *, slow_kmh: float = 10.0, limit_kmh: float | None = None,
          speed_bands=None, density_bands=DENSITY_BANDS, default_color_by: str = "speed",
          cols: int = 480, sample_s: float = 0.2, complete: bool = False,
          ground: dict | None = None, hex_m: float = 5.0, hex_min_vehicles: int = 3,
          default_style: str = "hex", cell_m: float = 2.5) -> tuple[dict, dict]:
    """`ground`: {epoch start time: image->ground homography} for the hexagon layer (missing:
    hexes in image pixels, about 1.1 car lengths across)."""
    classes = list(index["classes"])
    fps = float(index["fps"])
    W, H = int(index["width"]), int(index["height"])
    person = {i for i, c in enumerate(classes) if c == "person"}
    t0 = float(index.get("start_s", 0.0))
    resets = sorted(float(t) for t in index.get("view_resets", []) if float(t) > t0)
    g = HeatGrid(W, H, cols, sample_s=sample_s, t_start=t0)
    open_tracks: dict[int, list] = {}                   # tid -> [(t, x, y, w, kmh, cls)]
    car = classes.index("car") if "car" in classes else -1
    car_len: list[float] = []                           # box lengths of cars (fallback hex size)
    last_t: dict[int, float] = {}

    def paint(samples):
        a = np.asarray([s[:5] for s in samples], float)
        cls = np.bincount([s[5] for s in samples]).argmax()
        g.add_track(a[:, 1:3], a[:, 0], a[:, 4], a[:, 3], classes[cls] if cls < len(classes) else "")

    def flush_all():
        for s in open_tracks.values():
            paint(s)
        open_tracks.clear()
        last_t.clear()

    # parked vehicles (never moved more than about their own size in the whole video) are not
    # traffic: they would paint solid red spots. Queues still count (those vehicles move at times).
    frames = list(frames)
    first: dict[int, tuple] = {}
    reach: dict[int, float] = {}
    size: dict[int, list] = {}
    for fi, rows in frames:
        for row in rows:
            tid, c, x1, y1, x2, y2 = row[:6]
            if c in person:
                continue
            p = ((x1 + x2) / 2, float(y2))
            f0 = first.setdefault(tid, p)
            reach[tid] = max(reach.get(tid, 0.0), float(np.hypot(p[0] - f0[0], p[1] - f0[1])))
            s = size.setdefault(tid, [])
            if len(s) < 50:
                s.append(max(x2 - x1, y2 - y1))
    parked = {tid for tid, r in reach.items() if r < 1.0 * float(np.median(size[tid]))}

    r = 0
    for fi, rows in frames:
        t = fi / fps
        while r < len(resets) and t >= resets[r]:
            flush_all()
            g.new_epoch(resets[r])
            r += 1
        pts, ws, names, boxes = [], [], [], []
        for row in rows:
            tid, c, x1, y1, x2, y2, kmh10, flags = row[:8]
            if c in person or flags & 2:                # persons; boxes cut by the frame edge
                continue
            if tid in parked:
                continue
            x, y, w = (x1 + x2) / 2, float(y2), float(x2 - x1)
            if c == car and len(car_len) < 20000:
                car_len.append(max(x2 - x1, y2 - y1))
            pts.append((x, y))
            boxes.append((x1, y1, x2, y2))
            ws.append(w)
            names.append(classes[c] if c < len(classes) else "")
            if tid in last_t and t - last_t[tid] > GAP_S:
                paint(open_tracks.pop(tid))
            open_tracks.setdefault(tid, []).append((t, x, y, w, kmh10 / 10.0 if kmh10 >= 0 else np.nan, c))
            last_t[tid] = t
        g.add_frame(t, pts, ws, names, boxes)
        for tid in [k for k, v in last_t.items() if t - v > GAP_S]:   # finished tracks
            paint(open_tracks.pop(tid))
            last_t.pop(tid)
    flush_all()
    head, blobs = g.snapshot()
    fallback = 1.1 * float(np.median(car_len)) if car_len else 0.03 * W
    for e, ep in zip(g.epochs, head["epochs"]):            # the hexagon layer of each epoch
        Hg = _ground_for(ground, ep["t_start"], ep["t_end"])
        ep["hex"] = build_hexes(e, e["observed_s"], g.cell, W, H, Hg, hex_m, hex_min_vehicles,
                                fallback_px=fallback)
        # the Density view's honeycomb over the video: finer cells (image fallback ~half a car)
        ep["cells"] = build_hexes(e, e["observed_s"], g.cell, W, H, Hg, cell_m, hex_min_vehicles,
                                  fallback_px=fallback * cell_m / 5.0)
    head.update(car_px=round(fallback / 1.1, 1), complete=bool(complete), updated_until_s=index.get("processed_until_s"),
                heat_scale=make_scale(slow_kmh, limit_kmh, speed_bands, density_bands),
                default_color_by=default_color_by if head["speed"] else "density",
                default_style=default_style)
    return head, blobs


def _ground_for(ground: dict | None, t0: float, t1: float | None):
    """The homography recorded for an epoch (the latest one at or before its start + 1 s)."""
    if not ground:
        return None
    best = None
    for t, Hm in sorted(ground.items()):
        if t <= t0 + 1.0 and (t1 is None or t < t1):
            best = Hm
    if best is None:                                      # recorded a little after the start
        later = [(t, Hm) for t, Hm in sorted(ground.items()) if t >= t0 and (t1 is None or t < t1)]
        best = later[0][1] if later else None
    return None if best is None else np.asarray(best, float)


def ground_from_camera(cfg, W: int, H: int, starts) -> dict:
    """Homographies for older runs: the camera's own pixel -> ground transform (telemetry pose at
    each epoch start, or the manual calibration). Empty when there is no ground scale."""
    from core.hexgrid import fit_ground_h
    from services.worker import Pipeline
    try:
        vt = Pipeline._make_transformer(cfg, W, H)
    except Exception as exc:
        log.warning("hexagons: no ground transform (%s)", exc)
        return {}
    if vt is None:
        return {}
    out = {}
    for t in starts:
        if getattr(vt, "dynamic", False):
            vt.set_time(float(t) + 0.5)
        Hm = fit_ground_h(vt.to_world, W, H)
        if Hm is not None:
            out[float(t)] = Hm.tolist()
    return out


def read_ground(d: Path) -> dict | None:
    """overlay/ground.json written by the worker: {"epochs": [{"t": s, "H": 3x3}]}."""
    try:
        g = json.loads((d / "ground.json").read_bytes())
        return {float(e["t"]): e["H"] for e in g.get("epochs", []) if e.get("H")}
    except (OSError, ValueError):
        return None


def _atomic(path: Path, data: bytes):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def build_file(overlay_dir, complete: bool = False, out_dir=None, **kw) -> dict | None:
    d = Path(overlay_dir)
    try:
        index = json.loads((d / "index.json").read_bytes())
    except (OSError, ValueError):
        return None
    t0 = time.perf_counter()
    cam = kw.pop("camera_id", None)
    if "ground" not in kw:
        ground = read_ground(d)
        if ground is None and cam:                       # older run: from the camera config
            try:
                from services.store import load_camera_cfg, load_env
                load_env()
                cfg = load_camera_cfg(cam)
                t_start = float(index.get("start_s", 0.0))
                starts = [t_start] + sorted(float(t) for t in index.get("view_resets", []) if float(t) > t_start)
                ground = ground_from_camera(cfg, int(index["width"]), int(index["height"]), starts)
            except Exception as exc:
                log.warning("hexagons: camera %s config not usable (%s)", cam, exc)
        kw["ground"] = ground
    head, blobs = build(index, _frames(d, index.get("chunks", [])), complete=complete, **kw)
    o = Path(out_dir) if out_dir else d
    o.mkdir(parents=True, exist_ok=True)
    for eid, blob in blobs.items():                    # data first, header last
        _atomic(o / f"heat_e{eid}.bin.gz", blob)
    _atomic(o / HEADER, json.dumps(head, separators=(",", ":")).encode())
    keep = {e["file"] for e in head["epochs"]}
    for old in o.glob("heat_e*.bin.gz"):
        if old.name not in keep:
            old.unlink(missing_ok=True)
    log.info("heatmap: %d epoch(s), speed=%s, %.1f s -> %s", len(head["epochs"]), head["speed"],
             time.perf_counter() - t0, o / HEADER)
    return head


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("overlay", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--slow-kmh", type=float, default=10.0)
    ap.add_argument("--limit-kmh", type=float, default=None)
    ap.add_argument("--speed-bands", type=float, nargs=2)
    ap.add_argument("--density-bands", type=float, nargs=2, default=list(DENSITY_BANDS))
    ap.add_argument("--color-by", choices=["speed", "density"], default="speed")
    ap.add_argument("--cols", type=int, default=480)
    ap.add_argument("--camera-id", help="older runs: the camera whose pixel -> ground transform lays out the hexagons")
    ap.add_argument("--hex-m", type=float, default=5.0)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        done = bool(json.loads((a.overlay / "index.json").read_bytes()).get("done"))
    except (OSError, ValueError):
        done = False
    head = build_file(a.overlay, done, a.out, slow_kmh=a.slow_kmh, limit_kmh=a.limit_kmh,
                      speed_bands=a.speed_bands, density_bands=a.density_bands,
                      default_color_by=a.color_by, cols=a.cols, camera_id=a.camera_id, hex_m=a.hex_m)
    if head is None:
        print(f"no overlay in {a.overlay}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
