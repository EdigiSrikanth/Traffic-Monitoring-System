"""Lane analytics from the overlay data the worker already wrote (no AI again), for the lanes
drawn in Setup (core/lanes.py):

    out/<cam>/overlay/lanes.json
        lanes        geometry (polygon, centre line, direction arrows, colour) + a summary each:
                     vehicles, by class, mean speed, mean / peak occupancy, time in each density
                     band, mean travel time through the lane
        series       once a second per lane: occupancy (share of the lane covered by vehicles),
                     vehicles in it, mean km/h, new vehicles
        members      per lane: [track id, class, entered, left, mean km/h, share of the lane covered]
        transitions  [[from lane, to lane, vehicles]]: merges, diversions, U-turns between lanes

    ./run.sh -m services.lanes out/<cam>/overlay --camera-id <cam>

Built at the end of each run, and again whenever the lanes are changed in Setup.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from core.lanes import Lane, assign

log = logging.getLogger("lanes")
FILE = "lanes.json"
BANDS = (0.08, 0.20)            # lane occupancy: light < 8 % covered <= moderate < 20 % <= heavy
MIN_RUN_S = 0.4                 # a vehicle belongs to a lane after this long in it
GAP_S = 1.0                     # a lane run survives this long a gap (occlusion / box jitter)
HEADING_S = 0.5


def _frames(d: Path, chunks):
    from services.overlay import chunk_name, read_chunk
    for k in sorted(chunks):
        try:
            data = read_chunk(d / chunk_name(k))
        except (OSError, ValueError, EOFError):
            continue
        for i, rows in sorted(data["f"], key=lambda f: f[0]):
            yield int(i), rows


def build(index: dict, frames, lanes_cfg: list, bands=BANDS, complete: bool = False) -> dict:
    classes = list(index["classes"])
    fps = float(index["fps"])
    W, H = int(index["width"]), int(index["height"])
    out = {"version": 1, "complete": bool(complete), "updated_until_s": index.get("processed_until_s"),
           "bands": [float(bands[0]), float(bands[1])], "step_s": 1.0, "lanes": [], "series": {}, "members": {},
           "transitions": []}
    lanes = [Lane(c, i) for i, c in enumerate(lanes_cfg)]
    if not lanes:
        return out
    cell = max(2.0, W / 480.0)
    rows_n, cols_n = int(np.ceil(H / cell)), int(np.ceil(W / cell))
    masks = [ln.mask(rows_n, cols_n, cell) for ln in lanes]
    integ = [np.pad(m.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0))) for m in masks]
    area = [max(1, int(m.sum())) for m in masks]
    person = {i for i, c in enumerate(classes) if c == "person"}
    nl = len(lanes)

    hist: dict[int, deque] = defaultdict(deque)          # tid -> (t, x, y, size)
    runs: dict[int, dict] = {}                           # tid -> current run
    seq: dict[int, list] = defaultdict(list)             # tid -> valid runs, in order
    last_seen: dict[int, float] = {}
    members = [[] for _ in range(nl)]
    sec = defaultdict(lambda: {"occ": np.zeros(nl), "n": 0, "now": np.zeros(nl), "kmh": np.zeros(nl), "kn": np.zeros(nl)})

    def close(tid):
        r = runs.pop(tid, None)
        if r is None or r["t1"] - r["t0"] < MIN_RUN_S or r["frames"] < 3:
            return
        kmh = r["ks"] / r["kn"] if r["kn"] else None
        cov = r["s1"] - r["s0"]
        rec = [tid, r["cls"], round(r["t0"], 2), round(r["t1"], 2), None if kmh is None else round(kmh, 1), round(cov, 3)]
        members[r["lane"]].append(rec)
        seq[tid].append((r["lane"], r["t0"], r["t1"]))

    for fi, rows in frames:
        t = fi / fps
        pts, sizes, kmh, tids, cls, foot = [], [], [], [], [], []
        for r in rows:
            tid, c, x1, y1, x2, y2, k10, flags = r[:8]
            if c in person or flags & 2:
                continue
            x, y, s = (x1 + x2) / 2.0, float(y2), max(x2 - x1, y2 - y1)
            h = hist[tid]
            h.append((t, x, y, s))
            while h and t - h[0][0] > HEADING_S + 0.5:
                h.popleft()
            pts.append((x, y)); sizes.append(s); tids.append(tid); cls.append(c)
            kmh.append(k10 / 10.0 if k10 >= 0 else np.nan)
            foot.append((x1, (y1 + y2) / 2.0, x2, y2))
            last_seen[tid] = t
        if pts:
            P = np.asarray(pts, float)
            head = np.zeros_like(P)
            moving = np.zeros(len(P), bool)
            for i, tid in enumerate(tids):
                h = hist[tid]
                j = 0
                while j < len(h) - 1 and t - h[j + 1][0] >= HEADING_S:
                    j += 1
                dx, dy = h[-1][1] - h[j][1], h[-1][2] - h[j][2]
                dist = float(np.hypot(dx, dy))
                if t - h[j][0] >= 0.25 and dist > 0.15 * sizes[i]:
                    head[i] = (dx / dist, dy / dist)
                    moving[i] = True
            best = assign(lanes, masks, cell, P, head, moving)
            # occupancy of each lane: covered share (all vehicles over it, whichever lane they use)
            F = np.asarray(foot, float) / cell
            fx1 = np.clip(F[:, 0].astype(int), 0, cols_n); fx2 = np.clip(np.ceil(F[:, 2]).astype(int), 0, cols_n)
            fy1 = np.clip(F[:, 1].astype(int), 0, rows_n); fy2 = np.clip(np.ceil(F[:, 3]).astype(int), 0, rows_n)
            S = sec[int(t)]
            S["n"] += 1
            for li in range(nl):
                I = integ[li]
                cov = (I[fy2, fx2] - I[fy1, fx2] - I[fy2, fx1] + I[fy1, fx1]).sum()
                S["occ"][li] += min(1.0, cov / area[li])
            for i, li in enumerate(best):
                if li < 0:
                    continue
                S["now"][li] += 1
                if np.isfinite(kmh[i]):
                    S["kmh"][li] += kmh[i]; S["kn"][li] += 1
                tid = tids[i]
                st, _ = lanes[li].locate(P[i:i + 1])
                r = runs.get(tid)
                if r is not None and r["lane"] != li:
                    close(tid)
                    r = None
                if r is None:
                    r = runs[tid] = {"lane": li, "cls": int(cls[i]), "t0": t, "t1": t, "frames": 0, "ks": 0.0, "kn": 0,
                                     "s0": float(st[0]), "s1": float(st[0])}
                r["t1"] = t
                r["frames"] += 1
                r["s0"], r["s1"] = min(r["s0"], float(st[0])), max(r["s1"], float(st[0]))
                if np.isfinite(kmh[i]):
                    r["ks"] += kmh[i]; r["kn"] += 1
        for tid in [k for k, r in runs.items() if t - r["t1"] > GAP_S]:
            close(tid)
        for tid in [k for k, v in last_seen.items() if t - v > 5.0]:
            hist.pop(tid, None); last_seen.pop(tid, None)
    for tid in list(runs):
        close(tid)

    # transitions between lanes (a vehicle's consecutive lanes, at most 3 s apart)
    trans = defaultdict(int)
    for tid, rs in seq.items():
        for (a, _, a1), (b, b0, _) in zip(rs, rs[1:]):
            if a != b and b0 - a1 <= 3.0:
                trans[(a, b)] += 1
    out["transitions"] = [[lanes[a].id, lanes[b].id, n] for (a, b), n in sorted(trans.items(), key=lambda x: -x[1])]

    # once-a-second series
    secs = sorted(sec)
    out["series"] = {"t": secs}
    for li, ln in enumerate(lanes):
        occ = [round(float(sec[s]["occ"][li] / max(1, sec[s]["n"])), 4) for s in secs]
        now = [round(float(sec[s]["now"][li] / max(1, sec[s]["n"])), 2) for s in secs]
        km = [round(float(sec[s]["kmh"][li] / sec[s]["kn"][li]), 1) if sec[s]["kn"][li] else None for s in secs]
        new = [0] * len(secs)
        pos = {s: i for i, s in enumerate(secs)}
        for m in members[li]:
            i = pos.get(int(m[2]))
            if i is not None:
                new[i] += 1
        out["series"][ln.id] = {"occ": occ, "now": now, "kmh": km, "new": new}
        mem = sorted(members[li], key=lambda m: (m[2], m[0]))
        out["members"][ln.id] = mem
        by_class: dict[str, int] = defaultdict(int)
        first_cls: dict[int, int] = {}
        for m in mem:                                     # each vehicle once, even if it came back
            first_cls.setdefault(m[0], m[1])
        for c in first_cls.values():
            by_class[classes[c] if c < len(classes) else "?"] += 1
        ks = [m[4] for m in mem if m[4] is not None]
        o = np.asarray(occ, float) if occ else np.zeros(0)
        band = np.where(o < bands[0], 0, np.where(o < bands[1], 1, 2)) if len(o) else np.zeros(0, int)
        travel = [m[3] - m[2] for m in mem if m[5] >= 0.6]
        g = ln.geometry()
        g["summary"] = {
            "vehicles": len({m[0] for m in mem}), "by_class": dict(sorted(by_class.items(), key=lambda x: -x[1])),
            "mean_kmh": round(float(np.mean(ks)), 1) if ks else None,
            "mean_occ": round(float(o.mean()), 4) if len(o) else 0.0, "peak_occ": round(float(o.max()), 4) if len(o) else 0.0,
            "band_share": [round(float((band == b).mean()), 3) if len(band) else 0.0 for b in range(3)],
            "mean_travel_s": round(float(np.mean(travel)), 1) if travel else None,
        }
        out["lanes"].append(g)
    return out


def build_file(overlay_dir, lanes_cfg=None, camera_id: str | None = None, complete: bool | None = None,
               bands=BANDS) -> dict | None:
    d = Path(overlay_dir)
    try:
        index = json.loads((d / "index.json").read_bytes())
    except (OSError, ValueError):
        return None
    if lanes_cfg is None and camera_id:
        from services.store import load_camera_cfg, load_env
        load_env()
        cfg = load_camera_cfg(camera_id)
        lanes_cfg, bands = cfg.lanes, tuple(cfg.paths.bands)
    lanes_cfg = lanes_cfg or []
    t0 = time.perf_counter()
    if not lanes_cfg:
        (d / FILE).unlink(missing_ok=True)               # no lanes drawn: no file
        return {"lanes": []}
    data = build(index, _frames(d, index.get("chunks", [])), lanes_cfg, bands,
                 bool(index.get("done")) if complete is None else complete)
    tmp = d / (FILE + ".tmp")
    tmp.write_bytes(json.dumps(data, separators=(",", ":")).encode())
    os.replace(tmp, d / FILE)
    log.info("lanes: %d lanes, %s vehicles, %.1f s", len(data["lanes"]),
             [l["summary"]["vehicles"] for l in data["lanes"]], time.perf_counter() - t0)
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("overlay", type=Path)
    ap.add_argument("--camera-id", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return 0 if build_file(a.overlay, camera_id=a.camera_id) is not None else 1


if __name__ == "__main__":
    sys.exit(main())
