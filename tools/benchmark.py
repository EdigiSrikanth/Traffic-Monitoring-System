"""Per-stage latency benchmark (spec sections 4, 13, 18).

    ./run.sh -m tools.benchmark configs/cameras/<cam>.yaml \
        --weights weights/yolo26x_traffic.pt weights/best_960_b4.engine --imgsz 960 1280 --frames 300

Runs the full Pipeline (detect, track, analytics, annotate) with no sinks or video
writer, after a warm-up, and prints p50/p95 per stage plus end-to-end FPS.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone

import numpy as np


def bench(cfg, weights: str, imgsz: int, frames: int, warmup: int = 20) -> dict:
    from core.detector import Detector
    from core.source import open_source
    from services.sink import Sink
    from services.worker import Pipeline

    cfg = cfg.model_copy(deep=True)
    cfg.model.weights, cfg.model.imgsz = weights, imgsz
    cfg.events.enabled = False
    src = open_source(cfg)
    det = Detector.from_cfg(cfg.model)
    pipe = Pipeline(cfg, Sink(), src.fps, src.width, src.height, datetime.now(timezone.utc), det)
    decode, total, n = [], [], 0
    it = iter(src)
    t_dec = time.perf_counter()
    for fr in it:
        decode.append((time.perf_counter() - t_dec) * 1000)
        t0 = time.perf_counter()
        pipe.process(fr.image, fr.ts, want_annotated=True)
        total.append((time.perf_counter() - t0) * 1000)
        n += 1
        if n == warmup:
            pipe.timer.t.clear(); decode.clear(); total.clear()
        if n >= frames + warmup:
            break
        t_dec = time.perf_counter()
    src.close()
    p = lambda v, q: round(float(np.percentile(v, q)), 2)
    stages = pipe.timer.summary() | {"decode": {"p50_ms": p(decode, 50), "p95_ms": p(decode, 95)},
                                     "pipeline_total": {"p50_ms": p(total, 50), "p95_ms": p(total, 95)}}
    fps = 1000.0 / np.mean(np.add(total, decode))
    return {"weights": weights, "imgsz": imgsz, "frames": len(total), "source_fps": round(src.fps, 2),
            "end_to_end_fps": round(float(fps), 1), "realtime": bool(fps >= src.fps), "stages": stages}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--weights", nargs="+")
    ap.add_argument("--imgsz", nargs="+", type=int)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--json", help="write results to this file")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    from core.config import load_camera
    cfg = load_camera(a.config)
    results = []
    for w in a.weights or [cfg.model.weights]:
        for s in a.imgsz or [cfg.model.imgsz]:
            r = bench(cfg, w, s, a.frames)
            results.append(r)
            st = r["stages"]
            print(f"{w:<40} imgsz={s:<5} {r['end_to_end_fps']:>6.1f} FPS (source {r['source_fps']})  "
                  + "  ".join(f"{k}={v['p50_ms']}/{v['p95_ms']}" for k, v in st.items()))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
