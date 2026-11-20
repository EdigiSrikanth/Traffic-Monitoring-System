"""Regression report over a set of clips (spec section 18).

    ./run.sh -m eval.run_all [eval/clips.yaml]

For each clip: run the pipeline (CSV sink, no video, MOT export), then score
whatever ground truth exists (counts, MOT tracks, GPS speed passes). Writes
eval/reports/<timestamp>.md + .json, with model, tracker and git commit, so model
or tracker changes are compared like for like. Exit code 1 if any clip fails a target.
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

from core.config import load_camera
from eval import count_eval, mot_metrics, speed_validation
from services.worker import run

ROOT = Path(__file__).resolve().parent.parent


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, timeout=5).stdout.strip() or "n/a"
    except Exception:
        return "n/a"


def eval_clip(c: dict, out_root: Path) -> dict:
    cfg = load_camera(ROOT / c["config"])
    cfg.events.snapshot_dir = str(out_root / "snapshots")
    out = out_root / cfg.id
    out.mkdir(parents=True, exist_ok=True)
    mot = out / "pred_mot.txt"
    summary = run(cfg, "csv", video=False, out_dir=str(out_root), mot_path=str(mot))
    res: dict = {"clip": c["name"], "model": cfg.model.weights, "imgsz": cfg.model.imgsz,
                 "tracker": cfg.tracker.type, "frames": summary["frames"],
                 "processing_fps": summary["processing_fps"], "source_fps": round(summary["source_fps"], 2),
                 "realtime": summary["processing_fps"] >= summary["source_fps"]}
    res["accept"] = res["realtime"]
    if c.get("gt_counts"):
        r = count_eval.compare(count_eval.load_pred(str(out / "crossings.csv")),
                               count_eval.load_gt(str(ROOT / c["gt_counts"])))
        res["counts"] = {k: r[k] for k in ("total_gt", "total_pred", "total_abs_error_pct",
                                           "class_abs_error_pct", "accept")}
        res["accept"] &= r["accept"]
    if c.get("gt_mot"):
        m = mot_metrics.evaluate(mot_metrics.load_mot(str(ROOT / c["gt_mot"]), True), mot_metrics.load_mot(str(mot)))
        m["accept"] = m["IDF1"] >= 0.75
        res["tracking"] = m
        res["accept"] &= m["accept"]
    if c.get("gps_passes"):
        import csv
        from datetime import datetime as dt
        with open(ROOT / c["gps_passes"]) as f:
            passes = [(dt.fromisoformat(r["pass_ts"]), float(r["gps_kmh"]), r.get("cls") or None)
                      for r in csv.DictReader(f)]
        s = speed_validation.report(speed_validation.match(
            passes, speed_validation.load_vehicles(str(out / "vehicles.csv")), 3.0))
        res["speed"] = s
        res["accept"] &= bool(s.get("accept"))
    res["ground_truth"] = [k for k in ("gt_counts", "gt_mot", "gps_passes") if c.get(k)]
    return res


def _verdict(r: dict) -> str:
    if not r["accept"]:
        return "NO"
    return "yes" if r["ground_truth"] else "real-time only (no ground truth)"


def to_markdown(results: list[dict], meta: dict) -> str:
    L = [f"# Evaluation report {meta['when']}", "",
         f"commit `{meta['commit']}` · {len(results)} clips · "
         f"{'FAILURES' if not all(r['accept'] for r in results) else 'all measured targets met'}"
         f"{'' if all(r['ground_truth'] for r in results) else ' (some clips have no ground truth: accuracy not measured)'}", "",
         "| Clip | Model | Tracker | FPS (src) | Count err % | IDF1 | MOTA | ID sw | Speed MAPE % | Pass |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in results:
        cnt, trk, spd = r.get("counts", {}), r.get("tracking", {}), r.get("speed", {})
        L.append(f"| {r['clip']} | {Path(r['model']).name}@{r['imgsz']} | {r['tracker']} | "
                 f"{r['processing_fps']} ({r['source_fps']}) | {cnt.get('total_abs_error_pct', '–')} | "
                 f"{trk.get('IDF1', '–')} | {trk.get('MOTA', '–')} | {trk.get('ID_switches', '–')} | "
                 f"{spd.get('mape_pct', '–')} | {_verdict(r)} |")
    L += ["", "Targets: counts <= 3 % total and <= 5 % per major class; IDF1 >= 0.75; speed MAPE < 5 %; "
          "processing at or above source FPS.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="?", default=str(ROOT / "eval" / "clips.yaml"))
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    clips = yaml.safe_load(open(a.clips))["clips"]
    when = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = ROOT / "out" / "eval" / when
    results = []
    for c in clips:
        print(f"== {c['name']}", flush=True)
        results.append(eval_clip(c, out_root))
    meta = {"when": when, "commit": git_commit()}
    rep = ROOT / "eval" / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / f"{when}.json").write_text(json.dumps({"meta": meta, "results": results}, indent=2, default=str))
    md = to_markdown(results, meta)
    (rep / f"{when}.md").write_text(md)
    print(md)
    sys.exit(0 if all(r["accept"] for r in results) else 1)


if __name__ == "__main__":
    main()
