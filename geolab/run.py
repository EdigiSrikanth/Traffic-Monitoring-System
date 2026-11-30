"""One Accuracy-lab job, end to end, in its own process:

    python -m geolab.run out/geolab/<job id>

  1. in parallel: telemetry from the subtitle track AND the binary meta stream (merged and
     compared), a browser-playable 720p copy of the video (proxy.mp4), and detection +
     tracking of every vehicle (YOLO + ByteTrack)
  2. height above the road, old logic and new logic
  3. ground placement of every vehicle 10x a second, old and new (+ OSM road fit, flyovers,
     snapping for the new one)
  4. the side-by-side video (render.mp4)

Files in the job folder: job.json (state / stage / progress), telemetry.json, result.json,
proxy.mp4, render.mp4, log.txt. Nothing is written to the database or the main app's folders.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

log = logging.getLogger("geolab")


class Job:
    def __init__(self, d: Path):
        self.d = d
        self.f = d / "job.json"
        self.lock = threading.Lock()

    def read(self) -> dict:
        return json.loads(self.f.read_text())

    def update(self, **kw):
        with self.lock:
            j = self.read()
            j.update(kw)
            tmp = self.f.with_suffix(".tmp")
            tmp.write_text(json.dumps(j, indent=1))
            os.replace(tmp, self.f)

    def stage(self, name: str, progress: float):
        self.update(stage=name, progress=round(float(progress), 3))


def _series(tele: dict, every_s: float = 1.0) -> list:
    """Merged telemetry once a second for the page: t, lat, lon, rel_alt, abs_alt, gimbal yaw / pitch, focal, zoom."""
    t = tele["t"]
    k = np.searchsorted(t, np.arange(t[0], t[-1] + 1e-6, every_s))
    k = np.clip(k, 0, len(t) - 1)
    return [[round(float(t[i]), 2), round(float(tele["lat"][i]), 7), round(float(tele["lon"][i]), 7),
             round(float(tele["rel_alt"][i]), 2), round(float(tele["abs_alt"][i]), 2), round(float(tele["yaw"][i]) % 360, 1),
             round(float(tele["pitch"][i]), 1), round(float(tele["focal"][i]), 1), round(float(tele["zoom"][i]), 2)] for i in k]


def run(d: Path) -> None:
    from core import selfcal
    from core.telemetry import read_camera_model
    from geolab import detect, geometry, render, telemetry
    job = Job(d)
    j = job.read()
    src = d / j["source"]
    p = j.get("params") or {}
    selfcal.CACHE_DIR = d / "cache"                 # never the main app's calibration cache
    job.update(state="running", started=time.strftime("%Y-%m-%dT%H:%M:%S"), stage="telemetry", progress=0.0)

    # 1. telemetry, proxy and detection in parallel
    tele_box: dict = {}

    def read_tele():
        try:
            tele_box["v"] = telemetry.read(str(src))
        except Exception as exc:
            tele_box["err"] = exc
    th = threading.Thread(target=read_tele)
    th.start()
    proxy = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-i", str(src), *(["-ss", str(p["start_s"])] if p.get("start_s") else []),
                              *(["-to", str(p["end_s"])] if p.get("end_s") else []), "-vf", "scale=-2:720", "-c:v", "libx264",
                              "-preset", "veryfast", "-crf", "26", "-an", "-movflags", "+faststart", str(d / "proxy.mp4")],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    job.stage("detecting vehicles", 0.0)
    det = detect.detect_and_track(str(src), p.get("start_s") or 0.0, p.get("end_s"),
                                  progress=lambda x: job.stage("detecting vehicles", x))
    th.join()
    if "err" in tele_box:
        raise tele_box["err"]
    tele, rep = tele_box["v"]
    if tele is None:
        raise RuntimeError("this video has no DJI telemetry (neither a subtitle track nor a DJI meta stream)")
    (d / "telemetry.json").write_text(json.dumps({"report": rep, "series": _series(tele),
                                                  "columns": ["t", "lat", "lon", "rel_alt", "abs_alt", "gimbal_yaw",
                                                              "gimbal_pitch", "focal_mm", "zoom"]}))

    # 2. heights
    job.stage("height above the road", 0.0)
    model = read_camera_model(str(src))
    fps = det["fps"]
    t0, t1 = det["first_frame"] / fps, det["last_frame"] / fps
    hts = geometry.heights(str(src), tele, det["rows"], det["classes"], fps, det["width"], det["height"], model,
                           t0, t1, p.get("takeoff_height_m"))
    log.info("heights: %s", hts)

    # 3. placement
    job.stage("placing vehicles on the map", 0.0)
    placed = geometry.place(det, tele, hts, model, progress=lambda x: job.stage("placing vehicles on the map", x))
    result = {"heights": hts, **placed, "video": {"fps": fps, "width": det["width"], "height": det["height"],
                                                  "start_s": round(t0, 3), "end_s": round(t1, 3), "camera_model": model}}
    (d / "result.json").write_text(json.dumps(result, separators=(",", ":")))

    # 4. side-by-side video
    job.stage("rendering the comparison video", 0.0)
    info = render.render(str(src), det, placed, hts, d / "render.mp4",
                         progress=lambda x: job.stage("rendering the comparison video", x))
    proxy.wait()
    summary = {"heights": {k: hts[k] for k in ("old", "new")}, "rel_alt_m": hts["rel_alt_m"],
               "accuracy": placed["accuracy"], "osm": placed["osm"], "flyover_tracks": placed["flyover_tracks"],
               "alignment": {k: (v and {x: v.get(x) for x in ("theta_deg", "shift_en", "on_road_before", "on_road_after", "applied")})
                             for k, v in placed["alignment"].items()},
               "telemetry": rep.get("source"), "render": info, "tracks": len({r[0] for rr in det["rows"].values() for r in rr})}
    job.update(state="done", stage="done", progress=1.0, finished=time.strftime("%Y-%m-%dT%H:%M:%S"), summary=summary,
               proxy=(d / "proxy.mp4").exists() and proxy.returncode == 0)


def main(argv=None) -> int:
    d = Path((argv or sys.argv[1:])[0]).resolve()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s",
                        handlers=[logging.FileHandler(d / "log.txt"), logging.StreamHandler()])
    job = Job(d)
    try:
        run(d)
        return 0
    except Exception as exc:
        log.error("job failed: %s\n%s", exc, traceback.format_exc())
        job.update(state="failed", error=str(exc)[:500], finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
        return 1


if __name__ == "__main__":
    sys.exit(main())
