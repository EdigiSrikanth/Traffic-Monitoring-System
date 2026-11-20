"""Video file helpers: probe, frame grab, CFR transcode, library listing."""
from __future__ import annotations

import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".ts", ".webm"}


def probe(path: str | Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,codec_name:format=duration,size",
         "-of", "json", str(path)], capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        raise ValueError(f"not a readable video: {out.stderr.strip()[:200]}")
    j = json.loads(out.stdout)
    if not j.get("streams"):
        raise ValueError("no video stream")
    s, f = j["streams"][0], j.get("format", {})
    r = Fraction(s.get("r_frame_rate", "0/1"))
    a = Fraction(s.get("avg_frame_rate") or "0/1")
    fps = float(r) if r else float(a)
    vfr = bool(a and r and abs(float(r) - float(a)) / float(r) > 0.01)
    dur = float(f.get("duration") or 0)
    return {"width": int(s["width"]), "height": int(s["height"]), "fps": round(fps, 3),
            "avg_fps": round(float(a), 3) if a else None, "vfr": vfr, "duration_s": round(dur, 2),
            "frames": int(s.get("nb_frames") or round(dur * fps)), "codec": s.get("codec_name"),
            "size_bytes": int(f.get("size") or 0)}


def has_dji_telemetry(path: str | Path) -> bool:
    """True if the subtitle track carries DJI flight telemetry (altitude, gimbal, GPS)."""
    try:
        out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:s:0", "-t", "2",
                              "-f", "srt", "-"], capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return False
    return "rel_alt" in out and "gb_pitch" in out


def grab_frame(path: str | Path, t: float = 0.0) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    try:
        if t > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, img = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, img = cap.read()
        if not ok:
            raise ValueError("cannot decode a frame")
        return img
    finally:
        cap.release()


def jpeg(img: np.ndarray, quality: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("jpeg encode failed")
    return buf.tobytes()


def transcode_cfr_cmd(src: str | Path, dst: str | Path, fps: float) -> list[str]:
    """Variable-frame-rate -> constant (speed = distance / time needs a true clock).
    CPU x264, once per upload: the GPU is reserved for AI."""
    return ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-map", "0:v:0", "-vsync", "cfr",
            "-r", f"{fps:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)]


def list_library(roots: list[Path], base: Path) -> list[dict]:
    out = []
    for root in roots:
        if not root.exists():
            continue
        found = []
        for d, _, files in os.walk(root, followlinks=True):     # samples/ holds symlinks
            found += [Path(d) / f for f in files]
        for p in sorted(found):
            if p.suffix.lower() in VIDEO_EXT and p.is_file():
                try:
                    rel = p.relative_to(base)
                except ValueError:
                    rel = p
                out.append({"path": str(rel), "name": p.name, "size_bytes": p.stat().st_size})
    return out
