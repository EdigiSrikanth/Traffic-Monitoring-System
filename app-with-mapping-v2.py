"""
Live Drone Analytics v2 — Single FastAPI Application
Unified Legend UI with Frame-Count-Based Averaging + Configurable Output FPS

v7 change: per-object geolocation tracker rewritten (grid-snap + adaptive
EMA still/move lock + IOU/velocity-gated matching + edge hysteresis) to
stop still objects' lat/lon from drifting and to cut down on track_id churn
for the 3D-sim use case. See the "Per-Object Geo-Tracking v2" section below.

Workflow:
  POST /drone-analytics  {action, stream_pull_url, stream_push_url, ai_engine, data_endpoint}
    - start → background thread: OpenCV → YOLO → AI Engine → FFmpeg push + metadata send
    - stop  → signal thread exit → release all resources

AI Engines:
  - people_count  (only people classes)
  - vehicle_count (only vehicle classes)
  - all_count     (people + vehicles)
  - none          (passthrough, no AI)

Backend (detection/streaming) and UI (legend overlay) are cleanly separated.
"""

# Reduce GPU memory fragmentation on long-running CUDA workloads. Must be set
# before torch initializes its CUDA allocator, so this happens before any
# torch/ultralytics import below.
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import glob
import json
import math
import time
import queue
import uuid
import threading
import logging
import shutil
import tempfile
import re
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import requests
import subprocess
import torch
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Header, UploadFile, File, BackgroundTasks
from fastapi.responses import FileResponse
from pydantic import BaseModel
from ultralytics import YOLO

from urllib.parse import urlparse

from digipin import encode as digipin_encode

# ---------------------------------------------------------------------------
# Mapping subsystem (NEW) — Scene generation + independent renderer.
# `mapping/` is a sibling package to this app module; nothing under it
# reaches back into this module except through the plain dicts passed
# into build_scene_frame() below, so it stays reusable outside FastAPI.
# ---------------------------------------------------------------------------
from mapping.scene.schema import DispType, SceneMeta, scene_frame_to_dict, scene_meta_to_dict
from mapping.scene.builder import build_scene_frame, TrackMotionHistory, ClassCountWindow
from mapping.renderer.density_renderer import render_density_video, render_both_modes, RendererError

# Photogrammetry / geolocation (sibling module — deploy alongside this file).
from drone_geoloc import (
    GeolocConfig, TrackerConfig, TelemetrySeries, LocalENU, GroundProjector, GeoKalmanTracker,
    REQUIRED_TEL_FIELDS as GEOLOC_REQUIRED_TEL_FIELDS,
    extract_dji_telemetry as geoloc_extract_dji_telemetry,
    pixel_to_latlon as geoloc_pixel_to_latlon,
    compute_fov_footprint as geoloc_compute_fov_footprint,
)

SRS_RTMP_PORT     = int(os.getenv("SRS_RTMP_PORT", "1935"))
SRS_HTTP_FLV_PORT = int(os.getenv("SRS_HTTP_FLV_PORT", "8080"))

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

load_dotenv()

MODEL_PATH         = os.getenv("MODEL_PATH")
CONF_THRESHOLD     = float(os.getenv("CONF_THRESHOLD", "0.2"))
PERSON_CLASS_ID    = int(os.getenv("PERSON_CLASS_ID", "0"))
VEHICLE_CLASS_IDS  = list(map(int, os.getenv("VEHICLE_CLASS_IDS", "1,2,3,4,5,6,7,8").split(",")))
API_KEYS           = json.loads(os.getenv("API_KEYS", "{}"))
LOG_DIR            = os.getenv("LOG_DIR", "logs")

OUTPUT_FPS         = int(os.getenv("OUTPUT_FPS", "30"))
SHOW_PEOPLE        = os.getenv("SHOW_PEOPLE", "yes").strip().lower() == "yes"
SHOW_VEHICLE       = os.getenv("SHOW_VEHICLE", "yes").strip().lower() == "yes"
LEGEND_POSITION    = os.getenv("LEGEND_POSITION", "bottom-left").strip().lower()
LEGEND_SIZE        = os.getenv("LEGEND_SIZE", "medium").strip().lower()

# Server bind settings, used only by the `python3 app_v4.py` entry point below
# (irrelevant if you launch via `uvicorn app_v4:app` instead).  This app must
# stay single-process: the YOLO model and the _streams registry both live in
# process memory, so multiple worker processes would each load their own
# copy of the model (multiplying VRAM) and would not share active streams.
SERVER_HOST        = os.getenv("SERVER_HOST", "0.0.0.0")
SERVER_PORT        = int(os.getenv("SERVER_PORT", "8074"))

# ---------------------------------------------------------------------------
# Inference / performance tuning (defaults reproduce the original behaviour
# exactly; override via env to trade accuracy for lower VRAM/CPU if desired)
# ---------------------------------------------------------------------------

DEVICE             = os.getenv("DEVICE", "0")
IOU_THRESHOLD      = float(os.getenv("IOU_THRESHOLD", "0.7"))   # ultralytics default
MAX_DET            = int(os.getenv("MAX_DET", "300"))            # ultralytics default
HALF_PRECISION     = os.getenv("HALF_PRECISION", "no").strip().lower() == "yes"
# Ultralytics deprecated the half= kwarg in favor of quantize=16 (fp16) /
# quantize=32 (fp32, the original default here). Keep the HALF_PRECISION
# env var as the user-facing toggle, translate it to the new API internally.
QUANTIZE           = 16 if HALF_PRECISION else 32
_imgsz_env         = os.getenv("IMGSZ", "640").strip()
IMGSZ              = int(_imgsz_env) if _imgsz_env else None      # None = ultralytics auto

# Thread caps to stop OpenCV/PyTorch from oversubscribing CPU cores against
# each other on a single-stream worker. Safe to raise via env if throughput
# (not CPU usage) is the priority.
CV2_NUM_THREADS    = int(os.getenv("CV2_NUM_THREADS", "1"))
TORCH_NUM_THREADS  = int(os.getenv("TORCH_NUM_THREADS", "1"))

# Bounded queue for the async output writer. Keeps RAM stable under sustained
# network/FFmpeg backpressure instead of growing without limit.
OUTPUT_QUEUE_SIZE  = int(os.getenv("OUTPUT_QUEUE_SIZE", "30"))

# --- Multiple-stream tunables (ported from app.py) ------------------------
# Number of YOLO model replicas loaded into GPU memory.  Each replica has its
# own lock, so multiple stream threads can run inference in parallel instead of
# serialising through a single _inference_lock.  2 replicas = 2 concurrent
# GPU forward passes; raise if you have VRAM for more.
MODEL_REPLICAS     = int(os.getenv("MODEL_REPLICAS", "2"))

# Adaptive frame-skip thresholds: when the output writer queue backs up
# (depth > ADAPTIVE_SKIP_THRESHOLD), the capture loop dynamically increases
# frame_step up to ADAPTIVE_SKIP_MAX so it stops producing frames faster than
# the encoder can consume them — preventing backpressure from stalling the
# entire pipeline.
ADAPTIVE_SKIP_THRESHOLD = int(os.getenv("ADAPTIVE_SKIP_THRESHOLD", "10"))
ADAPTIVE_SKIP_MAX       = int(os.getenv("ADAPTIVE_SKIP_MAX", "10"))

# Telemetry JSONL logging interval (milliseconds) for /process-video
LOG_TELE_NTH_MS    = int(os.getenv("LOG_TELE_NTH_MS", "1000"))

# Number of processed frames per legend/metadata averaging window. Replaces
# the previous wall-clock 5-second window: input stream frame delivery is
# not perfectly steady (network jitter, decode stalls), so a wall-clock
# window can close after a wildly different number of frames each time,
# which skews the average and can desync the header total from the sum of
# individual class rows. Counting frames instead of seconds makes every
# window's average computed over the exact same number of samples, so the
# legend total and per-class breakdown are always consistent, and results
# are reproducible regardless of stream timing hiccups.
AVERAGING_WINDOW_FRAMES = int(os.getenv("AVERAGING_WINDOW_FRAMES", "150"))

# 5-second averaging window in *frames*, derived from the stream/video's
# actual fps rather than assuming 30fps. 150 frames is only a true 5-second
# window when the source is 30fps; a 25fps or 50fps source needs a
# different frame count to still mean "every 5 seconds". If
# AVERAGING_WINDOW_FRAMES is explicitly set via env, that exact frame count
# is honoured as before (manual override takes precedence).
def _averaging_window_for_fps(input_fps: float) -> int:
    try:
        fps = float(input_fps)
        if fps > 0:
            return max(1, round(5.0 * fps))
    except (TypeError, ValueError):
        pass
    return AVERAGING_WINDOW_FRAMES

# Base directory for telemetry JSONL logs
TELEMETRY_LOG_DIR  = os.getenv("TELEMETRY_LOG_DIR", "output_telemetry_logs")

# Base directory for per-interval camera FOV ground-footprint JSON files
# (used only by /process-video; written alongside the existing telemetry
# JSONL logs, does not replace them)
FOOTPRINT_LOG_DIR  = os.getenv(
    "FOOTPRINT_LOG_DIR",
    "/opt/rohitt/31-Live-Drone-Analysis/digipin-integration/Output_lat_long",
)

# ---------------------------------------------------------------------------
# BotSort tracking configuration — activates ultralytics' BoT-SORT tracker
# for stable unique object IDs across frames.  The project-local
# botsort.yaml in the repo root is the canonical config; env vars below
# are convenience overrides for the few most-tuned knobs.
# ---------------------------------------------------------------------------
BOTSORT_TRACKER_YAML  = os.getenv("BOTSORT_TRACKER_YAML", "botsort.yaml")
BOTSORT_GMC_METHOD    = os.getenv("BOTSORT_GMC_METHOD", "sparseOptFlow")
BOTSORT_WITH_REID     = os.getenv("BOTSORT_WITH_REID", "True").strip().lower() == "true"

# ---------------------------------------------------------------------------
# Detection history — controls how long previously detected objects are
# shown as fading markers on the live video output.
# ---------------------------------------------------------------------------
DETECTION_HISTORY_TTL_MS  = int(os.getenv("DETECTION_HISTORY_TTL_MS", "10000"))
MAX_HISTORY_ENTRIES       = int(os.getenv("MAX_HISTORY_ENTRIES", "300"))

# ---------------------------------------------------------------------------
# Mapping renderer TTL overrides — how long (ms) detections persist on the
# GIS map before being evicted.  Passed to the Node renderer templates.
# ---------------------------------------------------------------------------
DENSITY_DOT_TTL_MS  = int(os.getenv("DENSITY_DOT_TTL_MS", "30000"))
OBJECTS_DOT_TTL_MS  = int(os.getenv("OBJECTS_DOT_TTL_MS", "25000"))

cv2.setNumThreads(CV2_NUM_THREADS)
try:
    torch.set_num_threads(max(1, TORCH_NUM_THREADS))
except Exception:
    pass

# ---------------------------------------------------------------------------
# DJI / non-standard FLV stream compatibility
# ---------------------------------------------------------------------------
# DJI drones (and some other FPV systems) produce FLV streams with:
#   - Non-increasing DTS (duplicate timestamps on SEI NAL units)
#   - Unknown SEI NAL unit types (e.g. DJI proprietary type 245)
#   - Missing pictures in access units
#
# Setting these options via the OPENCV_FFMPEG_CAPTURE_OPTIONS environment
# variable tells the FFmpeg FLV demuxer inside OpenCV to be more tolerant.
# The env var must be set before the first cv2.VideoCapture() call.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "fflags;+discardcorrupt+genpts+igndts"
    "|err_detect;ignore_err"
    "|analyzeduration;10000000"
    "|probesize;10000000"
    "|max_delay;500000"
    "|reconnect;1"
    "|reconnect_streamed;1"
    "|reconnect_delay_max;5",
)

# ---------------------------------------------------------------------------
# DJI relay (live stream normalisation) — ported from app.py
# ---------------------------------------------------------------------------
# The capture-option tolerance above lets OpenCV survive a broken DJI stream
# (drop corrupt packets, ignore decode errors) but it cannot remove DJI's
# proprietary SEI NAL units or fix a bogus reported fps. When enabled, a
# small FFmpeg relay process sits between the raw DJI RTMP/FLV source and
# this app: it decodes + re-encodes the stream, which strips proprietary
# NAL units and pins the output to a known-good fps, before this app's
# cv2.VideoCapture / _FFmpegFallbackReader ever opens it. Only used for
# live remote sources (rtmp/rtsp/http/https); local video files are
# untouched.
DJI_RELAY_ENABLED = os.getenv("DJI_RELAY_ENABLED", "yes").strip().lower() == "yes"
DJI_RELAY_OUTPUT_SUFFIX = os.getenv("DJI_RELAY_OUTPUT_SUFFIX", "-dji-relay")
# +discardcorrupt+genpts only — deliberately NO +igndts on the relay input.
# +igndts re-derives timing from wall-clock packet intervals; on DJI streams
# that can compute ~1000 fps, which overflows FLV's 32-bit ms timestamp
# field and causes "[flv] Packet mismatch" / a black output. The relay
# re-encodes, so +genpts alone is enough to fill missing PTS values.
# +igndts stays only in OPENCV_FFMPEG_CAPTURE_OPTIONS above, which reads
# the already-clean relay output (correct timestamps by then).
DJI_RELAY_INPUT_FFLAGS = os.getenv("DJI_RELAY_INPUT_FFLAGS", "+discardcorrupt+genpts")
DJI_RELAY_RECONNECT_DELAY_MAX = int(os.getenv("DJI_RELAY_RECONNECT_DELAY_MAX", "5"))
DJI_RELAY_ANALYZEDURATION = int(os.getenv("DJI_RELAY_ANALYZEDURATION", "10000000"))  # microseconds
DJI_RELAY_PROBESIZE = int(os.getenv("DJI_RELAY_PROBESIZE", "10000000"))              # bytes
# Re-encoding strips DJI's proprietary SEI NAL units (type 245), the cause
# of "missing picture in access unit" errors downstream. ultrafast+
# zerolatency keeps added latency under ~50 ms even on CPU.
DJI_RELAY_REENCODE = os.getenv("DJI_RELAY_REENCODE", "yes").strip().lower() == "yes"
DJI_RELAY_VIDEO_CODEC = os.getenv("DJI_RELAY_VIDEO_CODEC", "libx264")
DJI_RELAY_PRESET = os.getenv("DJI_RELAY_PRESET", "ultrafast")
DJI_RELAY_TUNE = os.getenv("DJI_RELAY_TUNE", "zerolatency")
DJI_RELAY_CRF = os.getenv("DJI_RELAY_CRF", "23")  # quality: 0=lossless, 51=worst
# Force a known-good output fps. DJI streams often report bogus values
# (commonly ~1000) derived from non-standard timestamps; without this the
# encoder inherits that rate and overflows FLV timestamps.
DJI_RELAY_OUTPUT_FPS = os.getenv("DJI_RELAY_OUTPUT_FPS", "25")
# Seconds to wait after starting the relay before this app opens it. Gives
# the relay time to handshake with SRS, probe the stream, and push its
# first keyframe before cv2's own connection attempt.
DJI_RELAY_SETTLE = float(os.getenv("DJI_RELAY_SETTLE", "8"))

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

Path(LOG_DIR).mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(Path(LOG_DIR) / "server.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# YOLO model replicas (ported from app.py for multi-stream parallelism)
# ---------------------------------------------------------------------------
# Load N copies of the same YOLO model, each with its own lock.  Multiple
# stream threads can run GPU inference on different replicas simultaneously
# instead of serialising through a single _inference_lock.  The original
# `model` reference is kept for class-name lookups (model.names) since all
# replicas are identical.

log.info("Loading %d YOLO model replica(s) from %s ...", MODEL_REPLICAS, MODEL_PATH)

_model_replicas = []
_model_replica_locks = []
for _ri in range(MODEL_REPLICAS):
    _m = YOLO(MODEL_PATH)
    _model_replicas.append(_m)
    _model_replica_locks.append(threading.Lock())
    log.info("  Replica %d loaded. Classes: %s", _ri, _m.names)

# Keep a convenience alias for code that only needs class names (e.g.
# _detect_filtered).  All replicas share the same names.
model = _model_replicas[0]

_warmup_frame = np.zeros((640, 640, 3), dtype=np.uint8)
for _ri, _m in enumerate(_model_replicas):
    try:
        with torch.inference_mode():
            _m.predict(_warmup_frame, device=DEVICE, quantize=QUANTIZE, verbose=False)
        log.info("  Replica %d warm-up complete", _ri)
    except Exception as exc:
        log.warning("  Replica %d warm-up skipped: %s", _ri, exc)

_replica_counter = 0
_replica_counter_lock = threading.Lock()


def _acquire_model_replica():
    """Round-robin assign a YOLO model replica and its lock to the caller."""
    global _replica_counter
    with _replica_counter_lock:
        idx = _replica_counter % len(_model_replicas)
        _replica_counter += 1
    return _model_replicas[idx], _model_replica_locks[idx]

# Reused HTTP session for metadata delivery (connection pooling instead of a
# fresh TCP/TLS handshake on every metadata send).
_http_session = requests.Session()

# Build raw class name → display group key mapping for UI legend aggregation
RAW_NAME_TO_GROUP = {}
for cls_id, group_key in {
    0: "person",
    1: "two_wheeler",
    2: "four_wheeler",
    3: "four_wheeler",
    4: "six_plus_wheeler",
    5: "three_wheeler",
    6: "three_wheeler",
    7: "six_plus_wheeler",
    8: "two_wheeler",
}.items():
    if cls_id in model.names:
        RAW_NAME_TO_GROUP[model.names[cls_id]] = group_key

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(title="Live Drone Analytics v2")

# ---------------------------------------------------------------------------
# Global state — supports multiple concurrent streams, each identified by a
# stream_id. One shared YOLO model instance is used for all streams (keeps
# VRAM flat regardless of stream count); _inference_lock serializes only the
# actual GPU forward pass, everything else per stream runs fully in parallel.
# ---------------------------------------------------------------------------

_streams: dict = {}    # stores information about all currently running streams stream_id -> {"thread", "state", "config"}
_streams_lock = threading.Lock()
_inference_lock = threading.Lock()

MAX_CONCURRENT_STREAMS = int(os.getenv("MAX_CONCURRENT_STREAMS", "8"))

# ---------------------------------------------------------------------------
# Request model
# ---------------------------------------------------------------------------

class DroneAnalyticsRequest(BaseModel):
    action: str
    stream_id: str | None = None
    stream_pull_url: str | None = None
    stream_push_url: str | None = None
    ai_engine: str | None = None
    data_endpoint: str | None = None

# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

def validate_api_key(api_key: str) -> None:
    if api_key not in API_KEYS.values():
        raise HTTPException(status_code=401, detail="Invalid API Key")

# ---------------------------------------------------------------------------
# Colours (BGR for OpenCV)
# ---------------------------------------------------------------------------

COLOR_CARD_BG       = (0, 0, 0)
COLOR_CARD_BORDER   = (147, 20, 255)
COLOR_TEXT_PRIMARY  = (147, 20, 255)
COLOR_TEXT_SECONDARY = (50, 50, 50)
COLOR_MARKER        = (200, 255, 50)

# ---------------------------------------------------------------------------
# Class-ID → display-group mapping (visualization/legend only)
# ---------------------------------------------------------------------------

CLASS_ID_GROUPS = {
    0: "person",
    1: "two_wheeler",
    2: "four_wheeler",
    3: "four_wheeler",
    4: "six_plus_wheeler",
    5: "three_wheeler",
    6: "three_wheeler",
    7: "six_plus_wheeler",
    8: "two_wheeler",
}

# Group → {label, colour (BGR)}
GROUP_DISPLAY = {
    "person":           {"label": "Person",  "color": (108, 255, 108)},
    "two_wheeler":       {"label": "2-W",     "color": (0, 215, 255)},
    "three_wheeler":     {"label": "3-W",     "color": (0, 0, 255)},
    "four_wheeler":      {"label": "4-W",     "color": (208, 224, 63)},
    "six_plus_wheeler":  {"label": "6+ W",    "color": (226, 43, 138)},
}

# Which legend groups to show for each AI engine
ENGINE_LEGEND_GROUPS = {
    "vehicle_count": ["two_wheeler", "three_wheeler", "four_wheeler", "six_plus_wheeler"],
    "people_count":  ["person"],
    "all_count":     ["person", "two_wheeler", "three_wheeler", "four_wheeler", "six_plus_wheeler"],
    "none":          [],
}

# ---------------------------------------------------------------------------
# Allowed engines based on SHOW_PEOPLE / SHOW_VEHICLE env vars
# ---------------------------------------------------------------------------

ALLOWED_ENGINES = ["none"]
if SHOW_PEOPLE:
    ALLOWED_ENGINES.append("people_count")
if SHOW_VEHICLE:
    ALLOWED_ENGINES.append("vehicle_count")
if SHOW_PEOPLE and SHOW_VEHICLE:
    ALLOWED_ENGINES.append("all_count")

# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def _rounded_rect_mask(h, w, r):
    """Return a uint8 mask (h×w) with filled rounded corners of radius r."""
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(mask, (r, 0), (w - 1 - r, h - 1), 255, -1)
    cv2.rectangle(mask, (0, r), (w - 1, h - 1 - r), 255, -1)
    for cx, cy in [(r, r), (w - 1 - r, r), (r, h - 1 - r), (w - 1 - r, h - 1 - r)]:
        cv2.ellipse(mask, (cx, cy), (r, r), 0, 0, 360, 255, -1)
    return mask



def _resolve_group(cls_id):
    """Map a raw class id to its display group key (colour/legend only)."""
    return CLASS_ID_GROUPS.get(cls_id)


def _draw_pin_marker(frame, x1, y1, x2, y2, scale, cls_id):
    """Draw detection pin/dot with per-group colour and glossy highlight."""
    if cls_id == PERSON_CLASS_ID:
        cx = (x1 + x2) // 2
        cy = y1
    else:
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

    r = max(2, int(6 * 0.6 * scale))
    group = _resolve_group(cls_id)
    dot_color = GROUP_DISPLAY[group]["color"] if group in GROUP_DISPLAY else COLOR_MARKER

    cv2.circle(frame, (cx, cy), r + 1, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), r, dot_color, -1, cv2.LINE_AA)

    hl_r = max(1, int(r * 0.45))
    hl_offset = max(1, int(r * 0.3))
    hl_cx, hl_cy = cx - hl_offset, cy - hl_offset

    H, W = frame.shape[:2]
    x0 = max(0, hl_cx - hl_r - 1)
    y0 = max(0, hl_cy - hl_r - 1)
    x1b = min(W, hl_cx + hl_r + 1)
    y1b = min(H, hl_cy + hl_r + 1)
    if x1b > x0 and y1b > y0:
        roi = frame[y0:y1b, x0:x1b]
        roi_overlay = roi.copy()
        cv2.circle(roi_overlay, (hl_cx - x0, hl_cy - y0), hl_r, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.addWeighted(roi_overlay, 0.35, roi, 0.65, 0, roi)
        frame[y0:y1b, x0:x1b] = roi


def _draw_detection_trail(frame, history, current_ts_ms, scale):
    """Draw fading dots for historical detections within the TTL window.

    Each dot's opacity and radius shrink linearly with age so recently
    detected objects appear brighter and older ones fade away.
    """
    if not history:
        return
    H, W = frame.shape[:2]
    ttl = max(1, DETECTION_HISTORY_TTL_MS)

    for entry in history:
        age_ms = current_ts_ms - entry["timestamp_ms"]
        if age_ms > ttl:
            continue
        age_frac = age_ms / ttl  # 0 = just now, 1 = about to expire
        alpha = max(0.04, 0.55 * (1.0 - age_frac))
        r = max(1, int(3 * scale * (1.0 - age_frac * 0.6)))

        for det in entry["detections"]:
            if len(det) >= 7:
                x1, y1, x2, y2 = det[:4]
                cls_id = det[4]
            else:
                x1, y1, x2, y2, cls_id = det[:5]
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            group = _resolve_group(cls_id)
            color = GROUP_DISPLAY[group]["color"] if group in GROUP_DISPLAY else (200, 255, 50)

            # Blend colour with frame background for alpha effect
            roi_x0 = max(0, cx - r - 1)
            roi_y0 = max(0, cy - r - 1)
            roi_x1 = min(W, cx + r + 2)
            roi_y1 = min(H, cy + r + 2)
            if roi_x1 <= roi_x0 or roi_y1 <= roi_y0:
                continue
            roi = frame[roi_y0:roi_y1, roi_x0:roi_x1]
            overlay = roi.copy()
            cv2.circle(overlay, (cx - roi_x0, cy - roi_y0), r, color, -1, cv2.LINE_AA)
            cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)
            frame[roi_y0:roi_y1, roi_x0:roi_x1] = roi


# ---------------------------------------------------------------------------
# Unified UI — draws the entire count legend overlay
# Separated entirely from backend logic. Single function for all UI drawing.
# ---------------------------------------------------------------------------

def _draw_ui_overlay(frame, ai_engine, avg_counts):
    """
    Draw the complete count legend panel with per-class breakdown.

    Format:
      ┌─────────────────────────────┐
      │       CATEGORY : N          │
      │─────────────────────────────│
      │ ● ClassName  - NN           │
      │ ● ClassName  - NN           │
      └─────────────────────────────┘

    Position controlled by LEGEND_POSITION env var (top-left, top-right,
    bottom-left, bottom-right).  Size controlled by LEGEND_SIZE env var
    (small, medium, large).  All count values come from the
    AVERAGING_WINDOW_FRAMES-frame averaging window, with each class
    pre-rounded to an int before this function ever sees it, so per-class
    rows and the header total are always in sync.
    """
    H, W = frame.shape[:2]

    groups = ENGINE_LEGEND_GROUPS.get(ai_engine, [])
    if not groups:
        return

    # Aggregate raw class-name counts into display-group counts
    group_counts = {}
    for raw_name, cnt in avg_counts.items():
        gk = RAW_NAME_TO_GROUP.get(raw_name)
        if gk and gk in groups:
            group_counts[gk] = group_counts.get(gk, 0) + cnt

    # avg_counts arrives with each raw class already rounded to an int by
    # the caller (per-frame-window averaging). Summing pre-rounded ints
    # into groups, then rounding the group sum (a no-op on an int), keeps
    # the header total always exactly equal to the sum of the per-class
    # rows shown below it.
    group_counts = {g: int(round(v)) for g, v in group_counts.items()}
    total = sum(group_counts.values())

    # Category title
    titles = {
        "people_count":  "PEOPLE",
        "vehicle_count": "VEHICLE",
        "all_count":     "TOTAL",
    }
    title = titles.get(ai_engine, "COUNT")

    # Size factor
    sf = {"small": 0.7, "medium": 1.0, "large": 1.3}.get(LEGEND_SIZE, 1.0)

    # Font and layout constants (scaled to frame size)
    base = 720.0
    scale = min(W, H) / base * sf
    font = cv2.FONT_HERSHEY_SIMPLEX
    # Larger, bolder font sizes than before
    font_scale_header = max(0.56, 0.72 * scale)
    font_scale_row   = max(0.46, 0.58 * scale)
    thick_header = max(2, int(2 * scale))
    thick_row    = max(2, int(1.6 * scale))

    pad     = max(10, int(14 * scale))
    row_h   = max(20, int(26 * scale))
    sw_r    = max(4, int(7 * scale))
    sep_h   = max(1, int(1 * scale))

    # Measure text widths
    def _tw(text, fs, th):
        (w, _), _ = cv2.getTextSize(text, font, fs, th)
        return w

    header_text = f"{title} : {total}"

    # Measure label column and count column separately so counts align
    max_label_w = 0
    max_count_w = 0
    dash_w = _tw(" - ", font_scale_row, thick_row)
    for g in groups:
        cnt   = int(round(group_counts.get(g, 0)))
        label = GROUP_DISPLAY[g]["label"]
        max_label_w = max(max_label_w, _tw(label, font_scale_row, thick_row))
        max_count_w = max(max_count_w, _tw(f"{cnt:02d}", font_scale_row, thick_row))

    row_content_w = max_label_w + dash_w + max_count_w
    max_w = max(_tw(header_text, font_scale_header, thick_header), row_content_w)

    # Box inner dimensions (total row removed)
    inner_w = max_w + sw_r * 2 + pad * 2
    inner_h = pad + row_h                     # header
    inner_h += sep_h + pad // 3               # separator
    inner_h += row_h * len(groups)            # class rows
    inner_h += pad                            # bottom

    border_thick = max(2, int(2 * scale))
    box_w = inner_w + border_thick * 2
    box_h = inner_h + border_thick * 2

    # Position
    margin = int(min(W, H) * 0.025)
    pos_map = {
        "top-left":      (margin, margin),
        "top-right":     (W - box_w - margin, margin),
        "bottom-left":   (margin, H - box_h - margin),
        "bottom-right":  (W - box_w - margin, H - box_h - margin),
    }
    bx, by = pos_map.get(LEGEND_POSITION, (margin, H - box_h - margin))

    # Clamp to frame bounds
    bx  = max(0, min(bx, W - box_w - 1))
    by  = max(0, min(by, H - box_h - 1))
    bx2 = min(W, bx + box_w)
    by2 = min(H, by + box_h)
    box_w = bx2 - bx
    box_h = by2 - by
    if box_w <= 0 or box_h <= 0:
        return

    # ---- Draw panel background: 75% black / 25% transparent (see-through) ----
    # Blend a solid black layer with the existing frame content underneath it,
    # so the panel reads as a dark glass card rather than a flat black box.
    corner_r = min(max(6, int(12 * scale * sf)), box_w // 2, box_h // 2)

    region = frame[by:by2, bx:bx2]
    black_layer = np.zeros_like(region)
    blended = cv2.addWeighted(black_layer, 0.75, region, 0.25, 0)

    if corner_r > 0:
        rr_mask = _rounded_rect_mask(box_h, box_w, corner_r)
        rr_3c   = (cv2.cvtColor(rr_mask, cv2.COLOR_GRAY2BGR) // 255).astype(np.uint8)
        # Inside rounded rect -> blended (transparent-black), outside -> untouched original
        panel = blended * rr_3c + region * (1 - rr_3c)
        panel = panel.astype(np.uint8)
    else:
        panel = blended

    frame[by:by2, bx:bx2] = panel

    # ---- Border ----
    cv2.rectangle(frame, (bx, by), (bx2 - 1, by2 - 1), COLOR_CARD_BORDER, border_thick, cv2.LINE_AA)
    inset = border_thick + 2
    cv2.rectangle(frame, (bx + inset, by + inset), (bx2 - 1 - inset, by2 - 1 - inset),
                  COLOR_CARD_BORDER, 1, cv2.LINE_AA)

    # ---- Content area inside border ----
    cx = bx + border_thick
    cy = by + border_thick

    # Full bright whites
    text_color_primary   = (255, 255, 255)
    text_color_light     = (255, 255, 255)
    text_color_count     = (255, 255, 255)
    separator_color      = (70, 70, 70)

    # Header
    hx = cx + (inner_w - _tw(header_text, font_scale_header, thick_header)) // 2
    hy = cy + pad + row_h // 2 + int(font_scale_header * 5)
    cv2.putText(frame, header_text, (hx, hy), font, font_scale_header,
                (0, 0, 0), thick_header + 2, cv2.LINE_AA)
    cv2.putText(frame, header_text, (hx, hy), font, font_scale_header,
                text_color_primary, thick_header, cv2.LINE_AA)

    cur_y = cy + pad + row_h + pad // 3

    # Separator after header
    cv2.line(frame, (cx + pad, cur_y), (cx + inner_w - pad, cur_y),
             separator_color, sep_h, cv2.LINE_AA)
    cur_y += sep_h + pad // 3

    # Fixed x-positions for label start and count column so everything aligns
    label_tx  = cx + pad * 2 + sw_r * 2
    count_col_right = cx + inner_w - pad   # right edge counts align to

    # Class rows
    for g in groups:
        cnt   = int(round(group_counts.get(g, 0)))
        info  = GROUP_DISPLAY[g]
        color = info["color"]
        label = info["label"]
        count_txt = f"{cnt:02d}"

        row_cy = cur_y + row_h // 2
        sw_cx  = cx + pad + sw_r

        # Swatch dot
        cv2.circle(frame, (sw_cx, row_cy), sw_r + 1, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.circle(frame, (sw_cx, row_cy), sw_r, color, -1, cv2.LINE_AA)
        hl_r = max(1, int(sw_r * 0.4))
        hl_off = max(1, int(sw_r * 0.3))
        cv2.circle(frame, (sw_cx - hl_off, row_cy - hl_off), hl_r, (255, 255, 255), -1, cv2.LINE_AA)

        ty = row_cy + int(4 * scale)

        # Thin dark outline behind text for extra pop/brightness contrast
        outline_th = thick_row + 2
        cv2.putText(frame, label, (label_tx, ty), font, font_scale_row,
                    (0, 0, 0), outline_th, cv2.LINE_AA)
        cv2.putText(frame, label, (label_tx, ty), font, font_scale_row,
                    text_color_light, thick_row, cv2.LINE_AA)

        # Count, right-aligned in its own column so all counts line up
        count_w = _tw(count_txt, font_scale_row, thick_row)
        count_tx = count_col_right - count_w
        cv2.putText(frame, count_txt, (count_tx, ty), font, font_scale_row,
                    (0, 0, 0), outline_th, cv2.LINE_AA)
        cv2.putText(frame, count_txt, (count_tx, ty), font, font_scale_row,
                    text_color_count, thick_row, cv2.LINE_AA)

        cur_y += row_h

    # Soft drop shadow under the whole panel
    soff = max(5, int(min(W, H) * 0.005))
    sx, sy = bx + soff, by + soff
    sx2, sy2 = min(sx + box_w, W), min(sy + box_h, H)
    if sx < W and sy < H and sx2 > sx and sy2 > sy:
        shadow_region = frame[sy:sy2, sx:sx2].copy()
        shd = np.full_like(shadow_region, (0, 0, 0), dtype=np.uint8)
        cv2.addWeighted(shd, 0.30, shadow_region, 0.70, 0, shadow_region)
        frame[sy:sy2, sx:sx2] = shadow_region


def _draw_corner_latlon_overlay(frame, corners, W, H, scale):
    """Draw the 4 ground-corner lat/lon labels at each frame corner."""
    if not corners or len(corners) < 4:
        return

    corner_colors = {
        "TL": (0, 255, 0),
        "TR": (255, 160, 0),
        "BR": (0, 0, 255),
        "BL": (255, 255, 0),
    }
    corner_pixels = {"TL": (0, 0), "TR": (W-1, 0), "BR": (W-1, H-1), "BL": (0, H-1)}
    # Text anchor offsets relative to the corner pixel
    label_offsets = {
        "TL": (10, int(24 * scale)),
        "TR": (None, int(24 * scale)),
        "BR": (None, None),
        "BL": (10, None),
    }
    labels_order = ["TL", "TR", "BR", "BL"]

    font = cv2.FONT_HERSHEY_SIMPLEX
    fs    = max(0.36, 0.46 * scale)
    thick = max(1, int(1.5 * scale))

    for name in labels_order:
        idx  = labels_order.index(name)
        latlon = corners[idx]
        color  = corner_colors[name]
        px, py = corner_pixels[name]

        # Small dot at corner
        dot_r = max(3, int(5 * scale))
        cv2.circle(frame, (px, py), dot_r, color, -1, cv2.LINE_AA)
        cv2.circle(frame, (px, py), dot_r, (255, 255, 255), 1, cv2.LINE_AA)

        if latlon is not None:
            lat, lon = latlon
            label = f"{name} {lat:.5f},{lon:.5f}"
        else:
            label = f"{name} N/A"

        (tw, th), _ = cv2.getTextSize(label, font, fs, thick)
        ox, oy = label_offsets[name]

        tx = (px + int(ox * scale)) if ox is not None else (px - tw - int(8 * scale))
        ty = (py + int(oy * scale)) if oy is not None else (py - int(8 * scale))
        tx = max(2, min(W - tw - 2, tx))
        ty = max(th + 2, min(H - 2, ty))

        pad = 3
        cv2.rectangle(frame, (tx - pad, ty - th - pad),
                      (tx + tw + pad, ty + pad), (0, 0, 0), -1)
        cv2.putText(frame, label, (tx, ty), font, fs, color, thick, cv2.LINE_AA)


def _draw_detection_latlon_overlay(frame, detections_with_geo, W, H, scale):
    """
    Draw a coloured circle and predicted lat/lon text for each detected object.

    Accepts either the legacy 8-tuple (x1,y1,x2,y2,cls_id,conf,lat,lon) or
    the tracker-produced 9-tuple with a trailing track_id
    (x1,y1,x2,y2,cls_id,conf,lat,lon,track_id) — track_id, if present, is
    shown in the label so multiple simultaneous objects stay distinguishable
    on screen.
    """
    if not detections_with_geo:
        return

    font = cv2.FONT_HERSHEY_SIMPLEX
    fs    = max(0.28, 0.36 * scale)
    thick = max(1, int(1.2 * scale))

    for det in detections_with_geo:
        track_id = None
        if len(det) >= 9:
            x1, y1, x2, y2, cls_id, conf, pred_lat, pred_lon, track_id = det[:9]
        else:
            x1, y1, x2, y2, cls_id, conf, pred_lat, pred_lon = det[:8]
        if pred_lat is None or pred_lon is None:
            continue

        group = _resolve_group(cls_id)
        color = GROUP_DISPLAY[group]["color"] if group in GROUP_DISPLAY else (255, 255, 255)

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # Draw a filled circle (dot) at the detection centre
        dot_r = max(3, int(5 * scale))
        cv2.circle(frame, (cx, cy), dot_r, color, -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), dot_r, (255, 255, 255), 1, cv2.LINE_AA)

        id_prefix = f"#{track_id} " if track_id is not None else ""
        label = f"{id_prefix}{pred_lat:.5f},{pred_lon:.5f}"
        (tw, th), _ = cv2.getTextSize(label, font, fs, thick)

        # Place label just above the bounding box
        tx = max(2, min(W - tw - 2, cx - tw // 2))
        ty = max(th + 4, y1 - int(6 * scale))

        pad = 2
        cv2.rectangle(frame, (tx - pad, ty - th - pad),
                      (tx + tw + pad, ty + pad), (0, 0, 0), -1)
        cv2.putText(frame, label, (tx, ty), font, fs, color, thick, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# AI Engine Registry
# Each engine returns (counts_dict, detections_list).
#   counts:      {class_name: total_in_this_frame}
#   detections:  [(x1, y1, x2, y2, cls_id, confidence), ...]
# ---------------------------------------------------------------------------

def _detect_filtered(frame, results, allowed_ids):
    counts = {}
    dets = []
    for box in results[0].boxes:
        cls = int(box.cls[0])
        if cls not in allowed_ids:
            continue
        name = model.names[cls]
        counts[name] = counts.get(name, 0) + 1
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        dets.append((x1, y1, x2, y2, cls, float(box.conf[0])))
    return counts, dets


def _engine_people_count(frame, results):
    return _detect_filtered(frame, results, {PERSON_CLASS_ID})


def _engine_vehicle_count(frame, results):
    return _detect_filtered(frame, results, set(VEHICLE_CLASS_IDS))


def _engine_all_count(frame, results):
    return _detect_filtered(frame, results, {PERSON_CLASS_ID} | set(VEHICLE_CLASS_IDS))


def _engine_none(frame, results):
    return {}, []


AI_ENGINES = {
    "people_count":  _engine_people_count,
    "vehicle_count": _engine_vehicle_count,
    "all_count":     _engine_all_count,
    "none":          _engine_none,
}

# Class-id allow-list per engine, passed straight to YOLO's `classes=` kwarg.
# This makes the model itself skip non-relevant classes during NMS/postproc
# instead of returning every class and filtering them out afterwards in
# Python — same resulting detections/counts, less work per frame.
ENGINE_ALLOWED_CLASSES = {
    "people_count":  [PERSON_CLASS_ID],
    "vehicle_count": list(VEHICLE_CLASS_IDS),
    "all_count":     [PERSON_CLASS_ID] + list(VEHICLE_CLASS_IDS),
    "none":          None,
}

# ---------------------------------------------------------------------------
# Metadata sender
# ---------------------------------------------------------------------------

def _send_metadata(endpoint: str, payload: dict) -> None:
    if not endpoint:
        return
    try:
        if endpoint.startswith("ws://") or endpoint.startswith("wss://"):
            _send_ws(endpoint, payload)
        else:
            _http_session.post(endpoint, json=payload, timeout=5)
    except Exception as exc:
        log.warning("Failed to send metadata: %s", exc)


def _send_metadata_async(endpoint: str, payload: dict) -> None:
    """Fire-and-forget metadata delivery so a slow endpoint can never stall
    the capture/inference/encode loop. Same payload, same endpoint, same
    JSON — just off the hot path."""
    if not endpoint:
        return
    threading.Thread(target=_send_metadata, args=(endpoint, payload), daemon=True).start()


def _send_ws(url: str, payload: dict) -> None:
    import asyncio
    try:
        import websockets
    except ImportError:
        log.warning("websockets not available")
        return

    async def _do():
        async with websockets.connect(url) as ws:
            await ws.send(json.dumps(payload))
    asyncio.run(_do())


def _resolve_push_urls(push_url: str):
    """
    Accepts EITHER an rtmp:// publish URL OR an http(s):// .flv playback URL
    for the OUTPUT stream, and returns (rtmp_publish_url, http_flv_playback_url).
    """
    parsed = urlparse(push_url)
    host = parsed.hostname
    if not host:
        raise ValueError(f"Could not parse host from stream_push_url: {push_url}")

    if parsed.scheme == "rtmp":
        app_stream = parsed.path.strip("/")
        rtmp_url = push_url
        http_flv_url = f"http://{host}:{SRS_HTTP_FLV_PORT}/{app_stream}.flv"
        return rtmp_url, http_flv_url

    if parsed.scheme in ("http", "https"):
        app_stream = parsed.path.strip("/")
        if app_stream.endswith(".flv"):
            app_stream = app_stream[: -len(".flv")]
        rtmp_url = f"rtmp://{host}:{SRS_RTMP_PORT}/{app_stream}"
        http_flv_url = push_url
        return rtmp_url, http_flv_url

    raise ValueError(f"Unsupported stream_push_url scheme: {parsed.scheme!r}")


class AsyncFFmpegWriter:
    """
    Writes annotated frames to an FFmpeg process's stdin on a dedicated
    thread via a small bounded queue.

    Why: a blocking `process.stdin.write()` call in the main capture loop
    means any hiccup in the encoder or downstream network (RTMP/SRS) stalls
    frame capture and inference too. Decoupling the write from the loop
    keeps capture/inference running at full speed; if the writer can't keep
    up, we drop the oldest queued frame (bounded memory, no queue buildup)
    rather let RAM grow or the whole pipeline stall.
    """

    def __init__(self, process, maxsize=30):
        self.process = process
        self.q = queue.Queue(maxsize=max(1, maxsize))
        self.alive = True
        self.last_error = None
        self.frames_written = 0
        self.frames_dropped = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while self.alive:
            try:
                frame = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            if frame is None:  # shutdown sentinel
                break
            try:
                self.process.stdin.write(frame.tobytes())
                self.frames_written += 1
            except (BrokenPipeError, OSError) as exc:
                self.last_error = str(exc)
                self.alive = False
                break
            except Exception as exc:
                # Catch any other unexpected write failure so the writer
                # thread degrades to "unhealthy" instead of dying silently.
                self.last_error = str(exc)
                self.alive = False
                break

    def write(self, frame):
        """Non-blocking enqueue; drops the oldest queued frame on backpressure."""
        # Stop accepting/queuing frames once the writer has already failed,
        # instead of piling them up.
        if not self.alive:
            return
        try:
            self.q.put_nowait(frame)
        except queue.Full:
            try:
                self.q.get_nowait()
                self.frames_dropped += 1
            except queue.Empty:
                pass
            try:
                self.q.put_nowait(frame)
            except queue.Full:
                pass

    @property
    def depth(self):
        return self.q.qsize()

    def is_healthy(self):
        return self.alive

    def stop(self):
        self.alive = False
        try:
            self.q.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=5)


# ---------------------------------------------------------------------------
# FFmpeg fallback reader  — for non-standard FLV streams (DJI drones, etc.)
# ---------------------------------------------------------------------------

class _FFmpegFallbackReader:
    """Reads video frames from a stream using FFmpeg with error-resilient flags.

    Used as a fallback when cv2.VideoCapture fails on non-standard streams
    (e.g. DJI drone FLV with proprietary SEI NAL units, non-increasing DTS).
    Provides the same read()/get()/release() interface as cv2.VideoCapture.
    """

    def __init__(self, url: str) -> None:
        self.url = url
        self.width: int = 0
        self.height: int = 0
        self._proc: subprocess.Popen | None = None
        self._frame_size: int = 0

    def _probe(self) -> tuple[int, int]:
        cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height",
            "-print_format", "json",
            self.url,
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            data = json.loads(result.stdout or "{}")
            stream = (data.get("streams") or [{}])[0]
            w, h = stream.get("width"), stream.get("height")
            if w and h:
                return int(w), int(h)
        except Exception:
            pass
        return 0, 0

    def open(self) -> bool:
        w, h = self._probe()
        if not w or not h:
            log.warning("ffprobe could not determine resolution — defaulting to 1920x1080")
            w, h = 1920, 1080
        self.width, self.height = w, h
        self._frame_size = w * h * 3

        cmd = [
            "ffmpeg",
            "-fflags", "+discardcorrupt+genpts",
            "-analyzeduration", "5000000",
            "-probesize", "5000000",
            "-err_detect", "ignore_err",
            "-i", self.url,
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}",
            "-r", "30",
            "pipe:1",
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
            )
        except Exception as exc:
            log.error("FFmpeg fallback failed to launch: %s", exc)
            self._proc = None
            return False
        return True

    def isOpened(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def read(self):
        if not self.isOpened():
            return False, None
        raw = self._proc.stdout.read(self._frame_size)
        if not raw or len(raw) < self._frame_size:
            return False, None
        frame = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3))
        return True, frame.copy()

    def get(self, prop: int) -> float:
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self.width)
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self.height)
        if prop == cv2.CAP_PROP_FPS:
            return 30.0
        return 0.0

    def release(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None


# ---------------------------------------------------------------------------
# DJI relay — ported from app.py
# ---------------------------------------------------------------------------
# Normalises a raw DJI live source before this app's cv2.VideoCapture /
# _FFmpegFallbackReader ever touches it. See the DJI_RELAY_* config block
# above for why this exists in addition to OPENCV_FFMPEG_CAPTURE_OPTIONS.

def _url_scheme(url: str) -> str:
    """Extract the protocol scheme from a URL string (e.g. 'rtsp', 'rtmp')."""
    if not url:
        return ""
    return url.split("://", 1)[0].lower()


def _is_remote_url(url: str) -> bool:
    """True if the URL uses a network protocol (not a local file path)."""
    return _url_scheme(url) in ("rtmp", "rtsp", "http", "https")


def _dji_relay_urls_for(stream_id: str, source_url: str):
    """
    Build (rtmp_publish_url, http_flv_read_url) for the relay's clean output.

    The relay publishes back to the same SRS host the raw source lives on,
    under the same application path, using a distinct stream name
    (<stream_id><DJI_RELAY_OUTPUT_SUFFIX>) so it never collides with the
    raw DJI stream name.
    """
    parsed = urlparse(source_url)
    host = parsed.hostname or "127.0.0.1"
    path = parsed.path.strip("/")
    if path.lower().endswith(".flv"):
        path = path[: -len(".flv")]
    app_name = path.rsplit("/", 1)[0] if "/" in path else ""
    relay_name = f"{stream_id}{DJI_RELAY_OUTPUT_SUFFIX}"
    app_stream = f"{app_name}/{relay_name}" if app_name else relay_name
    rtmp_url = f"rtmp://{host}:{SRS_RTMP_PORT}/{app_stream}"
    flv_url = f"http://{host}:{SRS_HTTP_FLV_PORT}/{app_stream}.flv"
    return rtmp_url, flv_url


def build_dji_relay_command(source_url: str, relay_rtmp_url: str):
    """
    FFmpeg relay that normalises a DJI RTMP/FLV stream before this app reads it.

    DJI drones inject proprietary SEI NAL units (type 245 / payload type 0xF5)
    into the H.264 bitstream to carry telemetry. Passed straight through
    (-c:v copy) these units survive into the output; downstream decoders build
    an H.264 access unit with SEI data but no picture, producing:

        [h264] missing picture in access unit with size 119

    and zero output frames. Fix: decode + re-encode with libx264. Re-encoding
    reconstructs the H.264 bitstream from decoded YUV frames, which naturally
    strips every proprietary NAL unit and produces a clean standard-compliant
    stream. ultrafast+zerolatency keeps added latency under ~50 ms.

    When DJI_RELAY_REENCODE=no the relay falls back to -c:v copy for
    low-power environments where the source is already clean.
    """
    cmd = [
        "ffmpeg",
        # --- input error tolerance ---
        "-fflags", DJI_RELAY_INPUT_FFLAGS,
        "-err_detect", "ignore_err",
        "-analyzeduration", str(DJI_RELAY_ANALYZEDURATION),
        "-probesize", str(DJI_RELAY_PROBESIZE),
        "-max_delay", "500000",
        # --- reconnect on network drop ---
        "-reconnect", "1",
        "-reconnect_streamed", "1",
        "-reconnect_delay_max", str(DJI_RELAY_RECONNECT_DELAY_MAX),
        # --- input ---
        "-i", source_url,
        # --- video stream selection ---
        "-map", "0:v:0",
    ]

    if DJI_RELAY_REENCODE:
        # -r MUST be set explicitly. DJI streams carry bogus fps values
        # (commonly 1000) derived from non-standard DTS spacing. Without -r
        # the encoder inherits that rate, overflows FLV's 32-bit millisecond
        # timestamp field within seconds, and produces "Packet mismatch"
        # errors and a silent / black-screen output.
        fps = DJI_RELAY_OUTPUT_FPS or "25"
        gop = str(max(1, int(float(fps))))  # 1-second GOP at the chosen fps
        cmd += [
            "-r", fps,
            "-c:v", DJI_RELAY_VIDEO_CODEC,
            "-preset", DJI_RELAY_PRESET,
            "-tune", DJI_RELAY_TUNE,
            "-crf", DJI_RELAY_CRF,
            "-g", gop,
            "-keyint_min", str(max(1, int(float(fps)) // 2)),
            "-sc_threshold", "0",
        ]
    else:
        cmd += ["-c:v", "copy"]

    cmd += [
        # Reset output timestamps to 0. DJI streams may carry large absolute
        # PTS values that survive genpts and overflow FLV timestamps.
        "-avoid_negative_ts", "make_zero",
        # Flush the muxer immediately instead of buffering for interleave —
        # critical for live streams with missing frames where the next
        # keyframe may never arrive.
        "-muxdelay", "0",
        "-muxpreload", "0",
        "-max_interleave_delta", "0",
        "-f", "flv",
        relay_rtmp_url,
    ]
    return cmd


class _DjiRelay:
    """
    Manages one FFmpeg relay subprocess for one live stream_id.

    Owned entirely by the worker thread that starts it: start() is called
    before opening the input, stop() is called from the same thread's
    cleanup path once the stream ends. No cross-thread state.
    """

    def __init__(self, stream_id: str, source_url: str) -> None:
        self.stream_id = stream_id
        self.source_url = source_url
        self.relay_rtmp_url, self.relay_flv_url = _dji_relay_urls_for(stream_id, source_url)
        self._proc: subprocess.Popen | None = None

    def start(self) -> bool:
        cmd = build_dji_relay_command(self.source_url, self.relay_rtmp_url)
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception as exc:
            log.error("DJI relay failed to start | stream_id=%s err=%s", self.stream_id, exc)
            self._proc = None
            return False
        log.info("DJI relay started | stream_id=%s src=%s -> %s",
                  self.stream_id, self.source_url, self.relay_flv_url)
        return True

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def stop(self) -> None:
        if self._proc is None:
            return
        try:
            self._proc.terminate()
            self._proc.wait(timeout=5)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
        self._proc = None
        log.info("DJI relay stopped | stream_id=%s", self.stream_id)


# ---------------------------------------------------------------------------
# Camera FOV footprint & per-object geolocation
#
# All photogrammetry (telemetry interpolation/smoothing, camera intrinsics
# from focal_len/dzoom or a calibration file, pixel -> ground ray casting,
# ground-contact point, Kalman ground tracking) lives in drone_geoloc.py — a
# sibling module that MUST be deployed next to this file. The app, the
# offline accuracy tool (tools/geoloc_validate.py) and the unit tests all
# share that one implementation. Tunables are GEOLOC_* environment
# variables, documented in drone_geoloc.GeolocConfig / TrackerConfig.
# ---------------------------------------------------------------------------

GEOLOC_CONFIG = GeolocConfig.from_env()
GEOLOC_TRACKER_CONFIG = TrackerConfig.from_env()


def _geoloc_pixel_to_latlon(u, v, telemetry, frame_w, frame_h, hfov_deg=None, cfg=None):
    """(lat, lon) of pixel (u,v) on flat ground, or None. hfov_deg=None derives
    the field of view from the telemetry's focal_len (the normal case)."""
    return geoloc_pixel_to_latlon(u, v, telemetry, frame_w, frame_h, cfg or GEOLOC_CONFIG, hfov_deg)


def _geoloc_compute_fov_footprint(telemetry, frame_w, frame_h, hfov_deg=None, cfg=None):
    """Ground footprint [TL, TR, BR, BL] as (lat, lon) or None per corner."""
    return geoloc_compute_fov_footprint(telemetry, frame_w, frame_h, cfg or GEOLOC_CONFIG, hfov_deg)


def GeoObjectTracker():
    """Per-object ground tracker (constant-velocity Kalman filter in metres)."""
    return GeoKalmanTracker(GEOLOC_TRACKER_CONFIG)


def _iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0



# ---------------------------------------------------------------------------
# Stable Track-ID Continuity Layer — NEW
#
# Problem: BoT-SORT (like most trackers) can silently mint a brand-new raw
# track_id for an object that never actually left the scene — a couple of
# missed detections, a brief occlusion, or a Re-ID mismatch is enough.
# Every downstream consumer (pin markers, geolocation dots, JSONL/Scene
# logging) previously keyed directly off that raw id, so an ID switch
# showed up as: the same physical object suddenly gets a second on-screen
# ID and a second, spurious geolocation point next to the real one.
#
# This layer sits between raw `model.track()` output and everything else:
#
#   1. Re-acquisition — if a new raw track_id appears close to (IOU +
#      predicted-position gated, same class) where a recently-lost stable
#      track was last seen, it is treated as a continuation of that
#      stable track instead of minting a new one. One stable ID persists
#      for the object's entire lifetime, however many times the raw
#      tracker churns underneath.
#
#   2. Temporal + confidence confirmation — a track must be matched for
#      STABLE_CONFIRM_FRAMES consecutive frames, each at/above
#      STABLE_MIN_CONFIRM_CONF confidence, before it is reported to the
#      rest of the pipeline (geolocation, map plotting, JSONL logging) at
#      all. A single noisy, low-confidence, one-off detection — model
#      noise, an unstable box, a flickering tracker ID — never survives
#      long enough to reach the geolocation stage, so it never leaves a
#      dot on the map. A low-confidence frame also erodes an
#      not-yet-confirmed track's progress, so a run of spurious hits can't
#      sneak through one "lucky" frame at a time.
# ---------------------------------------------------------------------------

STABLE_MATCH_MAX_PIXEL_DIST = float(os.getenv("STABLE_MATCH_MAX_PIXEL_DIST", "80"))
STABLE_MATCH_MIN_IOU        = float(os.getenv("STABLE_MATCH_MIN_IOU", "0.10"))
STABLE_TRACK_TIMEOUT_FRAMES = int(os.getenv("STABLE_TRACK_TIMEOUT_FRAMES", "20"))
STABLE_CONFIRM_FRAMES       = int(os.getenv("STABLE_CONFIRM_FRAMES", "3"))
STABLE_MIN_CONFIRM_CONF     = float(os.getenv("STABLE_MIN_CONFIRM_CONF", str(max(CONF_THRESHOLD, 0.35))))


class _StableTrack:
    __slots__ = ("stable_id", "cls_id", "cx", "cy", "vx", "vy", "box",
                 "raw_id", "hits", "misses", "confirmed", "last_conf")

    def __init__(self, stable_id, cls_id, cx, cy, box, raw_id, conf):
        self.stable_id = stable_id
        self.cls_id = cls_id
        self.cx, self.cy = cx, cy
        self.vx, self.vy = 0.0, 0.0
        self.box = box
        self.raw_id = raw_id
        self.hits = 1
        self.misses = 0
        self.confirmed = False
        self.last_conf = conf

    def predicted_center(self):
        return self.cx + self.vx, self.cy + self.vy


class StableTrackIDMapper:
    """
    Wraps raw model.track() (BoT-SORT) output into stable, persistent
    track IDs with confidence + temporal-consistency gating.

    Call update(detections_with_raw_id) once per frame, where
    detections_with_raw_id = [(x1,y1,x2,y2,cls_id,conf,raw_track_id), ...]
    (this is exactly what the r.boxes.id-derived tuple already looks like).

    Returns only CONFIRMED detections (real, temporally-consistent objects)
    as [(x1,y1,x2,y2,cls_id,conf,stable_track_id), ...] — the same shape
    as the input, so it drops in anywhere raw BoT-SORT ids were previously
    consumed directly (geo tracker, pin-marker/label drawing, JSONL/Scene
    logging).
    """

    def __init__(self):
        self._tracks = {}          # stable_id -> _StableTrack
        self._raw_to_stable = {}   # raw_track_id -> stable_id (current binding)
        self._next_id = 1

    def _match_unbound(self, cls_id, cx, cy, box, candidate_stable_ids):
        """Try to re-acquire a recently-lost stable track for a raw id we
        have never bound before — this is the BoT-SORT-switched-IDs case."""
        best_id, best_score = None, None
        for sid in candidate_stable_ids:
            trk = self._tracks[sid]
            if trk.cls_id != cls_id:
                continue
            pcx, pcy = trk.predicted_center()
            dist = math.hypot(cx - pcx, cy - pcy)
            iou = _iou(box, trk.box)
            if dist > STABLE_MATCH_MAX_PIXEL_DIST and iou < STABLE_MATCH_MIN_IOU:
                continue
            score = iou - (dist / STABLE_MATCH_MAX_PIXEL_DIST) * 0.01
            if best_score is None or score > best_score:
                best_id, best_score = sid, score
        return best_id

    def update(self, detections_with_raw_id):
        results = []
        seen_stable_ids = set()
        available_for_reacquire = set(self._tracks.keys())

        for x1, y1, x2, y2, cls_id, conf, raw_id in detections_with_raw_id:
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            box = (x1, y1, x2, y2)

            sid = self._raw_to_stable.get(raw_id)
            if sid is None or sid not in self._tracks:
                # Never-bound raw id (or its old stable track already
                # expired) — first try to re-acquire a recently-lost
                # stable track before minting a brand-new identity.
                sid = self._match_unbound(
                    cls_id, cx, cy, box, available_for_reacquire - seen_stable_ids)
                if sid is None:
                    sid = self._next_id
                    self._next_id += 1
                    self._tracks[sid] = _StableTrack(sid, cls_id, cx, cy, box, raw_id, conf)
                self._raw_to_stable[raw_id] = sid

            trk = self._tracks[sid]
            dvx, dvy = cx - trk.cx, cy - trk.cy
            trk.vx = 0.5 * dvx + 0.5 * trk.vx
            trk.vy = 0.5 * dvy + 0.5 * trk.vy
            trk.cx, trk.cy, trk.box = cx, cy, box
            trk.cls_id = cls_id
            trk.raw_id = raw_id
            trk.last_conf = conf
            trk.misses = 0
            seen_stable_ids.add(sid)

            # ---- Temporal + confidence confirmation ----
            if conf >= STABLE_MIN_CONFIRM_CONF:
                trk.hits += 1
            elif not trk.confirmed:
                trk.hits = max(0, trk.hits - 1)
            if not trk.confirmed and trk.hits >= STABLE_CONFIRM_FRAMES:
                trk.confirmed = True

            if trk.confirmed:
                results.append((x1, y1, x2, y2, cls_id, conf, sid))

        # ---- Age out tracks not seen this frame ----
        for sid in list(self._tracks.keys()):
            if sid in seen_stable_ids:
                continue
            trk = self._tracks[sid]
            trk.misses += 1
            if trk.misses > STABLE_TRACK_TIMEOUT_FRAMES:
                del self._tracks[sid]
                for rid, mapped_sid in list(self._raw_to_stable.items()):
                    if mapped_sid == sid:
                        del self._raw_to_stable[rid]

        return results


# def _smooth_telemetry(prev_smoothed, new_tel, alpha=0.75):
#     """
#     EMA-smooth the telemetry fields used for geolocation, to damp GPS/gimbal
#     sensor noise before it propagates into lat/lon math. `alpha` is the
#     weight given to history (higher = smoother but slower to react to real
#     drone movement). Non-numeric / missing fields fall back to new_tel as-is.
#     """
#     if new_tel is None:
#         return prev_smoothed
#
#     fields = ("latitude", "longitude", "rel_alt", "gb_yaw", "gb_pitch", "gb_roll")
#     if prev_smoothed is None:
#         return dict(new_tel)
#
#     smoothed = dict(new_tel)  # carries over any non-numeric fields untouched
#     for f in fields:
#         try:
#             new_v = float(new_tel.get(f))
#         except (TypeError, ValueError):
#             continue
#         try:
#             prev_v = float(prev_smoothed.get(f))
#         except (TypeError, ValueError):
#             smoothed[f] = new_v
#             continue
#         smoothed[f] = alpha * prev_v + (1 - alpha) * new_v
#     return smoothed


# ---------------------------------------------------------------------------
# DJI Telemetry Extraction — NEW (used by /process-video telemetry logging)
# ---------------------------------------------------------------------------

def _extract_dji_telemetry(video_path):
    """
    Extract DJI telemetry from the embedded subtitle track of a drone MP4.
    Returns a list of per-frame telemetry dicts ordered by time, each with:
      frame_index, start_time_ms, end_time_ms, FrameCnt, DateTime,
      and all key:value pairs from the [bracket] metadata (iso, shutter,
      focal_len, dzoom_ratio, latitude, longitude, rel_alt, abs_alt,
      gb_yaw/gb_pitch/gb_roll, ...) as strings.
    Returns empty list if no subtitle track exists (non-DJI video).
    """
    return geoloc_extract_dji_telemetry(video_path)


def _get_digipin(latitude, longitude):
    """Encode (latitude, longitude) into a 10-digit DIGIPIN (dashes removed)."""
    try:
        dgp = digipin_encode(float(latitude), float(longitude))
        return "".join(dgp.split("-"))
    except Exception:
        return None



def _corner_latlon_dict(corner):
    """Convert a single (lat, lon) tuple (or None) from
    _geoloc_compute_fov_footprint() into {"latitude": ..., "longitude": ...},
    or None if the ray never hit the ground (e.g. near-horizontal shot)."""
    if corner is None:
        return None
    lat, lon = corner
    return {"latitude": lat, "longitude": lon}


def _build_frame_footprint_entry(tel, frame_w, frame_h, frame_idx, video_timestamp_ms):
    """
    Compute the camera's ground FOV footprint for a telemetry sample using
    _geoloc_compute_fov_footprint(), and shape it into the minimal JSON
    structure requested for the per-interval footprint output: frame_index,
    video_timestamp_ms, and the four ground corners only.
    Returns None if telemetry is missing the fields the geolocation math
    needs (e.g. non-DJI video with no embedded telemetry).
    """
    required_fields = ("latitude", "longitude", "rel_alt", "gb_yaw", "gb_pitch", "gb_roll")
    if not tel or any(f not in tel for f in required_fields):
        return None

    try:
        corners = _geoloc_compute_fov_footprint(tel, frame_w, frame_h)
    except Exception:
        return None

    # _geoloc_compute_fov_footprint returns [top-left, top-right, bottom-right, bottom-left]
    top_left, top_right, bottom_right, bottom_left = corners

    return {
        "frame_index": frame_idx,
        "video_timestamp_ms": video_timestamp_ms,
        "frame_corners": {
            "top_left": _corner_latlon_dict(top_left),
            "top_right": _corner_latlon_dict(top_right),
            "bottom_right": _corner_latlon_dict(bottom_right),
            "bottom_left": _corner_latlon_dict(bottom_left),
        },
    }


def _write_footprint_json(footprint_dir, request_uuid, frame_idx, entry):
    """Write a single frame's footprint entry to its own JSON file under
    footprint_dir, alongside the existing telemetry JSONL logs."""
    try:
        Path(footprint_dir).mkdir(parents=True, exist_ok=True)
        out_path = os.path.join(footprint_dir, f"{request_uuid}_frame{frame_idx}.json")
        with open(out_path, "w") as f:
            json.dump(entry, f)
    except Exception as exc:
        log.warning("Failed to write footprint JSON for frame %d: %s", frame_idx, exc)


# ---------------------------------------------------------------------------
# Stream worker (background thread)
# ---------------------------------------------------------------------------

def _stream_worker(stream_id, stream_state, pull_url, push_url, ai_engine, data_endpoint):
    log.info("Worker started | stream_id=%s pull=%s push=%s engine=%s", stream_id, pull_url, push_url, ai_engine)

    rtmp_publish_url, http_flv_url = _resolve_push_urls(push_url)
    log.info("Resolved output | rtmp=%s flv=%s", rtmp_publish_url, http_flv_url)

    # ---- Acquire a YOLO model replica (parallel inference across streams) ----
    model_ref, model_lock = _acquire_model_replica()
    log.info("Assigned model replica %d | stream_id=%s",
             _model_replicas.index(model_ref), stream_id)

    # ---- DJI relay: normalise a raw live drone stream before opening it ----
    # OPENCV_FFMPEG_CAPTURE_OPTIONS (set at import time) lets OpenCV tolerate
    # a broken DJI stream, but it can't strip DJI's proprietary SEI NAL
    # units or fix a bogus reported fps. For remote live sources, decode +
    # re-encode through a relay first and read the clean copy instead.
    # Local video files are never remote URLs, so this is a no-op for them.
    relay = None
    effective_pull_url = pull_url
    if DJI_RELAY_ENABLED and _is_remote_url(pull_url):
        relay = _DjiRelay(stream_id, pull_url)
        if relay.start():
            log.info("DJI relay settling (%.1fs) | stream_id=%s", DJI_RELAY_SETTLE, stream_id)
            time.sleep(DJI_RELAY_SETTLE)
            if relay.is_alive():
                effective_pull_url = relay.relay_flv_url
            else:
                log.warning("DJI relay exited during settle, falling back to raw source | stream_id=%s", stream_id)
                relay = None
        else:
            relay = None

    # ---- Open input (with FFmpeg fallback for DJI / non-standard streams) ----
    cap = cv2.VideoCapture(effective_pull_url)

    if not cap.isOpened():
        log.warning("cv2.VideoCapture failed, trying FFmpeg fallback | stream_id=%s", stream_id)
        fallback = _FFmpegFallbackReader(effective_pull_url)
        if fallback.open():
            cap = fallback
            log.info("FFmpeg fallback reader opened | stream_id=%s", stream_id)
        else:
            log.error("Failed to open input (all methods): %s | stream_id=%s", effective_pull_url, stream_id)
            stream_state["running"] = False
            if relay is not None:
                relay.stop()
            with _streams_lock:
                _streams.pop(stream_id, None)
            return

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    input_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if not (1.0 <= input_fps <= 120.0):
        # DJI streams can report bogus fps (commonly ~1000) derived from
        # non-standard timestamps. Left unclamped this breaks frame_step,
        # the averaging window, and telemetry-timestamp math further down.
        log.warning("Unrealistic input fps %.2f reported, falling back to 25.0 | stream_id=%s",
                    input_fps, stream_id)
        input_fps = 25.0
    log.info("Input | %dx%d @ %.2f fps | stream_id=%s", width, height, input_fps, stream_id)

    # ---- FFmpeg (use OUTPUT_FPS for output framerate) ----
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}",
        "-r", str(OUTPUT_FPS),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-tune", "zerolatency",
        "-pix_fmt", "yuv420p",
        "-f", "flv",
        rtmp_publish_url,
    ]

    process = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    writer = AsyncFFmpegWriter(process, maxsize=OUTPUT_QUEUE_SIZE)

    # ---- Select engine ----
    engine_fn = AI_ENGINES.get(ai_engine)
    if engine_fn is None:
        log.error("Unknown engine '%s' — using vehicle_count | stream_id=%s", ai_engine, stream_id)
        engine_fn = _engine_vehicle_count
        ai_engine = "vehicle_count"

    allowed_classes = ENGINE_ALLOWED_CLASSES.get(ai_engine)

    # ---- BotSort tracker + geolocation tracker (persistent across frames) ----
    geo_tracker = GeoObjectTracker()
    detection_history = deque(maxlen=MAX_HISTORY_ENTRIES)

    # ---- Sliding-window averaging state ----
    interval_counts = {}
    interval_frames = 0
    averaging_window_frames = _averaging_window_for_fps(input_fps)
    count_history = deque(maxlen=averaging_window_frames)

    _all_groups_for_engine = ENGINE_LEGEND_GROUPS.get(ai_engine, [])
    last_avg_counts = {g: 0 for g in _all_groups_for_engine}

    # ---- Fade-in state ----
    FADE_FRAMES = 30
    frame_idx = 0

    # ---- Pin marker scale ----
    scale_ref = min(width, height) / 720.0

    # ---- Frame-skipping for output FPS (with adaptive skip) ----
    base_frame_step = max(1, round(input_fps / OUTPUT_FPS))
    frame_step = base_frame_step
    write_counter = 0

    # ---- Main loop ----
    while stream_state["running"]:
        ret, frame = cap.read()
        if not ret:
            log.warning("Stream ended | stream_id=%s", stream_id)
            break

        write_counter += 1
        should_write = (write_counter >= frame_step)
        if should_write:
            write_counter = 0

        if ai_engine == "none":
            # Passthrough: no inference, no UI, no pin markers
            detections = []
            counts_this = {}
        else:
            # ---- Inference on model replica (parallel across streams) ----
            # Each stream uses its own model replica + lock, so multiple
            # streams can infer simultaneously without blocking each other.
            with model_lock, torch.inference_mode():
                results = model_ref.track(
                    frame,
                    persist=True,
                    tracker=BOTSORT_TRACKER_YAML,
                    conf=CONF_THRESHOLD,
                    iou=IOU_THRESHOLD,
                    max_det=MAX_DET,
                    classes=allowed_classes,
                    imgsz=IMGSZ,
                    quantize=QUANTIZE,
                    device=DEVICE,
                    verbose=False,
                )

            # ---- Per-frame detection counts ----
            counts_this, detections = engine_fn(frame, results)

            # ---- Record detection history for trailing markers ----
            current_ts_ms = frame_idx / input_fps * 1000
            detection_history.append({
                "timestamp_ms": current_ts_ms,
                "detections": detections,
            })

            # ---- Draw trail markers (historical detections, fading) ----
            if should_write and detection_history:
                _draw_detection_trail(frame, detection_history, current_ts_ms, scale_ref)

            # ---- Draw current pin markers (only on output frames) ----
            if should_write:
                for (x1, y1, x2, y2, cls_id, conf) in detections:
                    _draw_pin_marker(frame, x1, y1, x2, y2, scale_ref, cls_id)

        # ---- Sliding-window average (every frame, regardless of should_write) ----
        frame_counts = dict(counts_this)
        count_history.append(frame_counts)
        for cls_name, cnt in frame_counts.items():
            interval_counts[cls_name] = interval_counts.get(cls_name, 0) + cnt
        interval_frames += 1

        # When the window overflows, subtract the oldest frame's counts
        if len(count_history) > averaging_window_frames:
            oldest = count_history.popleft()
            for cls_name, cnt in oldest.items():
                if cls_name in interval_counts:
                    interval_counts[cls_name] -= cnt
                    if interval_counts[cls_name] <= 0:
                        del interval_counts[cls_name]
            interval_frames -= 1

        # Always recompute the average (available from frame 1 onward)
        if interval_frames > 0:
            avg = {g: 0 for g in _all_groups_for_engine}
            for cls, total in interval_counts.items():
                gk = RAW_NAME_TO_GROUP.get(cls)
                if gk and gk in avg:
                    avg[gk] += total
            last_avg_counts = {g: int(round(v / interval_frames)) for g, v in avg.items()}

        # Send metadata only when the window is full (every ~5 seconds)
        if len(count_history) == averaging_window_frames and ai_engine != "none":
            meta = {
                "timestamp": datetime.utcnow().isoformat(),
                "ai_engine": ai_engine,
                "averaging_window_frames": averaging_window_frames,
                "frames_in_interval": interval_frames,
                "counts": last_avg_counts,
                "total_count": sum(last_avg_counts.values()),
            }
            _send_metadata_async(data_endpoint, meta)

        if should_write:
            # ---- Adaptive frame skipping ----
            # When the writer queue backs up, dynamically increase frame_step
            # to drop more input frames — prevents backpressure from stalling
            # the entire capture/inference pipeline.
            qd = writer.depth
            if qd > ADAPTIVE_SKIP_THRESHOLD:
                dynamic_skip = base_frame_step + (qd // ADAPTIVE_SKIP_THRESHOLD)
                frame_step = min(dynamic_skip, ADAPTIVE_SKIP_MAX)
            else:
                frame_step = base_frame_step

            # ---- Fade-in alpha ----
            fade_alpha = min(1.0, frame_idx / FADE_FRAMES) if frame_idx < FADE_FRAMES else 1.0

            # ---- Draw unified UI overlay (count legend) ----
            if ai_engine != "none" and fade_alpha > 0.01:
                if fade_alpha < 1.0:
                    overlay = frame.copy()
                    _draw_ui_overlay(overlay, ai_engine, last_avg_counts)
                    frame = cv2.addWeighted(overlay, fade_alpha, frame, 1 - fade_alpha, 0)
                else:
                    _draw_ui_overlay(frame, ai_engine, last_avg_counts)

            # ---- Push to FFmpeg (async, non-blocking) ----
            if not writer.is_healthy():
                log.error("FFmpeg terminated: %s | stream_id=%s", writer.last_error, stream_id)
                break
            writer.write(frame)

        frame_idx += 1

    # ---- Cleanup ----
    log.info("Worker shutting down ... | stream_id=%s", stream_id)
    cap.release()
    if relay is not None:
        relay.stop()
    writer.stop()
    if process.stdin:
        process.stdin.close()
    process.wait()

    stream_state["running"] = False
    with _streams_lock:
        _streams.pop(stream_id, None)
        remaining = len(_streams)

    try:
        if remaining == 0:
            torch.cuda.empty_cache()
            log.info("GPU cache cleared (no active streams remaining)")
    except Exception:
        pass

    log.info("Worker stopped | stream_id=%s", stream_id)


# ---------------------------------------------------------------------------
# Shared production analytics generator — NEW (app_v8 / mapping extension)
#
# Extracted verbatim (same order, same calls, same fallback behaviour) from
# the body of the original _process_video_file loop below. This is now the
# SINGLE place that runs: per-frame YOLO inference, telemetry interpolation +
# zero-lag smoothing, ground-footprint computation, and per-object geolocation via
# GeoObjectTracker.
#
# Two consumers iterate this, and only this, for their analytics:
#   1. _process_video_file()      — draws the existing overlay, writes the
#                                    annotated MP4 + telemetry JSONL. Its
#                                    behaviour is 100% unchanged; it is only
#                                    reshaped to pull frames from here
#                                    instead of inlining the same code.
#   2. _process_video_for_scene() — (new) builds Scene JSON per frame for
#                                    the /process-video-mapping renderer.
#                                    Contains NO drawing/encoding of its own.
#
# Neither consumer re-implements detection, tracking, or geolocation, so
# the two endpoints can never disagree about what was detected or where.
# ---------------------------------------------------------------------------

class VideoAnalyticsRun:
    """
    Context manager wrapping one full analytics pass over a video file.

    Usage:
        with VideoAnalyticsRun(input_path, ai_engine, extract_telemetry=True) as run:
            for fdata in run.frames():
                ...

    `fdata` is a dict per frame:
        frame                 mutable BGR ndarray (safe to draw on in place)
        frame_idx             0-based frame index
        input_fps             float
        width, height         int
        ai_engine             normalized engine name (may differ from the
                               constructor arg if it fell back to
                               "vehicle_count" for an unknown engine)
        counts_this           {raw_class_name: count} for this frame
        detections            [(x1,y1,x2,y2,cls_id,conf), ...]
        detections_with_geo   [(x1,y1,x2,y2,cls_id,conf,lat,lon,track_id), ...]
        footprint_corners     [ (lat,lon)|None, ... ] (TL,TR,BR,BL) or None
        telemetry_raw         most recent raw per-frame telemetry dict or None
        telemetry_smoothed    telemetry interpolated to this frame's timestamp
                               and zero-lag smoothed (the pose actually used
                               for geolocation), or None
        scale_ref             min(width,height)/720.0, for consumers that
                               draw pixel-scaled markers
    """

    def __init__(self, input_path: str, ai_engine: str, extract_telemetry: bool = True,
                 takeoff_height_m: float = None):
        """takeoff_height_m: height (m) of the take-off point above the road
        surface the video looks at (e.g. +12 if launched from a 12 m roof).
        None -> GEOLOC_TAKEOFF_ABOVE_GROUND_M (default 0)."""
        self.input_path = input_path
        self.cap = cv2.VideoCapture(input_path)
        if not self.cap.isOpened():
            raise ValueError(f"Failed to open video: {input_path}")

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.input_fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0

        engine_fn = AI_ENGINES.get(ai_engine)
        if engine_fn is None:
            log.error("Unknown engine '%s' — falling back to vehicle_count", ai_engine)
            ai_engine = "vehicle_count"
            engine_fn = _engine_vehicle_count

        self.ai_engine = ai_engine
        self._engine_fn = engine_fn
        self._allowed_classes = ENGINE_ALLOWED_CLASSES.get(ai_engine)
        self.scale_ref = min(self.width, self.height) / 720.0

        self.telemetry_list = []
        if extract_telemetry:
            self.telemetry_list = _extract_dji_telemetry(input_path)
            log.info("Extracted %d telemetry entries from video subtitles", len(self.telemetry_list))

        self.geo_cfg = (GEOLOC_CONFIG if takeoff_height_m is None
                        else GeolocConfig.from_env(takeoff_above_ground_m=float(takeoff_height_m)))
        self.tel_series = TelemetrySeries(self.telemetry_list,
                                          smooth_ms=self.geo_cfg.telemetry_smooth_ms,
                                          offset_ms=self.geo_cfg.telemetry_offset_ms)
        # One fixed metric origin per video, so the Kalman tracker's state
        # stays in a single coordinate frame while the drone moves.
        self._enu = None
        if self.tel_series.valid:
            first = self.tel_series.at(0.0)
            self._enu = LocalENU(first["latitude"], first["longitude"])
            probe = GroundProjector(first, self.width, self.height, self.geo_cfg, self._enu)
            log.info("Geolocation: %d usable telemetry samples, camera=%s (HFOV %.2f deg), "
                     "height above ground %.1f m",
                     len(self.tel_series), probe.cam.source, probe.cam.hfov_deg, probe.height)
        elif self.telemetry_list:
            log.warning("Telemetry present but missing %s — geolocation disabled",
                        ", ".join(GEOLOC_REQUIRED_TEL_FIELDS))

        self._geo_tracker = GeoObjectTracker()
        self._stable_id_mapper = StableTrackIDMapper()
        self._last_tel = None
        self._smoothed_tel = None
        self.projector = None   # GroundProjector for the most recent frame

    def frames(self):
        frame_idx = 0
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            if self.ai_engine == "none":
                detections, counts_this = [], {}
                detections_with_id = []
            else:
                with _inference_lock, torch.inference_mode():
                    results = model.track(
                        frame,
                        persist=True,
                        tracker=BOTSORT_TRACKER_YAML,
                        conf=CONF_THRESHOLD,
                        iou=IOU_THRESHOLD,
                        max_det=MAX_DET,
                        classes=self._allowed_classes,
                        imgsz=IMGSZ,
                        quantize=QUANTIZE,
                        device=DEVICE,
                        verbose=False,
                    )
                counts_this, detections = self._engine_fn(frame, results)

                # Build (x1,y1,x2,y2,cls_id,conf,track_id) tuples for geo tracker
                r = results[0]
                if r.boxes.id is not None:
                    ids = r.boxes.id.int().tolist()
                    xyxy = r.boxes.xyxy.tolist()
                    confs = r.boxes.conf.tolist()
                    clss = r.boxes.cls.tolist()
                    detections_with_id = [
                        (int(bx1), int(by1), int(bx2), int(by2), int(cls), conf, tid)
                        for (bx1, by1, bx2, by2), conf, cls, tid
                        in zip(xyxy, confs, clss, ids)
                    ]
                else:
                    detections_with_id = []

                # ---- Stable-ID continuity + confidence/temporal gating ----
                # Replaces each frame's raw BoT-SORT track_id with a stable
                # id that survives raw-ID switches, and drops any detection
                # that hasn't yet passed confirmation (isolated/low-conf/
                # noisy hits never reach the geo tracker or the map below).
                detections_with_id = self._stable_id_mapper.update(detections_with_id)

            # ---- Camera pose for THIS frame: telemetry interpolated to the
            # frame timestamp and smoothed with a centred (zero-lag) window.
            t_ms = frame_idx / self.input_fps * 1000.0
            footprint_corners = None
            detections_with_geo = []
            self.projector = None
            if self.tel_series.valid:
                self._last_tel = self.tel_series.raw_at(t_ms)
                self._smoothed_tel = self.tel_series.at(t_ms)
                try:
                    self.projector = GroundProjector(self._smoothed_tel, self.width, self.height,
                                                     self.geo_cfg, self._enu)
                    footprint_corners = self.projector.footprint()
                except Exception:
                    log.exception("Ground projection failed at frame %d", frame_idx)
                    self.projector = None

            if self.projector is not None:
                # Called even with no detections so unseen tracks age out.
                detections_with_geo = self._geo_tracker.update_with_tracker(
                    detections_with_id, self.projector, self.width, self.height,
                    t_s=t_ms / 1000.0, group_of=CLASS_ID_GROUPS.get)

            yield {
                "frame": frame,
                "frame_idx": frame_idx,
                "input_fps": self.input_fps,
                "width": self.width,
                "height": self.height,
                "ai_engine": self.ai_engine,
                "counts_this": counts_this,
                "detections": detections,
                "detections_with_geo": detections_with_geo,
                "footprint_corners": footprint_corners,
                "telemetry_raw": self._last_tel,
                "telemetry_smoothed": self._smoothed_tel,
                "scale_ref": self.scale_ref,
            }
            frame_idx += 1

    def release(self):
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()
        return False


# ---------------------------------------------------------------------------
# Video-file processing (same YOLO pipeline, file upload → file download)
# ---------------------------------------------------------------------------

def _process_video_file(input_path: str, output_path: str, ai_engine: str,
                        jsonl_path: str = None, request_uuid: str = None,
                        takeoff_height_m: float = None):
    """
    Process a local video file through the same YOLO detection + UI overlay
    pipeline used by the streaming endpoint, then write the annotated result
    to output_path as .mp4.

    When jsonl_path is provided, telemetry data is also written to the JSONL
    file every LOG_TELE_NTH_MS milliseconds during processing.

    When request_uuid is provided, a separate camera FOV ground-footprint
    JSON file (top-left/top-right/bottom-right/bottom-left lat/lon only) is
    also written to FOOTPRINT_LOG_DIR for each telemetry logging interval,
    alongside (not replacing) the existing telemetry JSONL log.
    """
    run = VideoAnalyticsRun(input_path, ai_engine, extract_telemetry=bool(jsonl_path),
                            takeoff_height_m=takeoff_height_m)
    width, height, input_fps = run.width, run.height, run.input_fps
    ai_engine = run.ai_engine  # normalized; may have fallen back to vehicle_count

    # Match the streaming pipeline's frame-skip logic
    frame_step = max(1, round(input_fps / OUTPUT_FPS))

    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}",
        "-r", str(OUTPUT_FPS),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        output_path,
    ]

    process = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    writer = AsyncFFmpegWriter(process, maxsize=OUTPUT_QUEUE_SIZE)

    # Sliding-window averaging: per-frame counts are stored in a deque of
    # length averaging_window_frames.  The running sum (interval_counts) is
    # updated by adding the newest frame and subtracting the oldest, so the
    # average is always computed over the latest 5 seconds of video and is
    # available from frame 1 onward (no "first window shows zeros" gap).
    interval_counts = {}
    interval_frames = 0
    averaging_window_frames = _averaging_window_for_fps(input_fps)
    count_history = deque(maxlen=averaging_window_frames)

    _all_groups_for_engine = ENGINE_LEGEND_GROUPS.get(ai_engine, [])
    last_avg_counts = {g: 0 for g in _all_groups_for_engine}

    # ---- Detection history for trailing dots ----
    detection_history = deque(maxlen=MAX_HISTORY_ENTRIES)

    FADE_FRAMES = 30
    write_counter = 0

    # ---- Telemetry JSONL logging setup ----
    jsonl_file = None
    last_telemetry_log_time = time.time()
    if jsonl_path:
        Path(jsonl_path).parent.mkdir(parents=True, exist_ok=True)
        jsonl_file = open(jsonl_path, "w")

    try:
        for fdata in run.frames():
            frame = fdata["frame"]
            frame_idx = fdata["frame_idx"]
            scale_ref = fdata["scale_ref"]
            counts_this = fdata["counts_this"]
            detections = fdata["detections"]
            last_detections_with_geo = fdata["detections_with_geo"]
            last_footprint_corners = fdata["footprint_corners"]
            last_tel = fdata["telemetry_raw"]

            write_counter += 1
            should_write = (write_counter % frame_step == 0)

            if ai_engine != "none" and should_write:
                for (x1, y1, x2, y2, cls_id, conf) in detections:
                    _draw_pin_marker(frame, x1, y1, x2, y2, scale_ref, cls_id)

            # ---- Record detection history for trailing dots ----
            current_ts_ms = frame_idx / input_fps * 1000
            detection_history.append({
                "timestamp_ms": current_ts_ms,
                "detections": detections,
            })

            # ---- Draw trail dots for past detections (small, fading) ----
            if should_write and detection_history:
                _draw_detection_trail(frame, detection_history, current_ts_ms, scale_ref)

            # ---- Sliding-window average ----
            frame_counts = dict(counts_this)
            count_history.append(frame_counts)
            for cls_name, cnt in frame_counts.items():
                interval_counts[cls_name] = interval_counts.get(cls_name, 0) + cnt
            interval_frames += 1

            # When the window overflows, subtract the oldest frame's counts
            if len(count_history) > averaging_window_frames:
                oldest = count_history.popleft()
                for cls_name, cnt in oldest.items():
                    if cls_name in interval_counts:
                        interval_counts[cls_name] -= cnt
                        if interval_counts[cls_name] <= 0:
                            del interval_counts[cls_name]
                interval_frames -= 1

            # Always recompute the average (available from frame 1 onward)
            if interval_frames > 0:
                avg = {g: 0 for g in _all_groups_for_engine}
                for cls, total in interval_counts.items():
                    gk = RAW_NAME_TO_GROUP.get(cls)
                    if gk and gk in avg:
                        avg[gk] += total
                last_avg_counts = {g: int(round(v / interval_frames)) for g, v in avg.items()}

            # ---- Telemetry JSONL logging ----
            if jsonl_file:
                now_check = time.time()
                if (now_check - last_telemetry_log_time) * 1000 >= LOG_TELE_NTH_MS:
                    last_telemetry_log_time = now_check

                    tel = last_tel

                    lat = tel.get("latitude") if tel else None
                    lng = tel.get("longitude") if tel else None
                    digipin_id = _get_digipin(lat, lng) if lat and lng else None

                    # ---- Build per-category detection dicts with geo ----
                    points_by_category = {}
                    for det in last_detections_with_geo:
                        x1, y1, x2, y2, cls_id, conf, pl, po, tid = det
                        group = CLASS_ID_GROUPS.get(cls_id, f"unknown_{cls_id}")
                        if group not in points_by_category:
                            points_by_category[group] = []
                        points_by_category[group].append({
                            "track_id": tid,
                            "x1": int(x1), "y1": int(y1),
                            "x2": int(x2), "y2": int(y2),
                            "center_x": int((x1 + x2) // 2),
                            "center_y": int((y1 + y2) // 2),
                            "confidence": round(float(conf), 4),
                            "predicted_lat":  round(pl, 6) if pl is not None else None,
                            "predicted_long": round(po, 6) if po is not None else None,
                        })

                    # ---- Footprint corners as JSON-serialisable dict ----
                    footprint_dict = None
                    if last_footprint_corners and len(last_footprint_corners) == 4:
                        _fl = ["top_left", "top_right", "bottom_right", "bottom_left"]
                        footprint_dict = {}
                        for _i, _flbl in enumerate(_fl):
                            _c = last_footprint_corners[_i]
                            footprint_dict[_flbl] = (
                                {"latitude": _c[0], "longitude": _c[1]}
                                if _c is not None else None)

                    log_entry = {
                        "timestamp": datetime.utcnow().isoformat() + "Z",
                        "frame_index": frame_idx,
                        "video_timestamp_ms": round(frame_idx / input_fps * 1000, 2),
                        "telemetry": tel,
                        "digipin": digipin_id,
                        "frame_corners": footprint_dict,
                        "detections": points_by_category,
                    }
                    if run.projector is not None:
                        log_entry["geoloc"] = {
                            "camera": run.projector.cam.source,
                            "hfov_deg": round(run.projector.cam.hfov_deg, 3),
                            "height_above_ground_m": round(run.projector.height, 2),
                            "pose_used": {k: round(float(fdata["telemetry_smoothed"][k]), 7)
                                          for k in GEOLOC_REQUIRED_TEL_FIELDS},
                        }

                    jsonl_file.write(json.dumps(log_entry) + "\n")
                    jsonl_file.flush()

            fade_alpha = min(1.0, frame_idx / FADE_FRAMES) if frame_idx < FADE_FRAMES else 1.0

            if should_write:
                # ---- Corner lat/lon labels at frame edges ----
                if last_footprint_corners:
                    _draw_corner_latlon_overlay(
                        frame, last_footprint_corners, width, height, scale_ref)

                # ---- Per-detection lat/lon labels + dots (tracked/locked) ----
                if last_detections_with_geo:
                    _draw_detection_latlon_overlay(
                        frame, last_detections_with_geo, width, height, scale_ref)

                if ai_engine != "none" and fade_alpha > 0.01:
                    if fade_alpha < 1.0:
                        overlay = frame.copy()
                        _draw_ui_overlay(overlay, ai_engine, last_avg_counts)
                        frame = cv2.addWeighted(overlay, fade_alpha, frame, 1 - fade_alpha, 0)
                    else:
                        _draw_ui_overlay(frame, ai_engine, last_avg_counts)

                if not writer.is_healthy():
                    run.release()
                    writer.stop()
                    process.stdin.close()
                    process.wait()
                    raise RuntimeError(f"FFmpeg terminated: {writer.last_error}")
                writer.write(frame)
    finally:
        if jsonl_file:
            jsonl_file.close()

    run.release()
    writer.stop()
    if process.stdin:
        process.stdin.close()
    process.wait()


def _cleanup_temp(path: str):
    try:
        os.unlink(path)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Scene generation for /process-video-mapping — NEW
#
# Reuses VideoAnalyticsRun (the exact same detect/track/geolocate pass that
# backs /process-video) and shapes its per-frame output into Scene JSON via
# mapping.scene.builder. Contains no drawing and no encoding of its own —
# those live entirely in the independent rendering subsystem under
# mapping/renderer/, invoked separately by the endpoint below.
# ---------------------------------------------------------------------------

def _process_video_for_scene(input_path: str, scene_jsonl_path: str, ai_engine: str,
                             takeoff_height_m: float = None) -> SceneMeta:
    """
    Runs the shared analytics pass and writes one Scene-JSON line per frame
    to scene_jsonl_path. Returns SceneMeta describing the run (disp_type is
    left blank here — the caller fills it in, since that's a request-level
    concept the analytics pass itself has no opinion about).
    """
    run = VideoAnalyticsRun(input_path, ai_engine, extract_telemetry=True,
                            takeoff_height_m=takeoff_height_m)
    motion_history = TrackMotionHistory()
    seen_track_ids = set()
    frame_count = 0

    # Same "true 5-second window" sizing as the video overlay legend (see
    # _averaging_window_for_fps above) — every SceneFrame's class_counts_avg
    # is the map-side equivalent of that same rolling average, not a
    # per-frame instantaneous count and not an unbounded cumulative total.
    avg_window_frames = _averaging_window_for_fps(run.input_fps)
    _all_display_labels = [info["label"] for info in GROUP_DISPLAY.values()]
    count_window = ClassCountWindow(avg_window_frames, all_groups=_all_display_labels)

    Path(scene_jsonl_path).parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(scene_jsonl_path, "w") as f:
            for fdata in run.frames():
                scene_frame = build_scene_frame(
                    fdata,
                    CLASS_ID_GROUPS,
                    GROUP_DISPLAY,
                    model.names,
                    motion_history,
                    seen_track_ids,
                    count_window,
                )
                f.write(json.dumps(scene_frame_to_dict(scene_frame)) + "\n")
                frame_count += 1
    finally:
        run.release()

    return SceneMeta(
        request_id="",
        ai_engine=run.ai_engine,
        disp_type="",
        source_fps=run.input_fps,
        frame_width=run.width,
        frame_height=run.height,
        total_frames=frame_count,
        averaging_window_frames=avg_window_frames,
    )


# ---------------------------------------------------------------------------
# /drone-analytics  (single endpoint, multi-stream)
# ---------------------------------------------------------------------------

@app.post("/drone-analytics")
def drone_analytics(
    request: DroneAnalyticsRequest,
    x_api_key: str = Header(...),
):
    validate_api_key(x_api_key)
    action = request.action.strip().lower()

    # ---- START ----
    if action == "start":
        pull_url  = request.stream_pull_url
        push_url  = request.stream_push_url
        ai_engine = (request.ai_engine or "").replace("-", "_").lower()
        data_ep   = request.data_endpoint or ""
        stream_id = request.stream_id or uuid.uuid4().hex[:12]

        if not pull_url:
            raise HTTPException(status_code=400, detail="stream_pull_url is required")
        if not push_url:
            raise HTTPException(status_code=400, detail="stream_push_url is required")
        if ai_engine not in ALLOWED_ENGINES:
            raise HTTPException(status_code=400,
                                detail=f"ai_engine must be one of {sorted(ALLOWED_ENGINES)}")

        try:
            rtmp_publish_url, http_flv_url = _resolve_push_urls(push_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        with _streams_lock:
            if stream_id in _streams:
                raise HTTPException(status_code=409,
                                    detail=f"A stream is already running for stream_id={stream_id!r}")
            if len(_streams) >= MAX_CONCURRENT_STREAMS:
                raise HTTPException(status_code=429,
                                    detail=f"Max concurrent streams reached ({MAX_CONCURRENT_STREAMS})")

            stream_state = {"running": True}
            config = {
                "pull_url": pull_url,
                "push_url": push_url,
                "ai_engine": ai_engine,
                "data_endpoint": data_ep,
            }
            worker_thread = threading.Thread(
                target=_stream_worker,
                args=(stream_id, stream_state, pull_url, push_url, ai_engine, data_ep),
                daemon=True,
            )
            _streams[stream_id] = {
                "thread": worker_thread,
                "state": stream_state,
                "config": config,
            }
            worker_thread.start()

        log.info("Started | stream_id=%s pull=%s push=%s engine=%s", stream_id, pull_url, push_url, ai_engine)

        return {
            "status": "ok",
            "message": "Stream processing started",
            "action": action,
            "stream_id": stream_id,
            "ai_engine": ai_engine,
            "data_endpoint": data_ep,
            "stream_pull_url": pull_url,
            "stream_push_url": push_url,
            "stream_push_rtmp_url": rtmp_publish_url,
            "stream_push_flv_url": http_flv_url,
        }

    # ---- STOP ----
    elif action == "stop":
        stream_id = request.stream_id

        with _streams_lock:
            if stream_id is None:
                # Backward-compatible convenience: with exactly one active
                # stream and no stream_id given, stop that one.
                if len(_streams) == 1:
                    stream_id = next(iter(_streams))
                elif len(_streams) == 0:
                    return {"status": "ok", "message": "No active stream", "action": action}
                else:
                    raise HTTPException(
                        status_code=400,
                        detail=f"stream_id is required (active streams: {list(_streams.keys())})",
                    )
            entry = _streams.get(stream_id)

        if entry is None:
            return {"status": "ok", "message": "No active stream", "action": action, "stream_id": stream_id}

        entry["state"]["running"] = False
        if entry["thread"].is_alive():
            entry["thread"].join(timeout=10)

        log.info("Processing stopped | stream_id=%s", stream_id)
        return {"status": "ok", "message": "Stream processing stopped", "action": action, "stream_id": stream_id}

    # ---- STOP ALL ----
    elif action == "stop_all":
        with _streams_lock:
            entries = list(_streams.items())

        for stream_id, entry in entries:
            entry["state"]["running"] = False
        for stream_id, entry in entries:
            if entry["thread"].is_alive():
                entry["thread"].join(timeout=10)

        log.info("Processing stopped for all streams (%d)", len(entries))
        return {
            "status": "ok",
            "message": f"Stopped {len(entries)} stream(s)",
            "action": action,
            "stream_ids": [sid for sid, _ in entries],
        }

    # ---- LIST ----
    elif action == "list":
        with _streams_lock:
            streams = {
                sid: entry["config"]
                for sid, entry in _streams.items()
            }
        return {"status": "ok", "action": action, "active_streams": streams, "count": len(streams)}

    else:
        raise HTTPException(status_code=400, detail="action must be 'start', 'stop', 'stop_all', or 'list'")


# ---------------------------------------------------------------------------
# /process-video  (file upload → processed .mp4 download + telemetry JSONL)
# ---------------------------------------------------------------------------

@app.post("/process-video")
async def process_video(
    file: UploadFile = File(...),
    ai_engine: str = "vehicle_count",
    takeoff_height_m: float = None,
    background_tasks: BackgroundTasks = None,
    x_api_key: str = Header(...),
):
    validate_api_key(x_api_key)
    ai_engine = ai_engine.replace("-", "_").lower()

    if not file.filename or not file.filename.lower().endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Only .mp4 files are supported")

    if ai_engine not in ALLOWED_ENGINES:
        raise HTTPException(status_code=400,
                            detail=f"ai_engine must be one of {sorted(ALLOWED_ENGINES)}")

    request_uuid = uuid.uuid4().hex
    now = datetime.utcnow()
    jsonl_dir = os.path.join(
        TELEMETRY_LOG_DIR,
        str(now.year),
        f"{now.month:02d}",
        f"{now.day:02d}",
    )
    os.makedirs(jsonl_dir, exist_ok=True)
    jsonl_path = os.path.join(jsonl_dir, f"{request_uuid}.jsonl")

    input_path = None
    output_path = None
    tmp_input = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    try:
        shutil.copyfileobj(file.file, tmp_input)
        tmp_input.close()
        input_path = tmp_input.name

        output_fd, output_path = tempfile.mkstemp(suffix=".mp4")
        os.close(output_fd)

        _process_video_file(input_path, output_path, ai_engine, jsonl_path=jsonl_path,
                            request_uuid=request_uuid, takeoff_height_m=takeoff_height_m)

        if background_tasks is not None:
            background_tasks.add_task(_cleanup_temp, input_path)
            background_tasks.add_task(_cleanup_temp, output_path)

        out_filename = f"processed_{file.filename}"
        return FileResponse(
            output_path,
            media_type="video/mp4",
            filename=out_filename,
            headers={
                "X-Request-ID": request_uuid,
                "X-Telemetry-Log": jsonl_path,
            },
        )
    except Exception as exc:
        if input_path:
            _cleanup_temp(input_path)
        if output_path:
            _cleanup_temp(output_path)
        log.exception("Video processing failed")
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# /process-video-mapping  (NEW — file upload → GIS/Digital-Twin MP4)
#
# Completely independent from /process-video above: separate request
# model (adds disp_type), separate response, separate output artifact.
# It reuses the SAME production analytics (_process_video_for_scene ->
# VideoAnalyticsRun) so detections/tracks/geolocation can never diverge
# from what /process-video reports for the same input.
#
# Pipeline: video -> analytics (shared) -> Scene JSON -> independent
# renderer subprocess (mapping/renderer/) -> MP4.
# ---------------------------------------------------------------------------

MAPPING_OUTPUT_DIR = os.getenv("MAPPING_OUTPUT_DIR", "output_mapping_videos")
MAPPING_SCENE_DIR = os.getenv("MAPPING_SCENE_DIR", "output_scene_json")


@app.post("/process-video-mapping")
async def process_video_mapping(
    file: UploadFile = File(...),
    ai_engine: str = "vehicle_count",
    disp_type: str = "density",
    takeoff_height_m: float = None,
    background_tasks: BackgroundTasks = None,
    x_api_key: str = Header(...),
):
    validate_api_key(x_api_key)
    ai_engine = ai_engine.replace("-", "_").lower()
    disp_type_raw = disp_type.strip().lower()

    if not file.filename or not file.filename.lower().endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Only .mp4 files are supported")

    if ai_engine not in ALLOWED_ENGINES:
        raise HTTPException(status_code=400,
                            detail=f"ai_engine must be one of {sorted(ALLOWED_ENGINES)}")

    try:
        disp_type_enum = DispType(disp_type_raw)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"disp_type must be one of {[d.value for d in DispType]}",
        )

    request_uuid = uuid.uuid4().hex
    now = datetime.utcnow()
    dated_subdir = os.path.join(str(now.year), f"{now.month:02d}", f"{now.day:02d}")

    scene_dir = os.path.join(MAPPING_SCENE_DIR, dated_subdir)
    os.makedirs(scene_dir, exist_ok=True)
    scene_jsonl_path = os.path.join(scene_dir, f"{request_uuid}.scene.jsonl")
    scene_meta_path = os.path.join(scene_dir, f"{request_uuid}.scene.meta.json")

    input_path = None
    tmp_input = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    try:
        shutil.copyfileobj(file.file, tmp_input)
        tmp_input.close()
        input_path = tmp_input.name

        # ---- Stage 1: shared production analytics -> Scene JSON ----
        scene_meta = _process_video_for_scene(input_path, scene_jsonl_path, ai_engine,
                                              takeoff_height_m=takeoff_height_m)
        scene_meta.request_id = request_uuid
        scene_meta.disp_type = disp_type_enum.value

        with open(scene_meta_path, "w") as f:
            json.dump(scene_meta_to_dict(scene_meta), f)

        # ---- Stage 2: render density + objects (always), plus real (3D
        # Digital Twin) when explicitly requested via disp_type="real" ----
        # output_dir = os.path.join(MAPPING_OUTPUT_DIR, dated_subdir)
        # os.makedirs(output_dir, exist_ok=True)
        # density_path = os.path.join(output_dir, f"{request_uuid}_density.mp4")
        # objects_path = os.path.join(output_dir, f"{request_uuid}_objects.mp4")
        # real_path = os.path.join(output_dir, f"{request_uuid}_real.mp4")
        # scene_dict = scene_meta_to_dict(scene_meta)

        # try:
        #     render_density_video(scene_dict, scene_jsonl_path, density_path,
        #                          mode="density", input_video_path=input_path)
        # except RendererError as exc:
        #     log.exception("Density renderer failed")
        #     raise HTTPException(status_code=502, detail=f"Density render failed: {exc}")

        # try:
        #     render_density_video(scene_dict, scene_jsonl_path, objects_path,
        #                          mode="objects", input_video_path=input_path)
        # except RendererError as exc:
        #     log.exception("Objects renderer failed")
        #     raise HTTPException(status_code=502, detail=f"Objects render failed: {exc}")

        # rendered_real = False
        # if disp_type_enum == DispType.real:
        #     try:
        #         render_density_video(scene_dict, scene_jsonl_path, real_path,
        #                              mode="real", input_video_path=input_path)
        #         rendered_real = True
        #     except RendererError as exc:
        #         log.exception("Real (3D Digital Twin) renderer failed")
        #         raise HTTPException(status_code=502, detail=f"Real render failed: {exc}")


        # ---- Stage 2: render only the requested mode(s) ----
        # disp_type="real"    -> real only          (1 render pass, ~3x faster)
        # disp_type="density" -> density + objects  (unchanged legacy behavior)
        # MAPPING_RENDER_ALL=1 forces all three regardless (legacy side-artifacts).
        output_dir = os.path.join(MAPPING_OUTPUT_DIR, dated_subdir)
        os.makedirs(output_dir, exist_ok=True)
        density_path = os.path.join(output_dir, f"{request_uuid}_density.mp4")
        objects_path = os.path.join(output_dir, f"{request_uuid}_objects.mp4")
        real_path = os.path.join(output_dir, f"{request_uuid}_real.mp4")
        scene_dict = scene_meta_to_dict(scene_meta)

        render_all = os.getenv("MAPPING_RENDER_ALL", "0") == "1"
        want_real = disp_type_enum == DispType.real
        want_density_objects = (not want_real) or render_all

        rendered_density = rendered_objects = rendered_real = False

        if want_density_objects:
            try:
                render_both_modes(scene_dict, scene_jsonl_path,
                                  density_path, objects_path,
                                  input_video_path=input_path)
                rendered_density = True
                rendered_objects = True
            except RendererError as exc:
                log.exception("Density+objects parallel render failed")
                raise HTTPException(status_code=502, detail=f"Render failed: {exc}")

        if want_real:
            try:
                render_density_video(scene_dict, scene_jsonl_path, real_path,
                                     mode="real", input_video_path=input_path)
                rendered_real = True
            except RendererError as exc:
                log.exception("Real (3D Digital Twin) renderer failed")
                raise HTTPException(status_code=502, detail=f"Real render failed: {exc}")

        if background_tasks is not None:
            background_tasks.add_task(_cleanup_temp, input_path)

        out_filename_density = f"mapped_density_{file.filename}"
        out_filename_objects = f"mapped_objects_{file.filename}"
        out_filename_real = f"mapped_real_{file.filename}"

        # When disp_type="real" was requested, the 3D Digital Twin video is
        # the primary deliverable returned in the response body; density and
        # objects remain available via their existing headers/routes.
        primary_path = real_path if rendered_real else density_path
        primary_filename = out_filename_real if rendered_real else out_filename_density
        primary_disp_type = "real" if rendered_real else "density"

        headers = {
            "X-Request-ID": request_uuid,
            "X-Scene-JSON": scene_jsonl_path,
            "X-Scene-Meta": scene_meta_path,
            "X-Disp-Type": primary_disp_type,
        }
        if rendered_objects:
            headers["X-Objects-Video"] = objects_path
            headers["X-Objects-Filename"] = out_filename_objects
        if rendered_density and rendered_real:
            headers["X-Density-Video"] = density_path
            headers["X-Density-Filename"] = out_filename_density
        if rendered_real:
            headers["X-Real-Video"] = real_path
            headers["X-Real-Filename"] = out_filename_real

        return FileResponse(
            primary_path,
            media_type="video/mp4",
            filename=primary_filename,
            headers=headers,
        )
    except HTTPException:
        if input_path:
            _cleanup_temp(input_path)
        raise
    except Exception as exc:
        if input_path:
            _cleanup_temp(input_path)
        log.exception("Video mapping processing failed")
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/process-video-mapping/{request_id}/objects")
async def download_objects_video(
    request_id: str,
    x_api_key: str = Header(...),
):
    """Download the objects-icon video for a completed /process-video-mapping request."""
    validate_api_key(x_api_key)
    import glob as _glob
    matches = _glob.glob(
        os.path.join(MAPPING_OUTPUT_DIR, "**", f"{request_id}_objects.mp4"),
        recursive=True,
    )
    if not matches:
        raise HTTPException(status_code=404, detail="Objects video not found for this request_id.")
    return FileResponse(
        matches[0],
        media_type="video/mp4",
        filename=f"mapped_objects_{request_id}.mp4",
    )


@app.get("/process-video-mapping/{request_id}/real")
async def download_real_video(
    request_id: str,
    x_api_key: str = Header(...),
):
    """Download the 3D Digital Twin (disp_type='real') video for a completed
    /process-video-mapping request. Only present if the original request was
    made with disp_type='real'."""
    validate_api_key(x_api_key)
    import glob as _glob
    matches = _glob.glob(
        os.path.join(MAPPING_OUTPUT_DIR, "**", f"{request_id}_real.mp4"),
        recursive=True,
    )
    if not matches:
        raise HTTPException(
            status_code=404,
            detail="Real (3D Digital Twin) video not found for this request_id. "
                   "It is only generated when disp_type='real' was requested.",
        )
    return FileResponse(
        matches[0],
        media_type="video/mp4",
        filename=f"mapped_real_{request_id}.mp4",
    )


# ---------------------------------------------------------------------------
# Entry point — allows `python3 app_v4.py` in addition to
# `uvicorn app_v4:app`. Single process only (see SERVER_HOST/PORT above).
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Live Drone Analytics v2 server")
    parser.add_argument("--host", default=SERVER_HOST,
                        help=f"Bind host (default: {SERVER_HOST}, or set SERVER_HOST env var)")
    parser.add_argument("--port", type=int, default=SERVER_PORT,
                        help=f"Bind port (default: {SERVER_PORT}, or set SERVER_PORT env var)")
    args = parser.parse_args()

    log.info("Starting server on %s:%d", args.host, args.port)
    uvicorn.run(app, host=args.host, port=args.port)