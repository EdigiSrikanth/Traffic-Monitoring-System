"""Detect and track every vehicle in the video (the same YOLO weights and ByteTrack settings as the
main app, but its own instances: nothing is shared at run time).

Output: per frame a list of rows [track id, class index, x1, y1, x2, y2] in full-resolution
pixels, plus the class list. Each track gets one class (confidence-weighted vote).
"""
from __future__ import annotations

import logging
import os
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("geolab.detect")
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = "weights/yolo26x_traffic.pt"


def weights_path() -> str:
    w = os.getenv("GEOLAB_WEIGHTS", DEFAULT_WEIGHTS)
    return str(w if Path(w).is_absolute() else ROOT / w)


def detect_and_track(uri: str, start_s: float = 0.0, end_s: float | None = None, batch: int = 8,
                     progress=None) -> dict:
    """{'fps', 'width', 'height', 'first_frame', 'classes', 'rows': {frame: [[tid, cls, x1, y1, x2, y2], ...]}}"""
    from core.config import ModelCfg, TrackerCfg
    from core.detector import Detector
    from core.tracker import ClassVoter, make_tracker
    det = Detector.from_cfg(ModelCfg(weights=weights_path()))
    cap = cv2.VideoCapture(uri)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_all = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    f0 = int(round(max(0.0, start_s) * fps))
    f1 = min(n_all, int(round(end_s * fps))) if end_s else n_all
    if f0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    tracker = make_tracker(TrackerCfg(), fps)
    voter = ClassVoter()
    raw: dict[int, list] = defaultdict(list)          # frame -> [tid, class name, box]
    f = f0
    while f < f1:
        imgs, idx = [], []
        while len(imgs) < batch and f < f1:
            ok, img = cap.read()
            if not ok:
                f1 = f
                break
            imgs.append(img)
            idx.append(f)
            f += 1
        if not imgs:
            break
        for fi, img, d in zip(idx, imgs, det(imgs)):
            d = tracker.update(d, fi / fps, img)
            if len(d) == 0 or d.tracker_id is None:
                continue
            d = voter.update(d)
            for tid, name, box in zip(d.tracker_id, d.data["class_name"], d.xyxy):
                raw[fi].append((int(tid), str(name), [round(float(v), 1) for v in box]))
        if progress:
            progress((f - f0) / max(1, f1 - f0))
    cap.release()
    classes = sorted({voter.get(t) for rows in raw.values() for t, _, _ in rows})
    cix = {c: i for i, c in enumerate(classes)}
    rows = {fi: [[t, cix[voter.get(t)], *b] for t, _, b in r] for fi, r in raw.items()}
    log.info("detected %d tracks in %d frames", len({t for r in raw.values() for t, _, _ in r}), f1 - f0)
    return {"fps": fps, "width": W, "height": H, "first_frame": f0, "last_frame": f1, "classes": classes, "rows": rows}
