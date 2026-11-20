"""Measure the drone's true height above the road from its own footage (no assumptions).

DJI `rel_alt` is barometric height above the TAKE-OFF point, not above the road. On the
2026-07-14 flight the road sat 11 m above the take-off point, so `rel_alt` overstated the
height by 27 % (and every speed with it).

Method (motion parallax, any gimbal pitch/yaw): while the drone translates with a fixed
camera pose, a static ground point satisfies

    D_a + H * g_a = D_b + H * g_b      ->      H = -(dD . dg) / |dg|^2

D = drone position from GPS (m), g = that pixel's ground offset per metre of height
(ray casting with the measured intrinsics). Each matched SIFT feature gives one H.
Raised objects (trees, roofs, vehicles) are closer than the road and give a SMALLER H,
so the road is the upper cluster: the 90th percentile per frame pair. Verified on the
nadir flight 2026-07-14 20:10 (46-54 s): 40-42 m for every pair vs rel_alt 53 m.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path

import cv2
import numpy as np

from core.telemetry import TelemetryTransformer

log = logging.getLogger(__name__)
CACHE_DIR = Path(__file__).resolve().parent.parent / "out" / "selfcal_cache"


def _cache_key(uri: str) -> str:
    st = Path(uri).stat()
    return hashlib.sha1(f"{Path(uri).resolve()}|{st.st_size}|{st.st_mtime_ns}|v2".encode()).hexdigest()[:16]


def _pairs(tele, fps: float, min_move=3.0, max_move=25.0, max_gap=2.5, step=0.25, max_pairs=40):
    t, n = tele["t"], len(tele["t"])
    E, N, A = tele["east"], tele["north"], tele["rel_alt"]
    P, Y = tele["pitch"], tele["yaw"]
    out = []
    i = 0
    stride = max(1, int(round(step * fps)))
    while i < n:
        if P[i] <= -30:                                  # ground fills most of the view
            for j in range(i + int(0.5 * fps), min(n, i + int(max_gap * fps) + 1)):
                if abs(P[j] - P[i]) > 0.3 or abs(Y[j] - Y[i]) > 0.5 or abs(A[j] - A[i]) > 0.5:
                    break
                d = math.hypot(E[j] - E[i], N[j] - N[i])
                if d >= min_move:
                    if d <= max_move:
                        out.append((i, j, d))
                    break
        i += stride
    if len(out) > max_pairs:                              # spread over the clip
        idx = np.linspace(0, len(out) - 1, max_pairs).round().astype(int)
        out = [out[k] for k in idx]
    return out


def measure_height(uri: str, tele: dict, width: int, height: int, camera_model: str | None,
                   use_cache: bool = True) -> dict | None:
    """Returns {'pairs': [...], 'offset_m': rel_alt - H, ...} or None if the clip has no usable
    drone translation (e.g. a hover)."""
    key = _cache_key(uri)
    cache = CACHE_DIR / f"{key}.json"
    if use_cache and cache.exists():
        return json.loads(cache.read_text()) or None
    cap = cv2.VideoCapture(uri)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    pairs = _pairs(tele, fps)
    result = None
    if pairs:
        T = TelemetryTransformer(tele, width, height, camera_model=camera_model)
        sift = cv2.SIFT_create(nfeatures=5000)
        bf = cv2.BFMatcher(cv2.NORM_L2)
        rows = []
        for i, j, dist in pairs:
            imgs = []
            for k in (i, j):
                cap.set(cv2.CAP_PROP_POS_FRAMES, k)
                ok, im = cap.read()
                imgs.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if ok else None)
            if imgs[0] is None or imgs[1] is None:
                continue
            ka, da = sift.detectAndCompute(imgs[0], None)
            kb, db = sift.detectAndCompute(imgs[1], None)
            if da is None or db is None or len(ka) < 50 or len(kb) < 50:
                continue
            m = [x for x, y in bf.knnMatch(da, db, k=2) if x.distance < 0.7 * y.distance]
            if len(m) < 40:
                continue
            pa = np.float32([ka[x.queryIdx].pt for x in m])
            pb = np.float32([kb[x.trainIdx].pt for x in m])
            ta, tb = tele["t"][i], tele["t"][j]
            T.set_time(ta + 1e-4)
            ga, va = T.unit_ground_offsets(pa)
            Da = np.array([T.e0, T.n0])
            alt_a = float(tele["rel_alt"][T.i])
            T.set_time(tb + 1e-4)
            gb, vb = T.unit_ground_offsets(pb)
            Db = np.array([T.e0, T.n0])
            dD = Db - Da
            dg = gb - ga
            ok = va & vb & (np.hypot(dg[:, 0], dg[:, 1]) > 1e-4)
            if ok.sum() < 30:
                continue
            dg = dg[ok]
            Hf = -(dg @ dD) / (dg ** 2).sum(1)
            cos = -(dg @ dD) / (np.linalg.norm(dg, axis=1) * np.linalg.norm(dD) + 1e-12)
            good = (cos > 0.95) & (Hf > 2) & (Hf < 2 * alt_a)
            if good.sum() < 30:
                continue
            Hg = Hf[good]
            rows.append({"t": round(float(ta), 2), "moved_m": round(float(dist), 2),
                         "H_road": round(float(np.percentile(Hg, 90)), 2),
                         "H_median": round(float(np.median(Hg)), 2), "rel_alt": round(alt_a, 2),
                         "east": round(float(Da[0]), 1), "north": round(float(Da[1]), 1),
                         "features": int(good.sum())})
        if len(rows) >= 3:
            off = np.array([r["rel_alt"] - r["H_road"] for r in rows])
            result = {"method": "motion parallax (GPS translation)", "pairs": rows, "n_pairs": len(rows),
                      "offset_m": round(float(np.median(off)), 2),
                      "offset_iqr_m": [round(float(x), 2) for x in np.percentile(off, [25, 75])],
                      "east": round(float(np.median([r["east"] for r in rows])), 1),
                      "north": round(float(np.median([r["north"] for r in rows])), 1),
                      "camera_model": camera_model}
    cap.release()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(result or {}, indent=1))
    if result:
        log.info("height self-calibration: rel_alt minus true height above road = %.2f m "
                 "(IQR %s) from %d frame pairs", result["offset_m"], result["offset_iqr_m"], result["n_pairs"])
    return result


def reference_scale(T: TelemetryTransformer, points, length_m: float, t: float) -> float:
    """Height correction from a user-measured distance on the road: true / measured.
    On flat ground all distances scale linearly with height, so H_true = H * scale."""
    T.set_time(t)
    w = T.to_world(np.asarray(points, float))
    measured = float(np.hypot(*(w[1] - w[0])))
    if not np.isfinite(measured) or measured <= 0:
        raise ValueError("reference points are not on visible ground")
    return length_m / measured
