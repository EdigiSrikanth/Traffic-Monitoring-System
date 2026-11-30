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


# ---- scale check from vehicle sizes ------------------------------------------------------
# Each vehicle is a box of known size (length, width, height in m) standing on the road. With its
# driving direction known (from its motion between two frames 0.4 s apart), the camera geometry
# predicts the image box it must fill; the height scale is what makes prediction and detection
# agree. (The old check compared the longer box side with the vehicle LENGTH; in oblique views
# most cars drive towards / away from the camera and show their width plus a foreshortened
# length, so they looked 1.5-2x too small and the height came out 1.5-2x too high.)
VEHICLE_BOX_M = {"car": (4.2, 1.75, 1.55), "auto_rickshaw": (2.7, 1.4, 1.75), "motorcycle": (2.0, 0.75, 1.45)}
VEHICLE_LENGTH_M = {k: v[0] for k, v in VEHICLE_BOX_M.items()}


def _cuboid_box(T: TelemetryTransformer, centre_en, heading_deg: float, dims) -> tuple[float, float] | None:
    """Image (width, height) in px of a vehicle box standing on the road at `centre_en`."""
    L, W, Hh = dims
    d = np.array([math.sin(math.radians(heading_deg)), math.cos(math.radians(heading_deg))])
    q = np.array([d[1], -d[0]])
    c = np.asarray(centre_en, float)
    base = [c + d * a * L / 2 + q * b * W / 2 for a in (-1, 1) for b in (-1, 1)]
    pts = np.array([[p[0], p[1], z] for p in base for z in (0.0, Hh)])
    px = T.to_image3(pts)
    if not np.isfinite(px).all():
        return None
    return float(np.ptp(px[:, 0])), float(np.ptp(px[:, 1]))


def _footprint_centre(T: TelemetryTransformer, box, dims) -> np.ndarray:
    from drone_geoloc import contact_fraction
    x1, y1, x2, y2 = box
    dep = math.degrees(T.alpha + math.atan((y2 - T.cy) / T.f))
    f = contact_fraction(dep, 0.5 * (dims[0] + dims[1]), dims[2])
    return T.to_world([[0.5 * (x1 + x2), y2 - f * (y2 - y1)]])[0]


def _box_scale(T, box, heading_deg, dims) -> float | None:
    """true / assumed height scale from one vehicle: a box of the real size at the true height
    looks like a box `1/s` the size at the assumed height (similar triangles about the camera)."""
    ow, oh = box[2] - box[0], box[3] - box[1]
    s = 1.0
    for _ in range(3):                                  # size and footprint depend a little on s
        dd = tuple(x / s for x in dims)
        c = _footprint_centre(T, box, dd)
        if not np.isfinite(c).all():
            return None
        pr = _cuboid_box(T, c, heading_deg, dd)
        if pr is None or pr[0] <= 0 or pr[1] <= 0:
            return None
        s *= (pr[0] + pr[1]) / (ow + oh)
        if not (0.05 < s < 20):
            return None
    return s


def _match(a_boxes, a_cls, b_boxes, b_cls):
    """Pairs (i, j): the same vehicle in two nearby frames (same class, nearest centre, close)."""
    if not len(a_boxes) or not len(b_boxes):
        return []
    ca = np.column_stack([(a_boxes[:, 0] + a_boxes[:, 2]) / 2, (a_boxes[:, 1] + a_boxes[:, 3]) / 2])
    cb = np.column_stack([(b_boxes[:, 0] + b_boxes[:, 2]) / 2, (b_boxes[:, 1] + b_boxes[:, 3]) / 2])
    d = np.hypot(*(ca[:, None, :] - cb[None, :, :]).transpose(2, 0, 1))
    size = np.maximum(a_boxes[:, 2] - a_boxes[:, 0], a_boxes[:, 3] - a_boxes[:, 1])
    out, used = [], set()
    for i in np.argsort(d.min(1)):
        j = int(np.argmin(d[i]))
        if j in used or a_cls[i] != b_cls[j] or d[i, j] > 1.5 * size[i]:
            continue
        if np.sum(d[:, j] < d[i, j]) > 0:              # another vehicle is closer to it: ambiguous
            continue
        used.add(j)
        out.append((int(i), j))
    return out


def vehicle_size_scale(uri: str, T: TelemetryTransformer, detector, t0: float = 0.0,
                       t1: float | None = None, n_frames: int = 24, use_cache: bool = True,
                       gap_s: float = 0.4) -> dict | None:
    """When the height above the road cannot be measured (the drone hovers), check the scale
    against the size of the vehicles in the video. Returns {'ratio': true / assumed height,
    'n': vehicles, 'iqr': [p25, p75], 'median_m': {class: apparent length}} or None (too few
    moving vehicles). Cached per video, so the API's geometry views use the same scale."""
    cache = CACHE_DIR / f"{_cache_key(uri)}_size_cuboid.json"
    if use_cache and cache.exists():
        return json.loads(cache.read_text()) or None
    if detector is None:
        return None
    cap = cv2.VideoCapture(uri)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_all = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    end = min(t1 if t1 is not None else 1e9, n_all / fps if n_all else t0 + 60.0, t0 + 120.0)
    gap_f = max(1, int(round(gap_s * fps)))

    def grab(frame):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, img = cap.read()
        return img if ok else None

    scales, lengths = [], {}
    for ts in np.linspace(t0, max(t0, end - gap_s - 0.1), n_frames):
        fa = int(ts * fps)
        ia, ib = grab(fa), grab(fa + gap_f)
        if ia is None or ib is None:
            continue
        h, w = ia.shape[:2]
        da, db = detector([ia])[0], detector([ib])[0]
        na = np.array([str(c) for c in da.data.get("class_name", [])], dtype=object)
        nb = np.array([str(c) for c in db.data.get("class_name", [])], dtype=object)
        xa, xb = np.asarray(da.xyxy, float).reshape(-1, 4), np.asarray(db.xyxy, float).reshape(-1, 4)
        for i, j in _match(xa, na, xb, nb):
            dims = VEHICLE_BOX_M.get(na[i])
            box = xa[i]
            if dims is None or box[0] <= 2 or box[1] <= 2 or box[2] >= w - 3 or box[3] >= h - 3:
                continue                                       # cut by the frame edge
            T.set_time(fa / fps)
            pa = _footprint_centre(T, box, dims)
            T.set_time((fa + gap_f) / fps)
            pb = _footprint_centre(T, xb[j], dims)
            mv = pb - pa
            move_px = np.hypot((xb[j, 0] + xb[j, 2] - box[0] - box[2]) / 2, (xb[j, 1] + xb[j, 3] - box[1] - box[3]) / 2)
            if not np.isfinite(mv).all() or move_px < max(3.0, 0.12 * (box[2] - box[0])):
                continue                                       # parked: driving direction unknown
            T.set_time(fa / fps)
            s = _box_scale(T, box, math.degrees(math.atan2(mv[0], mv[1])), dims)
            if s is not None:
                scales.append(s)
                lengths.setdefault(na[i], []).append(dims[0] / s)
    cap.release()
    result = None
    if len(scales) >= 12:
        sc = np.asarray(scales)
        result = {"ratio": round(float(np.median(sc)), 4), "n": len(sc), "method": "vehicle boxes (direction-aware)",
                  "iqr": [round(float(x), 3) for x in np.percentile(sc, [25, 75])],
                  "median_m": {k: round(float(np.median(v)), 2) for k, v in lengths.items()}}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(result))
    return result
