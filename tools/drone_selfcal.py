"""Measure the drone camera's geometry from its own footage (no spec-sheet assumptions).

1. Focal length (+ radial distortion k1, telemetry time lag) from PURE ROTATION:
   while the drone holds position and the gimbal tilts by a known angle (telemetry),
   static scene points move by K * R(dpitch) * K^-1 (independent of height). Fit f, k1, lag.
2. Height above ground from PURE TRANSLATION with the camera straight down:
   ground features shift by f * d / H pixels when the drone moves d metres (GPS) -> H.
   Compare with the barometric `rel_alt` (height above the TAKE-OFF point).

    ./run.sh -m tools.drone_selfcal rotation  <video> --segments 41-83 14-24
    ./run.sh -m tools.drone_selfcal translation <video> --segments 48-54 --f 1376
"""
from __future__ import annotations

import argparse
import json
import math

import cv2
import numpy as np
from scipy.optimize import least_squares

from core.telemetry import parse_dji_srt


def read_frames(uri: str, idxs: list[int]) -> dict[int, np.ndarray]:
    cap = cv2.VideoCapture(uri)
    out = {}
    for i in sorted(set(idxs)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, img = cap.read()
        if ok:
            out[i] = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cap.release()
    return out


_sift = cv2.SIFT_create(nfeatures=4000)
_matcher = cv2.BFMatcher(cv2.NORM_L2)


def match(a: np.ndarray, b: np.ndarray, ransac_px: float = 4.0):
    ka, da = _sift.detectAndCompute(a, None)
    kb, db = _sift.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 30 or len(kb) < 30:
        return None
    m = [x for x, y in _matcher.knnMatch(da, db, k=2) if x.distance < 0.75 * y.distance]
    if len(m) < 30:
        return None
    pa = np.float32([ka[x.queryIdx].pt for x in m])
    pb = np.float32([kb[x.trainIdx].pt for x in m])
    # static scene dominates: a homography RANSAC removes moving vehicles / mismatches
    H, inl = cv2.findHomography(pa, pb, cv2.RANSAC, ransac_px)
    if H is None:
        return None
    inl = inl.ravel().astype(bool)
    return pa[inl], pb[inl]


# ----------------------------------------------------------------- rotation model
def undistort_norm(xy: np.ndarray, k1: float) -> np.ndarray:
    """Distorted normalised coords -> ideal (fixed-point iterations)."""
    u = xy.copy()
    for _ in range(5):
        r2 = (u ** 2).sum(1, keepdims=True)
        u = xy / np.maximum(1 + k1 * r2, 0.2)
    return u


def distort_norm(xy: np.ndarray, k1: float) -> np.ndarray:
    r2 = (xy ** 2).sum(1, keepdims=True)
    return xy * (1 + k1 * r2)


def tilt_matrix(d_alpha: float) -> np.ndarray:
    """Camera tilts DOWN by d_alpha (rad): a fixed world ray seen in the new camera frame."""
    c, s = math.cos(d_alpha), math.sin(d_alpha)
    # camera axes x right, y down, z forward. Tilting down: a point that was straight ahead
    # ends up ABOVE the new image centre (y < 0). Verified on footage: dpitch<0 -> scene moves up.
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def project_rotation(pa, f, k1, d_alpha, cx, cy):
    xy = undistort_norm((pa - [cx, cy]) / f, k1)
    rays = np.c_[xy, np.ones(len(xy))]
    r = rays @ tilt_matrix(d_alpha).T
    xy2 = r[:, :2] / r[:, 2:3]
    return distort_norm(xy2, k1) * f + [cx, cy]


def rotation_cmd(a):
    tele = parse_dji_srt(a.video)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    cx, cy = W / 2, H / 2
    pitch_t = lambda t: float(np.interp(t, tele["t"], tele["pitch"]))
    pos = lambda t: np.array([np.interp(t, tele["t"], tele[k]) for k in ("east", "north", "rel_alt")])
    pairs = []
    for seg in a.segments:
        t0, t1 = map(float, seg.split("-"))
        t = t0
        while t + a.gap <= t1:
            ta, tb = t, t + a.gap
            dp = abs(pitch_t(tb) - pitch_t(ta))
            moved = np.linalg.norm(pos(tb) - pos(ta))
            if 1.0 <= dp <= 15 and moved < 0.3:
                pairs.append((int(round(ta * fps)), int(round(tb * fps))))
            t += a.step
    frames = read_frames(a.video, [i for p in pairs for i in p])
    data = []
    for ia, ib in pairs:
        if ia not in frames or ib not in frames:
            continue
        m = match(frames[ia], frames[ib])
        if m is None or len(m[0]) < 40:
            continue
        sel = np.random.default_rng(0).choice(len(m[0]), min(300, len(m[0])), replace=False)
        data.append((ia / fps, ib / fps, m[0][sel], m[1][sel]))
    print(f"rotation pairs used: {len(data)} of {len(pairs)}")
    if not data:
        return

    def resid(p):
        f, k1, lag = p
        out = []
        for ta, tb, pa, pb in data:
            d_alpha = math.radians(-(pitch_t(tb + lag) - pitch_t(ta + lag)))   # more negative pitch = tilt down
            out.append((project_rotation(pa, f, k1, d_alpha, cx, cy) - pb).ravel())
        return np.concatenate(out)

    best = None
    for f0 in (1100, 1250, 1400, 1550):
        r = least_squares(resid, [f0, 0.0, 0.0], loss="soft_l1", f_scale=2.0,
                          bounds=([600, -0.5, -1.0], [3000, 0.5, 1.0]))
        if best is None or r.cost < best.cost:
            best = r
    f, k1, lag = best.x
    res = np.abs(resid(best.x)).reshape(-1, 2)
    # per-pair f with k1/lag fixed: shows the spread (uncertainty)
    per = []
    for ta, tb, pa, pb in data:
        def r1(p, ta=ta, tb=tb, pa=pa, pb=pb):
            d_alpha = math.radians(-(pitch_t(tb + lag) - pitch_t(ta + lag)))
            return (project_rotation(pa, p[0], k1, d_alpha, cx, cy) - pb).ravel()
        per.append(least_squares(r1, [f], loss="soft_l1", f_scale=2.0).x[0])
    per = np.array(per)
    out = {"video": a.video, "pairs": len(data), "f_px": round(f, 1), "k1": round(k1, 4),
           "telemetry_lag_s": round(lag, 3),
           "hfov_deg": round(math.degrees(2 * math.atan(W / 2 / f)), 2),
           "f_per_pair_median": round(float(np.median(per)), 1),
           "f_per_pair_iqr": [round(float(x), 1) for x in np.percentile(per, [25, 75])],
           "median_reproj_px": round(float(np.median(np.hypot(res[:, 0], res[:, 1]))), 2)}
    print(json.dumps(out, indent=2))


# ----------------------------------------------------------------- translation (nadir) model
def translation_cmd(a):
    tele = parse_dji_srt(a.video)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    cx, cy = W / 2, H / 2
    g = lambda k, t: float(np.interp(t + a.lag, tele["t"], tele[k]))
    est = []
    for seg in a.segments:
        t0, t1 = map(float, seg.split("-"))
        t = t0
        while t + a.gap <= t1:
            ta, tb = t, t + a.gap
            t += a.step
            if abs(g("pitch", ta) + 90) > 1 or abs(g("pitch", tb) + 90) > 1:
                continue
            ia, ib = int(round(ta * fps)), int(round(tb * fps))
            fr = read_frames(a.video, [ia, ib])
            m = match(fr[ia], fr[ib], ransac_px=3.0)
            if m is None:
                continue
            pa, pb = m
            # undistort, then the median ground shift in ideal pixels
            ua = undistort_norm((pa - [cx, cy]) / a.f, a.k1) * a.f
            ub = undistort_norm((pb - [cx, cy]) / a.f, a.k1) * a.f
            shift = np.median(ub - ua, axis=0)
            de = g("east", tb) - g("east", ta)
            dn = g("north", tb) - g("north", ta)
            dist = math.hypot(de, dn)
            if dist < a.min_move:
                continue
            H_est = a.f * dist / float(np.hypot(*shift))
            # direction check: ground should move opposite to the drone's heading-relative motion
            yaw = math.radians(g("yaw", ta))
            fwd = de * math.sin(yaw) + dn * math.cos(yaw)
            right = de * math.cos(yaw) - dn * math.sin(yaw)
            pred_dir = np.array([-right, fwd]) / dist            # image x right, y down
            cosang = float(np.dot(pred_dir, shift / np.hypot(*shift)))
            est.append((ta, dist, H_est, g("rel_alt", ta), cosang, len(pa)))
    if not est:
        print("no usable translation pairs")
        return
    e = np.array(est)
    good = e[e[:, 4] > 0.95]
    print(f"translation pairs: {len(e)}, direction-consistent: {len(good)}")
    for r in good:
        print(f"  t={r[0]:5.1f}s moved {r[1]:5.2f} m  H_est={r[2]:5.2f} m  rel_alt={r[3]:5.2f} m  "
              f"dir_cos={r[4]:.3f} matches={int(r[5])}")
    out = {"f_px": a.f, "k1": a.k1, "H_est_median": round(float(np.median(good[:, 2])), 2),
           "H_est_iqr": [round(float(x), 2) for x in np.percentile(good[:, 2], [25, 75])],
           "rel_alt_median": round(float(np.median(good[:, 3])), 2)}
    out["height_ratio_est_over_rel_alt"] = round(out["H_est_median"] / out["rel_alt_median"], 4)
    print(json.dumps(out, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rotation")
    r.add_argument("video")
    r.add_argument("--segments", nargs="+", required=True, help="t0-t1 seconds with fixed position")
    r.add_argument("--gap", type=float, default=0.5)
    r.add_argument("--step", type=float, default=0.5)
    t = sub.add_parser("translation")
    t.add_argument("video")
    t.add_argument("--segments", nargs="+", required=True)
    t.add_argument("--f", type=float, required=True)
    t.add_argument("--k1", type=float, default=0.0)
    t.add_argument("--lag", type=float, default=0.0)
    t.add_argument("--gap", type=float, default=1.0)
    t.add_argument("--step", type=float, default=0.25)
    t.add_argument("--min-move", type=float, default=2.0)
    a = ap.parse_args()
    {"rotation": rotation_cmd, "translation": translation_cmd}[a.cmd](a)


if __name__ == "__main__":
    main()
