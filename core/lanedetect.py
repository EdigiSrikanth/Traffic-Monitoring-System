"""Automatic lanes from trajectories (Setup -> Lanes -> "Detect lanes automatically").

DataFromSky-style movement clustering instead of the coarse direction regions of
core/roadsections.py:

1. Each vehicle's smoothed ground point (box bottom centre, the point core/lanes.py assigns with)
   while it moves, resampled to K points by arc length, in travel order.
2. Long tracks are clustered (average linkage) by a direction-aware symmetric "mean closest point"
   distance: two tracks belong together only if they follow the same route the same way. A
   straight movement and a turn that share their approach stay apart, because the turn's other
   half is far from the straight path.
3. Per movement: the reference path (the most central long member) is refined to the median of
   the members' nearest points -> centre line. The width at each point is the members' lateral
   spread (10th..90th percentile) plus the local vehicle width, so it narrows with perspective.
4. Near-duplicate movements are merged; a movement that is only a piece of a longer one is dropped.
   All tracks (also short, broken ones) are then counted on the movement whose path they follow.

Pure numpy/scipy, no AI re-run; reads the overlay frames like the other builders.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from core.roadsections import Track, collect_tracks, motion

K = 24                    # points per resampled track
N_OUT = 40                # points per lane centre line (= core/lanes.N_POINTS)
CAR_M = 4.5               # a car's length, for the scale when nothing else is known


def _resample(p: np.ndarray, n: int) -> np.ndarray:
    seg = np.hypot(*np.diff(p, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] <= 0:
        return np.repeat(p[:1], n, 0)
    s = np.linspace(0, cum[-1], n)
    return np.stack([np.interp(s, cum, p[:, 0]), np.interp(s, cum, p[:, 1])], 1)


def _headings(p: np.ndarray) -> np.ndarray:
    d = np.gradient(p, axis=0)
    return d / np.maximum(np.hypot(*d.T), 1e-9)[:, None]


def _directed(a: np.ndarray, ha: np.ndarray, B: np.ndarray, HB: np.ndarray):
    """Mean distance from a's points to their nearest point on each of B (n, K, 2), and the mean
    cosine between a's heading and B's heading there."""
    d = np.hypot(a[None, :, None, 0] - B[:, None, :, 0], a[None, :, None, 1] - B[:, None, :, 1])   # n,K,K
    k = d.argmin(2)
    dist = np.take_along_axis(d, k[..., None], 2)[..., 0].mean(1)
    hb = np.take_along_axis(HB, k[..., None].repeat(2, -1), 1)                                     # n,K,2
    cos = (hb * ha[None]).sum(2).mean(1)
    return dist, cos


def _pick_epoch(tracks: list[Track], index: dict) -> tuple[float, float | None]:
    t_start = float(index.get("start_s", 0.0))
    cuts = sorted(float(t) for t in index.get("view_resets", []) if float(t) > t_start)
    bounds = list(zip([t_start] + cuts, cuts + [None]))
    def n_in(a, b):
        return sum(1 for tr in tracks if ((tr.t >= a) & ((tr.t < b) if b is not None else True)).sum() >= 3)
    return max(bounds, key=lambda ab: n_in(*ab))


def detect(index: dict, frames, max_lanes: int = 12, min_share: float = 0.02, min_vehicles: int = 3) -> dict:
    classes = list(index["classes"])
    W, H, fps = int(index["width"]), int(index["height"]), float(index["fps"])
    skip = {i for i, c in enumerate(classes) if c == "person"}
    car = classes.index("car") if "car" in classes else None
    tracks = collect_tracks(frames, fps, skip)
    t0, t1 = _pick_epoch(tracks, index) if tracks else (0.0, None)
    diag = math.hypot(W, H)

    paths, sizes, widths, lengths, is_car = [], [], [], [], []
    for tr in tracks:
        sel = (tr.t >= t0) & ((tr.t < t1) if t1 is not None else True)
        if sel.sum() < 5:
            continue
        m = motion(Track(tr.tid, tr.cls, tr.t[sel], tr.box[sel], tr.edge[sel]))
        if m is None or m.moving.sum() < 3:
            continue
        mv = np.nonzero(m.moving)[0]
        a, b = mv[0], mv[-1] + 1
        p = np.stack([m.x[a:b], m.y[a:b]], 1)
        L = float(np.hypot(*np.diff(p, axis=0).T).sum())
        size = float(np.median(m.size[a:b]))
        if L < max(3.0 * size, 0.04 * diag):
            continue
        bw = m.box[a:b]
        paths.append(_resample(p, K))
        sizes.append(size)
        widths.append(float(np.median(np.minimum(bw[:, 2] - bw[:, 0], bw[:, 3] - bw[:, 1]))))
        lengths.append(L)
        is_car.append(tr.cls == car)
    n = len(paths)
    out = {"version": 1, "epoch": [t0, t1], "tracks": n, "lanes": []}
    if n < min_vehicles:
        return out
    P = np.stack(paths)                                     # n,K,2
    HP = np.stack([_headings(p) for p in P])
    sizes, widths, lengths = np.asarray(sizes), np.asarray(widths), np.asarray(lengths)
    cars = sizes[np.asarray(is_car)]
    unit = float(np.median(cars)) if len(cars) >= 5 else float(np.percentile(sizes, 75))   # ~ a car length
    px_m = unit / CAR_M

    # ---- cluster the long tracks (the ones that show a whole route)
    # (a fixed share would drop whole movements whose tracks all have the same length as the cut)
    long_ = np.nonzero(lengths >= min(0.85 * np.percentile(lengths, 35), 8 * unit))[0]
    if len(long_) < 2:
        long_ = np.arange(n)
    Pl, Hl = P[long_], HP[long_]
    m_ = len(long_)
    D = np.zeros((m_, m_))
    for i in range(m_):
        d, c = _directed(Pl[i], Hl[i], Pl, Hl)
        D[i] = np.where(c > 0.5, d, 1e6)
    D = np.maximum(D, D.T)
    np.fill_diagonal(D, 0)
    T = 1.1 * unit                                          # ~5 m: neighbouring lanes of one movement stay together
    lab = fcluster(linkage(squareform(np.minimum(D, 1e6), checks=False), "average"), T, "distance") if m_ > 1 else np.ones(1, int)

    cands = []
    for c in np.unique(lab):
        mem = long_[lab == c]
        if len(mem) < min_vehicles:
            continue
        sub = D[np.ix_(lab == c, lab == c)]
        score = sub.mean(1) / unit - 0.6 * lengths[mem] / lengths[mem].max()
        ref = P[mem[int(score.argmin())]]
        cands.append(_refine(_resample(ref, N_OUT), P[mem], T))

    # ---- every track (long or short) goes to the movement whose path it follows best
    def count(cs):
        best, bd = np.full(n, -1), np.full(n, np.inf)
        for j, cl in enumerate(cs):
            dd, cc = _to_line(P, HP, cl)
            ok = (dd < T) & (cc > 0.5) & (dd < bd)
            best[ok], bd[ok] = j, dd[ok]
        return best

    # merge near-duplicates and drop movements that are just a piece of a longer one
    cands.sort(key=lambda cl: -_length(cl))
    keep: list[np.ndarray] = []
    for cl in cands:
        hc = _headings(cl)
        dup = False
        for k in keep:
            d_in, c_in = _directed(cl, hc, k[None], _headings(k)[None])
            if c_in[0] > 0.5 and d_in[0] < 0.6 * T:        # cl lies along k (same or a part of it)
                dup = True
                break
        if not dup:
            keep.append(cl)
    best = count(keep)
    lanes = []
    for j, cl in enumerate(keep):
        mem = np.nonzero(best == j)[0]
        if len(mem) < max(min_vehicles, min_share * n):
            continue
        w = _widths(cl, P[mem], widths[mem], px_m)
        nrm = _normals(cl)
        left, right = cl + nrm * (w / 2)[:, None], cl - nrm * (w / 2)[:, None]
        r = lambda a: [[int(round(x)), int(round(y))] for x, y in a]
        lanes.append({"centre": r(cl), "left": r(left), "right": r(right), "width_px": round(float(np.median(w)), 1),
                      "vehicles": int(len(mem)), "length_px": round(_length(cl), 1)})
    lanes.sort(key=lambda l: -l["vehicles"])
    out["lanes"] = lanes[:max_lanes]
    out["px_per_m"] = round(px_m, 2)
    return out


def _to_line(P: np.ndarray, HP: np.ndarray, line: np.ndarray):
    """For each track (n, K, 2): mean distance of its points to the nearest point of `line`, and the
    mean cosine between its heading and the line's heading there."""
    hl = _headings(line)
    d = np.hypot(P[:, :, None, 0] - line[None, None, :, 0], P[:, :, None, 1] - line[None, None, :, 1])
    k = d.argmin(2)
    dist = np.take_along_axis(d, k[..., None], 2)[..., 0].mean(1)
    cos = (hl[k] * HP).sum(2).mean(1)
    return dist, cos


def _length(p: np.ndarray) -> float:
    return float(np.hypot(*np.diff(p, axis=0).T).sum())


def _normals(c: np.ndarray) -> np.ndarray:
    h = _headings(c)
    return np.stack([h[:, 1], -h[:, 0]], 1)                 # left of travel (image y points down)


def _refine(ref: np.ndarray, members: np.ndarray, T: float) -> np.ndarray:
    """The median of the members' nearest points to each reference point, smoothed."""
    pts = members.reshape(-1, 2)
    cen = ref.copy()
    for _ in range(2):
        d = np.hypot(cen[:, None, 0] - pts[None, :, 0], cen[:, None, 1] - pts[None, :, 1])
        for i in range(len(cen)):
            near = pts[d[i] < 0.8 * T]
            if len(near) >= 3:
                cen[i] = np.median(near, 0)
        cen = np.stack([ndimage.uniform_filter1d(cen[:, k], 5, mode="nearest") for k in (0, 1)], 1)
        cen = _resample(_trim_hooks(cen), len(ref))
    return cen


def _trim_hooks(c: np.ndarray, max_deg: float = 40.0) -> np.ndarray:
    """Drop end points that bend back sharply (the members' last points bunch up at an end)."""
    def ang(a, b):
        return math.degrees(abs(math.atan2(a[0] * b[1] - a[1] * b[0], a @ b)))
    c = c.copy()
    for _ in range(2):                                    # the start, then the (reversed) end
        while len(c) > 8:
            d0, d1 = c[1] - c[0], c[4] - c[1]
            if np.hypot(*d0) < 1e-6 or ang(d0, d1) > max_deg:
                c = c[1:]
            else:
                break
        c = c[::-1]
    return c


def _widths(cl: np.ndarray, members: np.ndarray, veh_w: np.ndarray, px_m: float) -> np.ndarray:
    """Lane width at each centre point: lateral spread of the members there + a vehicle width."""
    nrm = _normals(cl)
    pts = members.reshape(-1, 2)
    vw = np.repeat(veh_w, members.shape[1])
    w = np.full(len(cl), np.nan)
    for i in range(len(cl)):
        rel = pts - cl[i]
        along = np.abs(rel @ np.array([nrm[i][1], -nrm[i][0]]))
        lat = rel @ nrm[i]
        near = (along < 0.08 * _length(cl) + 1) & (np.abs(lat) < 6 * px_m)
        if near.sum() >= 3:
            lo, hi = np.percentile(lat[near], [15, 85])
            w[i] = (hi - lo) + float(np.median(vw[near]))
    if np.all(np.isnan(w)):
        return np.full(len(cl), 3.5 * px_m)
    idx = np.arange(len(cl))
    ok = ~np.isnan(w)
    w = np.interp(idx, idx[ok], w[ok])
    w = ndimage.median_filter(w, 7, mode="nearest")
    w = ndimage.uniform_filter1d(w, 5, mode="nearest")
    return np.clip(w, 2.5 * px_m, 12 * px_m)
