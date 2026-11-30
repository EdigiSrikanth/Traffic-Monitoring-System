"""Side-by-side output video: the drone video (left) and a street map (right) on which every
vehicle is drawn twice per frame - OLD logic (orange) and NEW logic (cyan), joined by a thin
line, so the improvement is visible frame by frame.

The map is one fixed street-map image for the whole video (tiles from MAP_TILE_URL, the same
server as the dashboard, downloaded once and cached in out/geolab/tiles); if tiles cannot be
fetched, the OSM roads are drawn instead (grey, as wide as the road; flyover decks lighter).
"""
from __future__ import annotations

import logging
import math
import os
import subprocess
import urllib.request
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("geolab.render")
TILE_DIR = Path(__file__).resolve().parent.parent / "out" / "geolab" / "tiles"
UA = "traffic-ai-geolab/1.0"
OLD_BGR = (40, 140, 255)          # orange
NEW_BGR = (255, 220, 0)           # cyan
DRONE_BGR = (255, 255, 255)
VH, MAP = 720, 720                # output height; map panel is MAP x MAP


def _merc(lat, lon, z):
    n = 256 * 2 ** z
    x = (lon + 180.0) / 360.0 * n
    s = math.sin(math.radians(lat))
    y = (0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * n
    return x, y


def _tile(z, x, y) -> np.ndarray | None:
    p = TILE_DIR / str(z) / str(x) / f"{y}.png"
    if not p.exists():
        url = os.getenv("MAP_TILE_URL", "https://tile.openstreetmap.org/{z}/{x}/{y}.png")
        url = url.replace("{z}", str(z)).replace("{x}", str(x)).replace("{y}", str(y)).replace("{s}", "a")
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=15).read()
        except Exception as exc:
            log.info("tile %s/%s/%s: %s", z, x, y, exc)
            return None
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    return img


class MapPanel:
    """A fixed map image around all points, with a lat/lon -> panel pixel transform."""

    def __init__(self, pts_ll: np.ndarray, roads: list | None, size: int = MAP, pad: float = 0.12):
        lat0, lat1 = pts_ll[:, 0].min(), pts_ll[:, 0].max()
        lon0, lon1 = pts_ll[:, 1].min(), pts_ll[:, 1].max()
        z = 19
        while z > 10:
            xa, ya = _merc(lat1, lon0, z)
            xb, yb = _merc(lat0, lon1, z)
            if max(xb - xa, yb - ya) * (1 + 2 * pad) <= size:
                break
            z -= 1
        self.z = z
        cx, cy = _merc((lat0 + lat1) / 2, (lon0 + lon1) / 2, z)
        self.x0, self.y0 = cx - size / 2, cy - size / 2
        self.size = size
        img = np.full((size, size, 3), 32, np.uint8)
        ok = 0
        tx0, ty0 = int(self.x0 // 256), int(self.y0 // 256)
        tx1, ty1 = int((self.x0 + size) // 256), int((self.y0 + size) // 256)
        for tx in range(tx0, tx1 + 1):
            for ty in range(ty0, ty1 + 1):
                t = _tile(z, tx, ty)
                if t is None:
                    continue
                ok += 1
                ox, oy = int(round(tx * 256 - self.x0)), int(round(ty * 256 - self.y0))
                sx0, sy0 = max(0, -ox), max(0, -oy)
                dx0, dy0 = max(0, ox), max(0, oy)
                w, h = min(256 - sx0, size - dx0), min(256 - sy0, size - dy0)
                if w > 0 and h > 0:
                    img[dy0:dy0 + h, dx0:dx0 + w] = t[sy0:sy0 + h, sx0:sx0 + w]
        self.tiles = ok > 0
        if self.tiles:
            img = cv2.addWeighted(img, 0.75, np.full_like(img, 255), 0.25, 0)   # paler, dots stand out
        elif roads:
            m_per_px = 156543.03 * math.cos(math.radians((lat0 + lat1) / 2)) / 2 ** z
            for r in sorted(roads, key=lambda r: r.get("bridge", False)):
                p = self.px(np.asarray(r["pts"], float)).round().astype(np.int32)
                th = max(1, int(round(r.get("width", 7.0) / m_per_px)))
                cv2.polylines(img, [p.reshape(-1, 1, 2)], False, (120, 120, 120) if not r.get("bridge") else (170, 170, 170), th)
        self.base = img
        self.m_per_px = 156543.03 * math.cos(math.radians((lat0 + lat1) / 2)) / 2 ** z

    def px(self, ll) -> np.ndarray:
        ll = np.asarray(ll, float).reshape(-1, 2)
        return np.array([[_merc(a, b, self.z)[0] - self.x0, _merc(a, b, self.z)[1] - self.y0] for a, b in ll])


def _label(img, text, org, scale=0.55, color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def render(uri: str, det: dict, placed: dict, hts: dict, out_path: Path, progress=None) -> dict:
    fps, W, H = det["fps"], det["width"], det["height"]
    f0, f1 = det["first_frame"], det["last_frame"]
    vw = int(round(VH * W / H / 2) * 2)
    old_by, new_by = {}, {}
    for d in placed["old"]:
        old_by.setdefault(d[0], {})[d[1]] = d
    for d in placed["new"]:
        new_by.setdefault(d[0], {})[d[1]] = d
    allp = np.array([d[3:5] for d in placed["old"]] + [d[3:5] for d in placed["new"]], float).reshape(-1, 2)
    if not len(allp):
        raise RuntimeError("nothing to draw: no vehicle was placed")
    lo, hi = np.percentile(allp, 1, axis=0), np.percentile(allp, 99, axis=0)      # the traffic, not stray dots
    panel = MapPanel(np.array([lo, hi]), placed.get("roads"))
    ts_new, ts_old = np.array(placed["t"]), np.array(placed["t_old"])
    route = placed["route"]
    rt = np.array([r["t"] for r in route]) if route else np.zeros(0)
    scale_px = 50.0 / panel.m_per_px                                     # a 50 m scale bar
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{vw + MAP}x{VH}",
           "-r", f"{fps:.4f}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    cap = cv2.VideoCapture(uri)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    sx, sy = vw / W, VH / H
    cls = placed["classes"]
    n = 0
    try:
        for f in range(f0, f1):
            ok, img = cap.read()
            if not ok:
                break
            t = f / fps
            left = cv2.resize(img, (vw, VH), interpolation=cv2.INTER_AREA)
            for tid, c, x1, y1, x2, y2 in det["rows"].get(f, []):
                if cls[c] in ("person",):
                    continue
                cv2.rectangle(left, (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy)), (230, 230, 230), 1)
            m = panel.base.copy()
            if len(rt):
                r = route[int(np.argmin(np.abs(rt - t)))]
                if len(r["view"]) > 2:
                    poly = panel.px(r["view"]).round().astype(np.int32)
                    ov = m.copy()
                    cv2.fillPoly(ov, [poly], (255, 255, 255))
                    m = cv2.addWeighted(ov, 0.18, m, 0.82, 0)
                    cv2.polylines(m, [poly], True, (255, 255, 255), 1, cv2.LINE_AA)
                dp = panel.px([[r["lat"], r["lon"]]])[0].round().astype(int)
                if 0 <= dp[0] < MAP and 60 <= dp[1] < MAP:                   # the drone, when in the map
                    cv2.drawMarker(m, tuple(dp), DRONE_BGR, cv2.MARKER_TRIANGLE_UP, 14, 2)
            ko = int(np.argmin(np.abs(ts_old - t))) if len(ts_old) else -1
            kn = int(np.argmin(np.abs(ts_new - t))) if len(ts_new) else -1
            od, nd = old_by.get(ko, {}), new_by.get(kn, {})
            for tid, d in nd.items():                              # connectors first
                if tid in od:
                    a = panel.px([od[tid][3:5]])[0].round().astype(int)
                    b = panel.px([d[3:5]])[0].round().astype(int)
                    cv2.line(m, tuple(a), tuple(b), (90, 90, 90), 1, cv2.LINE_AA)
            for d in od.values():
                p = panel.px([d[3:5]])[0].round().astype(int)
                cv2.circle(m, tuple(p), 4, OLD_BGR, -1, cv2.LINE_AA)
            for d in nd.values():
                p = panel.px([d[3:5]])[0].round().astype(int)
                if d[5]:
                    cv2.circle(m, tuple(p), 4, NEW_BGR, 1, cv2.LINE_AA)        # uncertain: ring
                else:
                    cv2.circle(m, tuple(p), 4, NEW_BGR, -1, cv2.LINE_AA)
                    cv2.circle(m, tuple(p), 4, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.rectangle(m, (0, 0), (MAP, 58), (20, 20, 20), -1)
            cv2.circle(m, (14, 16), 5, OLD_BGR, -1)
            _label(m, f"old logic  ({hts['old']['height_m']:.0f} m above road)", (26, 21), 0.5)
            cv2.circle(m, (14, 42), 5, NEW_BGR, -1)
            _label(m, f"new logic  ({hts['new']['height_m']:.0f} m above road)", (26, 47), 0.5)
            cv2.line(m, (MAP - 20 - int(scale_px), MAP - 18), (MAP - 20, MAP - 18), (0, 0, 0), 3)
            _label(m, "50 m", (MAP - 20 - int(scale_px), MAP - 26), 0.45)
            _label(left, f"t = {t:6.1f} s", (12, 28), 0.7)
            enc.stdin.write(np.hstack([left, m]).tobytes())
            n += 1
            if progress and n % 30 == 0:
                progress(n / max(1, f1 - f0))
    finally:
        cap.release()
        enc.stdin.close()
        enc.wait()
    if enc.returncode != 0:
        raise RuntimeError("video encoding failed")
    return {"frames": n, "map_zoom": panel.z, "map": "street map" if panel.tiles else "OSM roads (tiles unavailable)"}
