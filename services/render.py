"""Annotated MP4 made on the server from the stored overlay data (the AI is NOT run again).

The dashboard normally builds the download in the viewer's browser (WebCodecs). Browsers only
offer WebCodecs on https:// or localhost pages, so a dashboard opened as http://<lan-ip>:8610
cannot. Then it asks the API, which runs this module as a separate process:

    python -m services.render --src video.mp4 --overlay out/<cam>/overlay \
        --out out/<cam>/exports/annotated_2x.mp4 --status out/<cam>/exports/status.json \
        --speed 2 --layers '{"boxes": true, "hidden": ["person"]}'

Same frames and timing as the browser export: speed < 1 shows every frame for longer (slow
motion), speed >= 1 keeps the frame rate and skips frames. Drawing is core/annotate.py (the
design the browser overlay was ported from). Progress goes to the status JSON file.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import supervision as sv

from core.annotate import Annotator, PanelData
from core.heatgrid import heat_fields, heat_rgba, load_arrays, up_factor
from core.heatscale import HEX, RGB as HEAT_RGB, band, band_array
from core.roadsections import BAND_RGB, Fader, SectionsModel, place_badge, window_occupancy
from PIL import Image, ImageDraw
from core.streams import nvenc_available
from services.overlay import chunk_name, read_chunk, read_timeline

log = logging.getLogger("render")

F_OVER = 1                     # services/overlay.py row flags
NVENC_MAX_W = 4096             # h264_nvenc limit; wider frames use x264


def write_status(path: Path, **st):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(st))
    os.replace(tmp, path)


def frame_plan(f0: int, f1: int, fps: float, speed: float) -> tuple[list[int], float]:
    """Source frame indices to show, and the output frame rate (same as web/src/overlay/export.ts)."""
    if speed < 1:
        return list(range(f0, f1)), fps * speed
    out, j = [], 0
    while (k := f0 + round(j * speed)) < f1:
        out.append(k)
        j += 1
    return out, fps


class OverlayFrames:
    """Rows of one frame, loading the gzipped chunks on demand (keeps the last two)."""

    def __init__(self, overlay_dir: Path, idx: dict):
        self.dir, self.cf, self.chunks = overlay_dir, idx["chunk_frames"], set(idx["chunks"])
        self.cache: dict[int, dict[int, list]] = {}

    def rows(self, frame: int) -> list:
        k = frame // self.cf
        if k not in self.cache:
            data = {}
            if k in self.chunks and (self.dir / chunk_name(k)).exists():
                data = {int(i): rows for i, rows in read_chunk(self.dir / chunk_name(k))["f"]}
            self.cache[k] = data
            for old in [c for c in self.cache if c < k - 1]:
                del self.cache[old]
        return self.cache[k].get(frame, [])


class Scene:
    """Count totals and day/night state as the video time advances (monotonic)."""

    def __init__(self, idx: dict, tl: dict):
        self.cross = sorted(tl.get("crossings", []), key=lambda c: c[0])
        self.dn = sorted([e for e in tl.get("events", []) if e[1] == "daynight"], key=lambda e: e[0])
        self.i = self.j = 0
        self.state = self.dn[0][4].get("state", "day") if self.dn else "day"
        self.lines = [SimpleNamespace(id=l["id"], in_label=l["in_label"], out_label=l["out_label"],
                                      p1=np.asarray(l["points"][0], float), p2=np.asarray(l["points"][1], float),
                                      totals={"in": {}, "out": {}}) for l in idx["lines"]]
        self.by_id = {l.id: l for l in self.lines}

    def advance(self, t: float):
        while self.i < len(self.cross) and self.cross[self.i][0] <= t:
            _, line, d, cls = self.cross[self.i][:4]
            ln = self.by_id.get(line)
            if ln is not None and d in ("in", "out"):
                ln.totals[d][cls] = ln.totals[d].get(cls, 0) + 1
            self.i += 1
        while self.j < len(self.dn) and self.dn[self.j][0] <= t + 1e-6:
            self.state = self.dn[self.j][4].get("state", self.state)
            self.j += 1


class SectionsLayer:
    """Direction areas (core/roadsections.py, sections.json): the live "Road density" fill
    (`sections` layer, coverage + speed, same maths as the player) and the "Paths" layer: each
    direction's flow line with its count badge on it."""

    def __init__(self, overlay_dir: Path, idx: dict, frames: "OverlayFrames", hidden: set[str], opts: dict,
                 fill: bool = False, paths: bool = True):
        p = overlay_dir / "sections.json"
        self.model = None
        if p.exists() and (fill or paths):
            try:
                self.model = SectionsModel(json.loads(p.read_bytes()), list(idx["classes"]))
            except (ValueError, KeyError) as exc:
                log.warning("road density layer skipped: %s", exc)
        self.frames, self.fps = frames, float(idx["fps"])
        self.hidden = {i for i, c in enumerate(idx["classes"]) if c in hidden}
        self.badge = opts.get("badge", "total")
        self.window = float(opts.get("window", 2.0)) if fill else 0.0
        self.alpha = float(opts.get("opacity", 0.3))
        self.on_fill, self.on_paths = fill, paths
        self.fader = Fader()
        self.cache: dict = {}
        self.polys: dict[int, dict] = {}
        self.masks: dict[int, np.ndarray] = {}
        self.last = None

    def _geometry(self, ep, shape):
        key = id(ep)
        if key not in self.polys:
            polys = {sl["id"]: [np.asarray(q, np.float64).round().astype(np.int32).reshape(-1, 1, 2)
                                for q in sl["polygons"] if len(q) > 2]
                     for s in ep["raw"]["sections"] for sl in s["slices"]}
            mask = np.zeros(shape[:2], np.uint8)
            for ps in polys.values():
                if ps:
                    cv2.fillPoly(mask, ps, 255, cv2.LINE_8)
            self.polys[key], self.masks[key] = polys, mask
        return self.polys[key], self.masks[key]

    def update(self, k: int, t: float):
        """Measure this frame (the window only when the live fill is shown)."""
        self.last = None
        if self.model is None:
            return
        ep = self.model.epoch_at(t)
        if ep is None:
            return
        occ, now, kmh = window_occupancy(self.model, ep, self.frames.rows, k, self.fps, self.window,
                                         self.hidden, self.cache)
        self.last = (ep, now, t, occ, kmh)

    def fill(self, frame: np.ndarray) -> np.ndarray:
        if not self.on_fill or self.last is None:
            return frame
        ep, now, t, occ, kmh = self.last
        polys, mask = self._geometry(ep, frame.shape)
        lv = self.model.levels(occ, kmh)
        cols = self.fader.step(t, {sid: BAND_RGB[lv[sid]] for sid in polys})
        layer = frame.copy()
        for sid, ps in polys.items():
            if ps:
                r, g, b = cols[sid]
                cv2.fillPoly(layer, ps, (b, g, r), cv2.LINE_AA)
        blended = cv2.addWeighted(layer, self.alpha, frame, 1 - self.alpha, 0)
        np.copyto(frame, blended, where=(mask > 0)[..., None])
        return frame

    def flow_lines(self, frame: np.ndarray, scale: float) -> np.ndarray:
        """Main traffic directions as smooth tapered arrows (white, soft shadow); older files
        without arrows: the faint centre line of each direction."""
        if not self.on_paths or self.last is None:
            return frame
        secs = self.last[0]["raw"]["sections"]
        if any("major" in s for s in secs):
            arrows = [np.asarray(s["arrow"], float).round().astype(np.int32).reshape(-1, 1, 2)
                      for s in secs if s.get("major") and s.get("arrow")]
            if not arrows:
                return frame
            off = max(2, int(round(3 * scale)))
            shadow = frame.copy()
            for p in arrows:
                cv2.fillPoly(shadow, [p + off], (0, 0, 0), cv2.LINE_AA)
            frame = cv2.addWeighted(shadow, 0.35, frame, 0.65, 0)
            lay = frame.copy()
            for p in arrows:
                cv2.fillPoly(lay, [p], (250, 250, 250), cv2.LINE_AA)
            frame = cv2.addWeighted(lay, 0.85, frame, 0.15, 0)
            for p in arrows:
                cv2.polylines(frame, [p], True, (120, 120, 120), max(1, int(round(scale))), cv2.LINE_AA)
            return frame
        lines = [np.asarray(s["flow"], float) for s in secs if s.get("flow")]
        if not lines:
            return frame
        lay = frame.copy()
        lw = max(2, int(round(2 * scale)))
        for a in lines:
            pts = a.round().astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(lay, [pts], False, (0, 0, 0), lw + 2, cv2.LINE_AA)
        for a in lines:
            pts = a.round().astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(lay, [pts], False, (255, 255, 255), lw, cv2.LINE_AA)
            tip, d = a[-1], a[-1] - a[max(0, len(a) - 3)]
            n = float(np.hypot(*d)) or 1.0
            ux, uy = d / n
            hl = 7 * lw
            tri = np.array([tip, tip - hl * np.array([ux, uy]) + 0.45 * hl * np.array([-uy, ux]),
                            tip - hl * np.array([ux, uy]) - 0.45 * hl * np.array([-uy, ux])])
            cv2.fillPoly(lay, [tri.round().astype(np.int32)], (255, 255, 255), cv2.LINE_AA)
        return cv2.addWeighted(lay, 0.55, frame, 0.45, 0)

    def badges(self, frame: np.ndarray, annot) -> np.ndarray:
        if not self.on_paths or self.last is None or self.badge == "off":
            return frame
        ep, now, t = self.last[:3]
        totals = self.model.totals_at(ep, t, self.hidden)
        H, W = frame.shape[:2]
        placed: list = []
        arrows = any("major" in s for s in ep["raw"]["sections"])
        for si, s in enumerate(ep["raw"]["sections"]):
            if arrows and not s.get("major"):
                continue                                      # only the main directions
            txt = {"total": f"{totals[si]} vehicles" if arrows else f"{totals[si]}", "now": f"{now[si]} now",
                   "both": f"{totals[si]} · {now[si]} now"}[self.badge]
            patch = annot._label_patch(txt, (28, 28, 26), False)
            h, w = patch.shape[:2]
            r = h // 2
            disc = 2 * r + 2 if s.get("arrow_deg") is not None else 0
            line = s.get("arrow_line") or s.get("flow")
            if line:                                          # on its arrow / flow line
                bx0, by0 = place_badge(line, w + disc, h, placed)
                x, y = bx0 + disc, by0
            else:
                bx, by = s["badge"]
                x, y = bx - (w + disc) / 2 + disc, by - h / 2
            x = int(np.clip(x, disc, W - w))
            y = int(np.clip(y, 0, H - h))
            roi = frame[y:y + h, x:x + w].astype(np.float32)
            frame[y:y + h, x:x + w] = (roi * (1 - patch[..., 3:4]) + patch[..., :3]).astype(np.uint8)
            if s.get("arrow_deg") is not None:               # direction arrow in a dark disc
                cx, cy = x - r - 2, y + r
                cv2.circle(frame, (cx, cy), r, (26, 28, 28), -1, cv2.LINE_AA)
                a = np.radians(s["arrow_deg"])
                tip = (cx + np.cos(a) * r * 0.65, cy + np.sin(a) * r * 0.65)
                back = (cx - np.cos(a) * r * 0.5, cy - np.sin(a) * r * 0.5)
                n = (-np.sin(a) * r * 0.45, np.cos(a) * r * 0.45)
                tri = np.array([tip, (back[0] + n[0], back[1] + n[1]), (back[0] - n[0], back[1] - n[1])])
                cv2.fillPoly(frame, [tri.round().astype(np.int32)], (240, 239, 236), cv2.LINE_AA)
        return frame


class HeatLayer:
    """The whole-clip Heatmap (core/heatgrid.py, heat.json + heat_e<N>.bin.gz), same maths as
    web/src/overlay/heat.ts: blurred numerators / weights, upsampled, three crisp colours, alpha
    from coverage. One cached layer per epoch and mode, so each frame is a single blend."""

    def __init__(self, overlay_dir: Path, W: int, H: int, opacity: float = 0.85, style: str = "hex"):
        self.dir, self.W, self.H, self.opacity, self.style = overlay_dir, W, H, opacity, style
        self.head = None
        p = overlay_dir / "heat.json"
        if p.exists():
            try:
                self.head = json.loads(p.read_bytes())
            except ValueError as exc:
                log.warning("heatmap skipped: %s", exc)
        self.arrays: dict[int, dict] = {}
        self.layers: dict[tuple, tuple] = {}
        self.values: dict[tuple, np.ndarray] = {}

    @property
    def scale(self) -> dict:
        return self.head["heat_scale"] if self.head else {"speed_kmh": [10, 30], "density": [0.15, 0.4]}

    def epoch(self, t: float):
        if not self.head:
            return None
        for e in self.head["epochs"]:
            if e["t_start"] <= t + 1e-9 and (e["t_end"] is None or t < e["t_end"]):
                return e if e.get("painted", True) else None
        return None

    def _arr(self, e):
        if e["id"] not in self.arrays:
            self.arrays[e["id"]] = load_arrays((self.dir / e["file"]).read_bytes(), self.head["rows"], self.head["cols"])
        return self.arrays[e["id"]]

    def _hex_layer(self, e, mode, which: str = "hex"):
        """Hexagon honeycomb (core/hexgrid.py, built into heat.json): drawn once per epoch/mode.
        which="cells": the Density view's finer honeycomb (light cells faint, busy cells solid)."""
        from core.hexgrid import ALPHA_LEVELS, CELL_EDGE, CELL_FILL, CELL_LEVEL_STEP, alpha_level, cell_edge_rgb
        X = e.get(which) or {}
        rgb = np.zeros((self.H, self.W, 3), np.uint8)
        a = np.zeros((self.H, self.W), np.float32)
        lw = max(1, int(round(1.2 * self.W / 1920)))
        shapes = []
        for cx, cy, ring, veh, spd, dens in X.get("hexes", []):
            b = band(mode, spd if mode == "speed" else dens, self.scale) if (spd if mode == "speed" else dens) is not None else -1
            if b < 0:
                continue
            poly = np.asarray(ring, float).reshape(-1, 2).round().astype(np.int32).reshape(-1, 1, 2)
            c = HEAT_RGB[b][::-1]
            lv = alpha_level(veh, X.get("vol_p90", 1.0))
            fa = CELL_FILL[b] + CELL_LEVEL_STEP * lv if which == "cells" else ALPHA_LEVELS[lv]
            cv2.fillPoly(rgb, [poly], c, cv2.LINE_AA)
            cv2.fillPoly(a, [poly], fa * self.opacity / 0.85, cv2.LINE_8)
            if which == "cells":
                shapes.append((poly, cell_edge_rgb(HEAT_RGB[b])[::-1], CELL_EDGE[b]))
            else:
                shapes.append((poly, tuple(int(v * 0.6) for v in c), 0.9))
        for poly, edge, ea in shapes:                     # crisp outline of every hex
            cv2.polylines(rgb, [poly], True, edge, lw, cv2.LINE_AA)
            cv2.polylines(a, [poly], True, ea, lw, cv2.LINE_AA)
        return rgb, np.clip(a, 0, 1)

    def _layer(self, e, mode):
        key = (e["id"], mode, self.style)
        if key not in self.layers and self.style in ("hex", "cells") and e.get(self.style):
            rgb, a = self._hex_layer(e, mode, self.style)
            ys, xs = np.nonzero(a > 0.004)
            if not len(ys):
                self.layers[key] = None
            else:
                y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                a3 = a[y0:y1, x0:x1, None]
                premul = (rgb[y0:y1, x0:x1] * a3).round().astype(np.uint8)
                inv = np.repeat(((1 - a3) * 255).round().astype(np.uint8), 3, axis=2)
                self.layers[key] = ((y0, y1, x0, x1), premul, inv)
        if key not in self.layers:
            f = up_factor(self.head["cell_px"])
            rgb, a = heat_rgba(self._arr(e), e["observed_s"], mode, self.scale, self.opacity, f)
            full = (int(round(self.head["cols"] * self.head["cell_px"])), int(round(self.head["rows"] * self.head["cell_px"])))
            rgb = cv2.resize(np.ascontiguousarray(rgb[..., ::-1]), full, interpolation=cv2.INTER_LINEAR)[:self.H, :self.W]
            a = cv2.resize(a, full, interpolation=cv2.INTER_LINEAR)[:self.H, :self.W]
            ys, xs = np.nonzero(a > 0.004)
            if not len(ys):
                self.layers[key] = None
            else:
                y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                a3 = a[y0:y1, x0:x1, None]
                premul = (rgb[y0:y1, x0:x1] * a3).round().astype(np.uint8)
                inv = np.repeat(((1 - a3) * 255).round().astype(np.uint8), 3, axis=2)
                self.layers[key] = ((y0, y1, x0, x1), premul, inv)
        return self.layers[key]

    def draw(self, frame: np.ndarray, t: float, mode: str) -> np.ndarray:
        e = self.epoch(t)
        if e is None:
            return frame
        L = self._layer(e, mode)
        if L is None:
            return frame
        (y0, y1, x0, x1), premul, inv = L
        roi = frame[y0:y1, x0:x1]
        frame[y0:y1, x0:x1] = cv2.add(cv2.multiply(roi, inv, scale=1 / 255.0), premul)
        return frame

    def value_at(self, t: float, mode: str, x: float, y: float) -> float:
        """The heat value under an image point (density colouring of trails)."""
        e = self.epoch(t)
        if e is None:
            return float("nan")
        key = (e["id"], mode)
        if key not in self.values:
            self.values[key] = heat_fields(self._arr(e), e["observed_s"], mode, 1)[0]
        v = self.values[key]
        c = self.head["cell_px"]
        gx, gy = int(x // c), int(y // c)
        if 0 <= gy < v.shape[0] and 0 <= gx < v.shape[1]:
            return float(v[gy, gx])
        return float("nan")


def draw_trails(frame: np.ndarray, frames: "OverlayFrames", k: int, fps: float, classes: list[str],
                hidden: set[str], trail_s: float, peds: bool, mode: str, scale: dict, heat: HeatLayer | None,
                t: float) -> np.ndarray:
    """Smooth trails (5-point moving average) of the last `trail_s` seconds, each piece coloured
    by the current mode with the 3-colour scale; older half drawn see-through (as the player)."""
    n = max(2, int(round(trail_s * fps)))
    tracks: dict[int, list] = {}
    for r in frames.rows(k):
        c = classes[r[1]] if r[1] < len(classes) else ""
        if c in hidden or (c == "person" and not peds):
            continue
        tracks[int(r[0])] = []
    if not tracks:
        return frame
    for f in range(k - n, k + 1):
        for r in frames.rows(f):
            pts = tracks.get(int(r[0]))
            if pts is not None and not (r[7] & 2):
                pts.append(((r[2] + r[4]) / 2, float(r[5]), r[6] / 10.0 if r[6] >= 0 else np.nan, classes[r[1]] == "person"))
    W = frame.shape[1]
    lw = max(2, int(round(W / 640)))
    old_layer = frame.copy()
    new_pieces = []
    for pts in tracks.values():
        if len(pts) < 3:
            continue
        a = np.asarray([p[:3] for p in pts], float)
        m = min(5, len(a))
        xs = np.convolve(np.pad(a[:, 0], (m // 2, m - 1 - m // 2), mode="edge"), np.ones(m) / m, "valid")
        ys = np.convolve(np.pad(a[:, 1], (m // 2, m - 1 - m // 2), mode="edge"), np.ones(m) / m, "valid")
        P = np.column_stack([xs, ys])
        is_ped = pts[0][3]
        if mode == "speed":
            v = a[:, 2]
            ok = np.isfinite(v)
            v = np.interp(np.arange(len(v)), np.nonzero(ok)[0], v[ok]) if ok.any() else v
            b = band_array("speed", v, scale)
        else:
            b = np.array([band("density", heat.value_at(t, "density", x, y), scale) if heat else -1
                          for x, y in P], np.int8)
        cols = [(150, 150, 150) if (is_ped or bi < 0) else HEAT_RGB[bi][::-1] for bi in b]
        ip = P.round().astype(np.int32)
        cv2.polylines(old_layer, [ip.reshape(-1, 1, 2)], False, (0, 0, 0), lw + 2, cv2.LINE_AA)
        half = len(ip) // 2
        for i in range(len(ip) - 1):
            seg = (tuple(ip[i]), tuple(ip[i + 1]), cols[i + 1])
            if i < half:
                cv2.line(old_layer, seg[0], seg[1], seg[2], lw, cv2.LINE_AA)
            else:
                new_pieces.append(seg)
    frame = cv2.addWeighted(old_layer, 0.6, frame, 0.4, 0)
    for p0, p1, c in new_pieces:
        cv2.line(frame, p0, p1, c, lw, cv2.LINE_AA)
    return frame


def _hex_bgr(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    r, g, b = (int(c[i:i + 2], 16) for i in (0, 2, 4))
    return b, g, r


LANE_FLOW_PX_S = 90.0                 # flow dashes, video px per second (x scale): draw.ts LANE_FLOW_PX_S


def _text_on(bgr) -> tuple[int, int, int]:
    b, g, r = (c / 255 for c in bgr)
    return (17, 17, 16) if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.55 else (255, 255, 255)


def _dashes(line: np.ndarray, on: float, off: float, offset: float):
    """Segments [(p, q), ...] of a dash pattern along a polyline (canvas setLineDash semantics)."""
    seg = np.hypot(*np.diff(line, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    L, per = float(cum[-1]), on + off
    out, s = [], (offset % per) - per                    # the pattern moves forward by `offset`
    while s < L:
        a, b = max(0.0, s), min(L, s + on)
        if b > a:
            out.append((np.array([np.interp(a, cum, line[:, 0]), np.interp(a, cum, line[:, 1])]),
                        np.array([np.interp(b, cum, line[:, 0]), np.interp(b, cum, line[:, 1])])))
        s += per
    return out


class LanesLayer:
    """Lanes (lanes.json, services/lanes.py), drawn like the player (draw.ts drawLanes): a soft
    translucent ribbon in the lane's colour (or its busyness now, with laneFill), a glowing centre
    line with moving flow dashes and an arrowhead; a solid label in the lane's colour."""

    def __init__(self, overlay_dir: Path, fill: bool = False):
        self.data = None
        p = overlay_dir / "lanes.json"
        if p.exists():
            try:
                self.data = json.loads(p.read_bytes())
            except ValueError:
                self.data = None
        if self.data and not self.data.get("lanes"):
            self.data = None
        self.fill = fill
        if self.data:
            import bisect
            self._bisect = bisect
            self.t = self.data["series"]["t"]
            self.first = {l["id"]: sorted((m[2], m[0]) for m in self.data["members"].get(l["id"], []))
                          for l in self.data["lanes"]}

    def _i(self, t: float) -> int:
        return max(0, self._bisect.bisect_right(self.t, t) - 1)

    def _band(self, lid: str, i: int) -> int:
        b0, b1 = self.data.get("bands", [0.08, 0.2])
        occ = self.data["series"][lid]["occ"][i]
        return 0 if occ < b0 else 1 if occ < b1 else 2

    def draw(self, frame: np.ndarray, t: float, scale: float) -> np.ndarray:
        if not self.data:
            return frame
        i = self._i(t)
        lay, ribbons = frame.copy(), []
        for l in self.data["lanes"]:
            poly = np.asarray(l["polygon"], float).round().astype(np.int32).reshape(-1, 1, 2)
            col = HEAT_RGB[self._band(l["id"], i)][::-1] if self.fill and self.t else _hex_bgr(l["color"])
            cv2.fillPoly(lay, [poly], col, cv2.LINE_AA)
            ribbons.append((poly, col))
        a = 0.34 if self.fill else 0.26
        frame = cv2.addWeighted(lay, a, frame, 1 - a, 0)
        edge = frame.copy()                                              # thin soft edges
        for poly, col in ribbons:
            cv2.polylines(edge, [poly], True, col, max(1, int(round(1.2 * scale))), cv2.LINE_AA)
        frame = cv2.addWeighted(edge, 0.55, frame, 0.45, 0)
        glow = frame.copy()
        lines = []
        for l in self.data["lanes"]:
            c = np.asarray(l["centre"], float)
            if len(c) < 3:
                continue
            line = c[1:-1]
            col = _hex_bgr(l["color"])
            pts = line.round().astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(glow, [pts], False, col, max(3, int(round(9 * scale))), cv2.LINE_AA)
            lines.append((line, pts, col))
        frame = cv2.addWeighted(glow, 0.35, frame, 0.65, 0)              # soft glow under the line
        lw = max(2, int(round(3 * scale)))
        for line, pts, col in lines:
            cv2.polylines(frame, [pts], False, col, lw, cv2.LINE_AA)
            for p, q in _dashes(line, 6 * scale, 22 * scale, (t * LANE_FLOW_PX_S * scale) % (28 * scale)):
                cv2.line(frame, tuple(p.round().astype(int)), tuple(q.round().astype(int)), (235, 235, 235),
                         max(2, int(round(2.2 * scale))), cv2.LINE_AA)
            (x1, y1), (x0, y0) = line[-1], line[-3]
            ang = math.atan2(y1 - y0, x1 - x0)
            L, W = 16 * scale, 9 * scale
            ca, sa = math.cos(ang), math.sin(ang)
            tri = np.array([(x1 + ca * L * 0.6, y1 + sa * L * 0.6),
                            (x1 - ca * L * 0.4 - sa * W, y1 - sa * L * 0.4 + ca * W),
                            (x1 - ca * L * 0.4 + sa * W, y1 - sa * L * 0.4 - ca * W)]).round().astype(np.int32)
            cv2.fillPoly(frame, [tri], col, cv2.LINE_AA)
        return frame

    def badges(self, frame: np.ndarray, annot, t: float) -> np.ndarray:
        if not self.data:
            return frame
        from core.roadsections import place_badge
        i = self._i(t)
        H, W = frame.shape[:2]
        placed: list = []
        for l in self.data["lanes"]:
            seen = {tid for t0, tid in self.first[l["id"]] if t0 <= t}
            busy = bool(self.t)                            # the dot: how busy the lane is right now
            txt = f"{l['name']} · {len(seen)} veh"
            if busy:
                txt = "    " + txt
            col = _hex_bgr(l["color"])
            patch = annot._label_patch(txt, col[::-1], False, _text_on(col))
            h, w = patch.shape[:2]
            c = l["centre"][2:-2] if len(l["centre"]) > 6 else l["centre"]
            bx, by = place_badge(c, w, h, placed)
            x = int(np.clip(bx, 0, W - w))
            y = int(np.clip(by, 0, H - h))
            roi = frame[y:y + h, x:x + w].astype(np.float32)
            frame[y:y + h, x:x + w] = (roi * (1 - patch[..., 3:4]) + patch[..., :3]).astype(np.uint8)
            if busy:
                r = max(3, int(round(h * 0.23)))
                cx, cy = x + int(7 * annot.s) + r, y + h // 2
                cv2.circle(frame, (cx, cy), r, HEAT_RGB[self._band(l["id"], i)][::-1], -1, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), r, (255, 255, 255), max(1, int(round(1.5 * annot.s))), cv2.LINE_AA)
        return frame
        i = self._i(t)
        H, W = frame.shape[:2]
        for l in self.data["lanes"]:
            seen = {tid for t0, tid in self.first[l["id"]] if t0 <= t}
            txt = f"{l['name']} · {len(seen)} vehicles"
            if self.fill and self.t:
                txt += f" · {round(self.data['series'][l['id']]['occ'][i] * 100)} %"
            col = _hex_bgr(l["color"])
            patch = annot._label_patch(txt, col[::-1], False)
            h, w = patch.shape[:2]
            x = int(np.clip(l["label"][0] - w / 2, 0, W - w))
            y = int(np.clip(l["label"][1] - h / 2, 0, H - h))
            roi = frame[y:y + h, x:x + w].astype(np.float32)
            frame[y:y + h, x:x + w] = (roi * (1 - patch[..., 3:4]) + patch[..., :3]).astype(np.uint8)
        return frame


STATUS_CHIP = {None: ("Free flowing", HEAT_RGB[0]), "LOW": ("Slow", HEAT_RGB[1]),
               "MEDIUM": ("Congested", HEAT_RGB[2]), "HIGH": ("Congested", HEAT_RGB[2])}


def banner_status(events: list, t: float):
    """Worst congestion level active at t (None = free flowing)."""
    order = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}
    jams = active_jams(events, t)
    return max((j["level"] for j in jams), key=lambda l: order.get(l, 0), default=None)


def draw_banner(frame: np.ndarray, annot, title: str, when: str, level, vehicles: int,
                avg_kmh: float | None) -> np.ndarray:
    """Demo view top bar: location, time, overall status, vehicles so far, average speed."""
    sp = annot.sp
    label, rgb = STATUS_CHIP.get(level, STATUS_CHIP["HIGH"])
    f_b, f_t = annot.f_med, annot.f_txt
    pad, gap, h = int(14 * sp), int(18 * sp), int(44 * sp)
    parts = [(title or "Traffic monitoring", f_b, (240, 239, 236)), (when, f_t, (200, 199, 194)),
             (None, None, None),
             (f"{vehicles} vehicles", f_b, (240, 239, 236)),
             (f"avg {avg_kmh:.0f} km/h" if avg_kmh is not None else "avg – km/h", f_b, (240, 239, 236))]
    chip_w = int(f_b.getlength(label)) + int(30 * sp)
    w = pad * 2 + sum(int(f.getlength(t)) if t else chip_w for t, f, _ in parts) + gap * (len(parts) - 1)
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=int(12 * sp), fill=(14, 14, 13, 225), outline=(255, 255, 255, 45))
    x = pad
    for t, f, col in parts:
        if t is None:                                     # status chip
            ch = int(28 * sp)
            d.rounded_rectangle([x, (h - ch) // 2, x + chip_w, (h + ch) // 2], radius=ch // 2, fill=(*rgb, 255))
            d.text((x + chip_w / 2, h / 2), label, font=f_b, fill=(255, 255, 255, 255), anchor="mm")
            x += chip_w + gap
            continue
        d.text((x, h / 2), t, font=f, fill=(*col, 255), anchor="lm")
        x += int(f.getlength(t)) + gap
    W = frame.shape[1]
    return annot._blend(frame, layer, max(0, (W - w) // 2), int(14 * sp))


def draw_legend(frame: np.ndarray, annot, mode: str, scale: dict) -> np.ndarray:
    """Three colour chips bottom-left with the real band edges (the player draws the same)."""
    if mode == "speed":
        s0, s1 = scale["speed_kmh"]
        title, items = "Average speed", [f"{s1:g}+ km/h  free", f"{s0:g}–{s1:g} km/h  slow", f"< {s0:g} km/h  congested"]
    else:
        d0, d1 = scale["density"]
        title, items = "Road occupancy", [f"< {d0 * 100:g} %  light", f"{d0 * 100:g}–{d1 * 100:g} %  moderate", f"{d1 * 100:g} %+  heavy"]
    sp = annot.sp
    f_t, f_i = annot.f_med, annot.f_txt
    pad, chip, gap = int(10 * sp), int(14 * sp), int(8 * sp)
    widths = [int(f_i.getlength(t)) for t in items]
    w = max(int(f_t.getlength(title)), max(widths) + chip + gap) + 2 * pad
    lh = int(22 * sp)
    h = pad * 2 + lh + lh * 3
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=int(8 * sp), fill=(16, 16, 15, 215), outline=(255, 255, 255, 50))
    d.text((pad, pad), title, font=f_t, fill=(240, 239, 236, 255))
    for i, (txt, rgb) in enumerate(zip(items, HEAT_RGB)):
        y = pad + lh + i * lh + (lh - chip) // 2
        r = chip / 2                                      # hexagon swatch, as on the map
        cxh, cyh = pad + r, y + r
        d.polygon([(cxh + r * np.cos(np.radians(60 * k)), cyh + r * np.sin(np.radians(60 * k))) for k in range(6)],
                  fill=(*rgb, 255), outline=tuple(int(v * 0.6) for v in rgb) + (255,))
        d.text((pad + chip + gap, y + chip / 2), txt, font=f_i, fill=(230, 229, 226, 255), anchor="lm")
    H = frame.shape[0]
    return annot._blend(frame, layer, int(16 * sp), H - h - int(16 * sp))


LEVEL_BGR = {"LOW": (25, 178, 250), "MEDIUM": (90, 131, 236), "HIGH": (59, 59, 208)}


def active_jams(events: list, t: float) -> list[dict]:
    """Jams going on at t (same rule as web/src/overlay/draw.ts activeJams)."""
    jams: dict = {}
    for e in events:
        if e[0] > t:
            break
        p = e[4] or {}
        if p.get("jam_id") is None:
            continue
        if e[1] == "congestion":
            jams[p["jam_id"]] = dict(level=p.get("level", "LOW"), vehicles=p.get("vehicles", 0),
                                     polygon=p.get("polygon") or [], start=e[0] - p.get("duration_s", 0))
        elif e[1] == "congestion_cleared":
            jams[p["jam_id"]] = None
    return [j for j in jams.values() if j and len(j["polygon"]) > 2]


def draw_jams(frame: np.ndarray, jams: list[dict], t: float, scale: float):
    if not jams:
        return frame
    tint = frame.copy()
    for j in jams:
        cv2.fillPoly(tint, [np.asarray(j["polygon"], np.int32).reshape(-1, 1, 2)], LEVEL_BGR.get(j["level"], (59, 59, 208)))
    frame = cv2.addWeighted(tint, 0.18, frame, 0.82, 0)
    for j in jams:
        col = LEVEL_BGR.get(j["level"], (59, 59, 208))
        pts = np.asarray(j["polygon"], np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame, [pts], True, col, max(2, int(round(3 * scale))), cv2.LINE_AA)
        txt = f"CONGESTION {j['level']}  {j['vehicles']} veh  {max(0, round(t - j['start']))} s"
        fs, th = 0.9 * scale, max(2, int(round(2 * scale)))
        (tw, tht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        x = int(max(0, min(pts[:, 0, 0].min(), frame.shape[1] - tw - 16)))
        y = int(max(tht + 12, pts[:, 0, 1].min() - 6))
        cv2.rectangle(frame, (x, y - tht - 12), (x + tw + 16, y), col, -1)
        cv2.putText(frame, txt, (x + 8, y - 6), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)
    return frame


def detections(rows: list, classes: list[str], hidden: set[str], over_only: bool):
    rows = [r for r in rows if classes[r[1]] not in hidden and (not over_only or r[7] & F_OVER)]
    if not rows:
        d = sv.Detections.empty()
        d.data["stable_class"] = np.array([], dtype=object)
        return d, np.zeros(0), np.zeros(0, bool)
    a = np.asarray(rows, dtype=np.int64)
    d = sv.Detections(xyxy=a[:, 2:6].astype(float), tracker_id=a[:, 0], class_id=a[:, 1])
    d.data["stable_class"] = np.array([classes[c] for c in a[:, 1]], dtype=object)
    speeds = np.where(a[:, 6] >= 0, a[:, 6] / 10.0, np.nan)
    return d, speeds, (a[:, 7] & F_OVER) > 0


def encoder(width: int) -> list[str]:
    if width <= NVENC_MAX_W and nvenc_available():
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "23"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"]


def render(src: Path, overlay_dir: Path, out: Path, status: Path, speed: float, layers: dict,
           stop=lambda: False, title: str = ""):
    idx = json.loads((overlay_dir / "index.json").read_bytes())
    tl = read_timeline(overlay_dir) or {}
    fps, classes = float(idx["fps"]), list(idx["classes"])
    W, H = int(idx["width"]) // 2 * 2, int(idx["height"]) // 2 * 2
    f0, f1 = round(idx.get("start_s", 0) * fps), round(idx["processed_until_s"] * fps)
    plan, out_fps = frame_plan(f0, f1, fps, speed)
    if not plan:
        raise ValueError("nothing processed yet in this video")
    hidden, over_only = set(layers.get("hidden") or []), bool(layers.get("overOnly"))
    frames, scene = OverlayFrames(overlay_dir, idx), Scene(idx, tl)
    zones = [SimpleNamespace(kind=z.get("kind", "generic"), polygon=np.asarray(z["polygon"], float))
             for z in idx["zones"]]
    annot = Annotator(fps, W, classes)
    base = datetime.fromisoformat(idx["base_time"])
    note = idx.get("speed_short") or idx.get("speed_note") or ""
    events = sorted(tl.get("events", []), key=lambda e: e[0])
    show_jams = bool(layers.get("jams", True))
    show_fill, show_paths = bool(layers.get("sections", False)), bool(layers.get("paths", True))
    sections = SectionsLayer(overlay_dir, idx, frames, hidden, layers.get("sectionsOpts") or {},
                             fill=show_fill, paths=show_paths) if (show_fill or show_paths) else None
    # no coloured fills over the video unless asked for (the hexagons live on the Flight map)
    heat = HeatLayer(overlay_dir, W, H, float(layers.get("heatOpacity", 0.85)),
                     layers.get("heatStyle", "cells")) if layers.get("heat", False) else None
    show_banner = bool(layers.get("banner", False))
    lanes = LanesLayer(overlay_dir, bool(layers.get("laneFill", False))) if layers.get("lanes", True) else None
    title = title or idx.get("name") or idx.get("camera_id", "")
    first_seen = sorted(v[4] for v in tl.get("vehicles", []) if len(v) > 4 and v[1] != "person")
    if heat is not None and heat.head is None:
        heat = None
    mode = "density"                     # heatmaps and trails: density only (speed heatmap removed)
    heat_lookup = heat if heat is not None else HeatLayer(overlay_dir, W, H)   # trail colours need the map
    if heat_lookup.head is None:
        heat_lookup = None
    hscale = heat_lookup.scale if heat_lookup is not None else HeatLayer(overlay_dir, W, H).scale
    show_trails = bool(layers.get("traces", True))
    trail_s = float(layers.get("trailS", 3.0))
    peds = bool(layers.get("pedTrails", False))
    limit = idx.get("limit_kmh")

    part = out.with_name(out.stem + ".part.mp4")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
           "-r", f"{out_fps:.5f}", "-i", "-", *encoder(W), "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(part)]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise IOError(f"cannot open the source video {src.name}")
    if f0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    meta = dict(speed=speed, file=out.name, pid=os.getpid(), frames=len(plan),
                started=time.time())
    last = 0.0
    try:
        k, j = f0, 0
        while j < len(plan):
            if stop():
                raise InterruptedError
            ok, img = cap.read()
            if not ok:
                break                                   # video shorter than the overlay says
            if k == plan[j]:
                t = k / fps
                scene.advance(t)
                det, speeds, fast = detections(frames.rows(k), classes, hidden, over_only)
                veh = np.array([c != "person" for c in det.data["stable_class"]], bool)
                moving = speeds[veh & np.isfinite(speeds) & (speeds >= 3)] if len(det) else np.zeros(0)
                panel = PanelData(
                    state=scene.state, clock=datetime.fromtimestamp(base.timestamp() + t).strftime("%H:%M:%S"),
                    on_screen=int(veh.sum()), avg_kmh=float(moving.mean()) if len(moving) else None,
                    over_limit=int((fast & veh).sum()), limit_kmh=limit,
                    lines=[{"id": l.id, "in_label": l.in_label, "out_label": l.out_label,
                            "in": sum(l.totals["in"].values()), "out": sum(l.totals["out"].values()),
                            "by_class_in": dict(l.totals["in"]), "by_class_out": dict(l.totals["out"])}
                           for l in scene.lines],
                    speed_note=note, t_video=t)
                base_img = np.ascontiguousarray(img[:H, :W])
                # under the boxes, in the player's order: heatmap, live fill, flow lines, trails
                if heat is not None:
                    base_img = heat.draw(base_img, t, mode)
                if sections is not None:
                    sections.update(k, t)
                    base_img = sections.flow_lines(sections.fill(base_img), annot.s)
                if lanes is not None:
                    base_img = lanes.draw(base_img, t, annot.s)
                if show_trails:
                    base_img = draw_trails(base_img, frames, k, fps, classes, hidden, trail_s, peds, mode,
                                           hscale, heat_lookup, t)
                frame = annot.draw(base_img, det, speeds, scene.lines, zones, panel, limit,
                                   layers={**layers, "panel": False, "traces": False}, fast=fast)
                if sections is not None:
                    frame = sections.badges(frame, annot)
                if lanes is not None:
                    frame = lanes.badges(frame, annot, t)
                if heat is not None:                 # the colour key belongs to the heatmap
                    frame = draw_legend(frame, annot, mode, hscale)
                if show_banner:
                    import bisect
                    when = datetime.fromtimestamp(base.timestamp() + t, base.tzinfo).strftime("%d %b %Y · %H:%M:%S")
                    frame = draw_banner(frame, annot, title, when, banner_status(events, t),
                                        bisect.bisect_right(first_seen, t),
                                        float(moving.mean()) if len(moving) else None)
                if show_jams:                           # under the info card, as in the player
                    frame = draw_jams(frame, active_jams(events, t), t, annot.s)
                if layers.get("panel", True):
                    frame = annot._panel(frame, panel)
                enc.stdin.write(np.ascontiguousarray(frame).tobytes())
                j += 1
                if time.monotonic() - last > 0.5:
                    last = time.monotonic()
                    write_status(status, state="running", frac=round(j / len(plan), 4), **meta)
            k += 1
        enc.stdin.close()
        if enc.wait(timeout=600) != 0:
            raise RuntimeError("the video encoder failed")
        os.replace(part, out)
        write_status(status, state="done", frac=1.0, size=out.stat().st_size, ended=time.time(), **meta)
    except BaseException:
        if enc.poll() is None:
            enc.kill()
        part.unlink(missing_ok=True)
        raise
    finally:
        cap.release()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--overlay", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--status", required=True, type=Path)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--layers", default="{}")
    ap.add_argument("--title", default="", help="location shown in the Demo view banner")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    stopping = []
    signal.signal(signal.SIGTERM, lambda *_: stopping.append(1))
    meta = dict(speed=a.speed, file=a.out.name, pid=os.getpid())
    write_status(a.status, state="running", frac=0.0, **meta)
    try:
        render(a.src, a.overlay, a.out, a.status, a.speed, json.loads(a.layers), stop=lambda: bool(stopping),
               title=a.title)
    except InterruptedError:
        write_status(a.status, state="cancelled", frac=0.0, **meta)
        return 1
    except Exception as exc:
        log.exception("render failed")
        write_status(a.status, state="failed", frac=0.0, error=str(exc)[:300], **meta)
        return 1
    log.info("wrote %s", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
