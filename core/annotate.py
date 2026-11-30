"""Video overlay: class-coloured boxes and speed labels, traces, count lines, zones, and an
info card. Text is rendered with Noto Sans through PIL (OpenCV's Hershey fonts are coarse).

Colours match the dashboard: each class keeps one fixed colour (validated dark palette),
red is reserved for vehicles over the speed limit.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = Path("/usr/share/fonts/truetype/noto")
FONT_REG = FONT_DIR / "NotoSans-Regular.ttf"
FONT_BOLD = FONT_DIR / "NotoSans-Bold.ttf"
if not FONT_REG.exists():                                       # fall back to DejaVu
    FONT_REG = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    FONT_BOLD = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")

# class colours (RGB) = dashboard palette (web/src/colors.ts)
CLASS_RGB = {
    "car": (57, 135, 229), "motorcycle": (217, 89, 38), "auto_rickshaw": (25, 158, 112),
    "bus": (201, 133, 0), "truck": (213, 81, 129), "lcv": (12, 163, 12), "bicycle": (144, 133, 233),
    "person": (230, 103, 103),
}
NEUTRAL = (143, 142, 134)
RED = (208, 59, 59)
ZONE_RGB = {"arm": (57, 135, 229), "carriageway": (201, 133, 0), "crossing": (240, 239, 236),
            "stop_allowed": (143, 142, 134), "generic": (25, 158, 112)}
SHORT = {"motorcycle": "moto", "auto_rickshaw": "auto", "bicycle": "cycle", "person": "ped"}

ZONE_COLORS = {k: tuple(reversed(v)) for k, v in ZONE_RGB.items()}   # BGR, kept for old callers


def in_normal(p1, p2) -> np.ndarray:
    """Unit vector of the 'in' crossing direction for sv.LineZone(start=p1, end=p2).
    Verified empirically: for start->end = +x, moving -y counts as 'in'."""
    d = np.asarray(p2, float) - np.asarray(p1, float)
    n = np.array([d[1], -d[0]])
    return n / (np.linalg.norm(n) + 1e-9)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_BOLD if bold else FONT_REG), max(8, int(size)))


# Noto Sans has no arrows; lane names use them ("↗ Lane 1"): those characters come from DejaVu
SYMBOL_FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
SYMBOLS = set("←↑→↓↖↗↘↙⇄✣")


def _runs(text: str, f: ImageFont.FreeTypeFont):
    """(text, font) runs: arrow characters in the symbol font, the rest in `f`."""
    if not any(ch in SYMBOLS for ch in text) or not SYMBOL_FONT.exists():
        return [(text, f)]
    sym = ImageFont.truetype(str(SYMBOL_FONT), f.size)
    out: list = []
    for ch in text:
        g = sym if ch in SYMBOLS else f
        if out and out[-1][1] is g:
            out[-1] = (out[-1][0] + ch, g)
        else:
            out.append((ch, g))
    return out


def _hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(rgb)


@dataclass
class PanelData:
    state: str
    clock: str
    on_screen: int
    avg_kmh: float | None
    over_limit: int
    limit_kmh: float | None
    lines: list[dict] = field(default_factory=list)   # {id, in_label, out_label, in, out, by_class_in, by_class_out}
    speed_note: str = ""
    t_video: float = 0.0


class Annotator:
    def __init__(self, fps: float, frame_w: int, class_names: list[str] | None = None):
        s = max(0.6, frame_w / 1920)
        self.s = s
        self.sp = s * 1.4          # info card + line badges: readable when the video is shown small
        # palette indexed by the model's class id -> each class always gets its own colour
        names = class_names or []
        palette = [sv.Color.from_hex(_hex(CLASS_RGB.get(n, NEUTRAL))) for n in names] or \
            [sv.Color.from_hex(_hex(v)) for v in CLASS_RGB.values()]
        pal = sv.ColorPalette(colors=palette)
        red = sv.Color.from_hex(_hex(RED))
        self.box = sv.BoxAnnotator(color=pal, thickness=max(1, int(round(2 * s))),
                                   color_lookup=sv.ColorLookup.CLASS)
        self.box_fast = sv.BoxAnnotator(color=red, thickness=max(2, int(round(3.5 * s))))
        self.class_names = names
        self.f_label = _font(18 * s, True)
        self.f_label_fast = _font(20 * s, True)
        self._label_cache: dict[tuple, np.ndarray] = {}
        self.trace = sv.TraceAnnotator(color=pal, color_lookup=sv.ColorLookup.CLASS, trace_length=int(fps * 2),
                                       thickness=max(1, int(round(2 * s))), position=sv.Position.BOTTOM_CENTER)
        sp = self.sp
        self.f_title = _font(22 * sp, True)
        self.f_big = _font(34 * sp, True)
        self.f_med = _font(17 * sp, True)
        self.f_txt = _font(15 * sp)
        self.f_small = _font(13 * sp)
        self.f_badge = _font(15 * sp, True)

    # ------------------------------------------------------------------ frame
    def draw(self, img, det, speeds, lines, zones, panel: PanelData, limit_kmh: float | None = None,
             layers: dict | None = None, fast: np.ndarray | None = None):
        """layers: the dashboard's toggles (boxes, labels, speed, traces, lines, zones, panel);
        a missing key means on. fast: over-limit mask (default: speed > limit_kmh)."""
        on = (lambda k: True) if layers is None else (lambda k: bool(layers.get(k, True)))
        frame = img.copy()
        s = self.s
        for zm in (zones if on("zones") else []):          # thin zone outlines
            col = tuple(reversed(ZONE_RGB.get(zm.kind, ZONE_RGB["generic"])))
            cv2.polylines(frame, [zm.polygon.astype(np.int32)], True, col, max(1, int(round(1.5 * s))), cv2.LINE_AA)
        for lc in (lines if on("lines") else []):          # count lines + 'in' arrow
            p1, p2 = lc.p1.astype(int), lc.p2.astype(int)
            cv2.line(frame, tuple(p1), tuple(p2), (20, 20, 20), max(3, int(round(6 * s))), cv2.LINE_AA)
            cv2.line(frame, tuple(p1), tuple(p2), (245, 245, 245), max(2, int(round(3 * s))), cv2.LINE_AA)
            mid = (lc.p1 + lc.p2) / 2
            tip = mid + in_normal(lc.p1, lc.p2) * 42 * s
            cv2.arrowedLine(frame, tuple(mid.astype(int)), tuple(tip.astype(int)), (12, 163, 12),
                            max(2, int(round(3 * s))), cv2.LINE_AA, tipLength=0.35)
        if len(det):
            labels = []
            for t, c, v in zip(det.tracker_id, det.data["stable_class"], speeds):
                c = SHORT.get(c, c)
                labels.append(f"{c} #{t} · {v:.0f} km/h" if np.isfinite(v) and on("speed") else f"{c} #{t}")
            if fast is None:
                fast = (np.nan_to_num(speeds, nan=-1) > limit_kmh) if limit_kmh is not None \
                    else np.zeros(len(det), bool)
            if on("traces"):
                frame = self.trace.annotate(frame, det)
            if on("boxes"):
                frame = self.box.annotate(frame, det)
                if fast.any():
                    frame = self.box_fast.annotate(frame, det[fast])
            if on("labels"):
                frame = self._labels(frame, det, labels, fast)
        if on("lines"):
            frame = self._line_badges(frame, lines)
        return self._panel(frame, panel) if on("panel") else frame

    # ------------------------------------------------------------------ labels
    def _label_patch(self, text: str, rgb, fast: bool, fg=(255, 255, 255)) -> np.ndarray:
        """Rounded pill with bold text (white by default), as premultiplied BGR + alpha (cached)."""
        key = (text, rgb, fast, fg)
        hit = self._label_cache.get(key)
        if hit is not None:
            return hit
        f = self.f_label_fast if fast else self.f_label
        s = self.s
        pad_x, pad_y = int(7 * s), int(3 * s)
        runs = _runs(text, f)
        tw = int(sum(g.getlength(r) for r, g in runs))
        asc, desc = f.getmetrics()
        w, h = tw + 2 * pad_x, asc + desc + 2 * pad_y
        im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([0, 0, w - 1, h - 1], radius=int(6 * s), fill=(*rgb, 238))
        x = pad_x
        for r, g in runs:                        # same baseline for every run
            d.text((x, pad_y + asc), r, font=g, fill=(*fg, 255), anchor="ls")
            x += g.getlength(r)
        a = np.asarray(im, dtype=np.float32)
        patch = np.dstack([a[..., [2, 1, 0]] * (a[..., 3:4] / 255.0), a[..., 3:4] / 255.0])
        if len(self._label_cache) > 4000:
            self._label_cache.clear()
        self._label_cache[key] = patch
        return patch

    def _labels(self, frame, det, labels, fast):
        """Labels above each box; nudged up/down to avoid overlapping earlier labels."""
        H, W = frame.shape[:2]
        placed: list[tuple[int, int, int, int]] = []
        order = np.argsort(-det.xyxy[:, 3])               # nearest (lowest) vehicles first
        for i in order:
            x1, y1, x2, y2 = det.xyxy[i]
            if fast[i]:
                rgb = RED
            else:
                cid = int(det.class_id[i]) if det.class_id is not None else -1
                name = self.class_names[cid] if 0 <= cid < len(self.class_names) else str(det.data["stable_class"][i])
                rgb = CLASS_RGB.get(str(det.data["stable_class"][i]), CLASS_RGB.get(name, NEUTRAL))
            p = self._label_patch(labels[i], rgb, bool(fast[i]))
            h, w = p.shape[:2]
            x = int(np.clip(x1, 0, W - w))
            cands = [int(y1) - h - 2, int(y1) - 2 * h - 4, int(y2) + 2, int(y1) - 3 * h - 6]
            y = None
            for cy in cands:
                if cy < 0 or cy + h > H:
                    continue
                r = (x, cy, x + w, cy + h)
                if all(r[2] <= q[0] or r[0] >= q[2] or r[3] <= q[1] or r[1] >= q[3] for q in placed):
                    y = cy
                    break
            if y is None:
                y = int(np.clip(cands[0], 0, H - h))
            placed.append((x, y, x + w, y + h))
            roi = frame[y:y + h, x:x + w].astype(np.float32)
            frame[y:y + h, x:x + w] = (roi * (1 - p[..., 3:4]) + p[..., :3]).astype(np.uint8)
        return frame

    # ------------------------------------------------------------------ PIL helpers
    def _blend(self, frame, layer: Image.Image, x: int, y: int):
        """Alpha-composite a small RGBA layer onto the BGR frame at (x, y)."""
        a = np.asarray(layer, dtype=np.float32)
        h, w = a.shape[:2]
        H, W = frame.shape[:2]
        x2, y2 = min(W, x + w), min(H, y + h)
        if x2 <= x or y2 <= y:
            return frame
        a = a[: y2 - y, : x2 - x]
        alpha = a[..., 3:4] / 255.0
        roi = frame[y:y2, x:x2].astype(np.float32)
        roi = roi * (1 - alpha) + a[..., [2, 1, 0]] * alpha
        frame[y:y2, x:x2] = roi.astype(np.uint8)
        return frame

    def _line_badges(self, frame, lines):
        s = self.sp
        for lc in lines:
            tin, tout = sum(lc.totals["in"].values()), sum(lc.totals["out"].values())
            txt = f"{lc.id}  ·  {lc.in_label} {tin}  ·  {lc.out_label} {tout}"
            f = self.f_badge
            tw = int(f.getlength(txt))
            pad, h = int(10 * s), int(28 * s)
            layer = Image.new("RGBA", (tw + 2 * pad, h), (0, 0, 0, 0))
            d = ImageDraw.Draw(layer)
            d.rounded_rectangle([0, 0, tw + 2 * pad - 1, h - 1], radius=int(h / 2), fill=(16, 16, 15, 215),
                                outline=(255, 255, 255, 60))
            d.text((pad, h / 2), txt, font=f, fill=(240, 239, 236, 255), anchor="lm")
            x = int(min(lc.p1[0], lc.p2[0]))
            y = int(min(lc.p1[1], lc.p2[1]) - h - 8 * s)
            frame = self._blend(frame, layer, max(0, x), max(0, y))
        return frame

    def _panel(self, frame, p: PanelData):
        s = self.sp
        W = int(430 * s)
        pad = int(18 * s)
        # --- measure height
        row_h = int(78 * s)
        note_lines = self._wrap(p.speed_note, self.f_small, W - 2 * pad)
        h = pad + int(34 * s) + int(14 * s) + int(70 * s) + int(12 * s)
        h += len(p.lines) * row_h + (int(10 * s) if p.lines else 0) + len(note_lines) * int(19 * s) + int(8 * s) + pad
        layer = Image.new("RGBA", (W, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        d.rounded_rectangle([0, 0, W - 1, h - 1], radius=int(16 * s), fill=(14, 14, 13, 200),
                            outline=(255, 255, 255, 38), width=max(1, int(s)))
        y = pad
        # header: state chip + clock
        night = p.state == "night"
        chip = "NIGHT" if night else "DAY"
        chip_col = (144, 133, 233) if night else (250, 178, 25)
        cw = int(self.f_small.getlength(chip)) + int(34 * s)
        d.rounded_rectangle([pad, y, pad + cw, y + int(26 * s)], radius=int(13 * s), fill=(*chip_col, 48),
                            outline=(*chip_col, 160))
        d.ellipse([pad + int(10 * s), y + int(9 * s), pad + int(18 * s), y + int(17 * s)], fill=(*chip_col, 255))
        d.text((pad + int(24 * s), y + int(13 * s)), chip, font=self.f_small, fill=(240, 239, 236, 255), anchor="lm")
        d.text((W - pad, y + int(13 * s)), p.clock, font=self.f_med, fill=(240, 239, 236, 255), anchor="rm")
        y += int(34 * s) + int(14 * s)
        # KPIs
        cols = [("AVG SPEED", "–" if p.avg_kmh is None else f"{p.avg_kmh:.0f}", "km/h", (240, 239, 236)),
                ("ON SCREEN", str(p.on_screen), "", (240, 239, 236)),
                ("OVER LIMIT", str(p.over_limit), f"> {p.limit_kmh:.0f}" if p.limit_kmh else "",
                 RED if p.over_limit else (240, 239, 236))]
        cw = (W - 2 * pad) / 3
        for i, (lab, val, unit, col) in enumerate(cols):
            x = pad + int(i * cw)
            d.text((x, y), lab, font=self.f_small, fill=(143, 142, 134, 255))
            d.text((x, y + int(18 * s)), val, font=self.f_big, fill=(*col, 255))
            if unit:
                vx = x + int(self.f_big.getlength(val)) + int(5 * s)
                d.text((vx, y + int(38 * s)), unit, font=self.f_small, fill=(195, 194, 183, 255))
        y += int(70 * s) + int(12 * s)
        if p.lines:
            d.line([pad, y, W - pad, y], fill=(255, 255, 255, 34), width=max(1, int(s)))
            y += int(10 * s)
        for ln in p.lines:
            total = ln["in"] + ln["out"]
            d.text((pad, y), ln["id"], font=self.f_med, fill=(240, 239, 236, 255))
            d.text((W - pad, y), str(total), font=self.f_med, fill=(240, 239, 236, 255), anchor="ra")
            sub = f"{ln['in_label']} {ln['in']}   ·   {ln['out_label']} {ln['out']}"
            d.text((pad, y + int(25 * s)), sub, font=self.f_small, fill=(195, 194, 183, 255))
            # class chips with names (third row)
            by = {}
            for k, v in list(ln["by_class_in"].items()) + list(ln["by_class_out"].items()):
                by[k] = by.get(k, 0) + v
            x, cy = pad, y + int(55 * s)
            for cls, n in sorted(by.items(), key=lambda kv: -kv[1]):
                t = f"{SHORT.get(cls, cls)} {n}"
                tw = int(self.f_small.getlength(t))
                if x + tw + int(14 * s) > W - pad:
                    break
                d.ellipse([x, cy - int(4 * s), x + int(8 * s), cy + int(4 * s)], fill=(*CLASS_RGB.get(cls, NEUTRAL), 255))
                d.text((x + int(12 * s), cy), t, font=self.f_small, fill=(240, 239, 236, 255), anchor="lm")
                x += tw + int(26 * s)
            y += row_h
        # footer: where the speed comes from
        for i, ln in enumerate(note_lines):
            d.text((pad, y + int(4 * s) + i * int(19 * s)), ln, font=self.f_small, fill=(143, 142, 134, 255))
        return self._blend(frame, layer, int(16 * s), int(16 * s))

    @staticmethod
    def _wrap(text: str, font, width: int) -> list[str]:
        out, cur = [], ""
        for w in text.split():
            t = f"{cur} {w}".strip()
            if font.getlength(t) <= width or not cur:
                cur = t
            else:
                out.append(cur)
                cur = w
        return out + ([cur] if cur else [])
