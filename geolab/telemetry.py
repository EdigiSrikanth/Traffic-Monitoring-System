"""DJI flight telemetry from the raw video, from BOTH places DJI stores it:

  subtitle track   text, one record per frame ("SRT"): focal_len, dzoom_ratio, latitude /
                   longitude (6 decimals), rel_alt / abs_alt (3 decimals), gb_yaw / gb_pitch / gb_roll
  "DJI meta" data  binary protobuf ("dvtm_wa345t.proto"), one message per frame. Not encrypted,
  stream           just undocumented. Decoded field paths (Matrice 4T firmware 2026):
                     3.1.1   frame number          3.1.2  timestamp (us)
                     3.2.6.1 digital zoom (float)  3.2.2.1 ISO
                     3.3.3.1/2/3 drone roll / pitch / yaw (0.1 deg)
                     3.3.4.1.2/3 latitude / longitude (radians, double)
                     3.3.4.2 absolute altitude (mm)  3.3.5.1 altitude above take-off (mm, float)
                     3.4.3.1/2/3 gimbal pitch / roll / yaw (0.1 deg)
                   It has no focal length (only a lens code that does not tell the wide lens from
                   the medium tele) and, unless the laser rangefinder was switched on, no range.

merge(): position, altitude and gimbal angles from the binary stream (finer: full-precision GPS,
mm altitude), focal length and zoom from the subtitles; frame-by-frame agreement is reported.
The merged series has the same layout as core.telemetry.parse_dji_srt, so TelemetryTransformer
works on it directly.
"""
from __future__ import annotations

import math
import re
import struct
import subprocess

import numpy as np

SRT_RE = re.compile(
    r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->.*?"
    r"focal_len:\s*([\d.]+)\].*?dzoom_ratio:\s*([\d.]+)\].*?"
    r"latitude:\s*([-\d.]+)\]\s*\[longitude:\s*([-\d.]+)\]\s*"
    r"\[rel_alt:\s*([-\d.]+)\s+abs_alt:\s*([-\d.]+)\]\s*"
    r"\[gb_yaw:\s*([-\d.]+)\s+gb_pitch:\s*([-\d.]+)\s+gb_roll:\s*([-\d.]+)\]", re.S)
RAD = 180.0 / math.pi


def _streams(uri: str) -> list[dict]:
    import json
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=index,codec_type:stream_tags=handler_name",
                          "-of", "json", uri], capture_output=True, text=True, timeout=60).stdout
    try:
        return json.loads(out).get("streams", [])
    except ValueError:
        return []


# ------------------------------------------------------------------ subtitle track
def read_srt(uri: str, timeout: int = 300) -> dict | None:
    """Raw (unsmoothed) per-frame subtitle telemetry, or None."""
    try:
        txt = subprocess.run(["ffmpeg", "-v", "error", "-i", uri, "-map", "0:s:0", "-f", "srt", "-"],
                             capture_output=True, text=True, timeout=timeout).stdout
    except Exception:
        return None
    rows = SRT_RE.findall(txt)
    if len(rows) < 10:
        return None
    a = np.array([[int(r[0]) * 3600 + int(r[1]) * 60 + int(r[2]) + int(r[3]) / 1000.0, *map(float, r[4:])]
                  for r in rows], float)
    cols = ["t", "focal", "zoom", "lat", "lon", "rel_alt", "abs_alt", "yaw", "pitch", "roll"]
    return {c: a[:, i] for i, c in enumerate(cols)}


# ------------------------------------------------------------------ binary meta stream
def _varint(b: bytes, i: int):
    r = s = 0
    while True:
        x = b[i]
        i += 1
        r |= (x & 0x7F) << s
        s += 7
        if not x & 0x80:
            return r, i


def _fields(b: bytes):
    """(field number, wire type, value) of one protobuf message (no schema needed)."""
    i = 0
    while i < len(b):
        k, i = _varint(b, i)
        f, w = k >> 3, k & 7
        if w == 0:
            v, i = _varint(b, i)
            yield f, w, v - (1 << 64) if v >= 1 << 63 else v
        elif w == 1:
            yield f, w, struct.unpack("<d", b[i:i + 8])[0]
            i += 8
        elif w == 5:
            yield f, w, struct.unpack("<f", b[i:i + 4])[0]
            i += 4
        elif w == 2:
            n, i = _varint(b, i)
            yield f, w, b[i:i + n]
            i += n
        else:
            raise ValueError(f"wire type {w}")


def _sub(b, *path):
    for p in path:
        if b is None:
            return None
        b = next((v for f, w, v in _fields(b) if f == p and w == 2), None)
    return b


def _val(b, f):
    if b is None:
        return None
    return next((v for ff, w, v in _fields(b) if ff == f and w != 2), None)


def read_meta(uri: str, timeout: int = 300) -> dict | None:
    """Per-frame telemetry decoded from the binary 'DJI meta' stream, or None."""
    idx = next((s["index"] for s in _streams(uri) if s.get("codec_type") == "data"
                and "meta" in (s.get("tags", {}).get("handler_name", "")).lower()), None)
    if idx is None:
        return None
    try:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", uri, "-map", f"0:{idx}", "-c", "copy", "-f", "data", "-"],
                             capture_output=True, timeout=timeout).stdout
    except Exception:
        return None
    return decode_meta(raw)


def decode_meta(raw: bytes) -> dict | None:
    """The concatenated per-frame protobuf messages of the meta stream -> per-frame arrays."""
    rec = []
    try:
        for f, w, msg in _fields(raw):               # the concatenated per-frame messages
            if f != 3 or w != 2:
                continue
            head, cam, drone, gim = _sub(msg, 1), _sub(msg, 2), _sub(msg, 3), _sub(msg, 4)
            pos = _sub(drone, 4, 1)
            lat, lon = _val(pos, 2), _val(pos, 3)
            if lat is None or lon is None:
                continue
            att, gat = _sub(drone, 3), _sub(gim, 3)
            rel = _val(_sub(drone, 5), 1)
            rec.append([_val(head, 2) or 0, lat * RAD, lon * RAD, (_val(_sub(drone, 4), 2) or 0) / 1000.0,
                        (rel or 0) / 1000.0, (_val(gat, 1) or 0) / 10.0, (_val(gat, 2) or 0) / 10.0,
                        (_val(gat, 3) or 0) / 10.0, (_val(att, 1) or 0) / 10.0, (_val(att, 2) or 0) / 10.0,
                        (_val(att, 3) or 0) / 10.0, _val(_sub(cam, 6), 1) or 1.0])
    except (ValueError, IndexError, struct.error):
        pass                                          # a truncated tail: keep what decoded
    if len(rec) < 10:
        return None
    a = np.array(rec, float)
    cols = ["t_us", "lat", "lon", "abs_alt", "rel_alt", "pitch", "roll", "yaw",
            "drone_roll", "drone_pitch", "drone_yaw", "zoom"]
    d = {c: a[:, i] for i, c in enumerate(cols)}
    d["t"] = (d["t_us"] - d["t_us"][0]) / 1e6
    return d


# ------------------------------------------------------------------ merge + compare
def _smooth(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1 or len(x) < 3:
        return x
    w = min(w, len(x) | 1)
    xp = np.pad(x, w // 2, mode="edge")
    return np.convolve(xp, np.ones(w) / w, mode="valid")[: len(x)]


def _wrap(d):
    return (np.asarray(d) + 180.0) % 360.0 - 180.0


def compare(srt: dict, meta: dict) -> dict:
    """How far the two records of the same frames disagree (frames matched by order)."""
    n = min(len(srt["t"]), len(meta["t"]))
    k = 111_320.0
    dn = (meta["lat"][:n] - srt["lat"][:n]) * k
    de = (meta["lon"][:n] - srt["lon"][:n]) * k * math.cos(math.radians(float(np.median(srt["lat"]))))
    q = lambda x: {"median": round(float(np.median(np.abs(x))), 3), "max": round(float(np.max(np.abs(x))), 3)}
    return {"frames_srt": int(len(srt["t"])), "frames_meta": int(len(meta["t"])),
            "position_m": q(np.hypot(de, dn)), "rel_alt_m": q(meta["rel_alt"][:n] - srt["rel_alt"][:n]),
            "abs_alt_m": q(meta["abs_alt"][:n] - srt["abs_alt"][:n]),
            "gimbal_pitch_deg": q(meta["pitch"][:n] - srt["pitch"][:n]),
            "gimbal_yaw_deg": q(_wrap(meta["yaw"][:n] - srt["yaw"][:n])),
            "zoom": q(meta["zoom"][:n] - srt["zoom"][:n]),
            "distinct_positions": {"srt": int(len(np.unique(srt["lat"] + 1j * srt["lon"]))),
                                   "meta": int(len(np.unique(meta["lat"] + 1j * meta["lon"])))},
            "drone_body": {"roll_deg": [round(float(meta["drone_roll"].min()), 1), round(float(meta["drone_roll"].max()), 1)],
                           "pitch_deg": [round(float(meta["drone_pitch"].min()), 1), round(float(meta["drone_pitch"].max()), 1)]}}


def merge(srt: dict | None, meta: dict | None) -> tuple[dict | None, dict]:
    """(telemetry in core.telemetry.parse_dji_srt layout, report). Binary values replace the
    subtitle ones frame by frame when both have the same number of frames."""
    rep: dict = {"srt": srt is not None, "meta": meta is not None}
    if srt is None and meta is None:
        return None, rep
    if srt is not None and meta is not None:
        rep["comparison"] = compare(srt, meta)
    if srt is None:
        rep["source"] = "binary meta stream only (no focal length: 24 mm assumed)"
        d = {"t": meta["t"], "focal": np.full(len(meta["t"]), 24.0), "zoom": meta["zoom"].copy()}
        for c in ("lat", "lon", "rel_alt", "abs_alt", "yaw", "pitch", "roll"):
            d[c] = meta[c].copy()
    else:
        d = {c: np.array(srt[c], float) for c in srt}
        if meta is not None and len(meta["t"]) == len(srt["t"]):
            for c in ("lat", "lon", "rel_alt", "abs_alt", "yaw", "pitch", "roll"):
                d[c] = meta[c].copy()
            rep["source"] = "position / altitude / gimbal from the binary meta stream, focal length from the subtitles"
        else:
            rep["source"] = "subtitle track" + (" (binary stream has a different frame count: not merged)" if meta else "")
    if np.all(d["lat"] == 0):
        d["lat"][:] = d["lat"][0]
        d["lon"][:] = d["lon"][0]
    lat0 = math.radians(float(np.median(d["lat"])))
    d["east"] = (d["lon"] - d["lon"][0]) * 111_320.0 * math.cos(lat0)
    d["north"] = (d["lat"] - d["lat"][0]) * 110_540.0
    d["yaw"] = np.degrees(np.unwrap(np.radians(d["yaw"])))
    fps = 1.0 / max(1e-3, float(np.median(np.diff(d["t"])))) if len(d["t"]) > 1 else 30.0
    for c, win in (("east", 1.0), ("north", 1.0), ("rel_alt", 1.0), ("pitch", 0.2), ("yaw", 0.2)):
        d[c] = _smooth(d[c], max(1, int(round(win * fps))))
    return d, rep


def read(uri: str) -> tuple[dict | None, dict]:
    """Both sources read in parallel, then merged."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as ex:
        fs, fm = ex.submit(read_srt, uri), ex.submit(read_meta, uri)
        return merge(fs.result(), fm.result())
