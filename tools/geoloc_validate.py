#!/usr/bin/env python3
"""
Measure (and calibrate) drone-video geolocation accuracy against ground
control points (GCPs).

A GCP is a feature you can see in the video AND whose true lat/lon you know:
a lane-marking corner, a manhole, a kerb corner, a painted arrow tip. For
each one you record the frame, the pixel where it appears, and its true
position (survey/RTK ideally; otherwise the same basemap the 2D/3D map uses,
so "accuracy" means "agrees with the map").

Workflow
--------
1. Dump a few frames with a pixel grid to read GCP pixel coordinates from:
       python tools/geoloc_validate.py VIDEO.MP4 --dump-frames 0,150,300 --out-dir gcp_frames/

2. Write gcps.csv (header required; `time_s` may replace `frame`):
       frame,u,v,lat,lon,label
       0,1912,1544,17.4439712,78.4744318,arrow_tip_lane2
       150,2310,880,17.4440012,78.4744401,manhole_1

3. Measure the error of the current model (and of the old one for comparison):
       python tools/geoloc_validate.py VIDEO.MP4 --gcp gcps.csv --compare-legacy

4. Fit boresight / ground-height / focal / time-offset corrections and print
   the GEOLOC_* environment variables to deploy:
       python tools/geoloc_validate.py VIDEO.MP4 --gcp gcps.csv --fit yaw,pitch,alt

5. Inspect visually: --annotate DIR draws clicked pixel vs model reprojection
   of the true point on each GCP frame; --geojson FILE writes footprints,
   truth, predictions and error vectors (open in geojson.io / QGIS).
   Without --gcp, --geojson writes the per-second camera footprints and the
   drone path as a sanity check.

Fit tips: use GCPs spread across the whole frame, ideally from several
frames/headings. A yaw bias and a GPS offset look alike in a single narrow
view; the tool reports a parameter's uncertainty so you can see when it is
not identifiable. Fit only what the data supports (start with yaw,pitch).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import drone_geoloc as g  # noqa: E402

FIT_PARAMS = {
    # name: (GeolocConfig field, x_scale, env var)
    "yaw": ("yaw_bias_deg", 1.0, "GEOLOC_YAW_BIAS_DEG"),
    "pitch": ("pitch_bias_deg", 1.0, "GEOLOC_PITCH_BIAS_DEG"),
    "roll": ("roll_bias_deg", 1.0, "GEOLOC_ROLL_BIAS_DEG"),
    "alt": ("takeoff_above_ground_m", 1.0, "GEOLOC_TAKEOFF_ABOVE_GROUND_M"),
    "focal": ("focal_scale", 0.02, "GEOLOC_FOCAL_SCALE"),
    "time": ("telemetry_offset_ms", 100.0, "GEOLOC_TELEMETRY_OFFSET_MS"),
}
MISS_RESIDUAL_M = 50.0  # residual used when a GCP ray misses the ground


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def load_gcps(path: str, fps: float) -> list:
    gcps = []
    with open(path, newline="") as f:
        rows = [r for r in f if r.strip() and not r.lstrip().startswith("#")]
    for i, r in enumerate(csv.DictReader(rows)):
        r = {k.strip().lower(): (v or "").strip() for k, v in r.items() if k}
        if r.get("frame"):
            frame = int(float(r["frame"]))
        elif r.get("time_s"):
            frame = int(round(float(r["time_s"]) * fps))
        else:
            raise ValueError(f"GCP row {i + 1}: needs a 'frame' or 'time_s' column")
        gcps.append({
            "frame": frame, "u": float(r["u"]), "v": float(r["v"]),
            "lat": float(r["lat"]), "lon": float(r["lon"]),
            "label": r.get("label") or f"gcp{i + 1}",
        })
    if not gcps:
        raise ValueError(f"no GCPs in {path}")
    return gcps


def video_info(video: str):
    import cv2
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    info = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            cap.get(cv2.CAP_PROP_FPS) or 25.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    return info


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

class Model:
    """One geolocation variant: telemetry handling + camera config."""

    def __init__(self, entries, W, H, fps, cfg: g.GeolocConfig, legacy: bool = False):
        self.W, self.H, self.fps, self.cfg, self.legacy = W, H, fps, cfg, legacy
        self.series = g.TelemetrySeries(entries, smooth_ms=0.0 if legacy else cfg.telemetry_smooth_ms)
        if not self.series.valid:
            raise SystemExit("telemetry has no usable samples (needs %s)" % ", ".join(g.REQUIRED_TEL_FIELDS))
        first = self.series.at(0.0, offset_ms=0.0)
        self.enu = g.LocalENU(first["latitude"], first["longitude"])

    def with_cfg(self, cfg):
        m = object.__new__(Model)
        m.__dict__.update(self.__dict__)
        m.cfg = cfg
        return m

    def projector(self, frame: int) -> g.GroundProjector:
        t_ms = frame / self.fps * 1000.0
        if self.legacy:
            tel = self.series.at(t_ms, offset_ms=0.0, interpolate=False, smoothed=False)
            return g.GroundProjector(tel, self.W, self.H, g.GeolocConfig(), self.enu,
                                     hfov_override_deg=g.LEGACY_HFOV_DEG)
        tel = self.series.at(t_ms, offset_ms=self.cfg.telemetry_offset_ms)
        return g.GroundProjector(tel, self.W, self.H, self.cfg, self.enu)


def evaluate(model: Model, gcps: list) -> list:
    out = []
    cache = {}
    for p in gcps:
        if p["frame"] not in cache:
            cache[p["frame"]] = model.projector(p["frame"])
        proj = cache[p["frame"]]
        pe, pn = proj.project_enu([[p["u"], p["v"]]])[0]
        te, tn = model.enu.to_enu(p["lat"], p["lon"])
        row = dict(p, pred_lat=None, pred_lon=None, err_e=None, err_n=None, err_m=None,
                   range_m=float(math.hypot(float(te) - proj.drone_en[0], float(tn) - proj.drone_en[1])))
        if not (math.isnan(pe) or math.isnan(pn)):
            plat, plon = model.enu.to_latlon(pe, pn)
            de, dn = float(pe - te), float(pn - tn)
            row.update(pred_lat=float(plat), pred_lon=float(plon), err_e=de, err_n=dn, err_m=math.hypot(de, dn))
        out.append(row)
    return out


def summarize(rows: list) -> dict:
    e = np.array([r["err_m"] for r in rows if r["err_m"] is not None], float)
    s = {"n": len(rows), "missed": sum(r["err_m"] is None for r in rows)}
    if len(e):
        s.update(mean=float(e.mean()), median=float(np.median(e)), rmse=float(np.sqrt((e ** 2).mean())),
                 p90=float(np.percentile(e, 90)), max=float(e.max()))
        de = np.array([r["err_e"] for r in rows if r["err_m"] is not None])
        dn = np.array([r["err_n"] for r in rows if r["err_m"] is not None])
        s.update(bias_e=float(de.mean()), bias_n=float(dn.mean()))
    return s


def fmt_summary(name: str, s: dict) -> str:
    if "mean" not in s:
        return f"{name:>10}: no GCP projected onto the ground ({s['missed']}/{s['n']} missed)"
    return (f"{name:>10}: n={s['n']} missed={s['missed']}  mean {s['mean']:.2f} m  median {s['median']:.2f} m"
            f"  RMSE {s['rmse']:.2f} m  p90 {s['p90']:.2f} m  max {s['max']:.2f} m"
            f"  (mean offset E {s['bias_e']:+.2f} m, N {s['bias_n']:+.2f} m)")


def print_table(rows: list, title: str):
    print(f"\n{title}")
    print(f"{'label':<22}{'frame':>6}{'u':>7}{'v':>7}{'range m':>9}{'err E':>8}{'err N':>8}{'err m':>8}")
    for r in rows:
        if r["err_m"] is None:
            print(f"{r['label'][:21]:<22}{r['frame']:>6}{r['u']:>7.0f}{r['v']:>7.0f}{r['range_m']:>9.1f}"
                  f"{'ray misses ground / beyond limits':>24}")
        else:
            print(f"{r['label'][:21]:<22}{r['frame']:>6}{r['u']:>7.0f}{r['v']:>7.0f}{r['range_m']:>9.1f}"
                  f"{r['err_e']:>8.2f}{r['err_n']:>8.2f}{r['err_m']:>8.2f}")


# ---------------------------------------------------------------------------
# Calibration fit
# ---------------------------------------------------------------------------

def fit(model: Model, gcps: list, names: list):
    try:
        from scipy.optimize import least_squares
    except ImportError:
        raise SystemExit("--fit needs scipy (pip install scipy)")
    unknown = [n for n in names if n not in FIT_PARAMS]
    if unknown:
        raise SystemExit(f"unknown --fit parameter(s) {unknown}; choose from {sorted(FIT_PARAMS)}")
    if 2 * len(gcps) <= len(names):
        raise SystemExit(f"{len(gcps)} GCPs give {2 * len(gcps)} equations — not enough for {len(names)} parameters")

    fields = [FIT_PARAMS[n][0] for n in names]
    x0 = np.array([getattr(model.cfg, f) for f in fields], float)
    scale = np.array([FIT_PARAMS[n][1] for n in names], float)

    def cfg_for(x):
        return replace(model.cfg, **{f: float(v) for f, v in zip(fields, x)})

    def residuals(x):
        rows = evaluate(model.with_cfg(cfg_for(x)), gcps)
        r = []
        for row in rows:
            r += [MISS_RESIDUAL_M, MISS_RESIDUAL_M] if row["err_m"] is None else [row["err_e"], row["err_n"]]
        return np.array(r)

    res = least_squares(residuals, x0, x_scale=scale, diff_step=1e-3, loss="soft_l1", f_scale=2.0)
    dof = max(1, len(res.fun) - len(x0))
    s2 = float((res.fun ** 2).sum()) / dof
    try:
        cov = np.linalg.inv(res.jac.T @ res.jac) * s2
        std = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        cov, std = None, np.full(len(x0), np.inf)
    return cfg_for(res.x), list(zip(names, fields, x0, res.x, std)), cov


# ---------------------------------------------------------------------------
# Visual outputs
# ---------------------------------------------------------------------------

def read_frame(video: str, idx: int):
    import cv2
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def draw_grid(img, step: int = 100):
    import cv2
    h, w = img.shape[:2]
    fs = max(0.5, w / 3840 * 1.2)
    for x in range(0, w, step):
        major = x % (step * 2) == 0
        cv2.line(img, (x, 0), (x, h), (255, 255, 255) if major else (160, 160, 160), 1)
        if major:
            cv2.putText(img, str(x), (x + 3, int(28 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 255), 2)
    for y in range(0, h, step):
        major = y % (step * 2) == 0
        cv2.line(img, (0, y), (w, y), (255, 255, 255) if major else (160, 160, 160), 1)
        if major:
            cv2.putText(img, str(y), (3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 255), 2)
    return img


def dump_frames(video: str, frames: list, out_dir: str):
    import cv2
    os.makedirs(out_dir, exist_ok=True)
    for f in frames:
        img = read_frame(video, f)
        if img is None:
            print(f"frame {f}: could not read")
            continue
        path = os.path.join(out_dir, f"frame_{f:06d}_grid.png")
        cv2.imwrite(path, draw_grid(img))
        cv2.imwrite(os.path.join(out_dir, f"frame_{f:06d}.png"), read_frame(video, f))
        print("wrote", path)


def annotate(video: str, model: Model, rows: list, out_dir: str):
    """Green = pixel you clicked; red = where the model says the TRUE point
    is in the image. The red-green gap is the geolocation error in pixels."""
    import cv2
    os.makedirs(out_dir, exist_ok=True)
    by_frame = {}
    for r in rows:
        by_frame.setdefault(r["frame"], []).append(r)
    for f, rs in sorted(by_frame.items()):
        img = read_frame(video, f)
        if img is None:
            continue
        proj = model.projector(f)
        fs = max(0.6, img.shape[1] / 3840 * 1.4)
        for r in rs:
            te, tn = model.enu.to_enu(r["lat"], r["lon"])
            tu, tv = proj.enu_to_pixel([[float(te), float(tn)]])[0]
            cu, cv_ = int(r["u"]), int(r["v"])
            cv2.circle(img, (cu, cv_), 12, (0, 255, 0), 3)
            if not (math.isnan(tu) or math.isnan(tv)) and abs(tu) < 1e6 and abs(tv) < 1e6:
                cv2.drawMarker(img, (int(tu), int(tv)), (0, 0, 255), cv2.MARKER_CROSS, 30, 3)
                cv2.line(img, (cu, cv_), (int(tu), int(tv)), (0, 0, 255), 2)
            err = "miss" if r["err_m"] is None else f"{r['err_m']:.2f} m"
            cv2.putText(img, f"{r['label']} {err}", (cu + 16, cv_ - 16), cv2.FONT_HERSHEY_SIMPLEX, fs,
                        (0, 255, 255), 2)
        path = os.path.join(out_dir, f"frame_{f:06d}_gcp.png")
        cv2.imwrite(path, img)
        print("wrote", path)


def _poly(fp):
    if fp is None or any(c is None for c in fp):
        return None
    ring = [[c[1], c[0]] for c in fp]
    return {"type": "Polygon", "coordinates": [ring + [ring[0]]]}


def write_geojson(path: str, model: Model, rows: list, n_frames: int):
    feats = []
    frames = sorted({r["frame"] for r in rows}) if rows else list(range(0, max(1, n_frames), max(1, int(round(model.fps)))))
    path_coords = []
    for f in frames:
        proj = model.projector(f)
        poly = _poly(proj.footprint())
        if poly:
            feats.append({"type": "Feature", "geometry": poly, "properties": {"kind": "footprint", "frame": f}})
        lat, lon = model.enu.to_latlon(*proj.drone_en)
        path_coords.append([float(lon), float(lat)])
    if len(path_coords) > 1:
        feats.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": path_coords},
                      "properties": {"kind": "drone_path"}})
    for r in rows:
        props = {"label": r["label"], "frame": r["frame"], "err_m": r["err_m"]}
        feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [r["lon"], r["lat"]]},
                      "properties": dict(props, kind="truth", **{"marker-color": "#2ca02c"})})
        if r["pred_lat"] is not None:
            feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [r["pred_lon"], r["pred_lat"]]},
                          "properties": dict(props, kind="predicted", **{"marker-color": "#d62728"})})
            feats.append({"type": "Feature", "geometry": {"type": "LineString",
                          "coordinates": [[r["lon"], r["lat"]], [r["pred_lon"], r["pred_lat"]]]},
                          "properties": dict(props, kind="error")})
    with open(path, "w") as f:
        json.dump({"type": "FeatureCollection", "features": feats}, f)
    print("wrote", path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?", help="DJI video with embedded SRT telemetry")
    ap.add_argument("--srt", help="use this SRT file instead of the video's embedded track")
    ap.add_argument("--fps", type=float, help="frame rate (required with --srt and no video)")
    ap.add_argument("--size", help="WxH frame size (required with --srt and no video), e.g. 3840x2160")
    ap.add_argument("--gcp", help="CSV: frame|time_s,u,v,lat,lon[,label]")
    ap.add_argument("--compare-legacy", action="store_true", help="also score the old 77.8 deg / raw-telemetry model")
    ap.add_argument("--fit", help=f"comma list to fit from {','.join(FIT_PARAMS)}")
    ap.add_argument("--takeoff-height", type=float, help="take-off point height above the road (m)")
    ap.add_argument("--geojson", help="write footprints / GCP truth / predictions / errors here")
    ap.add_argument("--annotate", metavar="DIR", help="write GCP frames with clicked vs reprojected points")
    ap.add_argument("--dump-frames", help="comma list of frame indices to save (with pixel grid)")
    ap.add_argument("--out-dir", default="geoloc_frames", help="directory for --dump-frames")
    ap.add_argument("--json", metavar="FILE", help="write the full per-GCP results as JSON")
    a = ap.parse_args(argv)

    if not a.video and not a.srt:
        ap.error("give a video or --srt")
    if a.video:
        W, H, fps, n_frames = video_info(a.video)
    else:
        if not (a.fps and a.size):
            ap.error("--srt without a video needs --fps and --size")
        W, H = (int(x) for x in a.size.lower().split("x"))
        fps, n_frames = a.fps, 0
    if a.fps:
        fps = a.fps

    if a.dump_frames:
        if not a.video:
            ap.error("--dump-frames needs the video")
        dump_frames(a.video, [int(x) for x in a.dump_frames.split(",") if x.strip()], a.out_dir)
        if not (a.gcp or a.geojson):
            return 0

    if a.srt:
        with open(a.srt, encoding="utf-8", errors="replace") as f:
            entries = g.parse_dji_srt_text(f.read())
    else:
        entries = g.extract_dji_telemetry(a.video)
    if not n_frames:
        n_frames = len(entries)

    cfg = g.GeolocConfig.from_env(takeoff_above_ground_m=a.takeoff_height)
    model = Model(entries, W, H, fps, cfg)
    cam = model.projector(0).cam
    print(f"video {W}x{H} @ {fps:.3f} fps, {len(entries)} telemetry samples ({len(model.series)} usable)")
    print(f"camera at frame 0: {cam.source}, HFOV {cam.hfov_deg:.2f} deg; config: "
          + ", ".join(f"{k}={v}" for k, v in cfg.__dict__.items()))

    rows = []
    if a.gcp:
        gcps = load_gcps(a.gcp, fps)
        rows = evaluate(model, gcps)
        print_table(rows, "Current model — per GCP error (predicted minus true, metres)")
        print()
        print(fmt_summary("current", summarize(rows)))
        if a.compare_legacy:
            legacy_rows = evaluate(Model(entries, W, H, fps, cfg, legacy=True), gcps)
            print(fmt_summary("legacy", summarize(legacy_rows)))

        if a.fit:
            names = [n.strip().lower() for n in a.fit.split(",") if n.strip()]
            new_cfg, params, _ = fit(model, gcps, names)
            print("\nFitted corrections:")
            for name, field, x0, x, sd in params:
                flag = "  <-- poorly constrained, do not trust" if not np.isfinite(sd) or sd > 3 * FIT_PARAMS[name][1] else ""
                print(f"  {name:<6} {field:<24} {x0:+.4f} -> {x:+.4f}  (+/- {sd:.4f}){flag}")
            model = model.with_cfg(new_cfg)
            rows = evaluate(model, gcps)
            print(fmt_summary("after fit", summarize(rows)))
            print("  (scored on the same GCPs it was fitted to — hold some back to check it generalises)")
            print("\nDeploy with:")
            for name, field, _, x, _ in params:
                print(f"  {FIT_PARAMS[name][2]}={x:.4f}")

        if a.annotate and a.video:
            annotate(a.video, model, rows, a.annotate)
        if a.json:
            with open(a.json, "w") as f:
                json.dump({"summary": summarize(rows), "gcps": rows}, f, indent=2)
            print("wrote", a.json)

    if a.geojson:
        write_geojson(a.geojson, model, rows, n_frames)
    if not (a.gcp or a.geojson or a.dump_frames):
        print("\nNothing to evaluate: pass --gcp (accuracy), --geojson (footprints) or --dump-frames.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
