"""4+ point road-plane calibration (spec section 10.2).

Interactive (needs a display):
    ./run.sh -m tools.calibrate frame.jpg --width 10.5 --length 45
    click TL, TR, BR, BL on the road (far edge first), extra points optional, press any key.

Headless (points from the camera YAML or the command line) - writes the
bird's-eye check image only:
    ./run.sh -m tools.calibrate frame.jpg --config configs/cameras/x.yaml
    ./run.sh -m tools.calibrate frame.jpg --points 540,420 1380,425 1820,1000 120,990 --width 10.5 --length 45

Grab a frame:  ffmpeg -ss 10 -i video.mp4 -frames:v 1 frame.jpg
Check: in <frame>_birdseye.jpg lane markings must be straight and parallel.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

from core.calibration import ViewTransformer


def click_points(img) -> list[list[int]]:
    pts: list[list[int]] = []
    view = img.copy()
    labels = ["TL", "TR", "BR", "BL"]

    def on_click(e, x, y, *_):
        if e == cv2.EVENT_LBUTTONDOWN:
            pts.append([x, y])
            cv2.circle(view, (x, y), 6, (0, 255, 255), -1)
            lab = labels[len(pts) - 1] if len(pts) <= 4 else str(len(pts))
            cv2.putText(view, lab, (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow("calib", view)

    cv2.namedWindow("calib", cv2.WINDOW_NORMAL)
    cv2.imshow("calib", view)
    cv2.setMouseCallback("calib", on_click)
    print("Click TL, TR, BR, BL on the road plane (far edge first), then press any key")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return pts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--config", help="camera YAML with a calibration block")
    ap.add_argument("--points", nargs="+", help="x,y pairs (TL TR BR BL ...)")
    ap.add_argument("--width", type=float, help="real width of the rectangle, m")
    ap.add_argument("--length", type=float, help="real length of the rectangle, m")
    ap.add_argument("--px-per-m", type=float, default=20.0)
    a = ap.parse_args()

    img = cv2.imread(a.image)
    if img is None:
        sys.exit(f"cannot read {a.image}")
    if a.config:
        from core.config import load_camera
        c = load_camera(a.config).calibration
        if c is None:
            sys.exit("config has no calibration block")
        vt = ViewTransformer.from_cfg(c)
        pts = c.image_points
    else:
        if a.points:
            pts = [[float(v) for v in p.split(",")] for p in a.points]
        else:
            pts = click_points(img)
        if len(pts) < 4:
            sys.exit("need at least 4 points")
        w = a.width if a.width is not None else float(input("real width (m): "))
        l = a.length if a.length is not None else float(input("real length (m): "))
        if len(pts) != 4:
            sys.exit("more than 4 points: put image_points and world_points (metres) in the YAML "
                     "and use --config; RANSAC is applied automatically")
        vt = ViewTransformer(pts, (w, l))
        print(yaml.safe_dump({"calibration": {"image_points": [[int(x), int(y)] for x, y in pts],
                                              "world_size_m": [w, l]}}, default_flow_style=None))

    out = Path(a.image).with_name(Path(a.image).stem + "_birdseye.jpg")
    cv2.imwrite(str(out), vt.birdseye(img, a.px_per_m))
    overlay = img.copy()
    if pts:
        cv2.polylines(overlay, [np.int32(pts[:4])], True, (0, 255, 255), 2)
    # 5 m grid projected back into the image, to eyeball scale
    for xm in np.arange(-20, 40, 5.0):
        line = vt.to_image(np.array([[xm, -20], [xm, 80]], float))
        cv2.line(overlay, tuple(np.int32(line[0])), tuple(np.int32(line[1])), (0, 200, 0), 1)
    for ym in np.arange(-20, 80, 5.0):
        line = vt.to_image(np.array([[-20, ym], [40, ym]], float))
        cv2.line(overlay, tuple(np.int32(line[0])), tuple(np.int32(line[1])), (0, 200, 0), 1)
    grid = Path(a.image).with_name(Path(a.image).stem + "_grid.jpg")
    cv2.imwrite(str(grid), overlay)
    print(f"bird's-eye: {out}\n5 m grid overlay: {grid}")


if __name__ == "__main__":
    main()
