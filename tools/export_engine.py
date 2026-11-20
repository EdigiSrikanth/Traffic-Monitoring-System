"""Build a TensorRT engine for this GPU (spec section 4, step 4).

    ./run.sh -m tools.export_engine --imgsz 960 --batch 4
    -> weights/best_960_b4.engine

Engines are not portable across GPUs / TensorRT versions: build on the target box.
Ultralytics 8.4 uses `quantize=16` for FP16 (the older `half=True` is deprecated).
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/yolo26x_traffic.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=4, help="max batch (cameras batched per GPU)")
    ap.add_argument("--quantize", type=int, default=16, choices=[8, 16, 32])
    ap.add_argument("--workspace", type=int, default=8, help="GiB")
    ap.add_argument("--out-dir", default="weights")
    ap.add_argument("--static", action="store_true",
                    help="fixed input shape (batch x imgsz x imgsz); fallback if the dynamic build fails")
    a = ap.parse_args()

    from ultralytics import YOLO
    src = Path(a.weights)
    tag = f"best_{a.imgsz}_b{a.batch}{'_static' if a.static else ''}{'' if a.quantize == 16 else f'_q{a.quantize}'}"
    dst = Path(a.out_dir) / f"{tag}.engine"
    model = YOLO(str(src))
    print(f"classes: {model.names}")
    t0 = time.time()
    path = model.export(format="engine", imgsz=a.imgsz, dynamic=not a.static, batch=a.batch,
                        quantize=a.quantize, workspace=a.workspace, device=0)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(path, dst)          # the intermediate .onnx stays in weights/ (git-ignored)
    print(f"engine: {dst}  ({time.time() - t0:.0f}s)")

    eng = YOLO(str(dst), task="detect")
    imgs = [np.zeros((1080, 1920, 3), np.uint8)] * min(a.batch, 4)
    r = eng.predict(imgs, imgsz=a.imgsz, device=0, verbose=False)
    assert eng.names == model.names, "class names differ between .pt and .engine"
    print(f"verified: batch of {len(r)} ok, names match")


if __name__ == "__main__":
    main()
