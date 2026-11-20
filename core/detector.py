"""YOLO wrapper returning sv.Detections with canonical class names (spec section 7).

Runs the model at the lowest per-class threshold, then filters per class, so
ByteTrack still sees low-score boxes it can use to keep tracks alive.
"""
from __future__ import annotations

import numpy as np
import supervision as sv
from ultralytics import YOLO


class Detector:
    def __init__(self, weights: str, imgsz: int = 960, conf_default: float = 0.3,
                 conf_per_class: dict[str, float] | None = None,
                 class_map: dict[str, str] | None = None,
                 keep_classes: list[str] | None = None, device=0, quantize: int = 16,
                 suppress_riders: bool = True, rider_overlap: float = 0.5):
        self.suppress_riders, self.rider_overlap = suppress_riders, rider_overlap
        self.model = YOLO(weights, task="detect")
        self.is_engine = str(weights).endswith(".engine")
        self.imgsz, self.device, self.quantize = imgsz, device, quantize
        raw = self.model.names                       # {id: name} from the checkpoint/engine
        class_map = class_map or {}
        n = max(raw) + 1
        self.raw_names = np.array([raw.get(i, str(i)) for i in range(n)], dtype=object)
        self.canon_names = np.array([class_map.get(x, x) for x in self.raw_names], dtype=object)
        self.keep = set(keep_classes) if keep_classes else set(self.canon_names)
        unknown = self.keep - set(self.canon_names)
        if unknown:
            raise ValueError(f"classes {sorted(unknown)} are not produced by the model "
                             f"(canonical names: {sorted(set(self.canon_names))})")
        self.set_profile(conf_default, conf_per_class or {})

    @classmethod
    def from_cfg(cls, m) -> "Detector":
        return cls(m.weights, m.imgsz, m.conf_default, m.conf_per_class, m.class_map,
                   m.classes, m.device, m.quantize, m.suppress_riders, m.rider_overlap)

    def set_profile(self, conf_default: float, conf_per_class: dict[str, float]):
        """Swap threshold sets (day/night) without reloading the model."""
        self.conf_default, self.conf_per_class = conf_default, dict(conf_per_class)
        self.floor = min([conf_default, *self.conf_per_class.values()])
        # per class-id threshold lookup; classes not kept get +inf
        self._thr = np.array([
            self.conf_per_class.get(c, conf_default) if c in self.keep else np.inf
            for c in self.canon_names], dtype=float)

    def predict_raw(self, images: list[np.ndarray]):
        kw = dict(imgsz=self.imgsz, conf=self.floor, device=self.device, verbose=False)
        if not self.is_engine:
            kw["quantize"] = self.quantize   # an .engine has its precision baked in
        return self.model.predict(images, **kw)

    def postprocess(self, result) -> sv.Detections:
        det = sv.Detections.from_ultralytics(result)
        if len(det) == 0:
            det.data["class_name"] = np.array([], dtype=object)
            return det
        cid = det.class_id.astype(int)
        det = det[det.confidence >= self._thr[cid]]
        cid = det.class_id.astype(int)
        det.data["class_name"] = self.canon_names[cid]
        if self.suppress_riders:
            det = drop_riders(det, self.rider_overlap)
        return det

    def __call__(self, images: list[np.ndarray]) -> list[sv.Detections]:
        return [self.postprocess(r) for r in self.predict_raw(images)]


RIDEABLE = ("motorcycle", "bicycle")


def drop_riders(det: sv.Detections, min_overlap: float = 0.5) -> sv.Detections:
    """Remove 'person' boxes whose area lies mostly inside a motorcycle/bicycle box,
    so a rider is not counted as a pedestrian (or as a second road user)."""
    names = det.data["class_name"]
    person = names == "person"
    ride = np.isin(names, RIDEABLE)
    if not person.any() or not ride.any():
        return det
    P, R = det.xyxy[person], det.xyxy[ride]
    ix1 = np.maximum(P[:, None, 0], R[None, :, 0]); iy1 = np.maximum(P[:, None, 1], R[None, :, 1])
    ix2 = np.minimum(P[:, None, 2], R[None, :, 2]); iy2 = np.minimum(P[:, None, 3], R[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = (P[:, 2] - P[:, 0]) * (P[:, 3] - P[:, 1]) + 1e-9
    rider = (inter / area[:, None]).max(1) >= min_overlap
    keep = np.ones(len(det), bool)
    keep[np.where(person)[0][rider]] = False
    return det[keep]
