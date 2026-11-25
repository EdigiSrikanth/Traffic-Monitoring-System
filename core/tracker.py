"""Tracker factory + per-track class voting (spec section 8).

Supervision >= 0.27 moved ByteTrack into Roboflow's `trackers` package
(`ByteTrackTracker`); that is what the default uses. BoT-SORT comes from
boxmot (AGPL) and is optional.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import supervision as sv


class TrackerAdapter:
    """Common interface: update(det, ts, frame) -> only confirmed tracks (tracker_id >= 0).

    IDs are unique for the whole run, also across `reset()`: the underlying trackers restart
    their ID counter on reset, and a reused ID would inherit the previous vehicle's line-
    crossing history, class votes and speed track (false crossings, false speeds).
    """

    id_offset = 0
    max_id = -1

    def update(self, det: sv.Detections, ts: float, frame: np.ndarray | None = None) -> sv.Detections:
        raise NotImplementedError

    def set_lost_seconds(self, seconds: float):
        raise NotImplementedError

    def reset(self):
        raise NotImplementedError

    def active_ids(self) -> set[int] | None:
        """IDs the tracker still holds (tracked or lost but recoverable), or None if unknown.
        A track is finished only when its ID has left this set."""
        return None

    def _offset_ids(self, out: sv.Detections) -> sv.Detections:
        if len(out):
            out.tracker_id = out.tracker_id.astype(int) + self.id_offset
            self.max_id = max(self.max_id, int(out.tracker_id.max()))
        return out

    def _next_epoch(self):
        self.id_offset = self.max_id + 1


class ByteTrackAdapter(TrackerAdapter):
    def __init__(self, cfg, fps: float):
        from trackers import ByteTrackTracker
        self._cls, self.cfg, self.fps = ByteTrackTracker, cfg, fps
        self.lost_s = cfg.lost_track_seconds
        self._make()

    def _make(self):
        c = self.cfg
        # trackers' buffer is expressed in 30-FPS frames: seconds * 30
        self.t = self._cls(
            lost_track_buffer=int(round(self.lost_s * 30)),
            frame_rate=self.fps,
            track_activation_threshold=c.activation_threshold,
            minimum_consecutive_frames=c.min_consecutive_frames,
            minimum_iou_threshold=c.min_iou,
            high_conf_det_threshold=c.high_conf_threshold,
        )

    def update(self, det, ts, frame=None):
        out = self.t.update(det, timestamp=ts)
        if len(out) == 0 or out.tracker_id is None:
            return out[np.zeros(len(out), bool)] if len(out) else out
        return self._offset_ids(out[out.tracker_id >= 0])

    def set_lost_seconds(self, seconds: float):
        # adjust in place so live tracks and IDs survive a day/night switch
        self.lost_s = seconds
        buf = int(round(seconds * 30))
        self.t.maximum_time_without_update = buf / 30.0
        self.t.maximum_frames_without_update = self.t._compute_maximum_frames_without_update(
            lost_track_buffer=buf, frame_rate=self.fps)

    def reset(self):
        self.t.reset()
        self._next_epoch()

    def active_ids(self) -> set[int] | None:
        tracks = getattr(self.t, "tracks", None)
        if tracks is None:
            return None
        return {int(t.tracker_id) + self.id_offset for t in tracks
                if getattr(t, "tracker_id", -1) is not None and t.tracker_id >= 0}


class BotSortAdapter(TrackerAdapter):
    """boxmot BoT-SORT (camera-motion compensation; ReID off). Converters follow
    optimisation_v1/opencode/app.py (_dets_to_boxmot / _boxmot_to_dets)."""

    def __init__(self, cfg, fps: float):
        from boxmot.trackers.bbox.botsort import BotSort
        self._cls, self.cfg, self.fps = BotSort, cfg, fps
        self.lost_s = cfg.lost_track_seconds
        self._make()

    def _make(self):
        self.t = self._cls(reid_model=None, with_reid=False, frame_rate=int(round(self.fps)),
                           # boxmot scales track_buffer by frame_rate/30
                           track_buffer=int(round(self.lost_s * 30)),
                           new_track_thresh=self.cfg.activation_threshold)

    def update(self, det, ts, frame=None):
        if frame is None:
            raise ValueError("BoT-SORT needs the frame (camera-motion compensation)")
        arr = np.empty((len(det), 6), np.float32)
        if len(det):
            arr[:, :4] = det.xyxy
            arr[:, 4] = det.confidence
            arr[:, 5] = det.class_id
        tr = self.t.update(arr, frame)
        if tr is None or len(tr) == 0:
            return det[np.zeros(len(det), bool)]
        idx = tr[:, 7].astype(int)           # det_ind: row in the input
        out = det[idx]
        out.xyxy = tr[:, :4].astype(float)   # tracker-smoothed box
        out.tracker_id = tr[:, 4].astype(int)
        return self._offset_ids(out)

    def set_lost_seconds(self, seconds: float):
        self.lost_s = seconds
        self.t.buffer_size = int(round(seconds * self.fps))
        self.t.max_time_lost = self.t.buffer_size

    def reset(self):
        self._make()
        self._next_epoch()


def make_tracker(cfg, fps: float) -> TrackerAdapter:
    if cfg.type == "bytetrack":
        return ByteTrackAdapter(cfg, fps)
    if cfg.type == "botsort":
        return BotSortAdapter(cfg, fps)
    raise NotImplementedError(cfg.type)


class ClassVoter:
    """Confidence-weighted majority class per track ID, so car<->auto or
    truck<->bus flicker never changes what a vehicle is counted as."""

    def __init__(self):
        self.votes: dict[int, Counter] = defaultdict(Counter)

    def update(self, det: sv.Detections) -> sv.Detections:
        names = det.data["class_name"]
        for tid, name, conf in zip(det.tracker_id, names, det.confidence):
            self.votes[int(tid)][name] += float(conf)
        det.data["stable_class"] = np.array(
            [self.votes[int(t)].most_common(1)[0][0] for t in det.tracker_id], dtype=object)
        return det

    def get(self, tid: int, default: str = "?") -> str:
        v = self.votes.get(tid)
        return v.most_common(1)[0][0] if v else default

    def forget(self, tid: int):
        self.votes.pop(tid, None)
