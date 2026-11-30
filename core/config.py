"""Camera configuration: one YAML file per camera (spec section 5).

Only `id`, `source.uri` and `model.weights` are required. Every analytic block
is optional: no calibration -> no speed, no zones -> no occupancy/OD, and so on.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

Point = tuple[float, float]


class StreamCfg(BaseModel):
    """A live camera. `pull`: we connect to `url`. `push`: the drone / encoder publishes to our
    media server (MediaMTX) with `push_key`. The real URL is stored only encrypted
    (`url_enc`, services/secretbox.py); `url` holds the masked form for display."""
    mode: Literal["pull", "push"] = "pull"
    url: str | None = None              # masked (no password) — display only
    url_enc: str | None = None          # Fernet-encrypted real URL
    protocol: str | None = None         # RTSP, RTMP, HTTP-FLV, HLS, SRT, UDP (display)
    transport: Literal["tcp", "udp"] = "tcp"     # RTSP transport
    # auto = normalise (re-encode at a fixed fps, NVENC if available; strips DJI SEI, fixes
    # bogus timestamps); copy = keep packets (clean H.264 sources, lowest CPU/GPU)
    transcode: Literal["auto", "copy", "x264", "nvenc"] = "auto"
    fps: float | None = None            # output frame rate; None = from the stream (sane) or 25
    segment_s: float = Field(2.0, ge=1.0, le=6.0)
    push_key_enc: str | None = None     # Fernet-encrypted publish key (push mode)


class SourceCfg(BaseModel):
    # file: a video file. stream: live via the ingest (recorded HLS segments, Phase 1).
    # rtsp: direct live read without recording (CLI / tests; any protocol despite the name).
    type: Literal["file", "stream", "rtsp"] = "file"
    uri: str
    fps_override: float | None = None
    start_s: float = 0.0            # process only a segment of a file
    end_s: float | None = None
    autostart: bool = False         # live only: start again after an API restart or a crash
    stream: StreamCfg | None = None   # type 'stream' only


class ModelCfg(BaseModel):
    weights: str
    imgsz: int = 960
    device: int | str = 0
    quantize: int = 16              # ultralytics 8.4 precision arg (16 = FP16); ignored for .engine
    conf_default: float = 0.30
    conf_per_class: dict[str, float] = Field(default_factory=dict)
    # model class name -> canonical name used everywhere downstream
    class_map: dict[str, str] = Field(default_factory=lambda: {
        "two-wheeler": "motorcycle", "tricycle": "auto_rickshaw",
        "awning-tricycle": "auto_rickshaw", "van": "lcv",
    })
    classes: list[str] | None = None   # canonical classes to keep; None = all
    # drop 'person' boxes that sit mostly inside a two-wheeler/bicycle box (riders)
    suppress_riders: bool = True
    rider_overlap: float = 0.5           # share of the person box inside the vehicle box


class TrackerCfg(BaseModel):
    type: Literal["bytetrack", "botsort"] = "bytetrack"
    lost_track_seconds: float = 1.5
    activation_threshold: float = 0.25   # min conf to start a track
    high_conf_threshold: float = 0.45    # ByteTrack stage-1 split
    min_iou: float = 0.1
    min_consecutive_frames: int = 2


class LineCfg(BaseModel):
    id: str
    points: tuple[Point, Point]
    in_direction_label: str = "in"
    out_direction_label: str = "out"
    forbidden_direction: Literal["in", "out"] | None = None   # wrong-way rule
    min_crossing_threshold: int = 2
    # a crossing counts only when the vehicle travelled this many of its own lengths across the
    # line (furthest point before + furthest point after): something standing ON the line and
    # wobbling never counts and never raises wrong-way. 0 = old behaviour
    min_cross_lengths: float = Field(0.8, ge=0, le=5)
    capacity_vph: float | None = None                          # for LOS (v/c)


class LaneCfg(BaseModel):
    """A lane / path drawn by hand: its left and right edges, each clicked in the direction of
    travel (many points allowed, so curves, U-turns and roundabout arcs work). The area between
    the edges is the lane. Lanes may overlap (merges, diversions). core/lanes.py"""
    id: str = Field(max_length=64)
    name: str = Field("", max_length=80)
    color: str = Field("", pattern=r"^(#[0-9a-fA-F]{3}|#[0-9a-fA-F]{6})?$")   # empty = palette colour
    left: list[Point] = Field(max_length=2000)
    right: list[Point] = Field(max_length=2000)
    # brush-drawn lanes keep their stroke and width, so the width can be changed later in Setup
    centre: list[Point] | None = Field(None, max_length=2000)
    width_px: float | None = Field(None, ge=0, le=10000)      # 0 / None: drawn by its edges (no stored width)

    @field_validator("left", "right")
    @classmethod
    def _min2(cls, v):
        if len(v) < 2:
            raise ValueError("a lane edge needs at least 2 points")
        return v


ZoneKind = Literal["generic", "arm", "carriageway", "crossing", "stop_allowed"]


class ZoneCfg(BaseModel):
    id: str
    polygon: list[Point]
    # arm: junction approach (OD matrix); carriageway: pedestrians here raise events;
    # crossing: pedestrian crossing; stop_allowed: signal/parking, no stopped-vehicle events.
    # A zone may have several kinds (`kinds: [arm, carriageway]`); `kind` is the first of them
    # (the colour) and alone is still accepted, as in older configs.
    kind: ZoneKind = "generic"
    kinds: list[ZoneKind] = Field(default_factory=list)
    length_m: float | None = None       # for density veh/km
    stop_line: str | None = None        # line id; queue length measured from it

    @field_validator("polygon")
    @classmethod
    def _min3(cls, v):
        if len(v) < 3:
            raise ValueError("zone polygon needs at least 3 points")
        return v

    @model_validator(mode="after")
    def _kinds(self):
        ks = list(dict.fromkeys(self.kinds or [self.kind]))       # given order, no duplicates
        if len(ks) > 1:
            ks = [k for k in ks if k != "generic"]                # every zone measures occupancy
        if "carriageway" in ks and "crossing" in ks:
            raise ValueError(f"zone {self.id}: cannot be both carriageway and crossing "
                             "(pedestrians in it would never raise an alert)")
        ks = ks or ["generic"]
        object.__setattr__(self, "kinds", ks)
        object.__setattr__(self, "kind", ks[0])
        return self

    def has(self, kind: str) -> bool:
        return kind in self.kinds


class CalibrationCfg(BaseModel):
    """Either a homography (>=4 road-plane points) or a flat GSD scale (nadir drone)."""
    image_points: list[Point] | None = None
    world_size_m: tuple[float, float] | None = None   # width x length of the rectangle (4 points)
    world_points: list[Point] | None = None           # explicit metres, for >4 points
    gsd_m_per_px: float | None = None

    @model_validator(mode="after")
    def _check(self):
        if self.gsd_m_per_px is None:
            if not self.image_points or len(self.image_points) < 4:
                raise ValueError("calibration needs >=4 image_points or gsd_m_per_px")
            if self.world_points is None and self.world_size_m is None:
                raise ValueError("calibration needs world_size_m or world_points")
            if self.world_points is not None and len(self.world_points) != len(self.image_points):
                raise ValueError("world_points and image_points differ in length")
            if self.world_points is None and len(self.image_points) != 4:
                raise ValueError("world_size_m works with exactly 4 points (TL, TR, BR, BL)")
        return self


class ReferenceCfg(BaseModel):
    """A distance the user knows on the road (e.g. a measured marking); fixes the height."""
    points: tuple[Point, Point]
    length_m: float = Field(gt=0)
    t: float = 0.0                      # video time (s) of the frame the points were drawn on


class SpeedCfg(BaseModel):
    window_s: float = 1.0
    min_track_s: float = 0.5
    ema: float = 0.3
    max_jump_m: float = 3.0         # reject single-frame jumps larger than this
    limit_kmh: float = 60.0
    tolerance_kmh: float = 5.0
    # With no `calibration` block: measure speed automatically - DJI telemetry if the
    # file has it, else an approximate scale from car sizes. False = speed off.
    auto: bool = True
    hfov_deg: float | None = None       # override the camera's horizontal FOV (telemetry mode)
    # Height above the road (telemetry mode). DJI altitude is relative to the TAKE-OFF point.
    #   auto      measure it from the footage (motion parallax) when the drone moves; else barometric
    #   manual    rel_alt - ground_offset_m
    #   reference from a known distance drawn on the road (`reference`)
    #   takeoff   the take-off point was `takeoff_height_m` above the road (a rooftop, a flyover):
    #             height = rel_alt + takeoff_height_m. Remembered for the place (services/sites.py)
    #             and used by later flights there that stay on "auto".
    #   height    the drone flew `height_m` above the road (as read off a map / laser rangefinder)
    height_source: Literal["auto", "manual", "reference", "takeoff", "height"] = "auto"
    ground_offset_m: float = 0.0        # manual: how much higher the road is than the take-off point
    takeoff_height_m: float = 0.0       # takeoff: take-off point height above the road (m)
    height_m: float | None = None       # height: drone height above the road (m)
    reference: ReferenceCfg | None = None
    max_range_m: float = 400.0          # ignore ground points further than this from the drone
    min_elevation_deg: float = 10.0     # ignore rays flatter than this below the horizon


class NightProfile(BaseModel):
    conf_default: float = 0.22
    conf_per_class: dict[str, float] | None = None
    lost_track_seconds: float = 2.0
    enhance: bool = False           # CLAHE; test the raw model first (spec 11)


class DayNightCfg(BaseModel):
    enabled: bool = True
    roi: str | None = None          # zone id; None = whole frame
    night_below: float = 60.0
    day_above: float = 80.0
    headlight_share: float = 0.02   # share of V>240 pixels that confirms night in the band
    hold_s: float = 30.0
    sample_every_s: float = 1.0
    night: NightProfile = Field(default_factory=NightProfile)


class AnalyticsCfg(BaseModel):
    bin_s: int = 60
    pcu: dict[str, float] = Field(default_factory=lambda: {
        # placeholders, replace with IRC:106 / IRC:64 values
        "car": 1.0, "lcv": 1.4, "bus": 3.7, "truck": 3.7, "motorcycle": 0.5,
        "auto_rickshaw": 1.2, "bicycle": 0.4,
    })
    count_classes: list[str] | None = None   # None = everything except person
    free_flow_kmh: float = 50.0
    queue_speed_kmh: float = 5.0
    # LOS from volume/capacity (PCU basis). Upper v/c bound for A..E; above E = F.
    # Placeholder IRC:106-style bands; replace with the client's.
    los_vc_bounds: list[float] = Field(default_factory=lambda: [0.6, 0.7, 0.8, 0.9, 1.0])


CongestionLevel = Literal["LOW", "MEDIUM", "HIGH"]


class EventsCfg(BaseModel):
    enabled: bool = True
    stopped_speed_kmh: float = 3.0
    stopped_seconds: float = 30.0
    # area congestion (core/congestion.py): packed slow vehicles anywhere on the road, outside
    # stop_allowed zones. Level by how long the area stays congested without a break.
    congestion_area: bool = True
    congestion_low_s: float = Field(3.0, ge=1, le=3600)
    congestion_medium_s: float = Field(15.0, ge=1, le=3600)
    congestion_high_s: float = Field(60.0, ge=1, le=3600)
    congestion_min_level: CongestionLevel = "LOW"          # lower levels raise no event
    congestion_min_vehicles: int = Field(5, ge=2, le=200)
    congestion_min_share: float = Field(0.7, ge=0.1, le=1.0)   # slow share of vehicles in the area
    congestion_speed_kmh: float = Field(10.0, gt=0, le=60)     # slower than this = stuck (crawling)
    congestion_grace_s: float = Field(3.0, ge=0, le=60)        # a gap this short is no break
    # old rule: a count line's congestion index above the threshold for N one-minute bins
    congestion_lines_alert: bool = False
    congestion_index: float = 0.6
    congestion_bins: int = 3
    # pedestrians without zones: standing in, or walking along, the road learned from traffic
    ped_auto: bool = True
    ped_auto_s: float = Field(5.0, ge=1, le=120)
    health_no_frame_s: float = 10.0
    health_frozen_s: float = 10.0
    # congestion evidence: a full-frame photo and a clip of the last N seconds (0 = no clip)
    congestion_photo: bool = True
    congestion_clip_s: float = Field(10.0, ge=0, le=60)
    snapshot_dir: str = "media/snapshots"

    @model_validator(mode="after")
    def _levels(self):
        if not self.congestion_low_s < self.congestion_medium_s < self.congestion_high_s:
            raise ValueError("congestion levels must increase: LOW < MEDIUM < HIGH seconds")
        return self


class PathsCfg(BaseModel):
    """"Road density" layer (core/roadsections.py): the road split into one area per direction of
    traffic, coloured by how much of it vehicles cover. Learned from the overlay data."""
    enabled: bool = True
    slice_m: float = Field(10.0, ge=2, le=200)       # stretch length along the flow
    # occupancy (share of the stretch covered by vehicles): light < bands[0] <= moderate <
    # bands[1] <= heavy. Starting values; one rule for every section.
    bands: tuple[float, float] = (0.08, 0.20)
    min_tracks: int = Field(3, ge=1, le=100)          # vehicles before a cell counts as road
    rebuild_s: float = Field(30.0, ge=5, le=3600)     # rebuild while processing, every N s of video
    min_share: float = Field(0.05, ge=0, le=1)        # flow arrows: directions with fewer vehicles are hidden

    @model_validator(mode="after")
    def _bands(self):
        if not 0 < self.bands[0] < self.bands[1] <= 1:
            raise ValueError("paths.bands must be 0 < light/moderate < moderate/heavy <= 1")
        return self


class HeatCfg(BaseModel):
    """Heatmap layer (core/heatgrid.py + core/heatscale.py): the whole clip's trajectories painted
    on the road, coloured by Speed or Density with three colours. Built from the overlay data."""
    default_color_by: Literal["speed", "density"] = "density"   # heatmaps are density only now
    speed_bands_kmh: tuple[float, float] | None = None   # None: [events.congestion_speed_kmh, 0.5 x limit]
    density_bands: tuple[float, float] = (0.15, 0.40)   # share of time occupied; placeholders
    occupancy_sample_s: float = Field(0.2, gt=0, le=2)
    cols: int = Field(480, ge=64, le=1920)                # grid columns (8 px cells at 4K)
    # hexagon heatmap (core/hexgrid.py): hexes laid out on the ground, `hex_m` across the flats
    style: Literal["hex", "smooth"] = "hex"
    hex_m: float = Field(5.0, ge=1, le=100)
    hex_min_vehicles: int = Field(3, ge=1, le=1000)
    # the Density view's finer honeycomb over the video ("cells")
    cell_m: float = Field(2.5, ge=0.5, le=50)

    @model_validator(mode="after")
    def _bands(self):
        if self.speed_bands_kmh is not None and not 0 < self.speed_bands_kmh[0] < self.speed_bands_kmh[1]:
            raise ValueError("heat.speed_bands_kmh must be 0 < red/yellow < yellow/green")
        if not 0 < self.density_bands[0] < self.density_bands[1] <= 1:
            raise ValueError("heat.density_bands must be 0 < green/yellow < yellow/red <= 1")
        return self


class OutputCfg(BaseModel):
    dir: str = "out"
    live_publish_hz: float = 2.0    # live numbers to Redis/WebSocket (no pixels are ever published)


class CameraCfg(BaseModel):
    id: str
    name: str = ""
    start_time: datetime | None = None   # wall-clock time of frame 0 (files); default = now
    source: SourceCfg
    model: ModelCfg
    tracker: TrackerCfg = Field(default_factory=TrackerCfg)
    lines: list[LineCfg] = Field(default_factory=list)
    zones: list[ZoneCfg] = Field(default_factory=list)
    lanes: list[LaneCfg] = Field(default_factory=list, max_length=40)
    calibration: CalibrationCfg | None = None
    speed: SpeedCfg = Field(default_factory=SpeedCfg)
    daynight: DayNightCfg = Field(default_factory=DayNightCfg)
    analytics: AnalyticsCfg = Field(default_factory=AnalyticsCfg)
    events: EventsCfg = Field(default_factory=EventsCfg)
    output: OutputCfg = Field(default_factory=OutputCfg)
    paths: PathsCfg = Field(default_factory=PathsCfg)
    heat: HeatCfg = Field(default_factory=HeatCfg)

    @model_validator(mode="after")
    def _refs(self):
        zone_ids = {z.id for z in self.zones}
        line_ids = {l.id for l in self.lines}
        if len(zone_ids) != len(self.zones) or len(line_ids) != len(self.lines):
            raise ValueError("duplicate line or zone id")
        if self.daynight.roi and self.daynight.roi not in zone_ids:
            raise ValueError(f"daynight.roi '{self.daynight.roi}' is not a zone id")
        for z in self.zones:
            if z.stop_line and z.stop_line not in line_ids:
                raise ValueError(f"zone {z.id}: stop_line '{z.stop_line}' is not a line id")
        return self

    def zone(self, zone_id: str) -> ZoneCfg:
        return next(z for z in self.zones if z.id == zone_id)


def load_camera(path: str | Path) -> CameraCfg:
    with open(path) as f:
        return CameraCfg.model_validate(yaml.safe_load(f))
