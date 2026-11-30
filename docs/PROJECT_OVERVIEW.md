# traffic-ai: Project Overview

*Updated 2026-11-26 (Road density, Heatmap, trails and paths added). This document explains the whole system to someone new: what it does, how
the pipeline works end to end, every feature that exists today, and where each one lives in the
code. For commands and setup steps see `README.md`; for operations see `docs/RUNBOOK.md`; for the
speed-measurement research see `docs/SPEED_RD.md`.*

---

## 1. What the project does

traffic-ai turns traffic video into traffic data. It works on:

- **Recorded videos**, mainly DJI drone footage (MP4 with per-frame flight telemetry), and also
  fixed CCTV clips.
- **Live streams**, pulled from a camera URL (RTSP, RTMP, HLS, SRT and others) or pushed by a
  drone or encoder to our own media server.

For every video it:

1. **Detects** each road user with a fine-tuned YOLO model. The classes are car, motorcycle,
   auto-rickshaw, bus, truck, LCV, bicycle and person.
2. **Tracks** each one with a stable ID (ByteTrack).
3. **Measures speed** in km/h. With DJI telemetry this is automatic, so no manual calibration is
   needed.
4. **Counts** vehicles crossing user-drawn lines, by direction and class.
5. **Raises events**: overspeed, wrong way, stopped vehicle, congestion (LOW / MEDIUM / HIGH),
   pedestrian on the road, camera health, day/night and stream problems.
6. **Computes traffic engineering numbers**: flow, PCU/h, space-mean speed, headway, v/c,
   Level of Service, density, queue length and the turning-movement (OD) matrix.
7. **Shows everything in a web dashboard**. The original video plays with the AI results drawn on
   top, frame-exact, and annotated MP4s can be downloaded.

```
 video file / live stream
          │
          ▼
 ┌──────────────────────────── AI worker (one process per video, GPU) ───────────────────────────┐
 │ read frame → day/night → detect (YOLO) → track (ByteTrack) → class vote → speed (km/h)        │
 │ → zones / OD / queue → line crossings → events → congestion → finalise tracks → 1-min bins    │
 └───────────────┬────────────────────────────┬──────────────────────────────┬───────────────────┘
                 │ numbers only               │ rows                         │ live state (2 Hz)
                 ▼                            ▼                              ▼
     out/<cam>/overlay/ (boxes per     TimescaleDB (crossings,        Redis pub/sub
     frame, timeline, index)           vehicles, bins, events)        live:<cam>
                 │                            │                              │
                 └────────────── FastAPI (port 8610, no video rendering) ────┘
                                              │
                                              ▼
                     React dashboard: plays the ORIGINAL video and draws the
                     overlay on a <canvas>, plus analytics, events and setup
```

**Key design rule: the GPU does AI, the browser does display.** The worker never draws or
re-encodes video. It stores numbers: boxes, IDs, speeds and flags per frame. The browser plays the
untouched original video and paints the overlay in sync. This tripled processing speed, from
27.8 to 85.6 FPS on a full clip, and lets the viewer switch layers on and off without
re-processing.

---

## 2. Technology

| Part | Technology |
|---|---|
| Detector | YOLO26x fine-tuned on traffic (ultralytics 8.4), `.pt` or TensorRT `.engine`, imgsz 960 |
| Tracker | ByteTrack from Roboflow `trackers` (`core/tracker.py`); BoT-SORT optional |
| Vision utilities | `supervision`, OpenCV, NumPy |
| Backend | FastAPI + Uvicorn (`api/main.py`), job runner (`api/jobs.py`) |
| Storage | TimescaleDB (Postgres; hypertables and continuous aggregates) on port 5442, Redis on port 6392 |
| Live video | FFmpeg ingest to HLS segments; our own MediaMTX for push |
| Frontend | React + Vite + TypeScript (`web/`), canvas overlay, hls.js, WebCodecs export |
| Hardware | RTX 5090 (shared); decoding stays on the CPU on purpose |

Python runs from the shared venv `../venv`, with extra packages in `./.pydeps`. `./run.sh` sets the
paths: `./run.sh -m <module>`.

---

## 3. Repository map

```
traffic-ai/
├── core/                  pure analytics building blocks (no I/O)
│   ├── config.py          camera YAML schema (pydantic): source, model, tracker, lines, zones, speed, events…
│   ├── source.py          frame sources with capture-clock timestamps (file, live segments, direct RTSP)
│   ├── detector.py        YOLO wrapper → sv.Detections with canonical class names, rider suppression
│   ├── tracker.py         ByteTrack/BoT-SORT factory + per-track class voting
│   ├── calibration.py     manual calibration: homography from 4 road points, or metres-per-pixel
│   ├── telemetry.py       DJI telemetry → per-frame ray casting to ground metres; car-size fallback
│   ├── selfcal.py         true drone height from parallax; vehicle-size scale check (hover clips)
│   ├── speed.py           live speed (windowed fit + EMA) and stored speed (whole-track fit)
│   ├── counting.py        line counting (real-crossing rule), zone occupancy, OD (turning) matrix
│   ├── roadmap.py         learned road map, track history, camera-motion detection
│   ├── congestion.py      area congestion with LOW/MEDIUM/HIGH levels
│   ├── roadsections.py    "Road density": one area per direction of traffic, coloured by occupancy
│   ├── heatgrid.py        whole-clip heatmap grid (passes, local speed, occupied time)
│   ├── heatscale.py       the shared 3-colour scale (speed / density bands)
│   ├── hexgrid.py         hexagon heatmap on the ground + flow-arrow geometry (Demo view)
│   ├── geo.py             ground metres <-> latitude/longitude, the area in view (Flight map)
│   ├── lanes.py           hand-drawn lanes: geometry, direction, which vehicle uses which lane
│   ├── events.py          event rules + vehicle snapshots
│   ├── analytics.py       1-minute bins: flow, PCU, speeds, headway, v/c, LOS, density, queue
│   ├── daynight.py        day/night detection with hysteresis
│   ├── annotate.py        Python drawing (server-side download and --burn-in QA video)
│   └── streams.py         live URL rules, per-protocol FFmpeg options, probing
├── services/              processes and I/O
│   ├── worker.py          the per-camera pipeline (the heart of the system)
│   ├── overlay.py         writes out/<cam>/overlay/ (what the browser draws)
│   ├── sink.py            CSV sink, DB sink (TimescaleDB + Redis, with fallback + replay), fan-out
│   ├── evidence.py        congestion photo + 10 s clip from already-analysed frames
│   ├── render.py          server-side annotated MP4 (when the browser cannot encode)
│   ├── roadsections.py    builds overlay/sections.json for the Road density layer
│   ├── heatmap.py         builds overlay/heat.json + heat_e<N>.bin.gz for the Heatmap
│   ├── flightmap.py       builds overlay/flight.json: route, area in view, events and hexes on the map
│   ├── lanes.py           builds overlay/lanes.json: per-lane counts, density, speed, lane-to-lane moves
│   ├── ingest.py          live: one supervised FFmpeg per camera → HLS segments on disk
│   ├── mediamtx.py        our own MediaMTX for push (RTMP/RTSP/SRT/WHIP) with per-camera keys
│   ├── secretbox.py       encryption at rest of stream URLs and keys
│   ├── retention.py       optional data retention + disk guard
│   └── store.py           shared DB helpers
├── api/                   main.py (REST + WebSocket), jobs.py (worker processes), media.py (probe, CFR)
├── web/src/               React dashboard
│   ├── pages/             Cameras (Videos), Setup, Run, Analytics, Events, Flights (Flight map)
│   ├── components/        OverlayPlayer (video + canvas), Live, Chart, ui
│   └── overlay/           loader.ts (overlay data), draw.ts (canvas drawing), sections.ts (road density),
│                          export.ts (MP4 in browser)
├── configs/cameras/       example camera YAMLs (example_cctv.yaml, drone_roundabout_demo.yaml)
├── db/migrations/         001_init.sql (tables, hypertables, aggregates), 002_api.sql
├── tools/                 calibrate, export_engine (TensorRT), benchmark, drone_selfcal
├── eval/                  count, tracking (MOT) and speed accuracy checks; regression runner
├── tests/                 pytest suite (229 tests)
├── docs/                  this file, RUNBOOK, SPEED_RD, plans and briefs
├── start.sh / run.sh      start everything / run a module with the right paths
└── docker-compose.yml     TimescaleDB, Redis, optional monitoring and app images
```

---

## 4. The pipeline, step by step

Everything below happens in `services/worker.py` (`Pipeline.process`), once per frame, in its
own process per video.

### 4.1 Reading frames with the right clock
`core/source.py`. Speed is distance divided by time, so every frame carries its **capture time**,
never the wall-clock processing time.
- Files: time = frame index / fps.
- Live streams: time comes from the stream's timestamps (PTS), unwrapped. Every reconnect starts a
  new "epoch". Tracking and speed reset there, and a `stream_gap` event is raised, so nothing is
  measured across a gap.
- A file can be processed partly (`start_s` / `end_s`).
- Variable-frame-rate uploads are converted to constant frame rate first (`api/media.py`).

### 4.2 Day / night
`core/daynight.py`. Once per second the road brightness is sampled; headlight pixels confirm
night. Hysteresis and a 30 s hold prevent flicker. At night the worker switches to the night
profile: lower confidence, longer track memory and optional CLAHE enhancement. A `daynight` event
records each switch.

### 4.3 Detection
`core/detector.py`. YOLO runs at the lowest per-class threshold and then filters per class, so the
tracker still sees weak boxes that keep tracks alive.
- Model classes are mapped to canonical names: two-wheeler → motorcycle, tricycle → auto_rickshaw,
  van → lcv.
- Riders: person boxes that sit mostly inside a motorcycle or bicycle box are removed, so a rider
  is not a pedestrian.

### 4.4 Tracking and class voting
`core/tracker.py`. ByteTrack gives each vehicle an ID. A track's class is decided by a vote over its
frames (`stable_class`), so one mis-classified frame does not change it. An ID whose vehicle row is
already written is never counted again.

### 4.5 Speed
`core/telemetry.py`, `core/calibration.py`, `core/speed.py`, `core/selfcal.py`. The ground point
of a vehicle is the bottom-centre of its box (tyre contact). It is converted to metres on the road,
and speed comes from how those metres change over time.

| Mode | How pixels become metres | Accuracy |
|---|---|---|
| **Automatic** (default), DJI video | Per-frame telemetry from the MP4 subtitle track (height, gimbal pitch/yaw, GPS, focal length). Each pixel is ray-cast onto flat ground from that frame's camera pose, using the measured focal length and lens distortion. It works for oblique views and a moving drone | about ±5 %; see SPEED_RD |
| **Automatic**, no telemetry | Scale learned from the apparent length of cars per image row | rough, about ±25 % |
| Road rectangle | Homography from 4 road points with known size | best, 3–5 % |
| Metres per pixel | Straight-down drone at fixed height | good if the value is right |

**Getting the drone's height right**, which matters because every distance scales with it:
- DJI's altitude is barometric, measured from the **take-off point**, not the road.
- When the drone moves, the true height above the road is measured by **motion parallax** from
  the footage itself.
- When it hovers, the scale is checked against **vehicle sizes**: car 4.4 m, motorcycle 2.0 m,
  auto 2.8 m, from at least 20 vehicles. If the barometric height is more than 25 % off, it is
  corrected and the note reads "height from vehicle sizes".
  - Example: a rooftop take-off logged 43 m, but the drone was really 109 m above the road, and
    speeds were 2.5× too low before this check.
  - Results are cached in `out/selfcal_cache/`.
- DJI's logged focal length already includes the digital zoom, so the zoom is not applied twice.
- The user can also fix the height from one known distance drawn on the road (Setup → "From a
  known distance"), and check any length with "Measure distance".

**Live speed** (shown on the overlay) is a least-squares fit over the last 1 s, smoothed. The
**stored speed** of a vehicle is a constant-velocity fit over its whole track, which is unbiased.
Curved tracks use path length divided by time on a smoothed trajectory. Boxes cut by the frame
edge are ignored, and no fit spans a time gap.

### 4.6 Zones, occupancy, OD and queues
`core/counting.py`. Zones are polygons with a purpose:
- **arm**: a junction approach. The vehicle's first and last arm give the **turning-movement
  (origin–destination) matrix**.
- **stop_allowed**: signal queues, parking, bus stops. No stopped-vehicle or congestion alerts
  come from vehicles standing there.
- **neither**: vehicle count (occupancy) only.

Every zone records occupancy. With a length it also gives density in vehicles per km, and with a
stop line it gives queue length in metres.

The **road itself and pedestrians need no zones**. The worker learns where vehicles actually drive
(`core/roadmap.py`, `RoadMap`): road cells are grid cells that several moving vehicles crossed.
Pavements, shop fronts and rows of parked vehicles never become road.

### 4.7 Line counting (with the real-crossing rule)
`core/counting.py` `LineCounter`. A count line has an "in" side (green arrow) and an "out" side.
- A crossing is triggered when the vehicle's ground point changes side.
- It is **only confirmed** when the vehicle travelled at least `min_cross_lengths` (0.8) of its
  own length across the line, from its furthest point before the line to its furthest point after.
- A vehicle parked or waiting on a line wobbles across it by a few pixels; that never counts, and
  never raises wrong-way.
- Each track counts at most once per line and direction.
- Counts are split by class and direction, and each crossing records its speed.

### 4.8 Events
`core/events.py`, `core/congestion.py`, `services/worker.py`.

| Event | Rule | Evidence |
|---|---|---|
| **Overspeed** | The vehicle's stored speed is above limit + tolerance (default 60 + 5 km/h), decided when its track ends | Photo of the vehicle at its fastest moment |
| **Wrong way** | A confirmed crossing of a line in its forbidden direction | Vehicle photo |
| **Stopped vehicle** | Below 3 km/h for 30 s, outside stop_allowed zones | Vehicle photo |
| **Congestion** (LOW / MEDIUM / HIGH) | See 4.9 | Full-frame photo + 10 s clip before the event |
| **Congestion cleared** | The jam ended, or was still going when the video ended or processing stopped | Duration, peak level, peak vehicles |
| **Pedestrian on road** | Automatic: a person standing in the learned road or walking along the traffic for 5 s. People crossing are not alerted, and each person alerts once | Photo |
| **Camera health** | Frozen image, or no frames | – |
| **Day / night** | State switch | – |
| **Stream down / back / gap**, **data loss** | Live source problems; rows that could not be stored | – |

### 4.9 Area congestion
`core/congestion.py`, evaluated once per second.
1. **Counted vehicles**: not people, not in a stop_allowed zone, and either moved at some point
   or standing on the learned road. Parked rows therefore never count.
2. **Slow**: below `congestion_speed_kmh` (default **10 km/h**). Without calibration, below 0.3
   body lengths per second.
3. **Clusters**: slow vehicles within 1.5 vehicle lengths of each other form one group. Its area
   is the padded outline (hull) of their boxes.
4. **Congested**: at least 5 slow vehicles, and at least 70 % of the counted vehicles in that area
   are slow.
5. **A jam** is the same area congested second after second. Breaks up to 3 s don't end it.
6. **Level by duration**: LOW from 3 s, MEDIUM from 15 s, HIGH from 60 s. There is one event per
   level reached and one "cleared" event at the end.
7. **Correct durations**:
   - A queue already standing when the video starts is dated from when its vehicles were first
     seen, not 2 s later.
   - A jam still going at the end is closed with its real length ("still jammed at the end").

All thresholds are editable in Setup → Speed & events. An older rule based on line congestion
index is still available (`congestion_lines_alert`, off by default).

**Camera motion**: if the drone's view moves more than 3 % of the frame
(`roadmap.CameraMotion`), everything learned in image positions is reset: road map, congestion
and history.

### 4.10 Traffic analytics (1-minute bins)
`core/analytics.py`. Per line and direction, every minute (`bin_s`):

| Metric | Meaning |
|---|---|
| Volume / flow | Vehicles per bin and per hour, by class |
| PCU, PCU/h | Passenger car units. The factors are placeholders until IRC values are supplied |
| Time-mean and space-mean speed, p85 | Speed statistics of crossing vehicles |
| Headway | Mean time gap between vehicles |
| v/c and **LOS A–F** | Volume / capacity, mapped to Level of Service bands (placeholders) |
| Congestion index | 1 − space-mean speed / free-flow speed |
| Zone occupancy, density (veh/km), queue (m) | Per zone |

TimescaleDB continuous aggregates build the 15-minute and hourly views.

### 4.11 Road density (directional road areas coloured by occupancy)
`core/roadsections.py`, `services/roadsections.py`, `web/src/overlay/sections.ts`. The road is
split into **one area per direction of traffic**. A normal road gets two, one per side; lanes are
not split. Each area is drawn as a **soft, see-through colour wash** that changes as the video
plays, with a vehicle-count badge per direction.

- **Learned from the overlay data** the worker already wrote, so nothing is detected again:
  - Moving vehicles mark the grid cells under their footprint (lower half of the box) with their
    heading.
  - Cells where one heading dominates grow into one area per direction. Each area holds headings
    within 50° of its mean, so the two sides of a road (180° apart) separate by themselves, and so
    do the turning flows of a junction.
  - A thick block of cells where traffic goes every way becomes a "junction centre" area.
  - Each area is cut into stretches of about 10 m along the flow, using a scale taken from car
    sizes, so a queue colours only its own end.
- **The colour comes from coverage AND speed, measured live**:
  - coverage = area covered by vehicle footprints inside the stretch ÷ the stretch's area, with
    footprints clipped exactly to the stretch and no spot counted above 100 %;
  - speed = mean km/h of the vehicles in the stretch.
  - Both are averaged over 2 s (or Instant or 5 s), then the same rule applies to every stretch:
    - **red (jammed)**: packed (≥ 20 % covered) **and** slow (below the camera's congestion
      "slow below" limit, 10 km/h by default);
    - **yellow (busy)**: packed but moving, or ≥ 8 % covered and slow;
    - **green (free)**: everything else.
  - Without calibrated speeds, coverage alone decides. The thresholds are `paths.bands` and
    `events.congestion_speed_kmh`.
  - The colour fades over about 0.5 s between computed colours.
- **Counts**: Total is the vehicles that drove at least one body length through the area in its
  direction, up to the current video time. Now is the vehicles in it at this moment. The class
  filter applies to both.
- **When it is built**: the worker rebuilds `overlay/sections.json` in a background thread every
  30 s of video, and once at the end. Runs processed earlier get it with the player's **Build road
  density** button, or with `./run.sh -m services.roadsections out/<cam>/overlay`.
- If the camera moves more than 3 %, a new epoch is learned for the new view.
- Config: `paths:` (enabled, slice_m 10, bands [0.08, 0.20], min_tracks 3, rebuild_s 30).
- The player and the server download use the same maths. A check on a real 4K frame gave
  identical occupancy and counts.

### 4.12 Heatmap, trails and paths (the DataFromSky-style view)
`core/heatgrid.py`, `core/heatscale.py`, `services/heatmap.py`, `web/src/overlay/heat.ts`. All
three use **one 3-colour scale**: green = free, yellow = medium, red = congested. There is never an
in-between hue.

| Colour by | Red | Yellow | Green |
|---|---|---|---|
| **Density** (share of time occupied; the only mode since the speed heatmap was removed) | 40 % and more | 15–40 % | under 15 % |

- **Heatmap**: the whole clip's trajectories painted on the road, shown at every second of the
  video.
  - **Grid:** 480 columns (8 px cells at 4K). Per cell it keeps:
    - vehicles that drove over it (at most one pass per vehicle);
    - the sum of their *local* speeds there;
    - the seconds during which at least one vehicle stood on it. Two vehicles at the same time
      count once, so this never exceeds the observed time.
  - **Drawing:**
    - the numerators and weights are blurred and upsampled separately, then divided, which gives
      soft, lane-shaped edges with no stair steps;
    - the colour is then picked from the three bands;
    - alpha comes from how many vehicles used the lane.
  - **Shape:** only where moving vehicles drove. Parking rows and footpaths stay clear.
  - It is built from the overlay data, like `sections.json`: every 30 s while processing and once
    at the end. Camera moves start a new map.
- **Trails**: the last 1 / 3 / 5 s of each vehicle (default 3 s), smoothed and drawn as curves.
  Each piece is coloured by the same mode: speed at that point, or the heatmap's density under it.
  Pedestrian trails are off by default.
- **Paths**: each traffic direction's faint flow line (centre line with an arrowhead) with its
  count badge on it (Total / Now / Both / Off).
- **Hexagon heatmap**: a 5 m honeycomb laid out on the ground from the drone telemetry
  (`core/hexgrid.py`), coloured by the same mode. Hexes appear only where at least 3 moving
  vehicles drove. It is shown **on the Flight map, not over the video**, so detections, zones,
  lines and counts stay readable. The video's Heatmap layer (smooth style) is off by default.
- **Flow arrows**: one smooth tapered arrow per main direction (at least 5 % of vehicles), with its
  count on it. Minor directions are hidden.
- **Present** switch (in the play bar; replaced "Demo view" and "Clean view" on 2026-11-27):
  adds the status bar (location, time, Free flowing / Slow / Congested, vehicles, average speed)
  to whichever view is shown and hides the info card. No coloured fills cover the video.
- **Legend**: three hexagon chips at the bottom left, with the real band edges, shown with the
  density heatmap.
- **Density view look (2026-11-27)**: a ~2.5 m honeycomb on the ground (`epochs[].cells` in
  `heat.json`; light cells faint, moderate / heavy solid; hover a cell for its numbers), or the
  smooth map (Layers → Heatmap look). Occupied time uses the lower half of each vehicle's box;
  parked vehicles are left out; a spot needs at least 2 vehicles; ID-switch jumps paint nothing.
- The browser and server downloads include all of this and use the same maths. The two
  heatmaps match pixel for pixel.
- Config: `heat:` (default_color_by, speed_bands_kmh, density_bands, occupancy_sample_s, cols).
  The band edges are written into `overlay/heat.json`.

### 4.12b Drawn lanes (path-based heatmap), separate from the density heatmap
`core/lanes.py`, `services/lanes.py`, `web/src/overlay/lanes.ts`, Setup → **Lanes** tab.

**Getting lanes (2026-11-27):**
- **✨ Detect lanes automatically** (recommended; `core/lanedetect.py`, `GET
  /api/cameras/{cam}/overlay/lane-suggestions`): the vehicles' trajectories (box bottom centre,
  smoothed, while moving) are clustered into movements, DataFromSky-style — direction-aware
  average-linkage clustering of the long tracks, so a straight movement and a turn sharing their
  approach stay apart. Each movement's centre line is the median of its members' paths; its width
  at every point is their lateral spread (15th–85th percentile) plus a vehicle width, so lanes
  narrow with perspective. Near-duplicates and pieces of longer movements are dropped; every track
  (also broken ones) is counted on the movement it follows. Under a second per video, no AI
  re-run. The lanes come with a colour, an arrow name ("↗ Lane 1"); the user removes the ones not
  needed (✕), renames, and saves.
- **Move / resize / reshape** (Setup → Lanes, click a lane), like a drawing tool:
  - drag the lane to **move** it;
  - a dashed **resize box**: corner / side handles make it **bigger or smaller** (length and width),
    the top handle **rotates** it (Konva Transformer; the transform is baked into the points);
  - white **dots** along the centre **bend** it (nearby points follow smoothly); the two **end dots
    stretch** it longer or shorter;
  - two **◆ grips** on the edges set the **width** (the whole lane scales, keeping its taper); the
    side panel has the same width as − / slider / + in metres.
- **Width**: − / slider / + in metres (2–14 m, 0.25 m steps; px per metre from the drone geometry,
  else from a 3.5 m default lane). Changing it scales each edge point towards / away from the centre,
  so detected lanes keep their taper.
- **✏ Draw a lane**: one brush stroke along the middle of the lane in the direction of travel;
  the circle under the pointer shows the width (3.5 m by default, slider to change). The stroke is
  smoothed and the edges are built ±width/2. ("Two edges" drawing was removed; old two-edge lanes
  still load and can be adjusted.)
- Curves, **U-turns** and **roundabout** arcs work.
- Lanes **may overlap** (merges, diversions). A vehicle in an overlap goes to the lane whose
  direction matches its heading best.
- Vehicles driving against a lane's direction are not counted in it.
- Each lane gets a **unique colour** (changeable), a name, and a "Reverse" button.
- **Look (player, downloads, Setup)**: a soft translucent ribbon in the lane's colour, a glowing
  centre line with flow dashes moving the way traffic goes and one arrowhead, and a solid label in
  the lane's colour with a green / yellow / red dot (how busy the lane is right now), its name and
  vehicles so far. Labels are placed along the lane where they don't cover each other. "Colour
  lanes by busyness" (Layers menu) fills the ribbons green / yellow / red instead.

**Measuring:**
- Saving in Setup measures the lanes on the already-processed video within seconds, with no AI
  re-run. New runs measure them at the end.
- The result is written to `overlay/lanes.json`. For each lane:
  - vehicles and their types;
  - mean speed;
  - **density** (share of the lane covered by vehicles; light < 8 %, moderate < 20 %, heavy above);
  - time spent in each density band;
  - time to cross;
  - a once-a-second series;
  - **lane-to-lane movements** (merges, diversions, U-turns).

**Where it shows:**
- **Player:** the **Lanes** layer shows each lane in its own colour, with direction chevrons and
  "Name · N vehicles". **Lane density** fills the lanes green / yellow / red by their density
  right now. Hovering a lane shows its numbers. Downloads include it too.
- **Analytics → "Lanes (drawn paths)":**
  - a per-lane table;
  - vehicles per lane by type;
  - time light / moderate / heavy;
  - lane density over time;
  - vehicles in each lane over time;
  - a Sankey chart of movements between lanes.

**The density heatmap** (4.12) stays a separate, automatic feature, with its own Analytics
section "Density heatmap": the frame with the honeycomb, the share of road light / moderate / heavy,
the occupancy distribution and the busiest spots.

**Heatmaps are density only.** The speed-coloured heatmap was removed: video heatmap, trails, map
hexagons and Flight map status all use road density (share of time occupied). Speed labels and
speed analytics are unchanged.

### 4.13 Flight map (GPS)
`core/geo.py`, `services/flightmap.py`, `web/src/components/FlightMap.tsx`,
`web/src/pages/Flights.tsx`. It uses the DJI telemetry in the MP4 (switch on **Video subtitles**
in DJI Pilot). Each run gets `overlay/flight.json`, built at the end of processing or by **Build
heatmap and paths** for older runs. It holds:
- the drone's route (one point per second, with height and heading);
- the ground area in view each second;
- events placed on the map:
  - congestion: one pin per jam, with its outline, level, vehicles and duration;
  - stopped vehicle, wrong way, overspeed and pedestrian on road: where that vehicle was;
- the hexagon heatmap in latitude / longitude.

Where it shows up:
- **Run page → Map:** an OpenStreetMap under the player. The drone marker and the yellow "area in
  view" follow the video. Clicking a pin shows its photo, **Play from here** and **Google Maps**.
  Layers: route, area in view, density hexagons, congestion, incidents,
  pedestrians (off by default).
- **Flight map page (navigation):** every video with GPS on one map, with filters by day, a
  flight list and congestion hotspots sorted by level. Clicking one opens the video at that
  moment.

Map tiles come from `MAP_TILE_URL` (OpenStreetMap by default; MapTiler or self-hosted can be set
in `.env`). An optional satellite layer comes from `MAP_SATELLITE_URL`. Accuracy is the drone's
GPS (about 1–3 m) plus the flat-ground assumption.

### 4.14 Outputs
`services/sink.py`, `services/overlay.py`. The worker never waits on its outputs.
- **CSV** (`--sink csv`): `out/<cam>/crossings.csv`, `vehicles.csv`, `flow_1m.csv`, `line_1m.csv`,
  `zone_1m.csv`, `events.csv`, `summary.json`.
- **DB** (`--sink db`, used by the dashboard): TimescaleDB tables `cameras`, `crossings`,
  `vehicles`, `flow_1m`, `line_1m`, `zone_1m`, `events`, written in background batches. If the DB
  is down, rows go to a capped fallback file and are replayed later. Any loss raises a `data_loss`
  event. Redis `live:<cam>` receives a 2 Hz live state containing numbers only.
- **Overlay data** for the browser, in `out/<cam>/overlay/`:
  - `index.json`: fps, size, classes, lines, zones, speed note.
  - Gzip chunks of 10 s: per frame `[track id, class, x1, y1, x2, y2, km/h×10, flags]`.
  - `timeline.json`: crossings, events and vehicles with video time. About 400 KB per minute.
  - `sections.json`: the road density areas, stretches, flow lines, label grid and per-direction
    members (about 30–40 KB).
  - `heat.json` + `heat_e<N>.bin.gz`: the heatmap header (grid, epochs, colour scale) and per epoch
    passes / speed sum / occupied time / speed count (about 200 KB per minute of 4K video).
- **Evidence**: vehicle photos and congestion photos and clips in `media/snapshots/<cam>/`.
- **Downloads**: annotated MP4s made on the server, in `out/<cam>/exports/`.

---

## 5. The dashboard (what a user sees)

Start with `./start.sh` and open `http://<host>:8610`. Enter the `API_KEY` from `.env` once.

| Page | Features |
|---|---|
| **Videos** | Upload by drag and drop, or pick a file already on the server. Status, progress and ETA per video. **Add a live stream**: pull (paste URL, **Test connection**) or push (get RTMP/RTSP/SRT/WHIP publish addresses with a private key, rotatable). |
| **Setup**, tab "Lines, zones, calibration" | Draw **count lines** (Flip swaps the in side; set a forbidden direction for wrong-way). Draw **zones** and tick what they are used for (arm, stop_allowed). Choose the **speed calibration** mode, use **Measure distance**, set **height from a known distance**, check the **bird's-eye view**. Choose the processing segment with the frame slider. |
| **Setup**, tab "Settings" | General; detection and tracking (confidences, track memory); **speed and events** (speed limit, tolerance, stopped rules, congestion levels, slow-below km/h, minimum vehicles and share, clip length, pedestrian alerts); day/night; traffic analytics (PCU, LOS, free-flow speed). |
| **Run** | Start or stop processing. The **player** plays the original video with the overlay drawn by the browser. Results appear 10 s at a time while the job runs. Details are in the table below. |
| **Analytics** | Tabs (2026-11-27): **Overview** (4 headline numbers, "What this video shows" — plain-language findings with links to their tab, vehicles by type, volume over time), **Flow & lanes**, **Density**, **Speed**, **Lines & zones**, **Vehicles & export**. Contents: headline numbers: vehicles, average and 85th-percentile speed, peak flow and PCU/h, open events. Also volume over time by class; vehicles by class; speed histogram with p85 and limit; the line metrics table (flow, PCU/h, space-mean speed, headway, v/c, LOS, congestion index); zone occupancy, density and queue; the turning-movement matrix; the vehicle list; CSV export. |
| **Events** | All events with photos. Congestion shows level, vehicles stuck and "jammed X s so far"; cleared events show "lasted X s" or "still jammed at the end"; congestion also has a ▶ 10 s clip. Filter by type and level, and acknowledge events. |

**Player features on the Run page:**
- **Three views** under the video (2026-11-27): **Traffic** (boxes, labels, speeds, trails, count
  lines, zones, congestion, info card), **Flow** (trails + your lanes filled by busyness, or the
  automatic flow arrows with counts when there are no lanes) and **Density** (the whole-video
  density heatmap with its legend). A line under the views says what the view shows, with the
  colour key.
- The play bar has **Present** (status bar for presentations) and **⚙ Layers**: one menu with every
  single layer (On the video / Road analytics), the vehicle-type filter, and the options of the
  layers that are on (trail length, arrow counts, heatmap strength, live density averaging).
  Changing a layer there makes the view "Custom".
- **Road density** (see 4.11):
  - a soft green/yellow/red wash per direction of traffic, with a count badge and an arrow showing
    the direction;
  - controls: the count shown (Total / Now / Both / Off), the averaging window (Instant / 2 s /
    5 s) and the opacity;
  - a legend;
  - hover an area for its direction, totals by class, vehicles now, and "jammed · 23 % of the
    road covered · 4 km/h";
  - click an area to highlight it and dim the others.
- Each vehicle is labelled `car #12 · 34 km/h`, so the ID and speed show together. Boxes turn red
  over the speed limit.
- Count lines show live in/out badges. Active jams are drawn as coloured areas with their level,
  vehicle count and seconds, plus a jam list you can jump to.
- Filters by class and "over limit only".
- Click a vehicle to open its card: speed curve and crossings.
- Event markers on the seek bar; frame stepping with `,` and `.`; 5 s jumps with ← and →; play at
  0.25×–4×; full screen.
- **Download N×**: an annotated MP4 at the chosen speed, with the layers you have on.
  - In Chrome, Edge, Safari or Firefox on https or localhost, it is built **in the browser**
    (WebCodecs).
  - On a plain `http://<lan-ip>` page, the **server** renders it instead (`services/render.py`), from
    the stored overlay with no AI re-run. Progress is shown and the job can be cancelled.

**Overlay accuracy**: the canvas is synced with `requestVideoFrameCallback` (frame =
round(time × fps)). A frame-numbered test stream matched 133 of 133 frames.

---

## 6. Live streams

- **Pull**: `rtsp://`, `rtsps://`, `rtmp://`, `rtmps://`, `http(s)…/x.flv`, `…/index.m3u8`, `srt://`,
  `udp://`. The password is stored encrypted and never shown again.
- **Push**: DJI Pilot / Fly "Custom RTMP", OBS, encoders or browsers (WHIP) publish to our MediaMTX
  on ports 11935/18554/18890/18889. A wrong key is refused, and only one publisher per camera is
  allowed.
- **Ingest** (`services/ingest.py`): one supervised FFmpeg per camera writes 2 s HLS segments to
  `media/live/<cam>/<session>/run_NNN/`.
  - DJI feeds are normalised by default (re-encoded at a fixed fps, with SEI data stripped).
  - It reconnects automatically with backoff, and has a stall watchdog and a disk guard.
- The **AI worker reads the same segments**, so overlay boxes match the recording frame for frame.
  The player is about 4–8 s behind real time. It pauses at the newest analysed frame instead of
  showing video without boxes.
- Each Start…Stop is a **recording session** that can be replayed later.
- Workers that crash or hang (no heartbeat for 60 s) are restarted with backoff, at most 5 times
  in 10 minutes. Cameras marked `autostart` come back after an API restart.
- Speed on streams: no telemetry arrives over a stream, so use manual calibration or the car-size
  scale.

---

## 7. Configuration

One YAML (or DB record) per camera, validated by `core/config.py`. Only `id`, `source.uri` and
`model.weights` are required; every other block is optional. Without calibration, speed is
automatic or off; without zones there is no occupancy or OD.

```yaml
id: my_cam
name: Main junction
source: {type: file, uri: samples/clip.mp4, start_s: 0, end_s: null}
model: {weights: weights/yolo26x_traffic.pt, imgsz: 960, conf_default: 0.30}
lines:
  - {id: north, points: [[100, 400], [600, 420]], forbidden_direction: out, min_cross_lengths: 0.8}
zones:
  - {id: signal_q, polygon: [[...], [...], [...]], kinds: [stop_allowed]}
speed: {auto: true, limit_kmh: 60, tolerance_kmh: 5, height_source: auto}
events: {congestion_speed_kmh: 10, congestion_low_s: 3, congestion_medium_s: 15, congestion_high_s: 60}
analytics: {bin_s: 60, free_flow_kmh: 50}
```

The dashboard's Setup page edits all of this. Important `.env` settings:

| Setting | Purpose |
|---|---|
| `API_KEY` | Dashboard and API login |
| `DATABASE_URL` / `DB_PASSWORD` | TimescaleDB connection |
| `MAX_PARALLEL_JOBS` | Videos processed at once (default 1) |
| `STREAM_SECRET_KEY` | Encryption of stream URLs and keys |
| `RETENTION_*`, `DISK_*_PCT` | Optional data retention and disk guard |

---

## 8. Security and robustness

- API calls need the API key. Video, image and WebSocket URLs use a signed, read-only **media
  token** (valid 8 h) instead of the key. `start.sh` refuses to run without a key on a
  network-reachable address.
- Stream credentials are encrypted at rest (`services/secretbox.py`). Only masked URLs appear in
  configs, API responses and logs.
- Each video runs in its own worker process: a crash fails only that run. Logs are size-capped
  and rotated, and hung workers are killed by heartbeat.
- Disk guard: warning at 85 %; new runs are refused at 95 %.
- `/health` and `/metrics` (Prometheus) are available, with an optional Prometheus + Grafana
  profile.

---

## 9. Quality: tests and accuracy checks

- `./run.sh -m pytest -q` runs **229 tests** (unit and integration, about 2 minutes). They cover
  counting and the real-crossing rule, speed and telemetry, congestion levels and durations,
  pedestrian alerts, road density (areas per direction, coverage + speed colour), evidence clips,
  server render, live segments and the API.
- Accuracy tools in `eval/`:
  - Count error against a manual count (target ≤ 3 %).
  - Tracking MOTA/IDF1 (target IDF1 ≥ 0.75).
  - Speed MAPE against GPS-logged drives (target < 5 %).
  - `eval.run_all`: a regression report over reference clips.
- Measured speed: 85.6 FPS on a full 1080p DJI clip (RTX 5090, AI only).

---

## 10. Typical workflow

1. **Videos**: upload the drone video, or add a live stream.
2. **Setup**: draw count lines (and forbidden directions for wrong-way) and any arm or
   stop_allowed zones. Leave speed on Automatic for DJI footage. Check the speed note and the
   bird's-eye view, adjust thresholds, then **Save & process**.
3. **Run**: watch results appear and check vehicles and events in the player. Download an
   annotated MP4.
4. **Analytics / Events**: read the counts, speeds, LOS and OD matrix; review and acknowledge
   alerts; export CSV.

---

## 11. Known limits

- **Flat ground is assumed** for speed. Flyovers and slopes need a reference distance.
- Absolute speed accuracy has not yet been validated against a GPS-logged test drive.
- The vehicle-size height check needs at least 20 clearly visible vehicles, and works only on
  video files.
- PCU factors, LOS bands and capacities are placeholders until real IRC values are supplied.
- Motorcycle riders are labelled `person` by the model and removed by overlap. Unusual cases can
  slip through.
- Live: no annotated download of a live recording yet, no automatic retention of recordings, and
  no multi-camera GPU batching or lag-based frame skipping.
- Road density areas live in image pixels, so they hold only while the camera is still. A moving
  drone starts a new epoch, which is learned again.
- Road density needs moving traffic to find the road: a side that had no moving vehicles during
  the clip gets no area. Areas fewer than 5 vehicles used are not shown.
- The density thresholds (8 % / 20 % covered, plus the slow limit) are starting values, to be
  tuned on more clips.
- Heatmap: short clips give thin maps (lanes used by only 1–2 vehicles look faint). A camera move
  starts a new map. The heatmap is not filtered by class. Its bands (10 / 30 km/h, 15 / 40 %) are
  placeholders.
- File runs do not survive an API restart (they are marked "Interrupted"; press Process again).
- The Docker app image is untested. The tested way to run the system is natively, with
  `./start.sh`.
