# Plan: moving drone videos (DJI Matrice 4T): congestion, vehicle counts and geo-tagged congestion photos

*Written 2026-11-26. Status: planned, not built. It is implemented phase by phase on request. It builds on `docs/PROJECT_OVERVIEW.md`.*

> **Progress 2026-11-26:**
> - The **Flight map** is built (§7, first part): the per-video map under the player, the Flight
>   map overview page, and route / area in view / pins / hexagons from the DJI GPS
>   (`services/flightmap.py`, `core/geo.py`).
> - Phases 0–4 (moving-drone congestion and counting in ground coordinates) are not started.
> - All test videos so far are hovers (the drone moved ≤ 13 m). A real moving flight is needed
>   for Phase 0.

## Context
Everything built so far assumes a still camera:
- Count lines, zones, the learned road, congestion areas, heatmap and paths all live in **image
  pixels**.
- When the drone moves more than 3 % of the frame (`core/roadmap.py` `CameraMotion`), the worker
  resets what it learned (`Pipeline._view_reset`, `services/worker.py`).

So on a moving flight, counts and congestion restart again and again, and lines and zones drift
off the road.

The user wants moving-drone support for congestion and vehicle counting, plus new features: above
all, **detect congestion and take a photo of it**. They fly a **DJI Matrice 4T**, and an online
map (OpenStreetMap) is allowed in the dashboard.

## 1. Short answer: yes
Every DJI 4T video carries per-frame telemetry: GPS, altitude, gimbal pitch/yaw and focal length.
`core/telemetry.py` (`TelemetryTransformer.to_world`) already ray-casts any pixel onto the ground in
**east/north metres in one fixed frame**, frame by frame. That is why **speed already works while
the drone moves**.

The fix is to run the analytics in that **ground frame** instead of in pixels, and to project the
results back into each frame for drawing:
- vehicle positions;
- count lines and zones;
- congestion clusters;
- the heatmap.

Hover segments of a flight keep the static pipeline that works today.

## 2. What breaks today on a moving drone

| Feature | Today | Why it breaks when the drone moves |
|---|---|---|
| Tracking (`core/tracker.py`, ByteTrack) | IoU on image boxes | A pan shifts every box, so IDs switch, which causes double counts |
| Line counting (`core/counting.py` `LineCounter`) | Lines in pixels | The line slides over the road, so false or missed crossings |
| Zones / stop_allowed | Polygons in pixels | Zones drift off their place |
| Road map, congestion (`core/roadmap.py`, `core/congestion.py`) | Pixel grid, pixel gaps | Reset at every >3 % move, so a jam never builds up |
| Congestion levels | By duration (3 / 15 / 60 s) | The drone passes a queue in seconds, so it never reaches a level |
| Heatmap / paths (`core/heatgrid.py`, `core/roadsections.py`) | Pixel grid per epoch | Each move starts a new, near-empty map |
| Speed (`core/speed.py` + telemetry) | Ground metres | **Already works** |
| Evidence photo (`services/evidence.py`) | Full frame at the event | Works, but has no location, and the jam may be half out of view |

## 3. Core design: a ground frame for everything

### 3.1 Flight-phase segmentation (quick win; runs first)
- **New `core/flightphase.py`.** It splits a flight into **hover**, **pan** and **transit**
  segments.
  - **Telemetry signals:** drone ground speed from GPS, yaw rate, gimbal changes.
  - **Image signal:** the visual shift already measured by `CameraMotion`.
- **Hover segments** (for example the drone parks over a junction) run the existing static
  pipeline unchanged. Each one is a sub-session named by its GPS location (reverse geocode
  optional). This covers "junction hopping" flights at once.
- **Pan and transit segments** use the ground pipeline below.

### 3.2 Georeferencing every frame (new `core/egomotion.py`)
- **From telemetry:** a per-frame **image ↔ ground homography** (flat ground), built from
  `TelemetryTransformer`. It adds the missing inverse projection `to_image(ground_pts)`, needed to
  draw ground-defined things.
- **Visual refinement:**
  - frame-to-frame homography from background features (ORB / optical flow at 960 px, as
    `CameraMotion` does; vehicle boxes masked out; RANSAC);
  - a small filter fuses it with the telemetry pose;
  - this removes GPS and yaw jitter, which can be 1–3 m and about 1°.
- **Target:** ≤ 1 m relative error within a segment, ≤ 3 m absolute (GPS).
- **Output per frame:** `H_img→ground` and `H_ground→img`, plus lat/lon of any ground point.

### 3.3 Motion-compensated tracking (in `core/tracker.py`)
- **Camera-motion compensation:** before association, the previous tracks' predicted boxes are
  warped by the frame-to-frame homography (the GMC idea of BoT-SORT, our own implementation, no
  AGPL). IDs then survive pans.
- **Re-association when a vehicle leaves and re-enters the view:** a lost track is matched again by
  ground position, ground velocity and class within a few seconds. An appearance embedding is an
  optional later step.

### 3.4 Ground-frame analytics (existing logic, metres instead of pixels)
- **Track history and road map:**
  - `TrackHistory` and `RoadMap` (`core/roadmap.py`) get a ground-grid variant, using 1 m cells in
    ENU metres;
  - the "road" learned from traffic and the main traffic direction then persist while the drone
    moves;
  - `CameraMotion` no longer resets them when georeferencing is available.
- **Congestion** (`core/congestion.py`): clusters in metres, with gaps of 1.5 × vehicle length,
  slow = **ground** speed < `congestion_speed_kmh`. Jam identity is kept by ground position, so
  the same queue seen from different places is one jam.

## 4. Congestion on a moving drone

**Instant levels (moving segments).** The drone passes a queue in a few seconds, so levels come
from **queue length and speed** instead of duration. All values are placeholders, set in the
camera config:

| Level | Rule |
|---|---|
| LOW | slow queue ≥ 50 m |
| MEDIUM | ≥ 100 m, or ≥ 50 m mostly stopped (< 3 km/h) |
| HIGH | ≥ 200 m mostly stopped |

Hover segments keep today's duration levels.

**Queue length:**
- measured along the learned road direction, in metres;
- marked **"extends beyond the view"** when the queue touches the frame edge on the side the drone
  has not seen yet;
- the length grows as the drone flies along the queue.

**False-alarm guards:**
- confirmed only when seen in ≥ 2 s of frames;
- geo `stop_allowed` zones (signals, parking) are excluded; signal stop lines are learned from
  hover data where available;
- parked rows are excluded (ground speed is 0 for the whole observation and they sit off the
  learned road).

## 5. "Click a photo" of congestion: geo-tagged evidence
- **Best shot:**
  - while a jam is in view, each frame is scored on: the share of the jam inside the frame, how
    centred it is, sharpness (Laplacian variance) and not being cut by the edge;
  - the best frame is kept;
  - the photo is written when the jam leaves the view, or after 10 s.
  - Frames are re-read from the file, the same way `services/evidence.py` does today.
- **Photo contents:**
  - the full annotated frame with the jam outline;
  - a zoomed crop of the jam;
  - the plain original frame;
  - a header with: level, queue length (m), vehicles, mean speed, time, the jam's GPS lat/lon and
    start/end points, and drone height.
- **Event payload:**
  - `lat`, `lon` and the polygon in lat/lon;
  - a Google Maps link;
  - a clip of the pass (reusing the evidence clip code);
  - one event per jam per flight, updated if a better photo comes later.
- **Matrice 4T extras** (Phase 6, optional):
  - the zoom camera for detail shots, when the recording uses it;
  - the laser rangefinder distance, when present in the telemetry, to check the height above the
    road.

## 6. Vehicle counts on a moving drone
- **Geo count lines and zones:**
  - drawn once on a reference frame, or on the map;
  - stored as **lat/lon**;
  - projected into every frame;
  - crossings tested in ground metres, using the existing real-crossing rule with a length in
    metres.
  - Valid while the line is in view, and the report says for how long it was observed.
- **Unique vehicles per road segment and direction** for corridor flights: deduplicated by ground
  track; direction from the ground heading against the learned road direction.
- **Density and space-mean speed per road segment** (veh/km, km/h) come from what is visible in
  each frame, so they work on any moving flight. LOS per segment.
- **Flow (veh/h):** only from hover segments, or from repeated passes (moving-observer method),
  and labelled as such. A single moving pass cannot measure flow honestly.

## 7. Display and dashboard
- **Ground-anchored overlays:**
  - count lines, zones, jam outlines, the heatmap and paths are stored on the ground and
    projected into each frame, so they **stick to the road** while the camera moves;
  - the heatmap gets a ground-grid version (1 m cells), so a whole flight builds one map.
- **New "Flight map" page** (Leaflet + OpenStreetMap):
  - the flight route from the telemetry;
  - road segments along the route coloured by speed or density (same 3-colour scale);
  - congestion pins (click to open the photo, clip and details);
  - a marker synced with the video player;
  - a hotspot list.
- **Flight report** (HTML/PDF): a route map, a segment table (speed, density, LOS), congestion
  hotspots with their photos, and counts.

## 8. Feature suggestions for moving-drone flights (ranked by value ÷ effort)

| # | Feature | Value | Effort |
|---|---|---|---|
| 1 | **Congestion hotspots with geo-tagged photo** (§4–5) | Core ask: where are the jams, with proof | M |
| 2 | **Auto hover-segment analysis**: junction hopping gives full static analytics per junction, named by place (§3.1) | Reuses everything that already works | S |
| 3 | **Corridor speed / congestion profile + Flight map + report** (§6–7) | A survey deliverable for authorities | M |
| 4 | **Queue length at signals in metres** (hover and pass-by) | Signal timing studies | S–M |
| 5 | **Stopped / broken-down vehicle and incident alert** along the corridor (stationary on the learned road, not at a signal) with a geo photo | Safety, quick response | S once the ground frame exists |
| 6 | **Roadside / illegal parking survey** (stationary vehicles in no-parking geo zones; parking occupancy per km) | Enforcement and planning | S–M |
| 7 | **Wrong-way in ground coordinates** (heading against the learned road direction, no lines needed) | Safety | S |
| 8 | **Flight mosaic (stitched overview image)** with heatmap and pins | One picture of the whole flight | M |
| 9 | **Repeat-flight comparison**: the same route on different days gives persistent hotspots and trends | Monitoring over time | M |
| 10 | **Night flights with the 4T thermal camera** (needs a thermal-tuned detector) | 24 h coverage | L (data + model) |
| 11 | **Live moving-drone alerts**: no telemetry arrives over RTMP, so visual ego-motion only, with scale from vehicle sizes; geotag only if telemetry is supplied separately (for example DJI FlightHub / MSDK) | Real-time patrol | M–L |

## 9. Phases (each with a short report, before/after frames and test results)

| Phase | Builds | Done when | Estimate |
|---|---|---|---|
| **0. Data and measurement** | Pick 3–5 moving 4T clips (corridor, pan, junction hopping). Report on telemetry quality (GPS jitter, yaw drift, SRT fields incl. LRF). Ground truth: manual counts, jam locations and lengths, 4–5 known distances. | A test set plus a baseline of today's errors on it | 2–3 days |
| **1. Flight phases + per-hover analysis** | `core/flightphase.py`; worker runs hover segments as static sub-sessions; Run page shows the segments | A junction-hopping flight gives correct counts and congestion per hover | 3–4 days |
| **2. Ground frame + tracking** | `core/egomotion.py` (telemetry + visual fusion, `to_image`), motion-compensated ByteTrack, ground `TrackHistory` / `RoadMap`, no reset on moves when georeferenced | Ground position error ≤ 1 m relative; ID switches during pans ≤ ½ of today's | 6–8 days |
| **3. Moving congestion + geo photo** | Ground-frame `AreaCongestion`, length-based levels, queue length, best-shot photo with lat/lon, event map link | ≥ 80 % of labelled jams found, ≤ 1 false alarm per 5 min of flight, every photo shows the jam whole and sharp | 5–7 days |
| **4. Moving counts** | Geo lines and zones (lat/lon), unique counts per segment and direction, density / SMS / LOS per segment | Counts within 10 % of manual on the corridor clips (stretch: 5 %) | 4–6 days |
| **5. Flight map, report, ground overlays** | Leaflet page, overlays and heatmap stuck to the road, mosaic, HTML/PDF report | The user can find each hotspot on the map and open its photo | 5–7 days |
| **6. Extras** | Incidents, parking survey, ground wrong-way, 4T zoom/LRF use, live visual-only mode | Per feature | Later, by priority |

## 10. Files (main)
- **New:**
  - `core/flightphase.py`, `core/egomotion.py`, a ground variant in `core/roadmap.py`;
  - geo helpers in `core/telemetry.py` (`to_image`, lat/lon);
  - `services/flightreport.py`;
  - `web/src/pages/FlightMap.tsx` (Leaflet, from the CDN or npm);
  - tests `tests/test_egomotion.py`, `tests/test_flightphase.py`, `tests/test_moving_congestion.py`.
- **Changed:**
  - `core/tracker.py` (motion compensation);
  - `core/congestion.py` (ground mode, length levels);
  - `core/counting.py` (geo lines);
  - `services/worker.py` (phases, no reset when georeferenced);
  - `services/evidence.py` (best shot, geotag);
  - `core/config.py` (`moving:` block for the levels and the confirm time);
  - `api/main.py` (flight / route endpoints);
  - the overlay format (a per-frame `H_ground→img` in the chunks, or a separate `ego.json`).
- **Unchanged:** the static pipeline, which stays exactly as it is for hover clips.

## 11. Accuracy, risks and limits
- **GPS** ±1–3 m and **yaw** about 1°. At 100 m height and an oblique view, 1° is about 2–3 m far
  from the drone. Visual refinement fixes the relative error, not the absolute error.
- **Flat ground is assumed**, so flyovers and slopes misplace vehicles. Avoid steep oblique views
  for counting.
- **Fast flight** (more than about 10 m/s) gives motion blur and fewer detections. Recommend about
  5–8 m/s and a gimbal pitch of 45–90° for surveys.
- **Each vehicle is seen briefly**, so per-vehicle speeds are less precise than from a hover.
  Congestion still works because it uses many vehicles.
- **Vehicles outside the view are never counted.** Corridor counts are "seen during the pass", not
  traffic volume.
- **Live streams carry no telemetry,** so live moving mode has no geotag unless telemetry is
  supplied separately.
- **Compute:** registration (ORB at 960 px) is about 3–6 ms per frame on the CPU, so the AI speed
  is unaffected.

## 12. Decisions for later (ask the user at each phase)
- The congestion length thresholds (50 / 100 / 200 m) and the confirm time (2 s).
- Whether counts from a single pass should be shown as "seen" only, or also turned into flow
  using repeated passes.
- PDF report branding and format.
- Whether to train a thermal model (needs labelled 4T thermal footage).

## 13. Resources, load and cost estimate (moving-drone features + maps)

### 13.1 Baseline measured on this box today (2026-11-26)
- **Hardware:**
  - GPU: RTX 5090, 32 GB. About 14 GB is already used by other services (vLLM, TTS and other drone
    apps), and GPU utilisation is often 100 % from them.
  - CPU: 16 cores. RAM: 60 GB (about 31 GB available).
- **Worker** on a 4K DJI clip (DJI_20261124142408, 3840×2160):
  - **46.7 FPS end to end**;
  - per frame (p50): detect 6.6 ms, track 1.3 ms, analytics 4.8 ms;
  - 1080p clips: 85.6 FPS.
- **VRAM per AI worker** (YOLO26x FP16, imgsz 960): about **1.0–1.5 GB**, judging by the similar
  drone processes on this GPU (1.0–1.4 GB each).
- **API** (FastAPI): about 1.4 GB RSS.
- **Data sizes:**
  - 4K source video at 43 Mbit/s is about **320 MB per minute**;
  - overlay data is about 0.7 MB per minute (busy 4K junction);
  - heatmap + paths + timeline are about 0.5 MB per clip;
  - a server-made 4K download at 1× is 301 MB for 54 s.

### 13.2 Added load per frame while processing (4K, Phases 0–5)

| Component | CPU per frame | RAM | VRAM |
|---|---|---|---|
| Flight-phase segmentation | < 0.1 ms | negligible | 0 |
| Ego-motion (ORB/optical flow at 960 px + RANSAC, fused with telemetry) | 3–6 ms (in its own thread: about +1 core, little added latency) | +20–50 MB | 0 |
| Ground projection both ways (telemetry homography) | < 0.5 ms | negligible | 0 |
| Motion-compensated tracking (warp predictions) | < 0.3 ms | negligible | 0 |
| Ground road map / congestion (1 m grid) | +0.5–1 ms | +10–50 MB (5 km × 100 m corridor ≈ 0.5 M cells) | 0 |
| Best-shot scoring (only while a jam is in view) | 1–2 ms | about 2–5 MB (best candidate kept as JPEG) | 0 |
| Geo-tagged photos (3 images per event: annotated 4K, crop, original) | about 40–60 ms per image, in a background thread | short peaks | 0 |

**Expected worker speed:**
- **4K:** 46.7 to about **40–44 FPS** (−5 to −15 %);
- **1080p:** 85 to about **75 FPS**;
- still faster than real time (30 fps).

**Per worker:**
- **RAM:** +100–200 MB on top of today's (an estimated 2–3 GB, mostly torch and the model).
- **VRAM:** **+0 GB for Phases 0–5**, because no new model is added.
- **Parallel jobs:** still limited by CPU decoding (about 3 cores per 4K job), so about 4 parallel
  4K jobs on 16 cores, as today.

**Optional extras (Phase 6) that do use the GPU:**
- appearance re-identification model (small OSNet/ResNet-18): +0.3–0.6 GB VRAM, +1–3 ms per
  frame;
- **4T thermal detector** (second YOLO): +1.2–1.5 GB VRAM while analysing thermal video. It also
  needs labelled thermal training data.

### 13.3 After each flight (background, CPU)

| Job | Time per 10-min 4K flight | Peak RAM |
|---|---|---|
| Ground heatmap + paths (like today's builders) | 2–5 s | < 300 MB |
| Flight mosaic (keyframe every 1 s, downscaled, stitched) | 1–3 min | 0.5–1.5 GB |
| Flight report HTML | < 1 s | negligible |
| Flight report PDF | 0 on the server with the browser's "Print to PDF"; 2–5 s with WeasyPrint (+about 50 MB of Python packages) | < 200 MB |
| Server-made download (heatmap warped to every frame) | +5–8 min CPU per 10-min 4K video (`cv2.warpPerspective` about 15–25 ms per frame) | as today |

### 13.4 Storage per 10 minutes of 4K flight
- **Source video:** about **3.2 GB**. This is the dominant cost, and DJI records it anyway.
- **Analysis outputs:**
  - overlay data: 5–7 MB;
  - per-frame ground transform (`ego.json`): 0.5–1 MB;
  - ground heatmap and paths: 2–5 MB;
  - **congestion evidence: about 10 MB per event** (3 photos about 5 MB + 10 s clip about 5 MB),
    so 10 events ≈ 100 MB;
  - mosaic tiles: 30–150 MB (0.3 to 0.1 m/px);
  - report: 5–15 MB.
- **Total analysis output:** about **5–10 % of the source video size**.
- **Database:** event rows plus the flight route as GeoJSON (50–200 KB per flight). This is
  negligible, and PostGIS is not needed.
- **Rule of thumb:** 1 TB of disk holds about **50 hours of 4K flight** including outputs.

### 13.5 Backend (API) cost
- **New endpoints:**
  - flight route / segments / pins as GeoJSON: about 20–60 KB gzipped per flight;
  - mosaic tiles served as static files, like overlay chunks.
- **API load:** +< 50 MB RAM, negligible CPU per request.
- **Place names for hover segments (optional):** the public Nominatim reverse geocoder allows at
  most 1 request per second, which is fine for a few per flight; results are cached. Alternatively,
  show lat/lon only.
- **No new server software is needed** (no tile server, no PostGIS) unless tiles are self-hosted
  (§13.7).

### 13.6 Frontend (viewer's browser) cost
- **Map library:** **Leaflet 1.9**, about 42 KB gzipped JS + 4 KB CSS. That adds about 3 % to the
  current bundle (1.3 MB app + 0.4 MB hls.js).
- **Flight map page:** about 50–100 MB of browser RAM.
  - Each map view downloads about 20–40 tiles, roughly **0.5–1.5 MB**.
  - Satellite tiles are about 2× heavier.
- **Ground-anchored overlays on the video:**
  - lines and jam outlines: < 0.5 ms per frame;
  - ground heatmap: needs a perspective warp each frame, done as a WebGL textured quad (no new
    library). That is 0.2–1 ms of GPU time and 16–64 MB of GPU memory, and works on integrated
    graphics.
- **Browser-made download:** about +5 % time for the warp.

### 13.7 Map tiles: options and monthly cost

| Option | Cost per month | Notes |
|---|---|---|
| **OpenStreetMap standard tiles** (tile.openstreetmap.org) | **$0** | Fine for development and a few internal users. It requires attribution and the Referer header, and bulk / offline download is prohibited. Heavy production use can be blocked without notice. |
| MapTiler Cloud Free | $0 | About 100k tile requests / 5k sessions per month, non-commercial only, logo required. |
| MapTiler Flex | about $25–30 | Commercial use, about 500k requests per month, satellite included. Overage is reported at about $0.10 per 1k requests. |
| Google Maps (Dynamic Maps) | free up to 10k map loads per month (70k for India-billed accounts), then about $7 per 1k | Needs a billing account, has satellite. Uses a different, heavier JS API than Leaflet. |
| **Self-hosted vector tiles** (Protomaps PMTiles extract for India) | **$0 recurring** | 1–3 GB disk, about 1 day of setup, works offline, no satellite. |

**Expected usage:** 5 users × 20 map views per day × 30 tiles × 22 days ≈ **66k tiles per month**,
which fits every free tier.

**Recommendation:**
- Start on OpenStreetMap tiles, behind a config switch.
- Move to MapTiler Flex (if satellite imagery or commercial use is needed) or self-hosted PMTiles
  (offline, $0) before showing it to clients.

### 13.8 Live moving drone (Phase 6)
- **Per live stream:**
  - the worker costs the same as above;
  - the ingest re-encode costs about 1 core at 1080p, or 2–4 cores at 4K (x264). **Live at 1080p
    is recommended.**
- No telemetry arrives over RTMP, so there is no geotag, unless telemetry is supplied separately
  (for example DJI FlightHub / MSDK, which is extra integration work).

### 13.8b Demo view and hexagon heatmap (built 2026-11-26)
- **Build:** < 0.5 s per clip (hex aggregation from the heat grid); `heat.json` +20–100 KB.
- **Browser:** about 1 ms per frame. **Server 4K download:** about 10–15 ms per frame.
- **VRAM:** 0. **AI processing speed:** unchanged.
- The hexes are laid out in ground metres, so the same lattice carries over to moving flights
  (Phase 2, per-frame transform).

### 13.9 Development effort
- **Phases 0–5:** about **25–35 developer-days** (§9).
- **Phase 6 extras:** about 3–10 days each. The thermal model is the exception: it needs a
  labelling and training effort.

### 13.10 Bottom line
- **The current machine handles all of it.** No new GPU or server is needed, and the AI workers
  need no extra VRAM.
- **Recurring cost:**
  - **$0** with OpenStreetMap or self-hosted tiles;
  - about **$25–30 per month** for a commercial tile plan with satellite.
- **What grows:**
  - **disk** (about 3.2 GB per 10-min 4K flight, mostly the original video);
  - **CPU** while processing (+1 core per job for ego-motion), plus mosaic and report building
    after each flight.
- **Risk:** the GPU is shared and often at 100 % from other services. Moving-drone work does not
  add GPU load, but processing speed depends on that sharing, as it does today.

Sources for tile pricing and policies (check before buying):
- [MapTiler Cloud pricing](https://www.maptiler.com/cloud/pricing/)
- [MapTiler Free plan terms](https://www.maptiler.com/cloud/terms/)
- [Google Maps Platform pricing](https://developers.google.com/maps/billing-and-pricing/pricing)
- [Google pricing categories (free caps)](https://developers.google.com/maps/billing-and-pricing/pricing-categories)
- [OSM tile usage policy](https://operations.osmfoundation.org/policies/tiles/)
