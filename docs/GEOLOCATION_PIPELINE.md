# Drone-video vehicle geolocation: complete specification

This document describes how to put every vehicle seen in a DJI drone video onto a map, frame by frame, with metre-level accuracy. It is written so that a developer (or a code generator) can build a **standalone script** from it that runs on any machine with Python and ffmpeg. It contains:

- the theory;
- every formula and constant;
- the order of the steps and the reasons behind them;
- the old method this replaces, and why it was wrong;
- how to verify the result.

It mirrors the working implementation in this repository:

| Code | Role |
|---|---|
| `geolab/` | Accuracy lab |
| `core/telemetry.py` | camera model and ray casting |
| `core/selfcal.py` | height checks |
| `core/groundheat.py` | per-frame ground placement |
| `core/roadalign.py` | OpenStreetMap roads, road fit, corridors, flyovers |

---

## 0. The whole picture

```
 DJI .MP4 ──┬─► subtitle track (text, per frame) ──┐
            ├─► "DJI meta" stream (protobuf)  ─────┼─► merged telemetry per frame
            │                                      │   (GPS, altitude, gimbal, focal length, zoom)
            └─► video frames ─► YOLO detection ─► ByteTrack tracking ─► boxes per frame per vehicle
                                                                      │
   height above the ROAD  ◄── take-off height (entered) / motion parallax / vehicle-size check
                                                                      │
   per frame: box ─► ground-contact pixel ─► ray from the camera ─► hits the road plane ─► east/north (m)
                                                                      │
   error gate (too far / too flat ⇒ "uncertain")                      │
   track smoothing                                                     │
   OpenStreetMap roads ─► rotation + shift fit ─► flyover decks ─► snap onto the road surface
                                                                      │
                                     latitude / longitude of every vehicle, 10× a second
                                     ─► CSV / GeoJSON / map video
```

The central fact behind most of the errors this pipeline fixes:

> **DJI altitude (`rel_alt`) is measured from the TAKE-OFF POINT, not from the road below the drone.**
>
> If the drone takes off from a roof 60 m above the road and climbs 37 m, it reports 37 m, while the true height above the road is 97 m. Every ground distance scales with that height, so a wrong height puts every vehicle in the wrong place and makes every speed wrong by the same factor.

---

## 1. Inputs, outputs, dependencies

### Command line (required interface)

```
python geoloc.py VIDEO.MP4 --weights DETECTOR.pt --out OUTDIR
       [--takeoff-height M]      # take-off point height above the road (m); overrides automatic
       [--height M]              # OR: the drone's true height above the road (m)
       [--start S] [--end S]     # process only this part (seconds)
       [--no-osm]                # never contact OpenStreetMap (no road fit / snapping / flyovers)
       [--render]                # also write the side-by-side map video
       [--compare-old]           # also compute the old method (for before/after numbers)
       [--sample 0.1]            # output interval for positions (s)
```

### Outputs, all in `OUTDIR`

| File | Content |
|---|---|
| `telemetry.json` | The merged telemetry once per second; the subtitle-vs-binary comparison; which source was used. |
| `heights.json` | The height above the road; its source; the raw size-check and parallax results. |
| `positions.csv` | One row per vehicle per sample: `t, track_id, class, lat, lon, uncertain, on_road, flyover`. |
| `positions.geojson` | The same rows as GeoJSON points (properties = the CSV columns), plus one LineString per track. |
| `summary.json` | Accuracy figures (section 12), road-fit result, counts. |
| `render.mp4` | With `--render`: the video on the left, the map with the dots on the right. |

### Dependencies

- **System:** Python ≥ 3.10 and `ffmpeg`/`ffprobe` ≥ 5.
- **Python packages:** `numpy`, `scipy`, `opencv-python` (≥ 4.8, with SIFT), `ultralytics` (YOLO), `supervision` (ByteTrack).
- **Hardware:** a GPU for YOLO is optional; with a CPU it is slower but works.
- **Network:** OpenStreetMap (Overpass API and map tiles) is optional. Everything must still run offline (section 9.5).

### Detector

Any YOLO checkpoint that detects road vehicles works. Map its class names to these canonical names:

- `car`
- `motorcycle` (two-wheeler, scooter)
- `auto_rickshaw` (tricycle)
- `bus`
- `truck`
- `lcv` (van, pickup)
- `bicycle`
- `person`

The weights used here are a VisDrone-style traffic model at `imgsz` 960. `person` is detected so riders can be suppressed, but people are **not placed on the map**: they walk on footpaths, so "on the road" does not apply to them.

---

## 2. Telemetry: reading both places DJI stores it

### 2.1 Subtitle track

A DJI MP4 (Matrice 4T, Mavic 3E/T, Mini 4 Pro and others) carries a `mov_text` subtitle stream with one record per frame. Extract it with:

```
ffmpeg -v error -i VIDEO -map 0:s:0 -f srt -
```

A record looks like this:

```
FrameCnt: 0 2026-11-25 11:29:03.408
[iso: 270] [shutter: 1/1250.0] [fnum: 2.8] [ev: 0] ... [focal_len: 91.60] [dzoom_ratio: 1.31],
[latitude: 17.422619] [longitude: 78.484996] [rel_alt: 37.219 abs_alt: 538.577]
[gb_yaw: -158.1 gb_pitch: -35.0 gb_roll: 0.0] ...
```

Parse every record with this regular expression (DOTALL mode):

```
(\d+):(\d+):(\d+)[,.](\d+)\s*-->.*?focal_len:\s*([\d.]+)\].*?dzoom_ratio:\s*([\d.]+)\].*?
latitude:\s*([-\d.]+)\]\s*\[longitude:\s*([-\d.]+)\]\s*\[rel_alt:\s*([-\d.]+)\s+abs_alt:\s*([-\d.]+)\]\s*
\[gb_yaw:\s*([-\d.]+)\s+gb_pitch:\s*([-\d.]+)\s+gb_roll:\s*([-\d.]+)\]
```

This gives `t` (s, from the SRT start time), `focal` (35 mm-equivalent mm), `zoom`, `lat`, `lon`, `rel_alt`, `abs_alt`, `yaw`, `pitch` and `roll`.

**Conventions:**
- `gb_yaw` is the gimbal heading in degrees, clockwise from north.
- `gb_pitch` is negative when the camera looks down (−90 is straight down).
- `gb_roll` is 0 when the gimbal holds the horizon.

### 2.2 Binary "DJI meta" data stream

Find it with `ffprobe -show_entries stream=index,codec_type:stream_tags=handler_name`: it is the `data` stream whose handler name contains "meta" ("DJI meta"). Dump the raw packets with:

```
ffmpeg -i VIDEO -map 0:<index> -c copy -f data -
```

The stream is **not encrypted**. It is undocumented Protocol Buffers (schema name `dvtm_wa345t.proto`), so decode it with a schema-less wire-format reader.

**Wire format.** Each field starts with a key varint `key = (field << 3) | wire_type`:

| Wire type | Meaning |
|---|---|
| 0 | varint. Negative int64 values are encoded as 2⁶⁴ + v, so subtract 2⁶⁴ when v ≥ 2⁶³. |
| 1 | 8-byte little-endian double |
| 5 | 4-byte little-endian float |
| 2 | length-delimited: varint length, then bytes; usually a nested message |

The packets are concatenated messages. Top-level field 1 is the file header (camera model and so on), field 2 is the stream info (width, height, fps), and **every field 3 is one video frame**. Fields inside a frame message, verified on Matrice 4T firmware from 2026:

| Path inside frame (field 3) | Type | Meaning |
|---|---|---|
| 1.1 | varint | frame number |
| 1.2 | varint | timestamp, µs |
| 2.2.1 | float | ISO |
| 2.6.1 | float | digital zoom ratio |
| 3.3.1 / 3.3.2 / 3.3.3 | varint, 0.1° | drone body roll / pitch / yaw |
| 3.4.1.2 / 3.4.1.3 | double, **radians** | latitude / longitude |
| 3.4.2 | varint, mm | absolute altitude |
| 3.5.1 | float, mm | altitude above the take-off point (`rel_alt`) |
| 4.3.1 / 4.3.2 / 4.3.3 | varint, 0.1° | gimbal pitch / roll / yaw |

**What it adds and what it lacks:**
- It adds full-precision GPS: 912 distinct positions in a hovering clip where the subtitles had 2, because of the 6-decimal rounding there.
- It adds mm-resolution altitude and the drone body attitude.
- It has **no focal length**. There is a lens code at 2.3.1, but it does not separate the wide lens from the medium tele.
- It has **no laser-rangefinder distance** unless the rangefinder was switched on in flight. If it ever appears as a new field, it would be the best height source of all.

Decode defensively:
- Tolerate a truncated last message by keeping the frames decoded before it.
- Ignore fields you don't know.

### 2.3 Merging and comparing

- If the two sources have the **same number of frames** (they normally match exactly), take `lat`, `lon`, `rel_alt`, `abs_alt`, gimbal pitch, gimbal yaw and gimbal roll from the binary stream, and `focal` and `zoom` from the subtitles. Frames are paired by order.
- If only one source exists, use it. With binary only, assume a 24 mm focal length and record that in `telemetry.json`.
- Always report the per-frame differences: position (m), `rel_alt`, `abs_alt`, gimbal angles, zoom, plus the number of distinct GPS positions in each source.

On real flights the two agree to within 0.08 m in position, 0.001 m in altitude and 0° in the gimbal angles. The binary stream is simply finer.

### 2.4 Local metric frame and smoothing

East/north metres relative to the first frame:

```
east  = (lon − lon₀) · 111 320 · cos(lat_median)
north = (lat − lat₀) · 110 540
lat   = lat₀ + north / 110 540
lon   = lon₀ + east / (111 320 · cos(lat_median))     (inverse)
```

1. Unwrap `yaw` (no jump at ±180°) before smoothing.
2. Apply centred moving averages:
   - `east`, `north`, `rel_alt` over 1.0 s;
   - `pitch`, `yaw` over 0.2 s.

   GPS is noisy at about 0.1 m resolution; the gimbal angles are clean.
3. Use `t_frame = frame_index / fps` for the video. A telemetry record applies from its time until the next one.

---

## 3. Camera model and ray casting

### 3.1 Intrinsics

The focal length in pixels comes from the 35 mm-equivalent focal length:

```
f_px = focal35 · zoom_eff · image_width / 34.61        (34.61 mm = width of a 4:3 frame on a 43.267 mm diagonal)
```

**Digital zoom is already included in `focal_len` on DJI.** For example, medium tele 70 mm at 1.31× logs `focal_len` 91.6 = 70 × 1.31. So:

```
zoom_eff = 1   if zoom > 1.01 and |focal35/zoom − L| < 0.6 for a lens L in {24, 70, 168} mm
zoom_eff = zoom otherwise
```

Multiplying by `dzoom_ratio` again would make the view 1.31× too narrow, so every distance comes out 1.31× too short.

**Measured exception:** the Matrice 4T **wide** camera (`focal35` = 24) has `f_px = 0.70938 · width` and radial distortion `k1 = 0.033`, from a gimbal-rotation self-calibration. Use measured values whenever a camera has been calibrated. Otherwise `k1` = 0.

Undistortion of normalised coordinates: solve `x_d = x_u · (1 + k1·r_u²)` by 5 fixed-point iterations.

### 3.2 Pixel → ground (flat road plane)

These are the per-frame values:

| Symbol | Meaning |
|---|---|
| α | depression of the optical axis = −`pitch` (degrees → radians) |
| ψ | heading = `yaw` (clockwise from north) |
| h | height of the camera above the road plane (section 5) |
| (e₀, n₀) | drone position |
| (cx, cy) | image centre |

For a pixel (u, v):

```
x = (u − cx)/f,  y = (v − cy)/f            (then undistort)
F = cos α − y·sin α          forward (horizontal, along the heading)
R = x                        right
D = y·cos α + sin α          down
valid if D/‖(F,R,D)‖ ≥ sin(10°) and h > 1 m
s = h / D
fwd, right = s·F, s·R;   valid if √(fwd² + right²) ≤ 400 m
east  = e₀ + fwd·sin ψ + right·cos ψ
north = n₀ + fwd·cos ψ − right·sin ψ
```

Inverse, for a 3D point (e, n, up), used by the size check and overlays:

```
fg = (e−e₀)·sin ψ + (n−n₀)·cos ψ,   rg = (e−e₀)·cos ψ − (n−n₀)·sin ψ,   Dv = h − up
zc = fg·cos α + Dv·sin α;   yc = −fg·sin α + Dv·cos α
u = cx + f·distort(rg/zc),  v = cy + f·distort(yc/zc)        (reject zc ≤ 0)
```

**Raised plane** (flyover deck): cast with `h − deck_height` instead of `h`. The pixel is the same, but the ground point is nearer the drone.

### 3.3 Where a vehicle touches the road

The bottom edge of a box is the vehicle's **near** edge, and the box centre is in the air. The footprint centre is a fraction `c` of the box height up from the bottom edge.

`θ` is the depression angle of the ray through the box bottom: `θ = α + atan((y2 − cy)/f)`. With a ground depth `Dg` and height `Hh` per class (m):

```
c = 0.5 · Dg·sin θ / (Hh·cos θ + Dg·sin θ)          nadir (θ=90°) → 0.5 (box centre); shallow → ~0 (bottom)
contact pixel = ((x1+x2)/2,  y2 − c·(y2 − y1))
```

| Class | Dg | Hh |
|---|---|---|
| car | 3.1 | 1.5 |
| lcv | 3.6 | 2.2 |
| truck | 6.0 | 3.2 |
| bus | 7.0 | 3.2 |
| motorcycle | 1.4 | 1.4 |
| bicycle | 1.2 | 1.4 |
| auto_rickshaw | 2.1 | 1.8 |
| other | 2.0 | 1.5 |

---

## 4. Detection and tracking

1. Decode frames in order (OpenCV `VideoCapture`; DJI 4K is HEVC). Seek to `--start` when given.
2. Run YOLO in batches of 8 at `imgsz` 960:
   - run the model at the lowest per-class threshold;
   - then filter at 0.30 per class;
   - keep low-score boxes for the tracker's second stage.
3. **Rider suppression:** drop a `person` box when ≥ 50% of its area is inside a `motorcycle` or `bicycle` box.
4. Track with ByteTrack:
   - activation threshold 0.25;
   - high-confidence split 0.45;
   - min IoU 0.1;
   - lost-track buffer 1.5 s;
   - min 2 consecutive frames.
5. Give each track one class by a confidence-weighted vote over all its detections, so car↔auto flicker never changes it.
6. Keep per frame the rows `[track_id, class, x1, y1, x2, y2]` in full-resolution pixels.
7. Ignore boxes touching the frame border (within `0.004 × width` px of the left, right or bottom edge): their bottom edge is not the vehicle's.

---

## 5. Height above the road (the most important step)

Every ground distance is proportional to `h` (section 3.2: `s = h/D`). A 2× height error puts each vehicle twice as far from the point under the drone. On a road seen lengthwise this mainly shows as traffic spilling sideways off the road, and speeds are 2× wrong.

Use the first source that applies, in this order:

1. **`--height M`**: `h = M`.
2. **`--takeoff-height M`**: `h = rel_alt + M`. This is exact for every frame, because the barometer tracks the height changes and M is the fixed offset. For daily patrols from the same spot, remember M per place (within 300 m) and reuse it.
3. **Laser rangefinder distance**, if the meta stream ever has one: `h = range · sin(α)` at the image centre.
4. **Motion parallax**, used only when the drone translated (section 5.1).
5. **Direction-aware vehicle-size check** (section 5.2). Apply it only if its ratio is outside 0.88–1.12 and it is based on ≥ 30 vehicles.
6. Otherwise `h = rel_alt`.

### 5.1 Motion parallax (drone moving, camera pose steady)

1. Find frame pairs i, j with all of these:
   - pitch ≤ −30°;
   - between them, pitch changes < 0.3°, yaw < 0.5° and `rel_alt` < 0.5 m;
   - the drone moved 3–25 m within 0.5–2.5 s.

   Step through the clip every 0.25 s and use at most 40 pairs, spread out.
2. Match SIFT features (5,000 features; Lowe ratio 0.7; ≥ 40 matches).
3. For each matched pixel, `g` = its ground offset per metre of height (the cast with h = 1).
4. A static ground point satisfies `D_a + H·g_a = D_b + H·g_b`, so:

   ```
   H = −(ΔD · Δg) / |Δg|²          ΔD = drone displacement (GPS), Δg = g_b − g_a
   ```

5. Keep features whose direction agrees (`cos > 0.95`) and `2 < H < 2·rel_alt`.
6. Raised objects (trees, roofs, vehicles) give a smaller H, so the road is the **90th percentile** per pair.
7. Take the median over pairs (≥ 3 pairs needed) as `offset = rel_alt − H`.
8. Use it only within 300 m of where it was measured.

### 5.2 Direction-aware vehicle-size check (hovering drone)

Model every moving vehicle as a 3D box of its class size, standing on the road and turned along its driving direction. Project its 8 corners into the image (section 3.2, inverse) at the assumed height `h₀ = rel_alt`.

Similar triangles about the camera give the key relation: a vehicle of real size at the true height `h = s·h₀` looks exactly like a vehicle `1/s` the size at `h₀`. So `s` is the scale that makes the predicted box match the detected box.

**Box sizes (length, width, height in m):**

| Class | Length | Width | Height |
|---|---|---|---|
| car | 4.2 | 1.75 | 1.55 |
| auto_rickshaw | 2.7 | 1.4 | 1.75 |
| motorcycle (with rider) | 2.0 | 0.75 | 1.45 |

**For each vehicle observation** (about once a second per track):
1. Take the same track 0.4 s later. Require a pixel motion ≥ max(3 px, 0.12 × box width): a parked vehicle has no known direction, so skip it.
2. Find the footprint centres in both frames (section 3.3, using the class sizes), cast to the ground. The heading is `atan2(Δe, Δn)`.
3. Start with s = 1 and repeat 3 times:
   - scale the dimensions to `dims / s`;
   - recompute the footprint centre;
   - project the cuboid to get the predicted box width and height, `pw` and `ph`;
   - update `s ← s · (pw + ph) / (box_w + box_h)`;
   - give up if s leaves (0.05, 20).

The result is the median of s over all observations, needing ≥ 12 (≥ 30 before it may override `rel_alt`). Report n and the IQR.

**Verification:**
- On synthetic views at 25°, 40° and 70° depression, it recovers a true/assumed ratio of 2.5 to within 0.2%.
- On real flights, cars come out at 4.2 m.

**The OLD check, for the before/after comparison only:**

```
m = max(box_w, box_h) · (lateral metres per pixel at the box bottom row);   ratio = L_class / m
L = {car 4.4, motorcycle 2.0, auto_rickshaw 2.8};  24 sampled frames;  median;  correct if outside 0.8–1.25
```

This is **biased high in oblique views**. A car driving towards or away from the camera shows its width plus a foreshortened length, never its full length, so it looks too short and the height comes out too large. In the tests the bias is 18% at 30° depression. On a real wide-lens flight (c1da) the old check gave 160 m where the direction-aware one gives 115 m.

---

## 6. Per-frame ground placement and tracks

For every frame from `--start` to `--end`:

1. Set the camera pose for `t = frame/fps` (sections 2.4 and 3).
2. For each whole (not border-cut) vehicle box:
   1. Compute the depression of its bottom row: `θ = α + atan((y2 − cy)/f)`.
   2. **Error gate.** The expected ground error for an angular uncertainty `σθ` = 0.5° (gimbal pitch accuracy) is:

      ```
      σ = h · σθ / sin²θ           e.g. h = 80 m: θ = 30° → 2.8 m; θ = 25° → 3.9 m; h = 160 m, θ = 25° → 7.8 m
      ```

      If `θ < 15°` or `σ > 5 m`, the detection is **uncertain**: output it (flagged) for display, but leave it out of tracks, the road fit and the accuracy figures.
   3. Compute the contact pixel (section 3.3) and cast it to the ground (section 3.2) to get (e, n).
3. Per track, ordered in time:
   1. Drop points implying more than 70 m/s between consecutive frames (a broken track).
   2. Apply a centred moving average over 0.6 s (offline, so there is no lag).
   3. The track is **moving** if its smoothed path is ≥ 6 m long. Its heading is the direction of the path gradient, `atan2(dE, dN)`.
4. Output the smoothed positions every `--sample` seconds (default 0.1).

Moving vehicles' (e, n, heading, t, u, v) samples feed the road fit.

---

## 7. OpenStreetMap roads (optional; see section 9.5 for offline)

**Query.** Use the Overpass API with a box of the traffic positions ± 0.0015–0.002°:

```
[out:json][timeout:35];way["highway"](lat_min,lon_min,lat_max,lon_max);out geom;
```

**Mirrors.** Send the query to all of these at once and take the first answer: `overpass-api.de`, `overpass.kumi.systems`, `overpass.private.coffee`. Use a 40 s timeout, up to 3 rounds, and wait 20 s × round between rounds. Send a descriptive `User-Agent`.

**Ways to keep.** Keep ways whose `highway` is one of:

```
motorway trunk primary secondary tertiary unclassified residential service living_street road
motorway_link trunk_link primary_link secondary_link tertiary_link
```

Keep their tags `name`, `highway`, `bridge`, `layer`, `lanes`, `width` and `oneway`, plus the geometry.

**Caching.** Cache answers on disk keyed by the box. If OSM is unreachable, merge cached roads that cover the box centre.

**Road width (m):**
1. the `width` tag, if it is 2–60 m;
2. else `lanes × 3.3`;
3. else by class: 12 for motorway, trunk and primary; 10 for secondary; 8 for tertiary; 7 for links; 6 for everything else.

A `oneway=yes` way wider than 7 m by default is half of a dual carriageway, so it gets `default/2 + 1`.

**Bridges.** A way is a bridge if `bridge` is anything but "no", or `layer` > 0. Its deck height is `6.5 m × layer` (at least 1 layer).

**Road corridors.** Rasterise all ways on a 0.5 m grid, each drawn as a polyline `width + 2 × 1.5 m` thick. Build three masks:
- all roads;
- street level only;
- decks only.

---

## 8. Road fit: correcting compass and GPS error

The telemetry placement is typically a few metres off from the GPS (1–3 m), and a 1–3° compass or gimbal-yaw error adds 2–5 m at 100 m range. To first order the whole ground picture is turned about the drone and shifted:

```
p' = c + R(θ)·(p − c) + t          c = median drone position, θ clockwise-positive, t = (te, tn)
R(θ) = [[cos θ, sin θ], [−sin θ, cos θ]]
```

**Fit** θ and t so that moving vehicles lie on OSM roads and run along them:

1. Build 6 orientation bins of 30°, undirected (heading mod 180). For each bin, make a score map on a 1 m grid from the road centre lines whose direction falls in that bin (each segment also counts in the nearer neighbouring bin):
   - on the road surface (centre line ± half-width): `1 − 0.25 · d_centre/half_width`;
   - outside: `0.75 · max(0, 1 − d_edge/10 m)`.

   Half-widths by class: motorway, trunk and primary 6.0 m; secondary 5.0; tertiary 4.0; links 3.5; other 3.0.
2. Use at most 6,000 samples (random, seed 0). For θ from −12° to +12° in steps of 0.5°:
   - rotate the samples about c and add θ to their headings;
   - rasterise the samples per bin;
   - cross-correlate with that bin's score map (OpenCV `matchTemplate`, `TM_CCORR`) over shifts of ±30 m;
   - sum the bins and divide by the number of samples.
3. Subtract a prior: `0.02 · (|t|²/25² + (θ/15)²)`. Take the best (θ, t).
4. **Accept** only if all three hold:
   - the on-road share after the fit is ≥ 50%;
   - it is ≥ the share before + **3 points** (the old method used 5);
   - the score after is > the score before.

   The on-road share is the fraction of samples inside the class-half-width surface + 1.5 m.
5. Apply the correction to every cast point. The inverse is used for drawing.

**Do NOT fit the height scale or the gimbal pitch from roads.** Both were tested and neither is observable:
- **Scale:** squeezing all traffic towards the drone always scores better (it piles the traffic onto one road), even for perfectly placed traffic.
- **Pitch:** a 1° pitch error mostly moves vehicles *along* the road; the score changed by under 0.01 and kept rising past the true value.

The height must come from section 5.

---

## 9. Flyovers, snapping, and offline mode

### 9.1 Flyover decks

When the view contains bridge ways, also cast each vehicle onto the plane `deck_height` above the road (section 3.2), using the same road-fit correction.

For each track, compute two shares:
- `s_deck`: the share of its deck-plane path inside the deck mask;
- `s_ground`: the share of its street-level path inside the street mask.

Place the track **on the deck** if `s_deck ≥ 0.6` and `s_deck ≥ s_ground + 0.2`.

Why it matters: a car on a 7 m deck seen 25° down lands about 15 m too far out if it is cast onto the street level.

### 9.2 Snapping onto the road surface

Apply this only when ≥ 60% of the moving samples already lie in the all-roads mask; otherwise the roads probably don't match and snapping would hide a real problem.

- **Vehicles:** inside the mask, leave them. Within 5 m of it, move them to the nearest mask cell (Euclidean distance transform with indices). Farther than 5 m, flag them **uncertain**.
- **Route lines** (if you draw flow): snap within 8 m.
- **Density hexagons** (if you draw them): drop any with < 50% of its area in the mask.

Snapping corrects only the last few metres. It must never be the main correction: sections 5, 6 and 8 are.

### 9.3 People

Do not place people on the map.

### 9.4 Coordinates out

Convert east/north to lat/lon with section 2.4, using the first frame as the reference and cos of the median latitude. Round to 1e-7°.

### 9.5 Offline mode (`--no-osm`, or OSM unreachable)

- Skip sections 7, 8, 9.1 and 9.2.
- Set `osm = "off"` or `"unreachable"` in `summary.json`.
- Positions then rest on the telemetry and the height alone; expect a few metres of compass and GPS error.

---

## 10. Optional: the side-by-side video (`--render`)

**Layout.** Each output frame is the source frame scaled to 720 px high on the left, and a 720 × 720 map on the right. Encode with ffmpeg (`rawvideo` bgr24 through a pipe, libx264, CRF 23, `yuv420p`, `+faststart`) at the source fps.

**The map.** It is one fixed map image covering the 1st–99th percentile of all vehicle positions, padded 12%, at the largest Web-Mercator zoom (≤ 19) that fits:

```
x = (lon + 180)/360 · 256·2^z;   y = (0.5 − ln((1+sin φ)/(1−sin φ))/(4π)) · 256·2^z
```

- **Tiles:** from `{z}/{x}/{y}` (default `https://tile.openstreetmap.org/{z}/{x}/{y}.png`; respect its usage policy), downloaded once and cached. Blend them 25% towards white so the dots stand out.
- **No tiles:** draw the OSM roads as grey lines, as wide as the road (lighter for decks).

**Drawn per frame:**
- the area in view, from the image border cast to the ground, filled at 18% white;
- the drone, when it is inside the map;
- for every vehicle, its **old** position (orange, filled, radius 4) and its **new** position (cyan, filled with a black outline; a cyan ring if uncertain), joined by a thin grey line;
- a legend with both heights, a 50 m scale bar, and the time;
- on the video side, thin white boxes around the tracked vehicles.

---

## 11. The old method (the baseline the new one is compared with)

The "old" placement differs from the new one in exactly these ways:

| | Old | New |
|---|---|---|
| Height (hovering) | longest box side vs vehicle length; corrected outside 0.8–1.25; ≥ 20 boxes | direction-aware cuboid check; outside 0.88–1.12; ≥ 30 moving vehicles; or the entered take-off height |
| Far / flat views | only θ ≥ 15° | plus σ = h·0.5°/sin²θ ≤ 5 m; the rest flagged uncertain |
| Road fit acceptance | +5 points | +3 points |
| Flyovers | street level | own deck plane when the track follows a deck |
| Snapping | none | ≤ 5 m onto the road surface; else uncertain |

Everything else is identical: telemetry, intrinsics, contact point, tracking, smoothing, the fit itself.

---

## 12. Accuracy figures and validation

### Figures to compute (`summary.json`)

| Figure | Meaning |
|---|---|
| `on_road_old` / `on_road_new_all` | share of all output positions inside the all-roads mask (section 7) |
| `on_road_new` | the same for certain positions only |
| `uncertain_new` | share flagged uncertain |
| heights | old and new, with their sources |
| road fit | θ, shift, and on-road share before → after, applied or not |
| `flyover_tracks` | number of tracks placed on a deck |
| telemetry | the subtitle-vs-binary comparison |

### Unit tests a reimplementation must pass

1. **Ray-cast round trip:** pixel → ground → pixel within 1e-6 px at nadir and at 30° oblique.
2. **Nadir scale:** 1000 px at nadir is `1000 · h/f` metres.
3. **Size check:** recovers a ratio of 2.5 to within 4% at 25°, 40° and 70° depression from cuboid boxes. It returns nothing for parked vehicles.
4. **Raised plane:** a deck point projects to the same pixel as its street-level cast, and lies nearer the drone.
5. **Road fit:** recovers an injected −4° / (5, −6) m error to within 1° and back to < 2 m mean error. It leaves correct data alone (|θ| ≤ 1°, |t| ≤ 1.5 m).
6. **Corridors:** width from tags; a point 3 m outside the edge snaps on; one 20 m away does not.
7. **Level chooser:** deck traffic is put on the deck; street traffic stays on the street.
8. **Protobuf decoder:** decodes synthetic frames (radian lat/lon, mm altitude, 0.1° angles) and survives a truncated tail.
9. **Merge:** binary position plus subtitle focal length; comparison figures are correct.

### Real-flight results with this logic (Hyderabad, DJI Matrice 4T, Nov 2026)

All 12 flights:
- 100% of density hexagons on a road (before: 74–83% on the worst flights);
- 99–100% of vehicle positions on a road.

| Flight | Height before → after | Note |
|---|---|---|
| c1da, Sardar Patel Road (oblique, zooming 24–387 mm) | 160 m → 115 m | traffic no longer spills onto the metro line and the land beside it; 35 tracks placed on the Begumpet flyover |
| fe47 | — | road fit took it from 21% to 97% on the road |
| 9f64, Begumpet (Accuracy lab, 15 s) | — | old 64% on road; new 100% of certain positions on the road, 21% flagged uncertain |

---

## 13. Pitfalls (each one cost accuracy in practice)

1. **`rel_alt` is above the take-off point.** Never use it as the height above the road without one of the corrections in section 5.
2. **`abs_alt` is barometric and drifts** by tens of metres between flights. Don't subtract it from a terrain model unless you have verified it.
3. **Don't multiply `focal_len` by `dzoom_ratio`** on DJI (section 3.1).
4. **The box bottom is not the ground contact,** and the box centre is in the air: use section 3.3.
5. **Don't trust detections near the horizon:** the error grows as 1/sin²θ.
6. **Don't fit scale or pitch from roads** (section 8).
7. **Overpass is flaky.** Ask the mirrors in parallel, cache, and run the OSM step in the background if you need a fast first result.
8. **Frame ↔ telemetry alignment is by frame index.** Both DJI streams have exactly one record per frame; a 2-frame dropout in the subtitle timestamps is normal.
9. **Video decode:** DJI 4K is HEVC. Use OpenCV built with FFmpeg, or pipe frames from `ffmpeg -f rawvideo`.
10. **Several flights over one place each carry their own few metres of error.** Show one flight at a time, or align them to each other before stacking.
