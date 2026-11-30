# Plan v2: make the Paths display look like the reference (heatmap coloured by speed or density, smooth trails)

> **Status 2026-11-26: built.** How it differs from this brief, as agreed with the user:
> - The heat grid is built from the saved overlay data (`services/heatmap.py`), not in the
>   worker's frame loop. The AI is not slowed down, and existing videos get it without
>   re-processing.
> - The live "Road density" fill is kept as a separate toggle, off by default. The new Heatmap is
>   on by default.
> - Paths are the direction areas of v1 as built. Each gets a flow line (centre line, arrowhead),
>   and its badge sits on that line.
> - The bands are written into `heat.json`, not `index.json`, to avoid racing the worker's
>   writer.
> - A 4th array `speed_n` keeps the speed average unbiased where a vehicle had no speed yet.
> - Colours are the dashboard's STATUS green / yellow / red.
>
> See `docs/PROJECT_OVERVIEW.md` §4.12.

*Brief for the implementing session in traffic-ai. Written 2026-11-26. It follows
`docs/PLAN_TRAFFIC_PATHS.md` (v1) and `docs/PROJECT_OVERVIEW.md`. Suggested location:
`docs/PLAN_TRAFFIC_PATHS_V2_VISUALS.md`.*

---

## 0. Read this first

**The existing work is good. Keep it.**
- The v1 Paths work (learned paths, `paths.json`, count badges, layer toggles) works and stays.
- Detection, tracking, speed, counting, events and congestion are all correct and are **not** part
  of this task.

**This task is only about how the result looks.** We compared our annotated output with the
reference video. The numbers are fine; the *display* differs. This brief explains:
- what the reference looks like (§1),
- what our output looks like today and where it goes wrong (§2),
- exactly what to change (§3–§6).

It also adds one new UI option, **"Colour by: Speed | Density"** (§5.5). It lets the user see
the colour-coded paths by vehicle speed or by traffic density.

**Rules:**
1. **Start with Phase 0 (diagnosis).** Find the code behind each problem in §2 and report a short
   mapping table *before* changing anything. File and function names in this brief are guesses
   from the overview. Where the code differs, follow the code's existing patterns and say so in
   your report.
2. **Scope is strict.** Change only drawing and display, plus the one new data product in §4.
   Don't change:
   - detection, tracking or the speed maths;
   - line counting, OD, events or the congestion *logic*;
   - DB tables, CSV columns or stored precision. Speeds stay stored as km/h×10;
   - **speed labels**: they work well. Leave their text, style, formatting and position exactly
     as they are, in both renderers.
   Don't refactor unrelated code. If a change seems to need anything outside this list, stop and
   ask.
3. **The design rule still holds.** The worker stores numbers only. The browser, and the server
   renderer when the browser cannot encode, does all drawing and colouring.
4. **Both renderers must match.** Our sample output `DJI_20261124142408_0001_V_annotated_1x.mp4`
   is a download. Find out which path produced it:
   - the browser WebCodecs export (`web/src/overlay/export.ts` → `draw.ts`), or
   - the server render (`services/render.py` → `core/annotate.py`).
   Every visual change must be made in **both**, using the same parameters, so the two downloads
   look the same.
5. All existing tests must pass (`./run.sh -m pytest -q`), and the web build must pass.
6. **The reference image.** The user has a screenshot of the reference. Ask them to save it as
   `docs/reference/datafromsky_reference.jpg`, then open it yourself. §1 describes it in words in
   case it is missing.

---

## 1. The target: what the reference looks like

Reference: DataFromSky, "Multi-level intersection drone traffic analysis". It is a top-down drone
view of a motorway interchange with a roundabout, at 0:28 of 0:48.

| # | Element | Exactly what it looks like |
|---|---|---|
| R1 | **Road heatmap colours = SPEED** | Road surfaces are painted with a semi-opaque colour showing the **average speed of the vehicles that drove there**. The motorway lanes (about 90–112 km/h) are red. The ramps and roundabout (about 20–40 km/h) are green to yellow. Near-stopped areas (0–5 km/h) are blue. It is speed, not density; the caption says the same view can also show acceleration, stationary duration or occupancy. **We copy the idea, not the reference's colours.** We use only green, yellow and red (§3). Our meaning is the reverse of the reference's: red = slow / congested, green = free flow. We also offer a second mode, **Density** (§5.5). |
| R2 | **The heatmap is smooth and lane-shaped** | The colour exactly follows the lanes vehicles used, with soft blurred edges. There are **no visible grid cells or stair-step edges**. Nothing is painted on verges, buildings or parking. |
| R3 | **The heatmap covers the whole clip** | At 0:28 the whole road network is already coloured. The map comes from every trajectory in the video, not only those seen so far. |
| R4 | **One colour scale for heat and trails** | The heatmap and the vehicle trails use the **same** colour scale. A vehicle's trail colour matches the road colour where it drives. (The reference uses six colours; **we use exactly three: green, yellow, red**.) |
| R5 | **Trails are long, smooth curves** | Each vehicle trails a thin line of about 3–4 px along its last several seconds of path. The curves are smooth with no zig-zag, and coloured by speed along their length. |
| R6 | **No clutter** | Apart from the vehicle labels, only the heatmap and the trails are on screen. There are no zone outlines, count lines, boxes or info panels. |

---

## 2. Our output today and where it goes wrong

Observed on `DJI_20261124142408_0001_V_annotated_1x.mp4` (3840×2160, 54.5 s), in frames at
3 s, 15 s, 30 s and 53 s and in a full-resolution crop at 30 s.

| Gap | What we see | Reference | Likely cause (confirm in Phase 0) |
|---|---|---|---|
| **G1** | The road fill has **blocky stair-step edges**, clearly visible at full resolution. It is drawn as hard-edged polygons of grid cells. | Smooth, blurred and lane-shaped (R2) | Coarse grid cells (looks like the learned road-map grid, tens of px), drawn with no smoothing or blur. |
| **G2** | The fill is **almost all one green**. Orange/red appears only in congested patches. | Colour varies with speed everywhere (R1) | The colour metric is density/occupancy, which is low almost everywhere. |
| **G3** | The fill covers **whole road areas**, including spots where vehicles never drive in a lane-like way (corners, edges near footpaths). Opposite directions and turns merge into one green area. | Paint only where moving vehicles' bodies passed (R2) | The fill comes from "road cells", not from vehicle footprints along trajectories. |
| **G4** | The fill is low-opacity and washed out. | Semi-opaque; busier lanes more solid | Fixed low alpha. |
| **G5** | **Trails are short and zig-zag** (wiggly orange lines). They are one colour (orange/red per class), not by speed. | Long, smooth, speed-coloured (R5) | Raw bottom-centre box points drawn as straight segments; box jitter shows directly. Trail colour comes from class. |
| **G6** | **Everything is on at once**: boxes, trails, zone outlines (blue polygons), count lines, the congestion box and label, path badges. | Only heat and trails, plus the labels (R6) | There is no "clean" preset. |
| **G7** | **Path badges** (`▶ 16`, `◤ 58`, …) **float on the road** with no visible line, so a viewer can't tell which movement a count belongs to. | – (our addition; keep it) | The route polyline isn't drawn, or the badge isn't anchored on it. |

**Phase 0 deliverable.** A table with one row per gap (G1–G7) giving:
- file(s) and function(s) responsible;
- where the data comes from;
- which renderer(s) are affected.

Also list:
- cell size of the current fill, in px at 4K;
- current trail length (s or frames) and smoothing.

Then continue.

---

## 3. One shared colour scale: three colours only (fixes R4)

**Only three colours are allowed: green, yellow and red.**
- There is no blue, cyan or orange, and no gradient between colours.
- Every value maps to exactly one of the three.
- This matches what we decided at the start (v1): **green = free, yellow = medium, red =
  congested**.
- **Red always means bad traffic**, whichever metric is shown.

**Colours.** If `draw.ts` already defines the LOW / MEDIUM / HIGH congestion colours, reuse
those exact values. Otherwise use:
- green `#22c55e`
- yellow `#eab308`
- red `#ef4444`

**Single source of truth: the worker writes the bands into `index.json`; both renderers read it.**

```json
"heat_scale": {
  "colors": {"green": "#22c55e", "yellow": "#eab308", "red": "#ef4444"},
  "speed_kmh": [10, 30],
  "density": [0.15, 0.40]
}
```

**Speed bands.** Low speed means congestion, so the speed scale runs the other way from
Density:

| Speed | Colour | Meaning |
|---|---|---|
| < `speed_kmh[0]` | **red** | jammed / crawling |
| `speed_kmh[0]` to < `speed_kmh[1]` | **yellow** | slow |
| ≥ `speed_kmh[1]` | **green** | free flow |

- `speed_kmh[0]` defaults to the existing `events.congestion_speed_kmh` (10 km/h), so the heatmap
  agrees with the congestion rule.
- `speed_kmh[1]` defaults to `0.5 × speed limit`, rounded (30 km/h for a 60 limit).

**Density bands.** Density is the share of time vehicles occupied that spot of road (§4.3).
High density means congestion:

| Density | Colour | Meaning |
|---|---|---|
| < `density[0]` (15 %) | **green** | light traffic |
| `density[0]` to < `density[1]` (15–40 %) | **yellow** | moderate traffic |
| ≥ `density[1]` (40 %) | **red** | heavy / queued |

**Only these two metrics exist: Speed and Density.** Do not add volume, stationary-time or any
other metric.

**Config.** All band edges are configurable in the camera YAML. They are placeholders until real
values are chosen.

```yaml
heat:
  default_color_by: speed      # speed | density, the mode the player opens in
  speed_bands_kmh: null        # null → [events.congestion_speed_kmh, round(0.5 × limit)]
  density_bands: [0.15, 0.40]  # share of time occupied
  occupancy_sample_s: 0.2      # Density sampling interval (§4.1)
```

Also write `"default_color_by"` into `index.json` next to `heat_scale`.

**Implementations:**
- **TypeScript:** new `web/src/overlay/heatScale.ts` with `bandColor(mode, value) →
  "green" | "yellow" | "red"`, where `mode` is `"speed" | "density"`, plus the RGB lookup.
- **Python:** the same function in the server renderer's module (or a small
  `core/heatscale.py`), so `annotate.py` uses identical colours.

The scale is used by the heatmap (§4), the trails (§5.1) and the legend (§5.4).

**Smooth shapes, crisp colours.** The blur in §4.3 smooths the *values*, which gives soft,
lane-shaped edges. The colour is then picked from the three bands, so a band change is a clean
switch from one colour to the next. Never blend two colours into an in-between hue.

---

## 4. Heat grid: the one new data product (fixes G1–G4, R1–R3)

**This replaces what the road-fill layer draws.**
- Keep the existing road-map backend (`core/roadmap.py` `RoadMap`) untouched. Congestion and the
  pedestrian rules depend on it.
- Only **stop drawing** it as the fill.
- If the current fill uses a data file that nothing else reads, leave the writer in place for now
  and report it. Do not delete it without asking.

### 4.1 Worker: new pure module `core/heatgrid.py` (NumPy + OpenCV, already dependencies)

```python
class HeatGrid:
    def __init__(self, frame_w, frame_h, cols=480): ...   # cell_px = frame_w / cols → 8 px at 4K, 4 px at 1080p
    def add_track(self, pts_px, times_s, speeds_kmh, box_w_px, class_name) -> None   # passes + speed (finished tracks)
    def add_frame(self, t_s, ground_pts_px, box_w_px, class_names) -> None          # occupancy / Density (every frame)
    def new_epoch(self, t_s) -> None                       # camera motion reset, same hook as PathMap
    def snapshot(self) -> dict + bytes                     # header + binary arrays, see 4.2
```

**Eligible tracks:** the same rule as PathMap:
- vehicle classes only (no `person`);
- the track moved at least `min_path_frac × diagonal`, so parked vehicles never paint;
- points with edge-cut boxes are dropped.

**Painting.** Call `add_track` once per track, at finalisation, from the same place PathMap is
called.

1. **Smooth the ground points:** centred moving average over 5 points.
2. **Build a per-track footprint mask** on a small region of interest of the grid:
   - join consecutive smoothed points with `cv2.line`;
   - `thickness = max(1, round(0.8 × median box width / cell_px))`, so the line is the vehicle's
     width and covers the lane;
   - **one mask per track**, so a vehicle adds at most 1 pass to a cell.
3. **Per-cell accumulators:**
   - `passes` (uint16): +1 for each cell in the mask. This is the number of vehicles that drove
     over the cell.
   - `speed_sum` (float32): + the vehicle's **local** speed at that place.
     - Rasterise segment by segment with that segment's speed; where segments overlap in one cell,
       use the mean.
     - Use the per-frame live speed series already computed for the overlay, so a vehicle slowing
       for a queue paints the queue cells red.
   - `occ_s` is **not** accumulated here. See "Density: occupied time" below.
4. **No speed available** (speed off or uncalibrated): leave `speed_sum` at zero and set
   `"speed": false` in the header. The browser then disables the Speed option and opens in
   Density (§5.5).

**Density: occupied time, counted once per cell per time interval (`add_frame`).**

`occ_s[cell]` means **how many seconds at least one vehicle was on that cell**. It does **not**
mean the sum of every vehicle's time there. Overlapping footprints must never be counted twice
for the same cell and the same time interval. That includes two vehicles side by side, or a
vehicle and the one queued behind it. Counting them twice would overestimate occupancy, and the
value could even go above 100 %.

This is why occupancy can't be accumulated per track at finalisation: tracks are processed one at
a time there, so overlaps between vehicles can't be seen. Do it per time interval across all
vehicles instead:

1. **Where:** call `add_frame` from the worker's frame loop, after tracking. Give it the tracked
   vehicles of that frame: the same set the overlay chunk stores.
   - Skip `person` and edge-cut boxes.
   - Parked vehicles are included: they really do occupy the road. The painted shape still comes
     from `passes` (moving vehicles only), so parking rows that moving traffic never uses stay
     transparent.
2. **Sampling:** process one sample every `occupancy_sample_s` (default 0.2 s of capture time),
   not every frame, to keep the cost low. `dt` = capture time since the previous sample.
   - If `dt > 1.0 s` (stream gap, skipped segment, new epoch), add nothing for that interval and
     restart from this sample.
3. **Union mask:**
   - Clear one reusable `uint8` mask the size of the grid.
   - For each vehicle, draw its footprint into the **same** mask with `cv2.circle(mask, ground
     point in cells, radius = max(1, round(0.4 × box width / cell_px)), 1, -1)`.
   - The mask is binary, so a cell covered by two or more vehicles is still just `1`.
4. **Accumulate once:**
   - `occ_s[mask == 1] += dt`;
   - and once per sample, `observed_s += dt` (per epoch).
5. **Invariant:** for every cell, `occ_s ≤ observed_s`. Density is therefore always between 0 and
   1.
   - Assert it in tests.
   - In production, clip at `observed_s` and log once if it is ever violated.

**Performance target:**
- `add_track` under 2 ms;
- `add_frame` under 1 ms per sample with 150 vehicles;
- `snapshot` under 30 ms.

Write a test with a generous bound.

### 4.2 Files (written with the overlay data, atomically, every `write_every_s` and at end/stop)

**Header `out/<cam>/overlay/heat.json`:**

```json
{
  "version": 1,
  "cols": 480,
  "rows": 270,
  "cell_px": 8.0,
  "speed": true,
  "complete": false,
  "updated_at_s": 312.4,
  "epochs": [
    {"id": 0, "t_start": 0.0, "t_end": null, "file": "heat_e0.bin.gz", "observed_s": 312.4}
  ]
}
```

**Binary `heat_e<id>.bin.gz`:** gzip of these little-endian arrays, back to back, row-major,
`rows × cols` each:
1. `passes` (uint16),
2. `speed_sum` (float32),
3. `occ_s` (float32).

Load it the same way the overlay chunks' gzip is loaded today.

Add `"heat": true` to `index.json`. Serve the files exactly the way the overlay chunks are
served (same media token).

### 4.3 Browser: drawing the heat (in the existing road-fill layer slot, renamed "Heatmap")

**Two colour modes.** The user switches between them with the "Colour by" control (§5.5).

| Mode | Value per cell | Colour (defaults, §3) | Unit in legend |
|---|---|---|---|
| **Speed** (default) | average speed: `speed_sum / passes` | red < 10, yellow 10–30, green ≥ 30 | km/h |
| **Density** | share of time occupied: `occ_s / observed_s` (both from §4.1) | green < 15 %, yellow 15–40 %, red ≥ 40 % | % of time occupied |

The code reads the real band edges from `index.json`.

**Smoothing (this is what removes G1; do it exactly like this):**
- **Don't** blur the coloured image. Blurring colour with alpha gives dark halos and mixed hues.
- **Do** blur the *numerator* and the *weight* separately on the small grid, then divide:
  - for Speed: `S = gauss(speed_sum)`, `P = gauss(passes)`, `value = S / P` where `P > ε`;
  - for Density: `value = gauss(occ_s) / observed_s`. The kernel is normalised, so the value
    stays between 0 and 1. Use the same `P = gauss(passes)` for alpha
    and the transparency cut, so **both modes paint exactly the same road shape** and only the
    colours change.
  - Use a separable Gaussian with σ = 1 cell and a 5-tap kernel, in JS on `Float32Array`
    (130 k cells is cheap).
- **Alpha from coverage:** `alpha = 0.25 + 0.5 × min(1, log1p(P) / log1p(p90(P)))`, multiplied by
  the layer opacity setting (default 85 %).
  - Cells with `P < 0.3` are transparent. That gives soft lane edges and no paint off-road.
- Write an `ImageData` at grid resolution, put it on an offscreen canvas, and draw it scaled to
  the video size with `imageSmoothingEnabled = true` (bilinear).
- **Cache the bitmap.** Keep one cached bitmap per mode, so switching back and forth is instant.
  Rebuild a bitmap only when the data or opacity change, never per frame. Per frame it's a
  single `drawImage`.

**Time behaviour (R3):**
- Show the **whole-epoch map** at every playback time, as the reference does.
- While processing is running it grows as new `heat.json` updates arrive. Poll on the same
  cadence as `paths.json`.
- If the playhead is in an epoch other than the one drawn, swap to that epoch's file.
- With no epoch at all, show the existing "Paths paused: camera moving" note.

**Class filter:** the heat grid is not split by class in this version. Say so in the layer's
tooltip ("Heatmap shows all vehicles"). Don't add per-class arrays.

**Server render:** port the same steps to `core/annotate.py`:
- same blur maths;
- `cv2.resize(..., INTER_LINEAR)`;
- alpha-blend.

---

## 5. Trails, path badges, clean view, legend

### 5.1 Trails (fixes G5, R5)

**Length:** a setting of 1 / 3 / 5 s, default **3 s**.
- Use the frames the loader already keeps for trails.
- If it keeps fewer than 3 s, extend the buffer for that track only, within the chunks that are
  already loaded.

**Smoothing:**
- Take the ground points (bottom-centre) over the trail window and drop edge-cut points.
- Apply a centred moving average over 5 points (fewer at the ends).
- Draw as a smooth curve: quadratic curves through the midpoints (`quadraticCurveTo`), or
  Catmull-Rom.

**Colour:** trails follow the same "Colour by" mode as the heatmap (§5.5), so the screen never
shows two meanings at once.
- **Speed mode:** each short piece of the trail is coloured by the live speed at that point,
  using the speed bands. A vehicle that slows into a queue changes from green to yellow to red
  along its trail.
- **Density mode:** each piece is coloured by the density of the heatmap cell under it. Look it
  up in the cached Density values; don't compute anything new.
- In both modes there is no blending between the three colours.

**Style:**
- width `max(2, displayWidth / 640)` px (about 3 px at 1920 display, 6 px in a 4K export);
- round caps and joins;
- a 1 px darker outline underneath (`rgba(0,0,0,0.35)`), drawn first;
- older points fade, alpha ramping 0.35 → 1.0.

**People:** pedestrian trails off by default (setting), or a thin grey line.

**Server render:** same smoothing and colours. Use `cv2.polylines` per piece, with `LINE_AA`.

### 5.2 Path badges (fixes G7; keep the v1 feature)

- When the Paths layer is on, draw each route's polyline faintly:
  - 2 px, `rgba(255,255,255,0.55)`;
  - over a 3 px `rgba(0,0,0,0.35)` outline;
  - with an arrowhead at the end.
- **Anchor each badge on its polyline.** Use the v1 label placement (50 % of arc length, then
  35/65/20/80 % to avoid overlaps), so the count visibly belongs to a path.
- Keep the badge content and modes (Total / Now / Both / Off).
- Badge style: dark pill, white text, and the path's arrow icon (keep the current icon).

### 5.3 "Clean view" preset (fixes G6, R6)

Add a **Clean view** button in the layer panel.

**Switching it on** sets:
- on: Heatmap (in the current "Colour by" mode; the preset does not change the mode), Trails,
  Path badges;
- off: boxes, zone outlines, count lines, congestion overlay and its label, info card;
- the vehicle label toggles keep whatever state they are in.

**Switching it off** restores the toggles exactly as they were before.

It only changes toggles. Nothing is removed from the code. If layer state is persisted, persist
the preset state the same way.

**Exports:** both renderers honour the current layer state. That already happens for the browser
export. Check that the server render request carries the layer set.

### 5.4 Legend

- Show three colour chips bottom-left whenever the Heatmap or the trails are on. It is not a
  gradient bar.
- The title shows the current mode, and the chips change with it:
  - **Colour by speed:** 🟩 `≥ 30 km/h` · 🟨 `10–30 km/h` · 🟥 `< 10 km/h`
  - **Colour by density:** 🟩 `< 15 % occupied` · 🟨 `15–40 %` · 🟥 `≥ 40 %`
- Use the real band edges from `index.json`, not these defaults.
- Include it in exports (both renderers).

### 5.5 "Colour by" option: Speed / Density (new UI option)

The user wants to see the colour-coded paths by **(1) vehicle speed** or **(2) vehicle/traffic
density**.

**Control:**
- A two-option segmented control labelled **"Colour by: Speed | Density"**.
- Put it in the Heatmap layer's settings, next to the Heatmap toggle, where it is visible
  without opening a menu.
- Show it whenever `index.json` has `"heat": true`.

**Default:** `default_color_by` from `index.json` (`speed` unless the camera config says
otherwise).
- If the header says `"speed": false`, open in Density, and grey out "Speed" with the tooltip
  "No speed calibration for this video".

**What it changes, together and instantly, with no re-processing:**
1. the heatmap colours (§4.3);
2. the trail colours (§5.1);
3. the legend (§5.4).

The path badges, boxes, speed labels and every other layer are unaffected.

**Tooltips on the two options:**
- Speed: "Average speed of vehicles on this part of the road".
- Density: "How much of the time this part of the road was occupied by vehicles. Queues show as
  red".

**Persistence:** remember the choice the same way the existing layer toggles are remembered. If
they aren't persisted, don't persist this either.

**Exports:**
- The browser export uses the current mode automatically.
- The **server render request must carry the mode** (`color_by: "speed" | "density"`), and
  `annotate.py` must use it. Default `speed` if it's missing, so old requests still work.

**Only one colour selector.** v1 may have added a "Colour by: Density now / Total vehicles"
control to the Paths popover. If it exists, report it in Phase 0 and ask the user whether to
remove it in favour of this one. Don't leave two "Colour by" controls on screen without asking.

---

## 6. Do not change

- Speed labels: their text, format, style and position.
- Speed computation, stored speeds (km/h×10), DB and CSV values, Analytics numbers.
- Counting, OD, congestion detection rules, events, evidence clips.
- `RoadMap` behaviour, which congestion and pedestrian rules use.
- The overlay chunk format.
- Existing layer toggles: you may add new ones and the preset, but don't remove any.
- No new Python or JS dependencies.

---

## 7. Phases and acceptance criteria

Report after each phase with before/after frames from the same clip at 3 s, 30 s and 53 s.

**Phase 0: diagnosis.** Deliver the mapping table from §2. No code changes.

**Phase 1: shared scale and trails** (§3, §5.1, §5.4 for speed).

Done when:
- trails are smooth, 3 s long and speed-coloured;
- the browser export and the server render match.

**Phase 2: heat grid and the "Colour by" option** (§4, §5.4, §5.5).

Done when:
- **at 100 % zoom on the 4K export there are no stair-step edges**;
- paint appears only where moving vehicles drove: no paint on footpaths, parking rows or
  buildings;
- in Speed mode, through lanes, queues and turns show different colours, consistent with the
  trail colours of vehicles there;
- in Density mode, the queue at a signal or stop line is red and free-flowing exits are green;
- switching Speed ↔ Density changes the heatmap, trails and legend together, instantly, with no
  re-processing. The painted road shape is identical in both modes;
- a video without speed calibration opens in Density, with Speed greyed out;
- browser and server downloads made in Density mode both show Density colours;
- the heat draw costs ≤ 2 ms per frame in the browser (cached bitmap);
- worker FPS drops ≤ 3 % on `tools/benchmark`;
- the server render matches.

**Phase 3: path badges on lines, Clean view** (§5.2, §5.3).

Done when:
- every badge sits on a visible path line;
- Clean view on our clip looks like R6: heat, trails and badges (plus the labels) only;
- toggling Clean view off restores the previous layer state.

**Tests (Python):** new `tests/test_heatgrid.py`:
1. A straight track paints a band about `0.8 × box width` wide.
2. One track adds at most 1 pass per cell.
3. Two tracks at 20 and 40 km/h over the same cells → mean 30.
4. A slow segment paints lower speed than a fast segment of the same track.
5. `person` and parked tracks paint nothing.
6. `new_epoch` starts an empty grid and closes the old epoch.
7. A binary round-trip gives the same arrays.
8. The performance bound.
9. Band mapping, with the default bands:
   - speed 9 → red, 10 → yellow, 29 → yellow, 30 → green;
   - density 0.1 → green, 0.2 → yellow, 0.5 → red.

   Only the three colours are ever returned.
10. Density accumulation: a vehicle standing still on cells for 10 s adds about 10 s of `occ_s`
    to those cells. A fast vehicle adds well under 1 s per cell.
11. **No double counting of overlapping footprints:** two vehicles occupying the same cell at the
    same time for 10 s → that cell gets **about 10 s** of `occ_s` (within ±0.3 s), **not 20 s**.
    Set it up with two stationary vehicles whose footprints overlap on a known cell, fed through
    `add_frame` at 30 fps for 10 s of capture time.
12. Invariant: after a random mix of overlapping, moving and stationary vehicles,
    `occ_s ≤ observed_s` for every cell. A `dt` gap above 1 s adds nothing.

If the web app has a test runner, add tests for `bandColor` and the blur-and-divide function.
Otherwise rely on the type check and build.

---

## 8. Known limits (tell the user; don't try to solve them here)

- **Short clips give thin heatmaps.** A 54 s clip has far fewer trajectories than the reference.
  The blur and the coverage alpha hide most of the gaps, but lanes with only 1–2 vehicles will
  still look faint. That is honest, not a bug.
- **Camera motion resets the heatmap** (new epoch). A slowly drifting hover that stays under the
  3 % motion threshold can smear the heat slightly. Ground-coordinate heatmaps from telemetry
  would fix that and are a separate future task.
- **The heatmap is not filtered by class** in this version.
