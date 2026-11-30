# Plan: Traffic Paths layer (density-coloured paths with vehicle counts)

> **Status 2026-11-26: built, with a changed design, as the "Road density" layer.** The user asked
> for one area per **direction of traffic** on normal roads and at junctions (no lanes). Each area
> is drawn as a **soft, see-through colour wash over the whole road area** of that direction,
> instead of a line along a route. Its colour comes **only from measured occupancy** (the share of
> each stretch covered by vehicles; never speed). There is a count badge per direction.
>
> What was built:
> - `core/roadsections.py`: learns the areas from the overlay data and holds the occupancy maths.
> - `services/roadsections.py`: writes `overlay/sections.json`. The worker calls it every 30 s and
>   at the end; older runs use the player's "Build road density" button.
> - `web/src/overlay/sections.ts`: the browser copy of the occupancy maths.
> - The Run player: a toggle, count and averaging options, opacity, a legend, a hover card, and
>   click to highlight.
> - The server download (`services/render.py`).
> - `tests/test_roadsections.py`.
>
> See `docs/PROJECT_OVERVIEW.md` §4.11. The route-based plan below is kept for reference and is
> superseded.

---

## Original plan (superseded)

*Implementation brief for traffic-ai. Written 2026-11-26 against `docs/PROJECT_OVERVIEW.md`
(same date). Hand this whole file to the implementing session. Suggested location in the repo:
`docs/PLAN_TRAFFIC_PATHS.md`.*

---

## 0. Instructions for the implementing session (read first)

1. **Read before coding**: `docs/PROJECT_OVERVIEW.md`, then the files listed in §6 ("Files to
   read first"). The overview describes the code at a high level. Real function and class names
   may be different. Where this plan and the code disagree, **follow the code's existing
   patterns**. Write down the difference in your summary at the end; do not quietly redesign.
2. **Scope is strict.** Build only what this plan lists. Do not refactor unrelated code, rename
   things, change the overlay chunk format, change line counting, OD, congestion or any existing
   event, or "improve" nearby code. If something here seems to need a change outside the listed
   files, stop and ask.
3. **Keep the design rule**: the GPU worker stores numbers only. It never draws and never
   re-encodes video. The browser draws.
4. **Work phase by phase** (§9). Finish each phase, run the tests, and report before you start
   the next one. Phase 3 is optional: do it only when asked.
5. All existing tests must still pass: `./run.sh -m pytest -q` (173 tests today). The web build
   must pass too (`npm run build` in `web/`, or whatever `package.json` defines).

---

## 1. What we are building (target behaviour)

A new **"Paths"** layer in the Run-page player, drawn over the original video like the other
layers:

- **Paths** are the routes vehicles actually drive, for example "north approach → east exit" or
  "straight through on the main road". They are **learned automatically** from finished vehicle
  tracks. The user does not draw them.
- Each path is drawn as a smooth line along the road. **Its colour shows vehicle density**:
  - green = free,
  - yellow = medium,
  - red = dense / queued.

  The colour **changes along the path**: the stretch with a queue at the stop line turns red
  while the free-flowing exit stays green. It updates as the video plays.
- A **count badge** on each path shows how many vehicles used it, for example `[ 128 ]`. The
  user can switch what the badge shows:
  - **Total**: vehicles that have used this path up to the current video time (it rises as the
    video plays and is correct after a seek).
  - **Now**: vehicles on the path at this moment.
  - **Both**: `128 · now 6`.
  - **Off**.
- A small arrowhead at the end of each path shows its direction.
- It is **flexible to view**:
  - a layer toggle;
  - a settings popover with colour mode, badge mode, density window, minimum vehicles per path,
    opacity and "width by volume";
  - a legend;
  - a hover tooltip;
  - click a path to highlight it and dim the others.

  The existing class filter also applies to paths (for example "only buses").

Static camera only. While the camera is moving (drone flying), the layer hides and shows "Paths
paused: camera moving". See §11.

---

## 2. Concepts and definitions (use these exact meanings)

| Term | Definition |
|---|---|
| **Ground point** | Bottom-centre of the vehicle's box, in image pixels. This is the same point the speed code uses. |
| **Eligible track** | A finished track whose stable class is a vehicle (not `person`). Its smoothed ground-point path is at least `min_path_frac × frame diagonal` long, so parked vehicles never qualify. Frames where the box is cut by the frame edge are excluded, as the speed code already does. |
| **Path (route)** | A cluster of eligible tracks that follow the same line in the same direction. It is stored as a representative polyline in image pixels, plus a member list. |
| **Member** | An eligible track assigned to exactly one path. **Total counts are exclusive**: each vehicle counts on one path only. |
| **Corridor** | The band within `corridor_px` of a path's polyline. It is used for "Now" counts and density. |
| **Now on path** | Vehicles in the current frame whose ground point is inside the corridor, and whose heading agrees with the path's direction (or who are stationary). **A vehicle on a stretch shared by two paths counts toward both**, for example a common approach before a left/straight split. That is physically right for density. The tooltip text must say so. |
| **Density (per segment)** | Mean number of vehicles present in a segment over the last `W` seconds (default 5 s), divided by the segment length in km → **veh/km**. If no metre scale exists, use **occupancy** instead: vehicles × median vehicle length (px) / segment length (px), from 0 to 1. |
| **Epoch** | A period of stable image geometry. A new epoch starts when `roadmap.CameraMotion` resets the learned state. Paths from one epoch are never shown in another. |

---

## 3. Architecture

```
worker (per frame, existing)                         browser (new drawing only)
──────────────────────────────                       ─────────────────────────────────────────
… → track finalised ──► PathMap.add_track()          loader.ts: fetch paths.json (poll while running)
                         (core/pathmap.py, pure)              │
      every write_every_s / end of run / stop                 ▼
                         PathMap.snapshot() ──► overlay.py   pathsCompute.ts (pure):
                         writes out/<cam>/overlay/paths.json   - total count at time t (members)
                         (atomic: tmp file + rename)           - now count + segment density from the
                                                                 overlay boxes already loaded for [t-W, t]
                                                              │
                                                              ▼
                                                     draw.ts: drawPaths() under the vehicle boxes
```

**Split of work:**

- The **worker** decides *which paths exist and who belongs to them*. This needs whole finished
  tracks, so it belongs server-side.
- The **browser** computes everything that depends on the playback time: Total at time t, Now,
  and density. It uses the per-frame boxes the overlay loader already has. No new per-frame data
  is written.

---

## 4. Backend design

### 4.1 New module `core/pathmap.py` (pure, no I/O, NumPy only, no new dependencies)

```python
class PathMap:
    def __init__(self, cfg: PathsConfig, frame_w: int, frame_h: int,
                 to_ground_m: Callable[[np.ndarray], np.ndarray] | None): ...
    def add_track(self, key, class_name: str, pts_px: np.ndarray, times_s: np.ndarray,
                  speed_kmh: float | None, origin_arm: str | None, dest_arm: str | None) -> None: ...
    def new_epoch(self, t_s: float) -> None:            # camera motion reset
    def snapshot(self, now_video_s: float, complete: bool) -> dict:   # JSON-ready, see §5
```

- `to_ground_m` maps image pixels (N×2) to ground metres (N×2). Pass the converter the speed
  code already uses (telemetry ray cast, homography, metres per pixel, or car-size scale). If
  speed is off or uncalibrated, pass `None`, and then `length_m` / `cum_m` are `null`. **Do not
  write a new calibration path.**
- `key` is the same vehicle identifier that `timeline.json` uses for vehicles, so the browser
  can link a member to its vehicle card. It must stay unique across stream reconnects; reuse
  whatever the vehicles table uses.

**`add_track` algorithm:**

1. **Preprocess.**
   - Drop edge-cut points.
   - Smooth with a centred moving average (window 5 points).
   - Compute the arc length. If it is below `min_path_frac × diag`, return (not eligible).
   - Drop `person` and any non-vehicle class.
2. **Resample** by arc length to `resample_points` (24) → `P` (24×2). Compute the unit heading
   of each point (forward difference).
3. **Distance from track to path** (asymmetric, so a **fragment** of a path still matches it).
   For a path polyline `R` (dense, `route_points` = 48):
   - `d_i` = distance from `P[i]` to the nearest segment of `R`;
   - `cos_i` = dot product of the track heading and that segment's heading;
   - `d = mean(d_i)`;
   - `dir_ok = mean(cos_i) >= direction_min_cos`.

   Vectorise this: point-to-all-segments distances in one NumPy expression.
4. **Assign.** Among paths in the current epoch with `dir_ok` and `d <= match_dist_px`, choose
   the smallest `d`. Append the member. If none match, create a new path whose polyline is `P`
   resampled to 48 points.
5. **Member record**: `(key, class_idx, t_enter, t_exit, speed_kmh×10 int)`.
   - `t_enter` and `t_exit` are the first and last track times in video seconds (the same clock
     as `timeline.json`).
   - `class_idx` is the index into the class list in `index.json`.

**Maintenance, run inside `snapshot()` before serialising:**

- **Representative polyline.** Take the members whose length is at least 0.8 × the longest
  member's length (at most the 50 most recent). Their medoid, by the symmetric mean of the two
  directed distances above, becomes the path's polyline. Store each member's resampled `P`
  internally for this; it is never written out.
- **Merge pass.**
  - Order paths shortest first.
  - If path A matches path B (step 3, A→B, using A's polyline as the "track"), move A's members
    into B and delete A. B keeps its ID.
  - Repeat until no change.
- **corridor_px** = max(`match_dist_px`, 0.6 × median box width of the members). Record the
  box width when adding each member.
- **minor** = `len(members) < min_members`.
- **length_m / cum_m**: apply `to_ground_m` to the polyline, then take the cumulative distance.
  Round to 0.1 m.
- **Arms.** If arm zones exist and the worker already knows a track's first and last arm (the
  same data that feeds the OD matrix), pass them in. The path stores the most common
  origin/destination pair among its members. Otherwise both are `null`. **Do not change the OD
  logic.**

**Determinism:** the same input must give the same output. No randomness. Ties go to the lower
path ID.

**Performance target:** `add_track` under 1 ms with 100 paths. `snapshot` under 50 ms with
100 paths and 5 000 members. Add a test with a generous bound.

### 4.2 Config: `core/config.py`

Add an optional `paths` block (a pydantic model with defaults) to the camera schema. Existing
YAMLs must still validate unchanged.

```yaml
paths:
  enabled: true
  resample_points: 24
  route_points: 48
  match_dist_frac: 0.02        # × frame diagonal → match_dist_px (about 44 px at 1080p)
  direction_min_cos: 0.8
  min_path_frac: 0.06          # × frame diagonal; shorter tracks are not counted on any path
  min_members: 3               # paths with fewer members are "minor" (hidden by default in the UI)
  write_every_s: 10
  density_bands_veh_km: [25, 60]     # PLACEHOLDER: green < 25 ≤ yellow < 60 ≤ red
  occupancy_bands: [0.15, 0.40]      # used when there is no metre scale
```

The density bands are placeholders, like the PCU and LOS values. Say so in a comment.

### 4.3 Worker integration: `services/worker.py`

- **Construct** `PathMap` when the pipeline starts, if `cfg.paths.enabled`. Use the frame size
  and the existing pixel→metre converter.
- **At the step where a track is finalised** (the same place its vehicle row is written), call
  `add_track(...)`:
  - pass the smoothed ground-point trajectory that the stored-speed fit uses (do not build a
    second history);
  - pass the stable class, the stored speed and the first/last arm if available.
- **On camera-motion reset** (where the road map, congestion and history are reset), call
  `pathmap.new_epoch(t)`.
- **Write `paths.json`:**
  - every `write_every_s` of video time, through the overlay writer (§4.4);
  - and always at end of run, on stop and on interrupt, with `complete: true` at a normal end.
- This must never block the frame loop longer than the snapshot itself takes. If the overlay
  writer already writes on a background thread, use that thread.
- A failure inside PathMap must not crash the worker. Log it once, disable paths for the run and
  continue.

### 4.4 Overlay writer: `services/overlay.py`

- Add `write_paths(snapshot: dict)`. Serialise compactly (`separators=(",", ":")`) to
  `out/<cam>/overlay/paths.json`.
- Write atomically: write `paths.json.tmp`, then `os.replace`.
- Add `"paths": true` to `index.json` when enabled, so the browser knows to fetch the file.
- Live sessions: write into the same per-session overlay folder the live worker already uses.

### 4.5 API: `api/main.py`

- Check how the overlay files (`index.json`, `timeline.json`, chunks) are served, and with which
  media-token check.
- If a generic file route already serves the overlay folder, **nothing changes**.
- If there is an allow-list of file names, add `paths.json`. Use the same caching headers as
  `timeline.json` (it changes during a run, so no long cache).

---

## 5. `paths.json` format (version 1)

```json
{
  "version": 1,
  "updated_at_s": 312.4,
  "complete": false,
  "frame": {"w": 1920, "h": 1080},
  "metric": "veh_per_km",
  "density_bands": [25, 60],
  "occupancy_bands": [0.15, 0.40],
  "epochs": [
    {
      "id": 0,
      "t_start": 0.0,
      "t_end": null,
      "routes": [
        {
          "id": "e0r3",
          "polyline": [[412, 980], [430, 941]],
          "cum_m": [0.0, 3.9],
          "length_px": 812,
          "length_m": 76.3,
          "corridor_px": 30,
          "origin_arm": "north",
          "dest_arm": "east",
          "minor": false,
          "members": [["v123", 0, 12.48, 19.02, 342]]
        }
      ]
    }
  ]
}
```

- `metric` is `"veh_per_km"` when `cum_m` is available, otherwise `"occupancy"`.
- `polyline` points are integer pixels. `cum_m` is `null` without a metre scale.
- The example `polyline`, `cum_m` and `members` are shortened. Real ones have 48 points and many
  members.
- Each member row is `[key, class_idx, t_enter, t_exit, kmh×10]`.
- Members are sorted by `t_enter`. Times are rounded to 0.01 s.
- Path IDs are stable across snapshots, except when a path is merged away. The browser must cope
  if a selected path disappears.
- Expected size: about 30 bytes per member, so about 150 KB for 5 000 vehicles. Acceptable.

---

## 6. Frontend design (`web/src/`)

**Files to read first:**

- `components/OverlayPlayer*`: layer toggles, filters, the vehicle card, how a frame is drawn.
- `overlay/loader.ts`: how `index.json`, `timeline.json` and chunks load, the media token,
  polling while a job runs, how past frames are kept for trails.
- `overlay/draw.ts`: coordinate scaling, colour constants (reuse the LOW/MEDIUM/HIGH congestion
  colours), drawing order.
- `overlay/export.ts`: confirm that it calls the same draw function, so the export includes
  paths for free.

### 6.1 Loading: `overlay/loader.ts`

- `loadPaths(cam)`: fetch `paths.json` the same way `timeline.json` is fetched (same token, same
  base URL), only if `index.json` says `paths: true`.
- While the job runs, re-fetch on the same cadence as the timeline refresh. Stop when
  `complete: true`.
- Add TypeScript types `PathsFile`, `PathEpoch`, `PathRoute` and `PathMember` (tuple).

### 6.2 Pure computation: new `overlay/pathsCompute.ts`

No DOM access, so it can be unit-tested.

- **`activeEpoch(paths, t)`** → the epoch with `t_start ≤ t < t_end` (or `t_end` null).
  `null` means hide the layer.
- **`totalAt(route, t, classFilter)`**: count members with `t_enter ≤ t` that pass the class
  filter. Members are sorted, so use binary search on `t_enter` and then filter by class.
  - Implementer note: counting at `t_enter` makes the badge rise as the vehicle starts along the
    path. Keep this choice in one place, so it is a one-line change if we prefer `t_exit`.
- **`buildSegments(route)`**: split the polyline into about 12 segments by arc length, with each
  segment at least 30 px. Each segment keeps:
  - its vertex range,
  - its length in px,
  - its length in m, from `cum_m`, or null.

  Cache the result per route ID and polyline version.
- **Point-in-corridor test**: distance from the ground point to the segment polyline must be
  ≤ `corridor_px`. Check the route's bounding box first (padded by `corridor_px`).
- **Heading of a box at time t**: use the same track's ground point about 0.5 s earlier, from
  the frames the loader already holds (the same data trails use).
  - If it moved less than 0.15 × the box height, the vehicle is **stationary**: accept it on
    distance alone, because queued vehicles must count for density.
  - Otherwise require `cos ≥ direction_min_cos` against the segment heading. Use 0.8 if the
    config value is not exposed.
- **`nowOnRoute(route, boxesAtT, classFilter)`** → count of vehicle boxes (not `person`) inside
  the corridor with a compatible heading.
- **`segmentDensity(route, framesInWindow, classFilter)`**:
  - for each segment, the mean count per frame over the frames in `[t − W, t]`;
  - divided by `length_m / 1000` → veh/km;
  - or, for `occupancy`, by `length_px`, multiplied by the median box length.
  - Recompute at most every 200 ms of wall time and on every seek, not on every animation frame.
- **`densityColour(value, bands)`** → green / yellow / red, using the existing palette.
  - Optional linear blend within ±10 % of each band edge, for smooth gradients.
- **`volumeColour(total, allTotals)`**: by tercile of totals among the visible paths, so the
  quietest third is green and the busiest third red.
- **`labelPositions(routes)`**: try 50 % of arc length, then 35, 65, 20 and 80 %. Choose the
  first spot where the badge box does not overlap a badge already placed. If none is free, use
  50 %.

### 6.3 Drawing: `overlay/draw.ts`

Add `drawPaths(ctx, state, opts)`. Call it **after zones and before boxes**, so the paths sit
under the vehicles.

**Line:**

- Draw each segment as a stroked polyline with round joins and caps.
- Width is 5 px at display scale.
- With "Width by volume", width is 3–14 px ∝ √(total / max total).
- A thin dark outline under each line keeps it visible on bright roads.
- Opacity comes from the settings.

**Colour mode:**

- **Density now** (default): per-segment colour from `segmentDensity`.
- **Total vehicles**: the whole path in `volumeColour`.

**Arrowhead** at the polyline end, in the path colour.

**Badge:**

- A rounded pill with dark fill, white text and a border in the path colour, at
  `labelPositions`.
- Text depends on the badge mode: `128` / `now 6` / `128 · now 6`.
- If the path has origin/destination arms, the tooltip (not the badge) shows `north → east`.

**Selection:**

- When a path is selected, draw the others at 25 % opacity and the selected one with a
  highlight outline.

**Hidden paths:**

- Minor paths are hidden unless "Show minor paths" is on.
- Paths are also hidden when their total at time t is below the minimum-vehicles slider.

**No active epoch:** hide all paths and show a small top-left note: "Paths paused: camera
moving".

### 6.4 Player UI: `components/OverlayPlayer`

- **Layer toggle "Paths"**, next to the existing layers. Default on if `paths.json` exists.
- **Paths settings popover** (a gear next to the toggle):

  | Control | Options | Default |
  |---|---|---|
  | Colour by | Density now / Total vehicles | Density now |
  | Badge | Total / Now / Both / Off | Total |
  | Density window | 2 s / 5 s / 15 s | 5 s |
  | Min vehicles per path | slider from 1 to the largest total | 3 |
  | Show minor paths | on / off | off |
  | Width by volume | on / off | off |
  | Opacity | 30–100 % | 85 % |

- **The existing class filter applies** to Total, Now and density.
- **Legend** (bottom-left when the layer is on):
  - three colour chips with band labels, for example `< 25`, `25–60`, `> 60 veh/km`;
  - in occupancy mode: "relative (no distance scale)";
  - in volume mode: "quietest → busiest".
- **Hover tooltip**, using the same hit test as the corridor, for the nearest path:
  - name (`north → east`, or `Path 3`);
  - total by class at time t;
  - now;
  - mean stored speed of its members so far;
  - density of the hovered segment;
  - the shared-stretch note from §2.
- **Click** a path to select it (click again or press Esc to clear). The tooltip stays pinned
  and shows a "Vehicles on this path" list of member keys up to time t. Clicking a member opens
  the existing vehicle card.
- **Persistence**: store the settings the way the existing layer toggles are stored. If they use
  localStorage, wrap it in try/catch. If they are not persisted, don't persist these either.

### 6.5 Export

- **Browser (WebCodecs) download**: it should include the paths automatically if `export.ts`
  uses `draw.ts` with the current layer state. Verify this.
- **Server-side render** (`services/render.py` + `core/annotate.py`): **not in Phases 1–2.**
  Until Phase 3, the server render simply leaves the Paths layer out. Show a one-line note in
  the download dialog when the server path is used: "Paths layer not included in server render".

---

## 7. Edge cases

| Case | Expected behaviour |
|---|---|
| Vehicle parked the whole video | Not eligible: path too short. It does count in "Now" and density if it stands in a corridor. This is correct: it occupies the road. |
| Vehicle waiting at a signal | Stationary, so it counts in density. That is what makes the queue stretch red. |
| ID switch splits one vehicle into two tracks | Both fragments match the same path, so Total over-counts by one. Accept this; it is a known tracker limit, like elsewhere. The fragment that is too short is excluded. |
| Two lanes, same direction | Usually one path (within `match_dist`). Intended: a path is a movement, not a lane. |
| Opposite directions on the same road | Separate paths: the heading check fails. |
| Left turn and straight share an approach | Two paths. "Now" and density on the shared stretch count toward both. Totals stay exclusive. |
| Pedestrians | Never members, never in "Now" or density. |
| Camera moves (more than 3 %) | New epoch. The old paths are hidden for times in the new epoch, and the new epoch starts empty. |
| Live stream reconnect (`stream_gap`) | Same epoch, since the image geometry is unchanged. Member keys stay unique. |
| Processing still running | Paths appear and update every `write_every_s`. Totals may lag the playhead by up to about 10 s, plus the track duration. Acceptable. |
| Partial run (`start_s` / `end_s`) | Times are video time, so it works unchanged. |
| No calibration, speed off | `metric = occupancy`. The legend says "relative". |
| `paths.enabled: false`, or an old run without `paths.json` | The layer toggle is not shown. No errors. |

---

## 8. Tests

### 8.1 Python: new `tests/test_pathmap.py`

Use synthetic tracks only; no video.

1. Two straight parallel tracks in opposite directions, 10 vehicles each → 2 paths with 10
   members each.
2. Ten vehicles in the same direction, offset within 20 px → 1 path.
3. A fragment covering 40 % of an existing path → assigned to that path, no new path.
4. Straight vs left turn sharing the first 40 % → 2 paths, with the correct split of members.
5. A short or stationary track → not added.
6. A `person` track → not added.
7. Merge pass: a short path created first, then long tracks that contain it → one path after
   `snapshot()`. The surviving ID is the longer path's.
8. `new_epoch` → later tracks go to epoch 1. Epoch 0 gets its `t_end`.
9. Determinism: shuffle the order of independent tracks → identical paths.
10. `to_ground_m` given as a constant metres-per-pixel → `length_m` is correct within 1 %.
    `None` → `cum_m` is null and `metric` is `occupancy`.
11. Snapshot JSON round-trip: valid keys, members sorted, times rounded.
12. Performance bound (generous): 100 paths and 5 000 members → snapshot under 0.5 s.

### 8.2 Integration

Extend the existing worker or integration test that runs a short sample clip. Assert that
`paths.json` exists, that `version == 1` and `complete == true`, and that the member total is no
greater than the number of vehicle rows.

### 8.3 Frontend

- If `web/` already has a test runner (vitest or jest), add `pathsCompute.test.ts` for
  `totalAt`, `activeEpoch`, the corridor test, `densityColour` and label placement.
- If it does not, **do not add a test framework**. Rely on the type check, the build and the
  manual QA below.

### 8.4 Manual QA (use `configs/cameras/drone_roundabout_demo.yaml` or a junction clip)

1. Process the clip. The Paths toggle appears, and paths follow the visible roads in both
   directions.
2. Play: queues at the approaches turn yellow/red and free exits stay green. Seek back and
   forth: totals go down and up correctly.
3. Badge modes, colour modes, the window, the min-vehicles slider and minor paths all work. The
   class filter "bus" changes the totals.
4. Hover and click a path: the tooltip, dimming and member list work, and a member opens the
   vehicle card.
5. Browser download with Paths on: the paths appear in the MP4.
6. Clip with camera motion: "Paths paused: camera moving", then new paths.
7. A run from before this feature still plays with no errors.

---

## 9. Phases and acceptance criteria

**Phase 1: backend** (`core/pathmap.py`, `core/config.py`, `services/worker.py`,
`services/overlay.py`, `api/main.py` only if needed, `tests/test_pathmap.py` and the integration
test).

Done when:

- `paths.json` is written during and at the end of a run;
- every test in 8.1 and 8.2 passes;
- the full suite passes;
- worker FPS on the benchmark clip drops by no more than 2 % (measure before and after with the
  existing `tools/benchmark`).

**Phase 2: frontend** (`loader.ts`, new `pathsCompute.ts`, `draw.ts`, `OverlayPlayer`, and
`export.ts` only if needed).

Done when:

- manual QA steps 1–7 pass;
- the web build passes;
- playback of a 1080p clip with Paths on stays smooth (no visible stutter at 1×).

**Phase 3: optional, only when asked.**

- (a) Setup → Settings: a "Traffic paths" section for `enabled`, `min_members` and the density
  bands.
- (b) Server-side render support: port `drawPaths` to `core/annotate.py`.
- (c) Analytics page: a paths table (path, origin→destination, total by class, mean speed) and a
  CSV export.

---

## 10. Out of scope (do not do)

- Do not change line counting, the OD matrix, congestion, events, DB tables or continuous
  aggregates.
- Do not add new database tables or Redis fields.
- Do not write new per-frame data to the overlay chunks.
- Do not add a new Python or JS dependency.
- Do not draw paths for a moving camera (see §11).
- Do not add a lane-level path network or user-drawn paths.

---

## 11. Known limits (document them in `PROJECT_OVERVIEW.md` §11 when the feature ships)

- Paths live in **image pixels**, so they work only while the camera is still. Moving-drone
  support would need paths stored in ground coordinates (from the telemetry ray cast) and
  projected back into each frame. This is a separate future task.
- An ID switch can over-count a path total by one vehicle.
- The density bands are placeholders until real values are chosen.
- On shared stretches, "Now" and density count a vehicle toward each path that uses the stretch.
