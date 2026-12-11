# KOEL assembly guidance

A camera watches an operator fit parts onto an assembly board. The system tells the
operator what to fit next, halts on a mistake, verifies each step and reports every build.

It is built in three layers. Only the **perception** layer knows about cameras and models;
the other two are generic and are configured per assembly by YAML files.

```
camera frame
   │  undistort (lens calibration) → rotate (station config)
   ▼
PERCEPTION  detector → board corners → BoardLocker → spot positions in the image
   │        detections assigned to spots → readings per spot        (observations only)
   ▼
EVENTS      AssemblyPlaced, TargetObserved, ReviewDecision, SourceFault, ...
   │        EventQueue: reorders by capture time, drops duplicates
   ▼
STATE ENGINE  target states → step states → issues → control state   (decides)
   │
   ▼
operator panel (message, stack light, buzzer)  +  build report (JSON)
```

Perception never decides whether something is right or wrong; it reports what it sees.
The engine decides, from the procedure config, and is fully deterministic: the same
events always give the same result.

---

## 1. Status

| Area | Status | Where |
|---|---|---|
| Config schema and strict loader | **Done**, tested | `src/koel_guidance/config/` |
| Real board configs (MSL board, 20 spots, 5 steps) | **Done**; P1 x-values and the y line need re-measuring (§8) | `configs/assemblies/`, `configs/procedures/` |
| Event types and reorder queue | **Done**, tested | `src/koel_guidance/events/` |
| State engine | **Done**, tested (POC scenarios 1–11 and more) | `src/koel_guidance/engine/` |
| Build report | **Done** | `src/koel_guidance/ledger/report.py` |
| Simulator (scripted builds → events) | **Done** | `sim/simulator.py` |
| Board locator (corners → homography → spots) | **Done**, tested and checked on real images | `src/koel_guidance/perception/assembly_locator.py` |
| Camera calibration (lens distortion) | **Done**: calibrated `fixed_top` | `scripts/calibrate_camera.py`, `configs/stations/fixed_top_calibration.yaml` |
| Object detector (`models/koel_det_model_v2.pt`, YOLO26-m, 27 classes) | **v2 trained**; tested on empty-board images | `perception/detector.py` |
| Detector → corrected frame → board lock → orientation check → part-to-spot assignment | **Done**, tested | `perception/detector.py`, `perception/spot_check.py`, `scripts/check_detector.py` |
| Spot reader (detections → TargetObserved) | **Done**, tested on video | `perception/target_reader.py`, `event_filter.py` |
| Live loop (camera → engine), board-removed and camera-stall detection | **Done**; tested on recordings at real speed, not yet on the live camera | `scripts/run_live.py`, `src/koel_guidance/pipeline.py`, `perception/camera.py` |
| Operator screen | **Basic** (camera view + engine bar, review keys) | `src/koel_guidance/guidance/ui.py` |
| Controller (stack light, buzzer) | Not started | `src/koel_guidance/guidance/controller.py` (empty) |
| Event log persistence | Not started | `src/koel_guidance/ledger/log.py` (empty) |

**Tests:** 135 pass (`.venv/bin/python -m pytest -q`).

---

## 2. Setup

```bash
cd assembly_guidance
python3 -m venv .venv
.venv/bin/pip install -e ".[vision,dev]"     # pyyaml, numpy, opencv, pytest
.venv/bin/python -m pytest -q                # 125 passed
.venv/bin/python scripts/run_sim.py          # simulated build, printed as the panel would show it
```

Python 3.11 or newer (developed on 3.13, OpenCV 5.1).

---

## 3. Project layout

```
assembly_guidance/
├── configs/
│   ├── assemblies/msl_board_template.yaml    # board geometry: size, corners, 20 spots (mm)
│   ├── procedures/msl_board_v2.yaml          # steps, order, policy (strict C-then-P order; used by the scripts)
│   ├── procedures/msl_board_v1.yaml          # same parts, any order within a component
│   └── stations/
│       ├── lab_rig.yaml                      # camera: source, fps, calibration, rotate_deg
│       └── fixed_top_calibration.yaml        # lens model (written by calibrate_camera.py)
├── src/koel_guidance/
│   ├── config/      schema.py, loader.py     # dataclasses + strict YAML validation
│   ├── events/      types.py, queue.py       # event types, reorder queue
│   ├── engine/      states.py, rules.py, engine.py
│   ├── ledger/      report.py (log.py: empty)
│   ├── perception/  assembly_locator.py (others: empty placeholders)
│   └── guidance/    (empty placeholders)
├── sim/simulator.py                          # scripted builds → events
├── scripts/
│   ├── run_sim.py                            # demo build on the MSL board
│   ├── check_locator.py                      # locator on still images → annotated output
│   ├── check_template.py                     # draw template spots on one image
│   └── calibrate_camera.py                   # checkerboard calibration
├── tests/                                    # pytest; fixtures/ holds a surrogate board
├── data/{raw,labels,splits}/                 # detector training data (empty)
├── models/                                   # trained weights (empty)
└── outputs/                                  # generated images (locator_check/, calibration/)
```

---

## 4. Configuration

Everything specific to one assembly is in YAML; the code has no part names, positions or
step lists. The loader rejects unknown keys, missing keys, duplicate IDs, spots outside
the board, a spot used by two steps, unknown or circular step dependencies, components not
in the list, invalid policy values, and a procedure that names the wrong template.

### 4.1 Assembly template: `configs/assemblies/msl_board_template.yaml`

Board geometry in millimetres, origin at the **top-left corner of the white foam**,
x to the right, y down.

- `size_mm: [520, 255]` (white foam, 52 × 25.5 cm)
- `placement: fixed_orientation`, `max_rotation_deg: 30`: the board always goes in the
  same way round, with only a slight tilt. The four corners can therefore be ordered by
  image position alone, and no asymmetric marker is needed.
- Landmarks: `corner_tl [0,0]`, `corner_tr [520,0]`, `corner_br [520,255]`, `corner_bl [0,255]`.
- 20 spots `C<component>P<position>`, all at y = 132.5, `radius_mm: 5`
  (P1 x revised 2026-12-04; P2–P4 x confirmed as first measured, 2026-12-07).
  At build start the detected spot centres correct these positions by a few mm (§7.4 step 5):

| x (mm) | P1 | P2 | P3 | P4 |
|---|---|---|---|---|
| C1 bolt | 29 | 158 | 288 | 419 |
| C2 washer | 48 | 179 | 309 | 439 |
| C3 small bolt | 67 | 196 | 327 | 457 |
| C4 T-nut | 80 | 209 | 338 | 470 |
| C5 pulley | 100 | 228 | 359 | 489 |

### 4.2 Procedure: `configs/procedures/msl_board_v2.yaml` (strict order)

The real build order (confirmed 2026-12-07): **C1 at P1, P2, P3, P4; then C2 at P1–P4; … C5.**

- 20 steps, one per spot (`c1p1 … c5p4`). Each requires the one before and is critical, so
  fitting any spot early halts with OUT_OF_SEQUENCE. The early part must be **removed and
  refitted** once its turn comes; fitting the missing one alone doesn't clear the halt.
- Same components and policy as v1. `check_detector.py` and `render_video.py` use v2.

### 4.2b Procedure: `configs/procedures/msl_board_v1.yaml` (any order within a component)

- Components: `bolt, washer, small_bolt, tnut, pulley`.
- Five steps, fitted by component type. Each needs the step before it and is critical:
  `bolts (C1P1–4) → washers (C2) → small_bolts (C3) → tnuts (C4) → pulleys (C5)`.
  Within a step, the spots can be fitted in any order.
- Policy: `on_wrong_component: halt`, `on_preexisting_part: halt`,
  `verify_timeout_s: 10`, `review_roles: [operator, quality_inspector]`.

### 4.3 Station: `configs/stations/lab_rig.yaml`

Camera settings only. There are no bins and no fixed pixel regions, because spot positions
come from locating the board in every build.

```yaml
cameras:
  - id: fixed_top
    source: rtsp://CAMERA_IP/stream1
    fps: 15
    calibration: fixed_top_calibration.yaml   # applied first, on the raw frame
    rotate_deg: 180                           # the camera faces the operator; applied second
```

---

## 5. Events: `src/koel_guidance/events/`

Every event has `t`, the **capture time** of the frame (not the time it was processed), plus
`event_id` and `source`.

| Event | Meaning |
|---|---|
| `AssemblyPlaced(template_id, build_id, pose)` | Board found and locked; starts a build |
| `AssemblyRemoved` | Board gone; ends the build |
| `AssemblyShifted` / `AssemblyRelocked(pose)` | Board moved during a build (fault) / located again |
| `TargetObserved(target, reading, component, confidence, evidence_ref)` | Reading at one spot: `EMPTY`, `PRESENT`, `UNCERTAIN` or `OCCLUDED` |
| `SourceFault(camera)` / `SourceRestored(camera)` | Camera lost / back |
| `ReviewDecision(target, approve, reviewer, role, reason, evidence_ref)` | A person approves or rejects a spot the camera couldn't verify |

`EventQueue(reorder_window_s=1.5)` holds events briefly and releases them in capture-time
order. It drops duplicate `event_id`s and records events that arrive too late.

---

## 6. State engine: `src/koel_guidance/engine/`

One `Engine(procedure)` owns the state of one station. It is the only place where any
decision is made.

```python
engine = Engine(load_procedure("configs/procedures/msl_board_v1.yaml"))
engine.handle(event)      # apply one event → log entries
engine.advance(t)         # let time pass with no event (timeouts); call from the live loop
engine.view()             # what the panel shows: control, message, steps, issues, stack_light, buzzer
engine.finished[-1]       # finished builds → ledger.report.build_report(engine, build)
```

### 6.1 States

The state has three separate dimensions, plus the result of the build.

- **Spot (target)**: `UNKNOWN`, `EMPTY_VERIFIED`, `PRESENT_UNVERIFIED`,
  `EXPECTED_COMPONENT_PRESENT`, `WRONG_COMPONENT_PRESENT`.
- **Step**: `PENDING`, `READY`, `IN_PROGRESS`, `VERIFYING`, `COMPLETED`, `UNVERIFIED`,
  `INVALIDATED`. A step's state is **computed from the current spot states every time**, never
  stored, so rework is handled automatically.
- **Control**: `NOT_STARTED`, `RUNNING`, `HALTED`, `REVIEW_REQUIRED`, `COMPLETED`, `ABORTED`,
  `SYSTEM_FAULT`.
- **Build result**: two separate fields.
  - Lifecycle: `ACTIVE`, `COMPLETED` or `ABORTED`.
  - Conformance: `SATISFIED`, `VIOLATED` or `UNKNOWN`.

### 6.2 Rules

| Situation | What the engine does |
|---|---|
| Expected part verified at every spot of a step, and earlier critical steps completed | Step `COMPLETED`; guidance moves to the next step |
| Wrong part at a spot | **Halt** until that part is seen removed |
| Part fitted while an earlier critical step is still open | Spot marked as fitted too early; **halt** until removed, naming the step to finish first |
| Part already on the board at build start (in the spot's first reading, within 2 s of the start) | **Halt** until removed |
| A verified part is removed later | Its step, and every step that depends on it, lose credit (`INVALIDATED`, shown as "Rework") and are re-checked once the part is refitted |
| `OCCLUDED` or `UNCERTAIN` reading | Never undoes a verified part; never counts as a removal |
| A part stays unidentified for `verify_timeout_s` | `REVIEW_REQUIRED` |
| Review decision | Needs a role from `review_roles` and a reason. Approval credits the spot; rejection halts until removal. A later removal overrides an approval |
| Board shifted / camera lost | `SYSTEM_FAULT`; spot readings are ignored until the board is located again or the camera is back |
| New board placed without removing the old one | The old build ends as `ABORTED` |
| Build completes | All steps `COMPLETED`, no open halt, nothing awaiting review |

On the panel: **red** light and buzzer on a halt or fault, **amber** for a pending review or a
warning, **green** otherwise.

### 6.3 Build report: `ledger/report.py`

`build_report(engine, build)` returns a JSON-ready dict with:
- build ID, template, config versions, start and end times;
- result (lifecycle, conformance, end reason);
- each step with its status, completion time, and the state and component of each spot;
- every halt with its kind, spot, start, duration and how it was cleared;
- warnings, reviews and the full event log.

`write_report(...)` writes it to a file.

### 6.4 Simulator: `sim/simulator.py`

The simulator scripts operator behaviour and produces the events the camera would.

```python
Sim(proc).place_assembly().place("C1P1").place("C1P2", "washer").remove("C1P2") \
         .do_step("washers").occlude(["C2P1"], 3).review("C3P1", approve=True) \
         .camera_fault(5).remove_assembly().run(engine)
```

`scripts/run_sim.py` runs a full MSL build that includes:
- a wrong part at C1P2;
- a washer fitted before the bolts are finished;
- a bolt removed later and refitted.

It ends `COMPLETED / SATISFIED` with 2 halts.

---

## 7. Perception: what exists

### 7.1 Board locator: `perception/assembly_locator.py`

The board stays put during a build but may sit somewhere else in the next build, so it is
located again at the start of every build. Spot positions are never hard-coded in pixels.

1. **Input**: the centres of the 4 `corner` detections from the detector, as (x, y) or
   (x, y, confidence). With more than 4, the 4 most confident are used.
2. **Order the corners** with `order_corners`. Using image position alone, TL has the smallest
   x+y, BR the largest x+y, TR the smallest y−x and BL the largest y−x. This holds while the
   tilt is under 45°.
3. **Shape check** with `check_shape`, which rejects a set of corners when:
   - they don't form a convex shape in TL-TR-BR-BL order;
   - the long-to-short side ratio is more than 15% off the template's;
   - opposite sides differ by more than 10%;
   - the tilt exceeds `max_rotation_deg`.
4. **Homography** from board mm to image px (DLT from the 4 corners), projecting every
   template spot into the image. This gives `BoardLock.spots_px`.
5. **Assignment**: `lock.assign(detection_centre)` converts a detection back to board mm and
   returns the nearest spot within its radius, or `None`.
6. **Stability over frames**: `BoardLocker` locks only after the corners have stayed within
   4 px for 5 frames in a row. It then emits `AssemblyPlaced` once, and `reset()` prepares it
   for the next build. A hand covering a corner resets the count, so a lock is never made
   from a partial view.

### 7.2 Camera calibration: `scripts/calibrate_camera.py`

The office IP camera has a wide-angle lens. The board's straight edges bowed by up to
23 px, about 8 mm. The 4-corner homography assumes straight lines, so without correction,
spots between the corners came out shifted by up to 9 mm.

```bash
.venv/bin/python scripts/calibrate_camera.py /path/to/checkerboard/images \
    --inner 6x9 --square-mm 25
```

- Pattern: 7 × 10 squares (6 × 9 inner corners), 25 mm squares, photographed on raw frames.
- Result: checkerboard found in all 71 images, 18 poor fits dropped, **RMS 0.37 px over 53 images**.
  Most of the dropped images are hand-held shots where the sheet bends (about 1.1 px error).
  Calibrating with or without them moves the spots by less than 1 mm, so the lens model is stable.
  The lens centre comes out at y ≈ 365 px in every version, so it's a property of this camera,
  not a lack of coverage.
- Saved to `configs/stations/fixed_top_calibration.yaml` (camera matrix and k1 k2 p1 p2 k3).
  It is applied to each raw frame **before** the 180° rotation.
- Outputs in `outputs/calibration/`:
  - `coverage.jpg`: where the checkerboard corners fell in the image;
  - `before_after.jpg`: one frame before and after correction;
  - `corners_*.jpg`: the corners detected in each image.
- Re-calibrate if the camera, its resolution, zoom or focus changes.

### 7.3 Checking on still images: `scripts/check_locator.py`

The corner detector isn't trained yet, so this script finds the corners classically:
- separate the white foam from the brown frame by colour;
- remove the timestamp text;
- fit each edge as a slight curve and take each corner where neighbouring edges meet.

It then runs the real locator. When the detector is ready, its `corner` detections
replace `find_corners()`; everything after that is the production code.

```bash
.venv/bin/python scripts/check_locator.py /path/to/board/images
.venv/bin/python scripts/check_locator.py --rectify      # also writes top-down views
```

Writes to `outputs/locator_check/`:
- `*_spots.jpg`: board outline, corners and all 20 spots;
- `*_zoom.jpg`: close-up of the spot line;
- `*_topdown.jpg`: the board straightened, with a 10 mm grid, for reading positions in mm.

### 7.4 Detector pipeline: `perception/detector.py`, `perception/spot_check.py`

Model classes: `bolt, washer, tnut, pulley, smallbolt` (renamed to `small_bolt` to match the
procedure), `board`, `corner`, and the 20 spot classes `p<position>c<component>` (`p2c3` = C3P2).

1. **Detect on the raw frame**, because that's what the model was trained on. Use `imgsz=640`;
   1280 produces duplicate spots.
2. **`CameraModel.map_detections`**: move each box centre through the lens correction and the
   180° turn into the corrected frame. Mapping points rather than images keeps the detector's
   input identical to its training data. A test checks that the point mapping matches the
   image correction for every rotation.
3. **Lock the board** from the `corner` centres: sort them as TL/TR/BR/BL, check the shape and
   tilt, and compute the homography (`assembly_locator.locate`).
4. **`check_orientation`**: the corners can't tell a board turned 180° from the right way
   round. The spot detections can. Each detected `p<m>c<n>` is compared with the template,
   as placed and as if reversed, giving `ok`, `reversed`, or `unknown` (fewer than 3 spots
   visible). Spots are only visible on an empty board, so run this at build start.
5. **`refine_spots`** (build start, orientation OK): for every spot class, take the most
   confident detection in each lock frame, convert to board mm, and take the median.
   If the spot was seen in at least half the frames and is within **8 mm** of the template,
   its position moves there; otherwise the template position stays. The returned lock
   carries the refined positions in its template, so `spots_px`, `assign()` and `to_mm()`
   all agree; the corner homography is unchanged. This absorbs small hand-measurement
   errors in the template.
6. **`assign_components`**: each component detection goes to the spot under its centre, or
   `None` if it isn't on one (loose on the board, in a hand).

```bash
# needs ultralytics: use the objdet_env conda env
~/miniconda3/envs/objdet_env/bin/python scripts/check_detector.py /path/to/board/images
```

Writes `outputs/detector_check/*_detector.jpg`, showing the corners with confidence, the
template spots, the detected spots, the orientation verdict, and each part with its spot
(green if it's the expected part, red otherwise).

**Results on the 5 board images (2026-12-05):**
- All 5 images: 4 corners found (confidence 0.74–0.92), board locked, orientation **OK**.
- Detected spots are on average **1.6 mm** from the template (reversed would be about 261 mm).
  The largest offset is about 3 mm.
- Detector corners are within 1–8 px (≤ 2.5 mm) of the edge-fit corners.
- With the 180° turn switched off, all 5 images correctly report **REVERSED**.
- No image with parts on the board yet, so part assignment is only covered by tests.

### 7.5 Video: `scripts/detect_video.py`, `scripts/render_video.py`

```bash
# 1. detector over every frame, once (GPU, about 8 fps including 8 MP decoding)
~/miniconda3/envs/objdet_env/bin/python scripts/detect_video.py ../Video/<video>.mp4
# 2. replay the saved detections: board lock, orientation, spots and parts drawn per frame (no GPU, ~15 s)
.venv/bin/python scripts/render_video.py ../Video/<video>.mp4
```

Outputs `outputs/video/<video>.dets.jsonl` and `<video>_annotated.mp4`. In the annotated video:
- **green** spot: the spot class was detected;
- **red** ring: a part detection sits on the spot;
- **grey**: neither was seen;
- **magenta**: a part not on any spot.

`best_corners` picks the 4 corner detections that make the most plausible board, rather than
the 4 most confident. The model gives some false corners up to 0.85 confidence.

**Findings on `cam_20261204-191358_part4_3m00s-4m38s.mp4` (detector v2, 2026-12-07):**
- **Board lock and orientation work.** The board locks from 4 stable corners, orientation is OK,
  and the median corner jitter is 1.8 px. A single frame can still mis-lock when a hand covers a
  corner, so lock once at build start and require a lasting change before reporting a shift.
- **Fitted parts are not detected.** While a part sits on its spot, the model reports the
  **spot class** (confidence 0.93–0.96 on many fitted spots) and almost no component class.
  Component detections appear mainly when parts lie loose (disassembly, 60–80 s), and there
  they're good (0.9 and above).
  **With v2, a fitted spot can't be told from an empty one, so the spot reader can't be built on it.**
  Fix in labelling: a fitted part gets its **component** box; the spot class only goes on an
  **empty** spot. See §9.
- **Spot refinement** (2026-12-07): board locked at t = 0.3 s, orientation OK, all 20 spots
  refined from the 5 lock frames. Corrections were 0.2–3.2 mm (largest C1P1, (−1.5, +2.8) mm);
  none was rejected. `--no-refine` keeps the template positions.
- **Order of work:** confirmed as C1 P1→P4, then C2 P1→P4, … (procedure v2).

---

### 7.6 Spot reader, event filter, full replay

- **`perception/target_reader.py` → `read_spots(lock, dets, components)`**: one frame → a reading
  per spot. Priority: hand box over the spot (+5 mm) → `OCCLUDED` (hand); part centre on the
  spot → `PRESENT` + part (conf ≥ 0.5) or `UNCERTAIN` (lower); spot class within 8 mm (conf ≥ 0.4)
  → `EMPTY`; nothing → `OCCLUDED` (unseen). A hand wins: a part held above a spot isn't fitted.
  Hand boxes are compared in the corrected frame (`Detection.cbox`, set by `map_detections`).
- **`perception/event_filter.py` → `EventFilter`**: per spot, keeps the last 0.6 s of readings; a
  reading becomes stable when it is ≥ 80 % of that window (flicker tolerated). Only changes of
  the stable reading are emitted, as `TargetObserved` dated back to the reading's onset.
  "Unseen" for 3 s becomes `UNCERTAIN`, so an unidentifiable part leads to a review, not a hang.
  Feed the events through `EventQueue` with a window longer than the hold time.
- **`scripts/replay_video.py DETS.jsonl`**: detections → lock → orientation → `refine_spots` →
  reader → filter → queue → engine (procedure v2). Prints the engine log and writes
  `outputs/video/<name>.events.jsonl` and `<name>.report.json`.

**Result on the v2 video (2026-12-07):** the chain runs, but the readings are wrong in the way
§7.5 predicts: 148 `EMPTY`, 126 `OCCLUDED`, 18 `UNCERTAIN`, 1 `PRESENT`. Spot classes keep
firing under fitted parts, so fitted spots read EMPTY; spots the model briefly loses become
UNCERTAIN and raise false out-of-order halts. The build ends at step 1/20. This needs v3; the
reader and filter are tested on v3-style made-up detections (`tests/test_spot_reader.py`:
correct build completes, wrong part halts, out-of-order halts).

### 7.7 v3 model on the video (2026-12-07)

`models/koel_v3.pt`: YOLO26m, imgsz 640, 28 classes (v2's 27 + `hand`), labelled the v3 way
(part box on fitted spots, spot box only on empty ones). Ran on CPU (GPU: CUDA error 804).

```bash
~/miniconda3/envs/objdet_env/bin/python scripts/detect_video.py VIDEO --weights models/koel_v3.pt \
    --out outputs/video/v3/<name>.dets.jsonl
.venv/bin/python scripts/replay_video.py outputs/video/v3/<name>.dets.jsonl [--procedure FILE]
.venv/bin/python scripts/render_video.py VIDEO --dets outputs/video/v3/<name>.dets.jsonl
```

- Per frame: about 6.6 part detections (v2: 0.6), 0.8 hands; spot classes drop as parts go on.
- Board lock at 0.3 s, orientation OK (1.7 mm), all 20 spots refined.
- **The operator in this video builds position by position** (P1: C1→C5, then P2…). With the
  configured order (v2, C1 P1→P4 first) the engine correctly halts OUT_OF_SEQUENCE from C2P1 on.
- With a position-first procedure (test only), **every one of the 20 parts is read as fitted, in
  order, with the right class, no false halt and no review**; the build reaches **COMPLETED at
  61.5 s**. Disassembly afterwards is seen as 20 removals.
- Fixes made:
  - Bolt (C1) and pulley (C5) box centres land 5–6.4 mm from their spots (the bolt slides in its
    slot; the pulley is the widest part), outside the 5 mm radius, so they read "unseen". Those
    spots now use `radius_mm: 8`; their neighbours are 19–21 mm away. C3/C4 stay at 5 mm (11–13 mm apart).
  - Event queue window cut from 1.6 s to hold time + 0.2 s (0.8 s): a fitted part is confirmed
    about 1.4 s after it goes down.

**Part 3 video** (`cam_20261204-191358_part3_1m18s-3m00s`, 102 s) is built **in the configured
order** (C1 at P1→P4, then C2…). With procedure v2: all 20 parts confirmed in order, from C1P1 at
2.3 s to C5P4 at 50.5 s, **COMPLETED at 50.5 s with no halt, review or warning**.

| Video | Built as | Configured order (v2) | Position-first (test) |
|---|---|---|---|
| part 3 | C-first | **COMPLETED 50.5 s**, no issues | halts at 4.6 s (correct) |
| part 4 | P-first | halts at 5.7 s (correct) | **COMPLETED 61.5 s**, no issues |
- The one WRONG_COMPONENT (washer on C1P3 at 65 s, during disassembly) is real: a removed washer
  was laid on that spot.

### 7.8 Parts fitted right after the board goes down (2026-12-08)

The engine treats a spot whose **first** reading is a part, within 2 s of build start
(`PREEXIST_S`), as a part that was already there (halt). Operators often fit C1P1 within the
first second, before the filter has reported the spot empty, so 6 of the 8 `cam_20261207-*`
videos halted with PREEXISTING_PART on C1P1.

Fix: **`spot_check.empty_at_start(lock, frames)`**. At the lock, every spot whose spot class was
detected at its locked position (≤ 8 mm, conf ≥ 0.4) in at least 2 of the frames from up to
3 s before the lock is sent to the engine as EMPTY. A part fitted afterwards is then a normal fit.
Also: orientation `unknown` (too few empty spots, e.g. a board that arrives with parts on it) now
starts the build with template positions; only `reversed` stops it.

Result: PREEXISTING_PART is gone from all videos except `180414`, which really starts with parts
fitted (all 20 reported as already there, which is correct). The other halts in the new videos
are the recorded mistakes, checked on frames: pulleys on washer spots and washers on pulley spots
(`181424`), T-nuts and small bolts swapped (`181601`), positions done P4→P1 (`181817`), and so on.

### 7.9 Spot state from component detections only (2026-12-08)

Spot classes proved unreliable as evidence that a spot is empty, so the reader now decides from
**component detections at the configured positions** only (`read_spots(..., use_spot_classes=False)`,
the default): part box on the spot → PRESENT (or UNCERTAIN below conf 0.5); hand over it →
OCCLUDED; **no part box → EMPTY**. The event filter's hold time stops a part missed for a few
frames from becoming a removal. Spot classes are still used at the lock for the orientation check
and the spot-position correction; both are optional (orientation `unknown` still starts the build).

`empty_at_start` uses the same rule, but only counts frames where the board's corners are already
within 5 mm of the lock (otherwise frames from before the board arrived would show "no part"
everywhere and a pre-assembled board would pass as empty).

Result on all 10 videos (TensorRT detections): same outcome as the spot-class rule (part 3
COMPLETED with no issue; the same recorded mistakes caught; `180414` correctly not empty at start).
Issues 165 vs 163, removals 152 vs 145 at hold 0.4; removals undone within 2 s by the same part:
4 at hold 0.4, 10 at hold 0.3. Recommended `hold_s` = 0.4.

### 7.10 Fitted parts hidden by hands or other parts (2026-12-08, video `181013`)

With "no part = empty", two false removals were found on `181013`, both confirmed on frames:
- **84.0 s, C1P4 bolt:** a hand fitting the T-nut at P3 covered the lower half of the P4 bolt.
  The bolt was still detected (0.91), but its box shrank and the centre slid 15–19 mm along the
  slot, outside the 8 mm spot tolerance. The false removal took credit from every later step, so
  the T-nut fitted at C4P3 during the gap became "too early", and the build stayed HALTED to the end.
- **97.0 s, C4P1 T-nut:** a pulley carried just over the spot hid the T-nut; the hand box ended
  17 mm short of the spot.

Fixes in `read_spots(..., held=...)`, where `held` is each spot's last informative stable part
(`EventFilter.held()`; a hand over the spot doesn't clear it, as in the engine):
- a loose part **of the same class** whose box still covers a held spot keeps it PRESENT;
- a loose part **of another class** covering a held spot makes it OCCLUDED (`why="covered"`).
Neither can create a fit: a bolt lying across the board during disassembly stays loose (an
earlier version without `held` turned those into 8 false WRONG_COMPONENT halts on part 4).

Result on all 10 videos (hold 0.3): halts 169 → 161, removals 160 → 150; `181013` 17 → 12 halts,
all now at recorded mistakes. Remaining in `181013`, all confirmed on frames: C1P4 bolt fitted
before P2/P3 (12.9 s); pulleys on washer spots (23–35 s); T-nuts on small-bolt spots and a T-nut
at C4P1 before its turn (48–61 s); pulley at P3 then P2 before P1 (91–99 s); pulleys lifted off
at the end (108–109 s).

### 7.11 Live loop: `scripts/run_live.py` (2026-12-08)

```
FrameSource (perception/camera.py)   RTSP (over TCP) / USB / video file; keeps only the newest frame,
                                     reconnects after 20 failed reads
  -> YoloDetector (raw frame) -> CameraModel.map_detections
  -> BuildPipeline (pipeline.py)     the replay chain, frame by frame: lock + orientation + refine +
                                     empty_at_start -> read_spots(held) -> EventFilter -> EventQueue -> Engine
  -> guidance/ui.py                  corrected frame + spots + engine bar in a window
```

Additions over the replay: board removed = no corner detection within 15 mm of a locked corner for
3 s (one corner is enough to keep the build: hands cover corners all the time) → `AssemblyRemoved`,
report saved, next board locks afresh. A reversed board is not started; the locker retries until it
is turned. No frame for 2 s → `SourceFault`; the next frame → `SourceRestored`. Keys: `r` new build,
`a`/`x` approve/reject the first target waiting for review. Times are the camera's arrival clock
(monotonic); a video file is paced at its fps, so frames are skipped when processing is slow, as live.

Check on `part3` (RTX 4060 laptop, `.engine`): every frame (`--fast`) gives the replay's result exactly
(COMPLETED at 50.73 s); at real speed it keeps 15.0 frames/s of 15 and gives the same result. The
saved `dets.jsonl` replays to the same result. Not yet tried on the live camera.

## 8. Validation on the real board (5 images, 2026-12-04)

The board was moved and tilted from −3.8° to +7.7° between the images.

| Check | Result |
|---|---|
| Corners | Within 1–3 px of the true foam corners in every image, including one partly covered by a stick |
| Consistency | The same drawn feature lands at the same board position (±1–2 mm) in every image, so the locator is stable as the board moves |
| Edge bow | 6–23 px before calibration; 2–7 px after |
| Scale | About 2.9 px/mm after calibration |

How the **configured spots compare with the outlines drawn on the board**, after
calibration and rotation (drawn / configured, mm):

| | P1 | P2 | P3 | P4 |
|---|---|---|---|---|
| washer circle | 46 / 50 (**−4**) | 178 / 179 | 310 / 309 | 440 / 439 |
| pulley circle | 97 / 100 (**−3**) | 226 / 228 | 360 / 359 | 490 / 489 |
| centre line y | **~136** / 130 | | | |

P2–P4 agree within about 2 mm. Spots are only 11 mm apart with a 5 mm radius, so the remaining
offsets matter. See §9.

How we got here:
- The first run, with the image not rotated, gave errors of up to ±9 mm.
- Turning the frame 180° fixed the board orientation, since the camera looks from the
  operator's side.
- Lens calibration removed the error that grew towards the board ends.
- What remains doesn't change with where the board sits, so it points to the configured
  numbers, not the camera.

---

## 9. Open items and next steps

1. **Template numbers: done.** 520 × 255 mm, y = 132.5, P1 x revised, P2–P4 kept as measured;
   remaining few-mm errors are corrected per build by `refine_spots`.
2. **Calibration: done.** The extra 17 photos (2026-12-04) confirmed the lens model; nothing more is needed
   unless the camera, resolution, zoom or focus changes. For future photos, tape the sheet to a
   rigid board, because a bending sheet gets dropped.
3. **Turn off the camera's timestamp overlay.** It sits over a board corner and will confuse
   the corner detector.
4. **Detector v3: done** (§7.7). Next: a video built in the configured order, and a video
   with deliberate mistakes (wrong part, out of order, removal mid-build). Earlier note: on a fitted spot, draw the component box (bolt,
   washer…) and no spot box; draw a spot box only when the spot is empty. Add `hand`. Then
   re-run `detect_video.py` + `render_video.py`. v2 works on the empty board. Next, test it on images with parts fitted, wrong
   parts and hands. Consider a `hand` class, which the reader needs to tell an occluded spot from
   an empty one.
5. **Spot reader + event filter: done** (§7.6). Re-tune `part_conf`, `spot_conf`, hold time and
   the 3 s unseen limit on v3 video. Still missing: `AssemblyShifted` / `AssemblyRemoved`
   detection from the corners during a build.
6. **Live loop: done** (§7.11), incl. `AssemblyRemoved`. Still missing: `AssemblyShifted` (board moved
   mid-build without being lifted away) and a test on the live camera.
7. **Operator UI, stack light and buzzer controller, persistent event log.**

---

## Running on another machine

**Copy:** `src/ configs/ scripts/ sim/ tests/ pyproject.toml README.md` and `models/koel_v3.pt`.
**Don't copy:** `.venv/`, `outputs/`, `models/*.engine` (only runs on the GPU + TensorRT that built it).
`configs/stations/fixed_top_calibration.yaml` belongs to the camera: it stays valid as long as the
same camera keeps the same mount, zoom, focus and stream size (2304x1296).

```bash
# on this machine: package it
tar czf koel_guidance.tgz --exclude=.venv --exclude=outputs --exclude='models/*.engine' \
    --exclude='models/*.onnx' --exclude='models/koel_det_model_v2.pt' --exclude=__pycache__ \
    -C .. assembly_guidance

# on the new machine (Linux, NVIDIA GPU + driver installed; `nvidia-smi` must work)
tar xzf koel_guidance.tgz && cd assembly_guidance
python3 -m venv .venv && source .venv/bin/activate        # or a conda env, Python 3.11-3.13
pip install torch --index-url https://download.pytorch.org/whl/cu121   # CUDA build of torch: pick the one for the driver
pip install -e ".[live,dev]"
pip install tensorrt                                       # for the .engine; skip to use the .pt or .onnx
python -c "import torch; print(torch.cuda.is_available())"     # must print True
python -m pytest -q                                        # all tests pass
python scripts/export_model.py --video SOME_RECORDING.mp4  # builds models/koel_v3.engine here, checks it vs the .pt
```

With one environment holding everything, the scripts use plain `python`
(`run_all_videos.sh` picks `python` when there is no `.venv` / `objdet_env`; override with `PY=` / `DET_PY=`).

---

## 10. Tests

```bash
.venv/bin/python -m pytest -q      # 135 passed
```

| File | Covers |
|---|---|
| `test_config_loader.py` | Good configs load. Each kind of bad config is rejected with a clear message. The MSL board configs load |
| `test_engine_scenarios.py` | POC scenarios 1–11 and more: correct build; any order within a step; part already present; wrong part; right part at the wrong spot; fitting too early; missing part; removal and rework; occlusion and uncertain readings; review timeout, approval, rejection and permissions; board shift; camera fault; consecutive builds; a second procedure on the same engine; the MSL board |
| `test_replay.py` | The same events give the same result; the queue restores capture-time order |
| `test_detector_geometry.py` | Raw→corrected point mapping (all rotations); spot class names; orientation ok/reversed/unknown; part assignment; `best_corners`; `refine_spots` (moves close spots, keeps far/unseen ones); procedure v2 order and its out-of-order halt in the engine |
| `test_spot_reader.py` | Reader priorities (hand > part > spot > unseen), far spot classes ignored; filter onset dating, flicker, unseen → occluded → uncertain; frames → reader → filter → queue → engine: correct build, wrong part, out of order |
| `test_pipeline.py` | Live chain on synthetic frames: correct build completes; board removed ends the build and the next board starts a new one; reversed board waits until turned; camera stall → fault → recovery; review with nothing pending; new build key |
| `test_assembly_locator.py` | Projection accuracy; corner ordering; rejection of bad corner sets; spot assignment; pose; `BoardLocker` stability and reset; homography round trip |

Engine tests use a separate surrogate board (`tests/fixtures/`), so they don't depend on the
real board's measurements.
