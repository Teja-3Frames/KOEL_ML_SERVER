# Changelog

Every change made to the KOEL guidance code, newest first. Each entry names the files it touches
and the git commit, so you can open it in VS Code (Source Control → Graph) or on GitHub to see the
exact lines. Changed lines in the code also carry a `# CHANGED <date>` comment.

To put a change on dristi: `git pull` in the project folder there, then restart `run_live.py`.

---

## 2026-12-18 — A fitted part only counts as removed when its empty pen mark is seen
**Why:** live run 17 Dec 16:53 (koel_v10) had 159 false "removed" events and halted again and
again. A forearm stretched across the board, a leg, or a head over the camera hides the parts,
but the detector only calls the hand itself "hand". The hidden parts read EMPTY → REMOVED, and
when the arm lifts they "reappear" → "fitted too early" halts. A real removal always uncovers
the empty pen mark; in the false ones it was never seen.
**Files:** `src/koel_guidance/perception/target_reader.py`, `tests/test_spot_reader.py`
**What changed:** `read_spots(..., removal_needs_mark=True)`: a spot that holds a part reads
EMPTY only when its spot class (p<m>c<n>) is detected there; otherwise OCCLUDED ("unseen", no
information; after 3 s the filter makes it UNCERTAIN). Empty spots work as before, so a part
fitted too early or on the wrong spot is still caught at once. `removal_needs_mark=False` gives
the old behaviour.
**Tested (replay of the live detections, hold 0.8):**

| Run | Before | After |
|---|---|---|
| 17 Dec 16:53, v10 | 114 removed, ended HALTED | 80 removed, 9 halts, all real wrong / out-of-order placements |
| 17 Dec 10:38, v10 | halted at C4P1 | COMPLETED (only real halts) |
| 16 Dec 12:34, v10 | 11 false halts | 0 halts |

All 136 tests pass.

## 2026-12-11 — Detector confidence 0.25 → 0.4
**Why:** fewer weak / false detections in the live run.
**Files:** `scripts/run_live.py`, `src/koel_guidance/perception/detector.py`,
`scripts/check_detector.py`, `scripts/detect_video.py` (one line each: the default `--conf`).
**Effect:** detections below 0.4 are dropped. Can still be overridden: `run_live.py --conf 0.25`.
**Note:** this does *not* remove the false washer on the pen-drawn circle at C2P4 — that one scores
0.70 median / 0.91 max. Fix for that: dots or crosses instead of circles, or retrain with the
pen-marked board.

## 2026-12-11 — Operator screen (UI)
**Why:** red on empty spots looked like an error; the message at the bottom was hard to see;
the OpenCV font with a white outline looked rough.
**File:** `src/koel_guidance/guidance/ui.py`
**What changed:**
- Spot circles: **green ring + name** = correct part in the right order;
  **red ring + WRONG / TOO EARLY / ALREADY THERE** = problem; **white ring** = empty;
  orange = unsure, blue = hand over it, grey = nothing seen (as before).
  Before: green = empty, red = any part fitted.
- Message panel moved from the bottom to the **top**: state (RUNNING / HALTED / ...) and the
  engine's message in a coloured bar (green running, red halted, orange review), status line under it.
- Text drawn with a TrueType font (Ubuntu / Noto / DejaVu, whichever the machine has) — no outline.
- The window is 84 px taller (the panel sits above the camera image, it does not cover it).

## 2026-12-08 — Starting point
Build 20261208 exactly as deployed on dristi (`~/Desktop/teja/koel_guidance_20261208`).
