# Changelog

Every change made to the KOEL guidance code, newest first. Each entry names the files it touches
and the git commit, so you can open it in VS Code (Source Control → Graph) or on GitHub to see the
exact lines. Changed lines in the code also carry a `# CHANGED <date>` comment.

To put a change on dristi: `git pull` in the project folder there, then restart `run_live.py`.

---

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
