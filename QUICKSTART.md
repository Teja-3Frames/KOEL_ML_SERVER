# KOEL assembly guidance: quick start

A camera watches an operator fit parts on the MSL foam board. The system locates the board,
reads which part is on each of the 20 spots, and checks every fit against the procedure:
wrong part, part fitted out of order, part removed. It halts on a mistake and reports each build.

Full documentation: `README.md`.

---

## 1. Requirements

- Linux with an **NVIDIA GPU** and its driver installed (`nvidia-smi` must work).
  CPU-only also works with the ONNX model, but slower.
- Python 3.11 to 3.13.
- For video tests: recordings from the same camera (2304x1296).

## 2. Install

```bash
tar xzf koel_guidance_YYYYMMDD.tar.gz          # or unzip the .zip
cd koel_guidance_YYYYMMDD

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# PyTorch with CUDA: pick the build for your driver from https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/cu121

pip install -e ".[live,dev]"     # numpy, opencv, ultralytics, pytest
pip install tensorrt             # optional: only for the fast TensorRT model
```

## 3. Check the install

```bash
python -c "import torch; print('GPU:', torch.cuda.is_available())"    # GPU: True
python -m pytest -q                                                    # all tests pass
```

## 4. Build the fast model for this machine (optional, recommended)

A TensorRT `.engine` only runs on the GPU that built it, so it is not in the package. Build it here:

```bash
python scripts/export_model.py --video /path/to/a/recording.mp4
```

This writes `models/koel_v3.engine` and checks it against `models/koel_v3.pt` on frames from the
video (same detections, and the speed of each). Without TensorRT, use `models/koel_v3.pt`
(GPU) or `models/koel_v3.onnx` (CPU) wherever the steps below say `.engine`.

## 5. Test on recorded videos

All videos in a folder, in one command:

```bash
scripts/run_all_videos.sh /path/to/videos models/koel_v3.engine
```

For each video this runs the detector, the full chain to the engine, and draws an annotated video.
Results in `outputs/video/koel_v3_engine/`:

| File | What |
|---|---|
| `summary.txt` | one line per video: board lock, first halt or completion, number of halts |
| `<video>_annotated.mp4` | the video with spots and messages drawn on it |
| `<video>.log` | every engine decision, with times |
| `<video>.report.json` | the build report |

Faster, without the annotated videos: `NO_RENDER=1 scripts/run_all_videos.sh ...`

**Reading the annotated video**

| On a spot | Meaning |
|---|---|
| green circle | empty |
| red ring + name | part fitted (" WRONG" if it isn't the expected part) |
| blue circle / box | hand over it |
| orange circle | unsure what part |

The bar at the bottom is what the operator would see: green = running, red = halted (with the
reason), orange = review needed.

## 6. Run live on the camera

**Before the first run, check:**

- [ ] The camera is the calibrated one, in the same place, zoom and focus, streaming **2304x1296**
      (otherwise: recalibrate, see section 9).
- [ ] This PC can reach the camera: `ping CAMERA_IP`. The stream URL works in VLC.
- [ ] The model for this PC exists: `models/koel_v3.engine` (section 4), or use `--weights models/koel_v3.pt`.
- [ ] A dry run on a recording works (below), and shows a window.

**Dry run on a recording** (no camera needed; plays at real speed, as the camera would):

```bash
python scripts/run_live.py --source /path/to/a/recording.mp4
```

**Live.** The camera URL contains the password, so it goes in an environment variable, never in a file:

```bash
export KOEL_CAMERA_URL='rtsp://USER:PASSWORD@CAMERA_IP:554/stream1'
python scripts/run_live.py
```

Other sources: `--source 0` for a USB camera. Other options: `--weights models/koel_v3.pt`,
`--hold 0.4`, `--record` (also save the raw video), `--no-display` (no window; stop with Ctrl+C),
`--scale 0.7` (bigger window). `python scripts/run_live.py --help` lists them all.

**In the window**

| Key | |
|---|---|
| `q` or `Esc` | quit |
| `r` | new build: forget this board and lock it again |
| `a` / `x` | approve / reject the spot the system asks you to review (orange bar) |

The terminal prints the speed every 10 s: `[15.0 frames/s processed, camera 15]`. If processed
is well below the camera's rate, use the `.engine` model.

**What it does on its own**

- Locks the board when it is still and its four corners are visible, checks it is the right way
  round (if not: a message, and it waits until it is turned), and checks the spots are empty.
- Board taken away (no corner seen for 3 s): the build ends, its report is saved, and the next
  board starts a new build.
- Camera stops sending (2 s): SYSTEM_FAULT on the bar; it reconnects by itself and carries on.

**Saved per session** in `outputs/live/<start time>/`:

| File | What |
|---|---|
| `log.txt` | every decision and message, with times |
| `<build>.report.json` | one per build, written when the board is removed (and at exit) |
| `dets.jsonl` | every frame's detections: replay the session with `python scripts/replay_video.py outputs/live/<...>/dets.jsonl` |
| `events.jsonl` | every event the engine got |
| `camera.mp4` | the raw video, with `--record` (useful for the first sessions: keep it to check problems) |

## 7. How to build a board (what the system expects)

1. Put the board down, the right way round, and **keep hands off its four corners** until it is
   still (about 0.3 s). The system locks the board and checks every spot is empty.
2. Fit parts in the configured order: **bolts at P1, P2, P3, P4; then washers P1 to P4; then
   small bolts; then T-nuts; then pulleys**. (`configs/procedures/msl_board_v2.yaml`)
3. A halt tells you what to fix: remove the wrong part, or remove a part fitted too early and
   refit it in its turn.

## 8. Settings you may want to change

| Setting | Where | Default |
|---|---|---|
| Build order | `configs/procedures/msl_board_v2.yaml` | C1 at P1 to P4, then C2 ... |
| How long a reading must hold before it counts | `src/koel_guidance/perception/event_filter.py`, `hold_s` | 0.3 s (0.4 recommended) |
| Spot positions and tolerances | `configs/assemblies/msl_board_template.yaml` | measured board, 5 / 8 mm |
| Camera calibration and rotation | `configs/stations/` | this camera, turned 180 deg |

## 9. Important

- **The camera calibration belongs to one camera** in one position, zoom, focus and stream size
  (2304x1296). A different camera, or this one moved or zoomed, needs a new calibration:
  photograph a checkerboard (25 mm squares, 6x9 inner corners) and run
  `python scripts/calibrate_camera.py /path/to/checkerboard/images`.
- Camera passwords never go in files: the URL is read from `KOEL_CAMERA_URL`.
- A board **moved** during a build (not lifted away) is not detected yet: if it moves more than
  about 15 mm, it counts as removed after 3 s and a new build starts. Press `r` after moving it on purpose.

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| `GPU: False`, or "Invalid CUDA device" | Check `nvidia-smi`. "Driver/library version mismatch" means the driver was updated: reboot. Then check torch is a CUDA build. |
| "frame ... differs from calibration" | The video is not 2304x1296: use the camera's 2304x1296 stream, or recalibrate at the new size. |
| `.engine` fails to load | It was built on another machine or TensorRT version: rebuild it (step 4). |
| "board never locked" in `summary.txt` | A corner was hidden or the board kept moving; check the start of the video. |
| "no window support (opencv-python-headless)" | `pip uninstall -y opencv-python-headless opencv-python && pip install opencv-python` |
| "cannot open rtsp://..." | Check the URL in VLC, the network, and the password. Exported in the same terminal? |
| "camera gives WxH, calibration is 2304x1296" | Select the 2304x1296 main stream in the camera's settings (or its URL). |
| Window opens, board never locks | All four corner markers must be visible (red crosses). Hands off the corners. |
| SYSTEM_FAULT on the bar | The camera stopped sending; check the network. It carries on by itself when frames return. |
