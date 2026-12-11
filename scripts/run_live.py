"""Live guidance: camera -> detector -> board lock -> spot reader -> filter -> engine, on screen.

    export KOEL_CAMERA_URL='rtsp://USER:PASSWORD@CAMERA_IP:554/stream1'    # never put it in a file
    python scripts/run_live.py --weights models/koel_v3.engine

    python scripts/run_live.py --source 0                 # USB camera
    python scripts/run_live.py --source recording.mp4     # a recording, played at real speed (dry run)

Keys in the window:  q / Esc quit   r new build (lock the board again)
                     a approve / x reject the spot waiting for review
Without a screen (--no-display) stop with Ctrl+C.

Every session is saved to outputs/live/<start time>/:
  dets.jsonl     every frame's detections (same format as scripts/detect_video.py, so a live
                 session can be replayed: scripts/replay_video.py outputs/live/<...>/dets.jsonl)
  events.jsonl   every event the engine got     log.txt   engine decisions and messages
  <build>.report.json  one per build, written when the build ends (and at exit)
  camera.mp4     the raw camera video, with --record
"""
import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src")]

from koel_guidance.perception.camera import FrameSource  # noqa: E402  (sets RTSP-over-TCP before cv2)

import cv2  # noqa: E402

from koel_guidance.config import load_procedure, load_template  # noqa: E402
from koel_guidance.guidance import ui  # noqa: E402
from koel_guidance.ledger import build_report  # noqa: E402
from koel_guidance.perception.detector import CameraModel, YoloDetector  # noqa: E402
from koel_guidance.pipeline import BuildPipeline  # noqa: E402

STATION = ROOT / "configs/stations/lab_rig.yaml"
TEMPLATE = ROOT / "configs/assemblies/msl_board_template.yaml"
PROCEDURE = ROOT / "configs/procedures/msl_board_v2.yaml"


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return getattr(x, "value", x)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=os.environ.get("KOEL_CAMERA_URL"),
                    help="RTSP URL, USB camera number, or a video file (default: $KOEL_CAMERA_URL)")
    ap.add_argument("--weights", default=str(ROOT / "models/koel_v3.engine"))
    ap.add_argument("--procedure", default=str(PROCEDURE))
    ap.add_argument("--hold", type=float, help="event filter hold time, s (default: EventFilter's hold_s)")
    ap.add_argument("--conf", type=float, default=0.4, help="detector confidence threshold")  # CHANGED 2026-12-11: was 0.25 (see CHANGELOG.md)
    ap.add_argument("--no-display", action="store_true", help="no window (log and files only)")
    ap.add_argument("--scale", type=float, default=0.5, help="window size relative to the camera frame")
    ap.add_argument("--record", action="store_true", help="also save the raw camera video")
    ap.add_argument("--fast", action="store_true",
                    help="video file only: every frame, as fast as possible (default: real speed, like a camera)")
    ap.add_argument("--out", default=str(ROOT / "outputs/live"))
    a = ap.parse_args()
    if not a.source:
        sys.exit("no camera: set KOEL_CAMERA_URL (rtsp://user:password@ip:554/stream1) or pass --source")
    weights = Path(a.weights)
    if not weights.exists():
        alt = [p for p in (weights.with_suffix(".pt"), weights.with_suffix(".onnx")) if p.exists()]
        sys.exit(f"{weights} not found" + (f"; build it (scripts/export_model.py) or use --weights {alt[0]}"
                                           if alt else ""))
    show = not a.no_display
    if show and not ui.has_gui():
        sys.exit("this OpenCV has no window support (opencv-python-headless). Either run with --no-display, or:\n"
                 "  pip uninstall -y opencv-python-headless opencv-python && pip install opencv-python")
    if show and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        sys.exit("no screen ($DISPLAY not set): run on the PC's desktop, or use --no-display")

    template, proc = load_template(TEMPLATE), load_procedure(a.procedure)
    cam = CameraModel.from_station(STATION)
    print(f"loading {weights.name} ...", flush=True)
    det = YoloDetector(weights, conf=a.conf)
    print(f"opening camera ...", flush=True)
    src = FrameSource(a.source, realtime=not a.fast)
    name = src._safe_name()
    if src.size != (cam.w, cam.h):
        src.close()
        sys.exit(f"camera gives {src.size[0]}x{src.size[1]}, calibration is {cam.w}x{cam.h}: use the camera's "
                 f"{cam.w}x{cam.h} stream, or recalibrate (scripts/calibrate_camera.py)")
    print(f"{name}: {src.size[0]}x{src.size[1]} at {src.fps:.0f} fps; detector input {det.imgsz}")

    out = Path(a.out) / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    dets_fh, events_fh, log_fh = (open(out / n, "w") for n in ("dets.jsonl", "events.jsonl", "log.txt"))
    dets_fh.write(json.dumps({"video": name, "fps": src.fps, "frames": None, "size": list(src.size),
                              "weights": str(weights), "imgsz": det.imgsz, "conf": a.conf, "live": True}) + "\n")
    rec = (cv2.VideoWriter(str(out / "camera.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), src.fps, src.size)
           if a.record else None)
    pipe = BuildPipeline(template, proc, hold_s=a.hold)
    corr = ui.Corrector(cam, a.scale) if show else None
    if show:
        cv2.namedWindow("KOEL guidance", cv2.WINDOW_NORMAL)
    saved: set[str] = set()
    notes: list[tuple[float, str]] = []

    def say(t, text):
        line = f"{t:8.2f}  {text}"
        print(line, flush=True)
        log_fh.write(line + "\n")
        log_fh.flush()

    def handle(res):
        for e in res.events:
            events_fh.write(json.dumps(jsonable({"type": type(e).__name__, **asdict(e)})) + "\n")
        for n in res.notes:
            say(res.t, n)
            notes.append((time.monotonic(), n))
        for entry in res.log:
            say(entry["t"], json.dumps(jsonable({k: v for k, v in entry.items() if k != "t"})))
            if entry.get("kind") in ("ISSUE_OPENED", "CONTROL", "BUILD_ENDED"):
                say(entry["t"], ">> " + pipe.engine.view()["message"])
        events_fh.flush()
        for b in pipe.engine.finished:
            if b.build_id not in saved:
                save(b)

    def save(b):
        (out / f"{b.build_id}.report.json").write_text(
            json.dumps(jsonable(build_report(pipe.engine, b)), indent=2, default=str))
        saved.add(b.build_id)
        say(pipe._last_t, f"report -> {out / (b.build_id + '.report.json')}")

    last, t_wall0, n, t_stat = -1, time.monotonic(), 0, time.monotonic()
    t = 0.0
    say(0, f"session -> {out}")
    try:
        while True:
            frame, idx, ft = src.read_new(last, timeout_s=2.0)
            if frame is None:
                if src.ended:
                    say(t, "end of video")
                    break
                t = time.monotonic() - t_wall0
                handle(pipe.source_fault(t))
                handle(pipe.tick(t))
                continue
            skipped, last, t = idx - last - 1, idx, ft
            if rec is not None:
                rec.write(frame)
            raw = det(frame)
            ds = cam.map_detections(raw)
            dets_fh.write(json.dumps({"i": idx, "t": round(t, 4),
                                      "d": [[d.cls, round(d.conf, 3), [round(v, 1) for v in d.box]] for d in raw]})
                          + "\n")
            res = pipe.step(t, ds, f"frame {idx}")
            handle(res)
            n += 1
            if time.monotonic() - t_stat >= 10:
                el = time.monotonic() - t_stat
                say(t, f"[{n / el:.1f} frames/s processed, camera {src.fps:.0f}"
                       + (f", reconnects {src.reconnects}" if src.reconnects else "") + "]")
                n, t_stat = 0, time.monotonic()
            if show:
                v = pipe.engine.view()
                now = time.monotonic()
                notes[:] = [(nt, s) for nt, s in notes if now - nt < 6]
                review = pipe.pending_review()
                top = (f"t={t:6.1f}s  " + ("board locked" if res.lock is not None else "locating board")
                       + (f"   review {review[0]}: a = approve, x = reject" if review else "")
                       + "   [q quit, r new build]")
                img = ui.draw(corr(frame), a.scale, ds, res.lock, res.readings, proc, v, top, [s for _, s in notes])
                cv2.imshow("KOEL guidance", img)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                if k == ord("r"):
                    handle(pipe.new_build(t))
                elif k in (ord("a"), ord("x")):
                    handle(pipe.review(t, approve=k == ord("a")))
    except KeyboardInterrupt:
        say(t, "stopped (Ctrl+C)")
    finally:
        handle(pipe.close(t))
        b = pipe.engine.build
        if b is not None and b.build_id not in saved:
            save(b)
        v = pipe.engine.view()
        say(t, f"final: {v['control']} - {v['message']}")
        src.close()
        if rec is not None:
            rec.release()
        for fh in (dets_fh, events_fh, log_fh):
            fh.close()
        if show:
            cv2.destroyAllWindows()
        print(f"session saved in {out}")


if __name__ == "__main__":
    main()
