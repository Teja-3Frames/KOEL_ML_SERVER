"""Annotated video from saved detections: what the perception layer sees, frame by frame.

    .venv/bin/python scripts/render_video.py VIDEO [--dets FILE] [--scale 0.5]

Draws on the corrected frame (lens correction + rotate_deg):
  - the board lock (made once, after the corners hold still: BoardLocker) and orientation
  - every spot as the spot reader sees it in THIS frame:
      GREEN = empty (spot class seen), RED ring + name = part on it (" WRONG" if not expected),
      ORANGE = uncertain (low-confidence part), BLUE = hand over it, GREY = nothing seen
  - hand boxes in blue, component detections off the spots (loose, in hand) in magenta
  - bottom bar: the engine's control state and message (reader -> filter -> queue -> engine)
Writes <dets folder>/<name>_annotated.mp4.
"""
import argparse
import json
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src")]

from koel_guidance.config import load_procedure, load_template  # noqa: E402
from koel_guidance.perception.assembly_locator import BoardLocker  # noqa: E402
from koel_guidance.perception.detector import DEFAULT_ALIASES, CameraModel, Detection  # noqa: E402
from koel_guidance.engine import Engine  # noqa: E402
from koel_guidance.events.queue import EventQueue  # noqa: E402
from koel_guidance.events.types import Reading, TargetObserved  # noqa: E402
from koel_guidance.perception.event_filter import EventFilter  # noqa: E402
from koel_guidance.perception.spot_check import (assign_components, best_corners, check_orientation,  # noqa: E402
                                                empty_at_start, refine_spots)
from koel_guidance.perception.target_reader import read_spots  # noqa: E402

STATION = ROOT / "configs/stations/lab_rig.yaml"
TEMPLATE = ROOT / "configs/assemblies/msl_board_template.yaml"
PROCEDURE = ROOT / "configs/procedures/msl_board_v2.yaml"
CONTROL_COL = {"RUNNING": (0, 140, 0), "COMPLETED": (0, 140, 0), "HALTED": (0, 0, 220),
               "REVIEW_REQUIRED": (0, 140, 255), "SYSTEM_FAULT": (120, 0, 120), "NOT_STARTED": (90, 90, 90)}


def put(img, text, org, col, scale, th=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), th + 3)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--dets")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--procedure", default=str(PROCEDURE))
    ap.add_argument("--hold", type=float, help="event filter hold time, s (default: EventFilter's hold_s)")
    ap.add_argument("--no-refine", action="store_true", help="keep template spot positions")
    a = ap.parse_args()
    stem = Path(a.video).stem
    dets_path = Path(a.dets) if a.dets else ROOT / "outputs/video" / f"{stem}.dets.jsonl"
    lines = dets_path.read_text().splitlines()
    head, frames = json.loads(lines[0]), [json.loads(l) for l in lines[1:]]

    template, proc = load_template(TEMPLATE), load_procedure(a.procedure)
    cam = CameraModel.from_station(STATION)
    mx, my = cv2.initUndistortRectifyMap(cam.K, cam.dist, None, cam.K, (cam.w, cam.h), cv2.CV_16SC2)
    rot = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(cam.rotate_deg)
    locker = BoardLocker(template)
    lock = orient = refine = None
    recent = deque(maxlen=locker.stable_frames)     # detections of the frames the lock is made from
    before = deque(maxlen=int(3 * head.get("fps", 15)))   # up to 3 s before the lock: spots seen empty
    flt = EventFilter() if a.hold is None else EventFilter(hold_s=a.hold)
    q, eng = EventQueue(reorder_window_s=flt.hold_s + 0.2), Engine(proc)

    cap = cv2.VideoCapture(a.video)
    fps = head["fps"]
    s = a.scale
    out_path = dets_path.parent / f"{stem}_annotated.mp4"
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (int(cam.w * s), int(cam.h * s)))
    for f in frames:
        ok, raw = cap.read()
        if not ok:
            break
        img = cv2.remap(raw, mx, my, cv2.INTER_LINEAR)
        img = cv2.rotate(img, rot) if rot is not None else img
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        ds = cam.map_detections([Detection(DEFAULT_ALIASES.get(c, c), p, tuple(b), ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
                                 for c, p, b in f["d"]])
        corners = [d for d in ds if d.cls == "corner"]
        placed = None
        if lock is None:
            recent.append(ds)
            before.append(ds)
            pts = best_corners(corners, template)
            placed = locker.update(f["t"], pts or [], build_id="video")
            if placed is not None:
                lock = locker.lock
                orient = check_orientation(lock, [d for fr in recent for d in fr])
                if orient.verdict == "ok" and not a.no_refine:
                    refine = refine_spots(lock, list(recent))
                    lock = refine.lock
                    print(f"locked at t={f['t']:.1f}s, orientation OK ({orient.err_mm} mm); refined "
                          f"{len(refine.moved_mm)} spots, kept {len(refine.rejected_mm)} too far "
                          f"{sorted(refine.rejected_mm)}, {len(refine.not_seen)} not seen {list(refine.not_seen)}")
                    for tid, (dx, dy) in sorted(refine.moved_mm.items()):
                        print(f"  {tid}: moved ({dx:+.1f}, {dy:+.1f}) mm")
                else:
                    print(f"locked at t={f['t']:.1f}s, orientation {orient.verdict}: template positions kept")
                if orient.verdict != "reversed":          # reversed: the engine doesn't start this build
                    q.push(placed)
                    for tid in empty_at_start(lock, list(before), proc.components):
                        q.push(TargetObserved(f["t"], target=tid, reading=Reading.EMPTY, evidence_ref="board lock",
                                              source="camera"))
        S = lambda p: (int(p[0] * s), int(p[1] * s))  # noqa: E731
        for d in corners:
            cv2.drawMarker(img, S(d.xy), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
        status = f"t={f['t']:6.1f}s  frame {f['i']}"
        if lock is not None:
            cv2.polylines(img, [np.array([S(c) for c in lock.corners_px])], True, (0, 255, 255), 2)
            r = max(int(template.targets["C1P1"].radius_mm * lock.px_per_mm * s), 4)
            readings = read_spots(lock, ds, proc.components, held=flt.held())
            if placed is None:
                for e in flt.update(f["t"], readings, evidence_ref=f"frame {f['i']}"):
                    q.push(e)
            for e in q.pop_ready(f["t"]):
                eng.handle(e)
            eng.advance(f["t"] - q.window)
            for d in ds:
                if d.cls == "hand" and d.cbox:
                    cv2.rectangle(img, S(d.cbox[:2]), S(d.cbox[2:]), (220, 120, 0), 2)
                    put(img, f"hand {d.conf:.2f}", (S(d.cbox[:2])[0], S(d.cbox[:2])[1] - 6), (220, 120, 0), 0.45, 1)
            places = assign_components(lock, ds, proc.components)
            n = {k: 0 for k in ("fitted", "empty", "hand", "unseen", "uncertain")}
            for tid, xy in lock.spots_px.items():
                c, rd = S(xy), readings[tid]
                if rd.reading == Reading.PRESENT:
                    n["fitted"] += 1
                    good = proc.expected_component(tid) == rd.component
                    cv2.circle(img, c, r + 3, (0, 0, 255), 3)
                    put(img, f"{rd.component}{'' if good else ' WRONG'}", (c[0] - 20, c[1] - r - 8 if int(tid[1]) % 2
                        else c[1] + r + 16), (0, 0, 200), 0.4, 1)
                elif rd.reading == Reading.EMPTY:
                    n["empty"] += 1
                    cv2.circle(img, c, r, (0, 170, 0), 2)
                elif rd.reading == Reading.UNCERTAIN:
                    n["uncertain"] += 1
                    cv2.circle(img, c, r, (0, 140, 255), 3)
                elif rd.why == "hand":
                    n["hand"] += 1
                    cv2.circle(img, c, r, (220, 120, 0), 2)
                else:
                    n["unseen"] += 1
                    cv2.circle(img, c, r, (150, 150, 150), 2)
            for p in places:
                if not p.target:
                    cv2.circle(img, S(p.det.xy), 6, (200, 0, 200), 2)
                    put(img, f"{p.det.cls} {p.det.conf:.2f}", (S(p.det.xy)[0] + 8, S(p.det.xy)[1]), (200, 0, 200), 0.4, 1)
            status += (f"   orientation {orient.verdict.upper()}   refined {len(refine.moved_mm) if refine else 0}/20"
                       f"   this frame: " + "  ".join(f"{k} {v}" for k, v in n.items()))
            v = eng.view()
            hh = img.shape[0]
            cv2.rectangle(img, (0, hh - 40), (img.shape[1], hh), CONTROL_COL.get(v["control"], (60, 60, 60)), -1)
            cv2.putText(img, f"{v['control']}: {v['message']}"[:150], (12, hh - 13), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2)
        else:
            status += f"   locating board ({len(corners)} corners)"
        put(img, status, (12, 26), (0, 0, 0), 0.6)
        vw.write(img)
    vw.release()
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
