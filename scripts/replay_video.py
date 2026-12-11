"""Saved video detections -> the full chain -> engine. No GPU, no video decoding.

    .venv/bin/python scripts/replay_video.py DETS.jsonl [--procedure FILE] [--no-refine]

    detections (detect_video.py) --map to corrected px-->
    BoardLocker + best_corners --> AssemblyPlaced, orientation check, refine_spots
    read_spots (per frame) --> EventFilter (stable changes) --> EventQueue --> Engine

Prints every event the filter emits and every engine log line, then the final view and
build report. Writes <name>.events.jsonl and <name>.report.json next to the detections file.
"""
import argparse
import json
import sys
from collections import deque
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src")]

from koel_guidance.config import load_procedure, load_template  # noqa: E402
from koel_guidance.engine import Engine  # noqa: E402
from koel_guidance.events.queue import EventQueue  # noqa: E402
from koel_guidance.ledger import build_report  # noqa: E402
from koel_guidance.perception.assembly_locator import BoardLocker  # noqa: E402
from koel_guidance.perception.detector import DEFAULT_ALIASES, CameraModel, Detection  # noqa: E402
from koel_guidance.perception.event_filter import EventFilter  # noqa: E402
from koel_guidance.events.types import Reading, TargetObserved  # noqa: E402
from koel_guidance.perception.spot_check import (best_corners, check_orientation, empty_at_start,  # noqa: E402
                                                refine_spots)
from koel_guidance.perception.target_reader import read_spots  # noqa: E402

STATION = ROOT / "configs/stations/lab_rig.yaml"
TEMPLATE = ROOT / "configs/assemblies/msl_board_template.yaml"


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return getattr(x, "value", x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dets")
    ap.add_argument("--procedure", default=str(ROOT / "configs/procedures/msl_board_v2.yaml"))
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--hold", type=float, help="event filter hold time, s (default: EventFilter's hold_s)")
    a = ap.parse_args()
    path = Path(a.dets)
    stem = path.name.removesuffix(".dets.jsonl")
    lines = path.read_text().splitlines()
    frames = [json.loads(s) for s in lines[1:]]

    template, proc = load_template(TEMPLATE), load_procedure(a.procedure)
    cam = CameraModel.from_station(STATION)
    locker, recent = BoardLocker(template), deque(maxlen=5)
    before = deque(maxlen=int(3 * json.loads(lines[0]).get("fps", 15)))   # up to 3 s before the lock
    flt = EventFilter() if a.hold is None else EventFilter(hold_s=a.hold)
    q, eng = EventQueue(reorder_window_s=flt.hold_s + 0.2), Engine(proc)
    lock, events = None, []

    def feed(evs, now):
        for e in evs:
            q.push(e)
        for e in q.pop_ready(now):
            events.append(e)
            for entry in eng.handle(e):
                print(f"  {entry['t']:7.2f}  {json.dumps(jsonable({k: v for k, v in entry.items() if k != 't'}))}")
        for entry in eng.advance(now - q.window):
            print(f"  {entry['t']:7.2f}  {json.dumps(jsonable({k: v for k, v in entry.items() if k != 't'}))}")

    for f in frames:
        t = f["t"]
        ds = cam.map_detections([Detection(DEFAULT_ALIASES.get(c, c), p, tuple(b), ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
                                 for c, p, b in f["d"]])
        if lock is None:
            recent.append(ds)
            before.append(ds)
            placed = locker.update(t, best_corners([d for d in ds if d.cls == "corner"], template) or [],
                                   build_id=stem)
            if placed is None:
                continue
            lock = locker.lock
            orient = check_orientation(lock, [d for fr in recent for d in fr])
            print(f"board locked t={t:.2f}s, orientation {orient.verdict} ({orient.err_mm} mm)")
            if orient.verdict == "reversed":
                print("board is reversed: stopping (the engine would not start this build)")
                return
            if orient.verdict == "unknown":
                print("orientation unknown (too few empty spots visible): starting anyway, template positions kept")
            elif not a.no_refine:
                r = refine_spots(lock, list(recent))
                lock = r.lock
                print(f"spots refined: {len(r.moved_mm)} moved, {len(r.rejected_mm)} too far, "
                      f"{len(r.not_seen)} not seen")
            empty = empty_at_start(lock, list(before), proc.components)
            print(f"seen empty at start: {len(empty)}/20" + (f" (not: {', '.join(sorted(set(template.targets) - set(empty)))})"
                                                             if len(empty) < 20 else ""))
            feed([placed] + [TargetObserved(t, target=tid, reading=Reading.EMPTY, evidence_ref="board lock",
                                            source="camera") for tid in empty], t)
            continue
        feed(flt.update(t, read_spots(lock, ds, proc.components, held=flt.held()), evidence_ref=f"frame {f['i']}"), t)

    for e in q.drain():
        events.append(e)
        eng.handle(e)
    out = path.parent
    with open(out / f"{stem}.events.jsonl", "w") as fh:
        for e in events:
            fh.write(json.dumps(jsonable({"type": type(e).__name__, **asdict(e)})) + "\n")
    v = eng.view()
    print(f"\nfinal: {v['control']}  -  {v['message']}")
    if eng.build:
        rep = build_report(eng, eng.build)
        (out / f"{stem}.report.json").write_text(json.dumps(jsonable(rep), indent=2, default=str))
        for s in rep["steps"]:
            print(f"  {s['id']:<6} {s['status']:<12} {s['count']['verified']}/{s['count']['required']}")
    n_obs = sum(type(e).__name__ == "TargetObserved" for e in events)
    print(f"\n{n_obs} TargetObserved events -> {out / (stem + '.events.jsonl')}")


if __name__ == "__main__":
    main()
