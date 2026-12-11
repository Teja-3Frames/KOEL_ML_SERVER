"""Run the detector over a video once and save every frame's detections (raw px) to JSON lines.

Everything after detection (board lock, spot readings, events, engine) can then be replayed
from this file in seconds, without a GPU: see scripts/replay_video.py.

    ~/miniconda3/envs/objdet_env/bin/python scripts/detect_video.py VIDEO [--weights models/koel_v3.engine] [--out FILE]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src")]

from koel_guidance.perception.detector import YoloDetector  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--weights", default=str(ROOT / "models/koel_det_model_v2.pt"))
    ap.add_argument("--imgsz", type=int, help="default: 640 for .pt, the export's size for .onnx/.engine")
    ap.add_argument("--conf", type=float, default=0.4)  # CHANGED 2026-12-11: was 0.25 (see CHANGELOG.md)
    ap.add_argument("--out")
    a = ap.parse_args()
    out = Path(a.out) if a.out else ROOT / "outputs/video" / (Path(a.video).stem + ".dets.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    det = YoloDetector(a.weights, imgsz=a.imgsz, conf=a.conf)
    t0, i = time.time(), 0
    with open(out, "w") as fh:
        fh.write(json.dumps({"video": str(a.video), "fps": fps, "frames": n,
                             "size": [int(cap.get(3)), int(cap.get(4))], "weights": a.weights,
                             "imgsz": det.imgsz, "conf": a.conf}) + "\n")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            dets = det(frame)
            fh.write(json.dumps({"i": i, "t": round(i / fps, 4),
                                 "d": [[d.cls, round(d.conf, 3), [round(v, 1) for v in d.box]] for d in dets]}) + "\n")
            i += 1
            if i % 150 == 0:
                print(f"  {i}/{n} frames, {i / (time.time() - t0):.1f} fps", flush=True)
    print(f"{i} frames -> {out}")


if __name__ == "__main__":
    main()
