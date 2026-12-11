"""Export the detector for fast inference, then check it against the .pt on real frames.

    ~/miniconda3/envs/objdet_env/bin/python scripts/export_model.py                  # TensorRT FP16, 640x640 (needs the GPU)
    ~/miniconda3/envs/objdet_env/bin/python scripts/export_model.py --format onnx     # ONNX (CPU is fine)
    ... --imgsz 640          # square 640x640 input (default; the training size)
    ... --imgsz 384,640      # h,w: rectangular input
    ... --imgsz camera       # the camera's shape at long side 640 (2304x1296 -> 384x640): same
                             # letterbox as .pt inference on these frames, ~40% less work
    ... --weights models/koel_v3.pt --fp32 --video VIDEO

A TensorRT .engine only runs on the GPU model and TensorRT version that built it: rebuild it
on the deployment PC, and after a driver or TensorRT upgrade.
Writes models/<name>.onnx or models/<name>.engine next to the .pt.
"""
import argparse
import math
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src")]

from koel_guidance.perception.detector import CameraModel, YoloDetector  # noqa: E402

STATION = ROOT / "configs/stations/lab_rig.yaml"
VIDEO = None   # pass --video: a recording from this camera, for the accuracy/speed check


def compare(pt_path, exp_path, video, device, n=20):
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in np.linspace(0, total - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    out = {}
    for name, w in (("pt", pt_path), ("export", exp_path)):
        det = YoloDetector(w, device=device)
        for f in frames[:3]:
            det(f)                                            # warm-up
        t = time.perf_counter()
        out[name] = [det(f) for f in frames]
        out[name + "_ms"] = (time.perf_counter() - t) / len(frames) * 1000
    # pair each .pt box with the closest unused export box of the same class within 15 px
    px, cf, only_pt, only_ex = [], [], [], []
    for a, b in zip(out["pt"], out["export"]):
        free = list(b)
        for d in sorted(a, key=lambda d: -d.conf):
            same = [e for e in free if e.cls == d.cls and math.dist(e.xy, d.xy) <= 15]
            if not same:
                only_pt.append(d)
                continue
            e = min(same, key=lambda e: math.dist(e.xy, d.xy))
            free.remove(e)
            px.append(math.dist(e.xy, d.xy))
            cf.append(abs(e.conf - d.conf))
        only_ex += free
    n_pt, n_ex = sum(map(len, out["pt"])), sum(map(len, out["export"]))
    print(f"\n{len(frames)} frames: .pt {n_pt} detections, export {n_ex}, matched {len(px)}")
    if px:
        print(f"matched boxes: centre difference median {np.median(px):.2f} px, max {max(px):.2f} px; "
              f"confidence difference median {np.median(cf):.3f}, max {max(cf):.3f}")
    for name, lst in (("only in .pt", only_pt), ("only in export", only_ex)):
        if lst:
            print(f"{name}: {len(lst)}  " + ", ".join(f"{d.cls} {d.conf:.2f}" for d in sorted(lst, key=lambda d: -d.conf)[:8]))
    print(f"speed: .pt {out['pt_ms']:.1f} ms/frame, export {out['export_ms']:.1f} ms/frame "
          f"({out['pt_ms'] / out['export_ms']:.1f}x)  [includes pre/post-processing]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "models/koel_v3.pt"))
    ap.add_argument("--format", choices=("engine", "onnx"), default="engine")
    ap.add_argument("--imgsz", default="640", help="640 (square), h,w (e.g. 384,640) or 'camera'")
    ap.add_argument("--fp32", action="store_true", help="TensorRT: keep FP32 (default FP16)")
    ap.add_argument("--video", default=VIDEO, help="frames for the accuracy/speed check")
    ap.add_argument("--no-check", action="store_true")
    a = ap.parse_args()

    if a.imgsz == "camera":
        cam = CameraModel.from_station(STATION)
        short = math.ceil(640 * min(cam.w, cam.h) / max(cam.w, cam.h) / 32) * 32
        imgsz = [short, 640] if cam.w >= cam.h else [640, short]
    else:
        v = [int(x) for x in a.imgsz.split(",")]
        imgsz = v * 2 if len(v) == 1 else v
    device = "cpu" if a.format == "onnx" else 0
    print(f"export input {imgsz[1]}x{imgsz[0]} (w x h), format {a.format}, "
          f"{'FP32' if a.fp32 or a.format == 'onnx' else 'FP16'}")

    from ultralytics import YOLO
    kw = dict(format=a.format, imgsz=imgsz, device=device)
    if a.format == "engine":
        kw.update(half=not a.fp32, workspace=4)
    else:
        kw.update(simplify=True)
    exported = Path(YOLO(a.weights).export(**kw))
    target = Path(a.weights).with_suffix(exported.suffix)
    if exported.resolve() != target.resolve():
        shutil.move(str(exported), target)
    print(f"-> {target}")
    if not a.no_check and not a.video:
        print("no --video given: skipping the check against the .pt")
    elif not a.no_check:
        compare(a.weights, str(target), a.video, device)


if __name__ == "__main__":
    main()
