"""Full perception check with the trained detector, on still images.

    raw frame --detector--> boxes (raw px)
              --lens correction + rotate_deg--> centres in the corrected frame
    corner centres --sort TL/TR/BR/BL + shape check--> board lock (homography)
    spot classes p<m>c<n> --> orientation check (board the right way round?)
    component boxes --> which spot each part sits on

Run it in an environment with ultralytics (e.g. the objdet_env conda env):

    python scripts/check_detector.py "IMAGE_FOLDER"
    ... --rotate 0     # pretend the camera isn't turned: the orientation check must say "reversed"

Writes annotated corrected frames to outputs/detector_check/.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from check_locator import COLOURS, find_corners  # noqa: E402
from koel_guidance.config import load_procedure, load_template  # noqa: E402
from koel_guidance.perception.assembly_locator import LocateError, locate  # noqa: E402
from koel_guidance.perception.detector import CameraModel, YoloDetector  # noqa: E402
from koel_guidance.perception.spot_check import assign_components, check_orientation  # noqa: E402

STATION = ROOT / "configs/stations/lab_rig.yaml"
PROCEDURE = ROOT / "configs/procedures/msl_board_v2.yaml"
TEMPLATE = ROOT / "configs/assemblies/msl_board_template.yaml"
OUT = ROOT / "outputs/detector_check"
COMP_COLOUR = {"bolt": (0, 0, 255), "washer": (0, 160, 0), "small_bolt": (255, 0, 0),
               "tnut": (0, 140, 255), "pulley": (200, 0, 200)}


def put(img, text, org, col, scale=0.6, th=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), th + 3)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th)


def draw(img, lock, mapped, orient, places, proc, name):
    out = img.copy()
    c = lock.corners_px.astype(int)
    cv2.polylines(out, [c.reshape(-1, 1, 2)], True, (0, 255, 255), 2)
    corner_dets = [d for d in mapped if d.cls == "corner"]
    for lbl, (x, y) in zip(("TL", "TR", "BR", "BL"), c):
        conf = min(corner_dets, key=lambda d: np.hypot(d.xy[0] - x, d.xy[1] - y)).conf
        cv2.drawMarker(out, (int(x), int(y)), (0, 0, 255), cv2.MARKER_CROSS, 40, 3)
        put(out, f"{lbl} {conf:.2f}", (int(x) + 8, int(y) - 10), (0, 0, 255), 0.8)
    # template spots (circle) and detected spot classes (dot + line to its template spot)
    r_px = lock.template.targets["C1P1"].radius_mm * lock.px_per_mm
    for tid, (x, y) in lock.spots_px.items():
        cv2.circle(out, (int(x), int(y)), int(r_px), COLOURS[tid[:2]], 2)
    for d in mapped:
        tid = d.spot_target
        if tid and tid in lock.spots_px:
            sx, sy = lock.spots_px[tid]
            cv2.line(out, (int(d.xy[0]), int(d.xy[1])), (int(sx), int(sy)), (60, 60, 60), 1)
            cv2.circle(out, (int(d.xy[0]), int(d.xy[1])), 3, (0, 0, 0), -1)
    for tid, (x, y) in lock.spots_px.items():
        put(out, tid, (int(x) - 18, int(y) + (-22 if int(tid[1]) % 2 else 32)), COLOURS[tid[:2]], 0.45, 1)
    # components
    for p in places:
        d = p.det
        x, y = int(d.xy[0]), int(d.xy[1])
        want = proc.expected_component(p.target) if p.target else None
        ok = p.target is not None and want == d.cls
        col = (0, 170, 0) if ok else (0, 0, 255)
        cv2.circle(out, (x, y), 10, col, 3)
        tag = f"{d.cls} {d.conf:.2f} -> {p.target or 'no spot'}" + ("" if ok or not p.target else f" (wants {want})")
        put(out, tag, (x + 12, y - 12), col, 0.55)
    lines = [f"{name}   tilt {lock.tilt_deg:+.2f} deg   {lock.px_per_mm:.2f} px/mm",
             f"orientation: {orient.verdict.upper()}  ({orient.n_spots} spots, mean error {orient.err_mm} mm; "
             f"if reversed {orient.err_reversed_mm} mm)",
             f"components on board: {len(places)}"]
    for i, s in enumerate(lines):
        put(out, s, (20, 40 + 34 * i), (0, 0, 0) if i else (60, 60, 60), 0.8)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="folder of .jpg images from this camera")
    ap.add_argument("--weights", default=str(ROOT / "models/koel_det_model_v2.pt"))
    ap.add_argument("--imgsz", type=int, help="default: 640 for .pt, the export's size for .onnx/.engine")
    ap.add_argument("--conf", type=float, default=0.4)  # CHANGED 2026-12-11: was 0.25 (see CHANGELOG.md)
    ap.add_argument("--rotate", type=int, help="override the station's rotate_deg (test only)")
    a = ap.parse_args()

    proc = load_procedure(PROCEDURE)
    template = load_template(TEMPLATE)
    cam = CameraModel.from_station(STATION)
    if a.rotate is not None:
        cam.rotate_deg = a.rotate % 360
    det = YoloDetector(a.weights, imgsz=a.imgsz, conf=a.conf)
    OUT.mkdir(parents=True, exist_ok=True)

    for path in sorted(Path(a.folder).glob("*.jpg")):
        raw = cv2.imread(str(path))
        img = cam.correct_image(raw)
        dets = det(raw)
        mapped = cam.map_detections(dets)
        corners = [(*d.xy, d.conf) for d in mapped if d.cls == "corner"]
        try:
            lock = locate(corners, template)
        except LocateError as e:
            print(f"{path.name}: NOT LOCKED ({len(corners)} corners): {e}")
            continue
        orient = check_orientation(lock, mapped)
        places = assign_components(lock, mapped, proc.components)

        # corner accuracy against the classic edge-fit corners (test aid only)
        try:
            ref = locate(find_corners(img), template).corners_px
            cerr = np.linalg.norm(lock.corners_px - ref, axis=1)
            cerr_s = " ".join(f"{e:.0f}" for e in cerr) + f" px (~{cerr.max() / lock.px_per_mm:.1f} mm max)"
        except Exception:
            cerr_s = "n/a"

        print(f"\n{path.name}: tilt {lock.tilt_deg:+.2f} deg, corners conf "
              f"{' '.join(f'{c[2]:.2f}' for c in sorted(corners, key=lambda c: -c[2]))}")
        print(f"  corner offset vs edge-fit (TL TR BR BL): {cerr_s}")
        print(f"  orientation {orient.verdict.upper()}: {orient.n_spots} spots, mean error {orient.err_mm} mm "
              f"(reversed would be {orient.err_reversed_mm} mm)")
        if orient.unknown_classes:
            print(f"  spot classes not in the template: {', '.join(orient.unknown_classes)}")
        if orient.residuals_mm:
            worst = sorted(orient.residuals_mm.items(), key=lambda kv: -np.hypot(*kv[1]))[:4]
            print("  largest spot offsets (detected - template, mm): "
                  + ", ".join(f"{k} ({dx:+.1f},{dy:+.1f})" for k, (dx, dy) in worst))
        for p in places:
            want = proc.expected_component(p.target) if p.target else None
            status = "no spot" if p.target is None else ("OK" if want == p.det.cls else f"WRONG, {p.target} wants {want}")
            print(f"  {p.det.cls:<10} conf {p.det.conf:.2f} at {p.xy_mm} mm -> {p.target}  {status}")
        cv2.imwrite(str(OUT / f"{path.stem}_detector.jpg"), draw(img, lock, mapped, orient, places, proc, path.name))
    print(f"\nannotated images in {OUT}")


if __name__ == "__main__":
    main()
