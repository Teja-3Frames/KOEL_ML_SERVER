"""Draw the template's spots on a camera image, to check the measurements by eye.

Corners come from --corners (4 points, any order, e.g. read off an image viewer) or,
until the detector is trained, from --auto: a simple threshold that finds the white
foam board. --auto is a test aid only; the live system uses the detector's corners.

    python scripts/check_template.py "../board images/s01_..._0043.jpg" --auto
    python scripts/check_template.py IMG --corners 352,98 1838,40 1878,738 404,828
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from koel_guidance.config import load_template  # noqa: E402
from koel_guidance.perception.assembly_locator import LocateError, locate  # noqa: E402

DEFAULT_TEMPLATE = ROOT / "configs/assemblies/msl_board_template.yaml"
COLOURS = {"C1": (0, 0, 255), "C2": (0, 170, 0), "C3": (255, 0, 0), "C4": (0, 140, 255), "C5": (200, 0, 200)}


def auto_corners(img: np.ndarray) -> np.ndarray:
    """Corners of the largest bright, unsaturated quadrilateral (the white foam)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 135), (180, 70, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise LocateError("no bright region found")
    c = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(c, True)
    for eps in (0.01, 0.02, 0.03, 0.05):
        approx = cv2.approxPolyDP(c, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(float)
    # fall back to the min-area rectangle
    return cv2.boxPoints(cv2.minAreaRect(c)).astype(float)


def draw(img: np.ndarray, lock) -> np.ndarray:
    out = img.copy()
    ppm = lock.px_per_mm
    cv2.polylines(out, [lock.corners_px.astype(np.int32)], True, (0, 255, 255), 3)
    for name, (x, y) in zip(("TL", "TR", "BR", "BL"), lock.corners_px):
        cv2.putText(out, name, (int(x) + 8, int(y) + 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    for sid, (x, y) in lock.spots_px.items():
        col = COLOURS.get(sid[:2], (0, 0, 0))
        r = max(2, int(round(lock.template.targets[sid].radius_mm * ppm)))
        cv2.circle(out, (int(round(x)), int(round(y))), r, col, 2)
        cv2.drawMarker(out, (int(round(x)), int(round(y))), col, cv2.MARKER_CROSS, 8, 1)
        dy = -r - 6 if sid[1] in "135" else r + 22
        cv2.putText(out, sid, (int(x) - 22, int(y) + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    info = f"{ppm:.2f} px/mm ({ppm * 10:.0f} px/cm)  tilt {lock.tilt_deg:+.1f} deg"
    cv2.putText(out, info, (30, out.shape[0] - 120), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 5)
    cv2.putText(out, info, (30, out.shape[0] - 120), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--auto", action="store_true", help="find the white board by thresholding")
    g.add_argument("--corners", nargs=4, metavar="X,Y", help="4 corner pixels, any order")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: next to each image)")
    args = ap.parse_args()

    template = load_template(args.template)
    status = 0
    for path in args.images:
        img = cv2.imread(str(path))
        if img is None:
            print(f"{path}: can't read"); status = 1; continue
        try:
            pts = auto_corners(img) if args.auto else [tuple(map(float, c.split(","))) for c in args.corners]
            lock = locate(pts, template)
        except LocateError as e:
            print(f"{path.name}: not locked: {e}"); status = 1; continue
        out_dir = args.out or path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        dst = out_dir / f"{path.stem}_spots.jpg"
        cv2.imwrite(str(dst), draw(img, lock))
        c = " ".join(f"{x:.0f},{y:.0f}" for x, y in lock.corners_px)
        print(f"{path.name}: corners {c}  {lock.px_per_mm * 10:.1f} px/cm  tilt {lock.tilt_deg:+.1f}  -> {dst}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
