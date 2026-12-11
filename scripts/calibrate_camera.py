"""Camera calibration from checkerboard photos: lens model for undistorting frames.

Calibrate on raw camera frames (no rotation, no crop), at the resolution, zoom and focus
used in production. Re-run whenever any of those change or the camera is replaced.

    python scripts/calibrate_camera.py CHECKERBOARD_IMAGE_FOLDER \
        --inner 6x9 --square-mm 25

Writes configs/stations/<camera>_calibration.yaml and outputs/calibration/ (per-image
corner overlays, coverage map, before/after view).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs/calibration"


def find(gray, inner):
    ok, c = cv2.findChessboardCornersSB(gray, inner, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if ok:
        return c
    ok, c = cv2.findChessboardCorners(gray, inner, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    return cv2.cornerSubPix(gray, c, (7, 7), (-1, -1),
                            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01))


def calibrate(obj, img, size):
    rms, K, dist, rv, tv = cv2.calibrateCamera(obj, img, size, None, None)
    per = []
    for o, i, r, t in zip(obj, img, rv, tv):
        proj, _ = cv2.projectPoints(o, r, t, K, dist)
        per.append(float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - i.reshape(-1, 2)) ** 2, axis=1)))))
    return rms, K, dist, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--inner", default="6x9", help="inner corners, across x down")
    ap.add_argument("--square-mm", type=float, default=25.0)
    ap.add_argument("--camera", default="fixed_top")
    ap.add_argument("--max-err-px", type=float, default=1.0, help="drop images worse than this, then refit")
    a = ap.parse_args()
    inner = tuple(int(v) for v in a.inner.lower().split("x"))
    grid = np.zeros((inner[0] * inner[1], 3), np.float32)
    grid[:, :2] = np.mgrid[0:inner[0], 0:inner[1]].T.reshape(-1, 2) * a.square_mm

    OUT.mkdir(parents=True, exist_ok=True)
    names, obj, img, size, frames = [], [], [], None, {}
    for p in sorted(Path(a.folder).glob("*.jpg")):
        im = cv2.imread(str(p))
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if size is None:
            size = g.shape[::-1]
        if g.shape[::-1] != size:
            print(f"{p.name}: SKIP, size {g.shape[::-1]} differs from {size}")
            continue
        c = find(g, inner)
        if c is None:
            print(f"{p.name}: checkerboard not found")
            continue
        names.append(p.name); obj.append(grid); img.append(c.reshape(-1, 1, 2).astype(np.float32)); frames[p.name] = im

    print(f"\nfound in {len(names)} images")
    rms, K, dist, per = calibrate(obj, img, size)
    bad = [i for i, e in enumerate(per) if e > a.max_err_px]
    for i in bad:
        print(f"dropping {names[i]}: reprojection error {per[i]:.2f}px")
    if bad:
        keep = [i for i in range(len(names)) if i not in bad]
        names = [names[i] for i in keep]; obj = [obj[i] for i in keep]; img = [img[i] for i in keep]
        rms, K, dist, per = calibrate(obj, img, size)

    for n, e in zip(names, per):
        print(f"  {n}: {e:.2f}px")
    print(f"\nRMS reprojection error {rms:.3f}px over {len(names)} images")
    print("K =\n", np.round(K, 1))
    print("dist (k1 k2 p1 p2 k3) =", np.round(dist.ravel(), 4))

    # coverage: where the corners fell over the image
    cov = np.full((size[1], size[0], 3), 255, np.uint8)
    for c in img:
        for x, y in c.reshape(-1, 2):
            cv2.circle(cov, (int(x), int(y)), 4, (200, 0, 0), -1)
    cv2.imwrite(str(OUT / "coverage.jpg"), cov)
    for n, c in zip(names, img):
        v = frames[n].copy()
        cv2.drawChessboardCorners(v, inner, c, True)
        cv2.imwrite(str(OUT / f"corners_{Path(n).stem}.jpg"), v)
    # before/after on the first image
    first = frames[names[0]]
    after = cv2.undistort(first, K, dist)
    cv2.imwrite(str(OUT / "before_after.jpg"), np.vstack([first, after]))

    out = ROOT / f"configs/stations/{a.camera}_calibration.yaml"
    out.write_text(yaml.safe_dump({
        "schema_version": "camera_calibration_v1",
        "camera": a.camera,
        "image_size": [int(size[0]), int(size[1])],
        "camera_matrix": np.round(K, 4).tolist(),
        "dist_coeffs": np.round(dist.ravel(), 6).tolist(),
        "rms_px": round(float(rms), 4),
        "images_used": len(names),
        "pattern": {"inner_corners": list(inner), "square_mm": a.square_mm},
    }, sort_keys=False))
    print(f"\nwrote {out}\noverlays in {OUT}")


if __name__ == "__main__":
    sys.exit(main())
