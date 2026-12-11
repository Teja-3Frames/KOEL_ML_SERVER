"""Check the board locator on still images, before the corner detector is trained.

The 4 corners are found classically (the white foam board against the brown frame):
bright, low-saturation mask -> largest contour -> 4-point polygon -> refine each side
with a fitted line and intersect neighbouring sides. When the detector is ready, its
`corner` box centres replace find_corners(); everything after that is production code.

    python scripts/check_locator.py "IMAGE_FOLDER"            # [--rectify] for top-down views

Writes annotated images to outputs/locator_check/.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src")]

from koel_guidance.config import load_template  # noqa: E402
from koel_guidance.perception.assembly_locator import LocateError, locate  # noqa: E402

TEMPLATE = ROOT / "configs/assemblies/msl_board_template.yaml"
STATION = ROOT / "configs/stations/lab_rig.yaml"
OUT = ROOT / "outputs/locator_check"
COLOURS = {"C1": (0, 0, 255), "C2": (0, 160, 0), "C3": (255, 0, 0), "C4": (0, 140, 255), "C5": (200, 0, 200)}
NAMES = {"C1": "bolt", "C2": "washer", "C3": "small bolt", "C4": "T-nut", "C5": "pulley"}


_ROTATE = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def load_frame(path) -> np.ndarray:
    """Read a raw frame, remove lens distortion (if calibrated), then turn it by rotate_deg.

    Order matters: the calibration was made on raw frames, so undistort before rotating.
    """
    import yaml
    cam = yaml.safe_load(STATION.read_text())["cameras"][0]
    img = cv2.imread(str(path))
    if cam.get("calibration"):
        cal = yaml.safe_load((STATION.parent / cam["calibration"]).read_text())
        if tuple(cal["image_size"]) != (img.shape[1], img.shape[0]):
            raise ValueError(f"{path}: size {img.shape[1::-1]} differs from calibration {cal['image_size']}")
        img = cv2.undistort(img, np.array(cal["camera_matrix"]), np.array(cal["dist_coeffs"]))
    code = _ROTATE[int(cam.get("rotate_deg", 0)) % 360]
    return img if code is None else cv2.rotate(img, code)


def find_corners(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # foam is white with a shaded rim (V 150-180); the wooden frame is saturated (S ~100)
    mask = ((hsv[..., 1] < 40) & (hsv[..., 2] > 140)).astype(np.uint8) * 255
    # The camera's white on-screen text overlaps the top-right corner. A wide opening
    # removes its thin strokes; the corner itself is recovered below from the fitted
    # sides, so rounded mask corners do not matter.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((17, 17), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise LocateError("no bright region found")
    c = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    approx = None
    for eps in np.linspace(0.01, 0.08, 15):
        a = cv2.approxPolyDP(hull, eps * peri, True)
        if len(a) == 4:
            approx = a.reshape(4, 2).astype(np.float64)
            break
    if approx is None:
        raise LocateError("board outline is not a quadrilateral")

    # Lens distortion bows each edge (by up to ~35 px here), so straight lines miss the
    # corners. Each side is fitted as a quadratic curve in its own frame
    # (across = a + b*along + c*along^2), robustly, so dents from a stick or hand drop
    # out; each corner is where two neighbouring curves meet.
    pts = c.reshape(-1, 2).astype(np.float64)

    def side_curve(i):
        a, b = approx[i], approx[(i + 1) % 4]
        L = np.linalg.norm(b - a)
        u = (b - a) / L
        n = np.array([-u[1], u[0]])
        rel = pts - a
        along, across = rel @ u, rel @ n
        sel = (along > 0.03 * L) & (along < 0.97 * L) & (np.abs(across) < 60)
        s_, t_ = along[sel], across[sel]
        coef = np.polyfit(s_, t_, 2)
        for tol in (8.0, 4.0, 2.5):                 # drop dents and bumps, refit
            keep = np.abs(np.polyval(coef, s_) - t_) < tol
            if keep.sum() > 30:
                s_, t_ = s_[keep], t_[keep]
                coef = np.polyfit(s_, t_, 2)
        def at(sv):
            sv = np.asarray(sv, dtype=np.float64)
            return a + np.outer(sv, u) + np.outer(np.polyval(coef, sv), n)
        return at, L

    curves = [side_curve(i) for i in range(4)]
    refined = []
    for i in range(4):
        (prev, Lp), (nxt, Ln) = curves[i - 1], curves[i]
        # corner i is near the end of side i-1 and the start of side i
        sp = np.linspace(0.85 * Lp, 1.15 * Lp, 1201)
        sn = np.linspace(-0.15 * Ln, 0.15 * Ln, 1201)
        P, N = prev(sp), nxt(sn)
        for _ in range(3):                           # coarse-to-fine closest points
            d = np.linalg.norm(P[:, None, :] - N[None, :, :], axis=2)
            j, k = np.unravel_index(d.argmin(), d.shape)
            sp = np.linspace(sp[max(j - 2, 0)], sp[min(j + 2, len(sp) - 1)], 401)
            sn = np.linspace(sn[max(k - 2, 0)], sn[min(k + 2, len(sn) - 1)], 401)
            P, N = prev(sp), nxt(sn)
        d = np.linalg.norm(P[:, None, :] - N[None, :, :], axis=2)
        j, k = np.unravel_index(d.argmin(), d.shape)
        refined.append((P[j] + N[k]) / 2)
    refined = np.array(refined)

    # how far each edge bows away from the straight line between its corners (px)
    bows = []
    for i in range(4):
        a, b = refined[i], refined[(i + 1) % 4]
        L = np.linalg.norm(b - a)
        u = (b - a) / L
        rel = pts - a
        along, across = rel @ u, rel @ np.array([-u[1], u[0]])
        near = (along > 0.1 * L) & (along < 0.9 * L) & (np.abs(across) < 40)
        bows.append(float(np.max(np.abs(across[near]))) if near.any() else float("nan"))
    find_corners.last_bow_px = bows        # top, right, bottom, left (in approx order)
    return refined


def radius_px(lock, tid):
    """A spot's radius in image px (mean of 4 directions; perspective makes it vary slightly)."""
    spot = lock.template.targets[tid]
    (x, y), r = spot.xy, spot.radius_mm
    c, *ring = lock.to_px([(x, y), (x + r, y), (x - r, y), (x, y + r), (x, y - r)])
    return float(np.mean([np.linalg.norm(q - c) for q in ring]))


def draw(img, lock, name):
    out = img.copy()
    cv2.polylines(out, [lock.corners_px.astype(np.int32)], True, (0, 255, 255), 2)
    for label, (x, y) in zip(("TL", "TR", "BR", "BL"), lock.corners_px):
        cv2.drawMarker(out, (int(x), int(y)), (0, 0, 255), cv2.MARKER_CROSS, 40, 3)
        cv2.putText(out, label, (int(x) + 10, int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
    for tid, (x, y) in lock.spots_px.items():
        col = COLOURS[tid[:2]]
        cv2.circle(out, (int(round(x)), int(round(y))), int(round(radius_px(lock, tid))), col, 2)
        cv2.circle(out, (int(round(x)), int(round(y))), 3, col, -1)
        dy = -22 if int(tid[1]) % 2 else 38          # alternate labels above / below the line
        cv2.putText(out, tid, (int(x) - 22, int(y) + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    info = (f"{name}  rotation {lock.tilt_deg:+.2f} deg  scale {lock.px_per_mm:.2f} px/mm  "
            f"spot radius ~{np.mean([radius_px(lock, t) for t in lock.spots_px]):.1f} px")
    cv2.putText(out, info, (30, out.shape[0] - 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
    cv2.putText(out, info, (30, out.shape[0] - 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    y0 = 40
    for k, v in NAMES.items():
        cv2.putText(out, f"{k} {v}", (30, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOURS[k], 2)
        y0 += 32
    return out


def zoom_strip(annotated, lock, scale=2):
    """Close-up of the centre line, where all the spots are, for easy checking."""
    ys = [y for _, y in lock.spots_px.values()]
    xs = [x for x, _ in lock.spots_px.values()]
    pad = int(60 * lock.px_per_mm / 2.8)
    y1, y2 = max(0, int(min(ys)) - pad), int(max(ys)) + pad
    x1, x2 = max(0, int(min(xs)) - pad), int(max(xs)) + pad
    strip = annotated[y1:y2, x1:x2]
    mid = strip.shape[1] // 2
    halves = [strip[:, :mid + 20], strip[:, mid - 20:]]
    halves = [cv2.resize(h, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) for h in halves]
    w = max(h.shape[1] for h in halves)
    halves = [cv2.copyMakeBorder(h, 0, 6, 0, w - h.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
              for h in halves]
    return np.vstack(halves)


def main(folder):
    template = load_template(TEMPLATE)
    OUT.mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(folder).glob("*.jpg")):
        img = load_frame(path)
        try:
            lock = locate(find_corners(img), template)
        except LocateError as e:
            print(f"{path.name}: NOT LOCKED: {e}")
            continue
        ann = draw(img, lock, path.name)
        cv2.imwrite(str(OUT / f"{path.stem}_spots.jpg"), ann)
        cv2.imwrite(str(OUT / f"{path.stem}_zoom.jpg"), zoom_strip(ann, lock))
        c = " ".join(f"{lbl}=({x:.0f},{y:.0f})" for lbl, (x, y) in zip(("TL", "TR", "BR", "BL"), lock.corners_px))
        bow = " ".join(f"{b:.0f}" for b in find_corners.last_bow_px)
        print(f"{path.name}: {c}  rot={lock.tilt_deg:+.2f}deg  {lock.px_per_mm:.2f}px/mm  edge bow px [{bow}]")
    print(f"\nannotated images in {OUT}")


if __name__ == "__main__" and "--rectify" not in sys.argv:
    folder = next((x for x in sys.argv[1:] if not x.startswith("--")), None)
    if folder is None:
        sys.exit("usage: python scripts/check_locator.py IMAGE_FOLDER [--rectify]")
    main(folder)


def rectify(img, lock, template, px_per_mm=4):
    """Top-down view of the board in board mm, with a 10 mm grid and the template spots."""
    w_mm, h_mm = template.size_mm
    S = np.diag([px_per_mm, px_per_mm, 1.0])
    M = S @ np.linalg.inv(lock.H)                    # image px -> board mm -> canvas px
    out = cv2.warpPerspective(img, M, (int(w_mm * px_per_mm), int(h_mm * px_per_mm)))
    for x in range(0, int(w_mm) + 1, 10):
        cv2.line(out, (x * px_per_mm, 0), (x * px_per_mm, out.shape[0]),
                 (180, 180, 255) if x % 50 else (0, 0, 255), 1)
        if x % 50 == 0:
            cv2.putText(out, f"{x}", (x * px_per_mm + 3, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    for y in range(0, int(h_mm) + 1, 10):
        cv2.line(out, (0, y * px_per_mm), (out.shape[1], y * px_per_mm),
                 (180, 180, 255) if y % 50 else (0, 0, 255), 1)
        cv2.putText(out, f"{y}", (3, y * px_per_mm - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    for tid, spot in template.targets.items():
        cx, cy = int(spot.xy[0] * px_per_mm), int(spot.xy[1] * px_per_mm)
        col = COLOURS[tid[:2]]
        cv2.circle(out, (cx, cy), int(spot.radius_mm * px_per_mm), col, 2)
        cv2.drawMarker(out, (cx, cy), col, cv2.MARKER_CROSS, 10, 1)
        cv2.putText(out, tid, (cx - 18, cy + (-26 if int(tid[1]) % 2 else 38)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    return out


if __name__ == "__main__" and "--rectify" in sys.argv:
    t = load_template(TEMPLATE)
    for path in sorted(Path(next(x for x in sys.argv[1:] if not x.startswith("--"))).glob("*.jpg")):
        im = load_frame(path)
        lk = locate(find_corners(im), t)
        cv2.imwrite(str(OUT / f"{path.stem}_topdown.jpg"), rectify(im, lk, t))
