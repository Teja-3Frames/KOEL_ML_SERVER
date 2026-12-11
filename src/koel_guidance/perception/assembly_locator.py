"""Board locator: 4 corner detections -> homography -> every spot's position in the image.

Input is the centre point of each `corner` detection from the detector. No model here.

    corners (any order) --order_corners--> TL, TR, BR, BL
                        --check_shape-->   reject misdetections
                        --homography-->    H: board mm -> image px
    H + template spots  -->                spot pixel positions, and px -> mm for assignment

Only `placement: fixed_orientation` is supported: the board always goes in the same way
round, tilted less than 45 deg, so corners are ordered by image position alone.

`BoardLocker` adds stability over frames: positions are locked only after the corners
have held still for a few frames, then it emits AssemblyPlaced once.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from koel_guidance.config.schema import AssemblyTemplate
from koel_guidance.events.types import AssemblyPlaced

CORNER_IDS = ("corner_tl", "corner_tr", "corner_br", "corner_bl")


class LocateError(ValueError):
    """The corners seen in this frame can't be trusted to lock spot positions."""


# --------------------------------------------------------------------------- geometry

def order_corners(points) -> np.ndarray:
    """Order 4 points as TL, TR, BR, BL using sums and differences (valid under 45 deg tilt)."""
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    if p.shape[0] != 4:
        raise LocateError(f"need exactly 4 corners, got {p.shape[0]}")
    s = p[:, 0] + p[:, 1]
    d = p[:, 1] - p[:, 0]
    idx = [int(np.argmin(s)), int(np.argmin(d)), int(np.argmax(s)), int(np.argmax(d))]
    if len(set(idx)) != 4:
        raise LocateError("corners are ambiguous (two points claim the same corner)")
    return p[idx]


def homography(src, dst) -> np.ndarray:
    """3x3 H with dst ~ H @ src, from exactly 4 point pairs (direct linear transform)."""
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    H = vt[-1].reshape(3, 3)
    return H / H[2, 2]


def apply_h(H: np.ndarray, pts) -> np.ndarray:
    p = np.asarray(pts, dtype=float).reshape(-1, 2)
    q = np.hstack([p, np.ones((len(p), 1))]) @ H.T
    return q[:, :2] / q[:, 2:3]


def _cross_z(a, b) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def check_shape(corners_px: np.ndarray, template: AssemblyTemplate,
                aspect_tol: float = 0.15, side_tol: float = 0.10) -> float:
    """Reject corner sets that can't be this board. Returns the board's tilt in degrees.

    - convex, clockwise in image coordinates (TL -> TR -> BR -> BL)
    - long/short side ratio within `aspect_tol` of the template's
    - opposite sides within `side_tol` of each other (perspective allows some difference)
    - tilt of the top edge within the template's max_rotation_deg
    """
    c = corners_px
    edges = [c[(i + 1) % 4] - c[i] for i in range(4)]
    turns = [_cross_z(edges[i], edges[(i + 1) % 4]) for i in range(4)]
    if not all(t > 0 for t in turns):
        raise LocateError("corners don't form a convex quadrilateral in TL-TR-BR-BL order")

    top, right, bottom, left = (float(np.linalg.norm(e)) for e in edges)
    if min(top, right, bottom, left) < 1:
        raise LocateError("two corners coincide")
    w_mm, h_mm = template.size_mm
    aspect = ((top + bottom) / 2) / ((left + right) / 2)
    want = w_mm / h_mm
    if abs(aspect / want - 1) > aspect_tol:
        raise LocateError(f"board aspect {aspect:.2f} doesn't match template {want:.2f}")
    for a, b, name in ((top, bottom, "top/bottom"), (left, right, "left/right")):
        if abs(a / b - 1) > side_tol:
            raise LocateError(f"{name} sides differ too much ({a:.0f} vs {b:.0f} px)")

    tilt = math.degrees(math.atan2(edges[0][1], edges[0][0]))
    if abs(tilt) > template.max_rotation_deg:
        raise LocateError(f"board tilted {tilt:.1f} deg, more than {template.max_rotation_deg} allowed")
    return tilt


# --------------------------------------------------------------------------- the lock

@dataclass(frozen=True)
class BoardLock:
    """Where the board is in the image, valid until the board moves."""
    template: AssemblyTemplate
    H: np.ndarray                       # board mm -> image px
    corners_px: np.ndarray              # TL, TR, BR, BL
    tilt_deg: float
    spots_px: dict[str, tuple[float, float]] = field(default_factory=dict)

    @property
    def H_inv(self) -> np.ndarray:
        return np.linalg.inv(self.H)

    @property
    def px_per_mm(self) -> float:
        """Average scale over the board (it varies a little across it under perspective)."""
        w_mm, h_mm = self.template.size_mm
        c = self.corners_px
        w_px = (np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3])) / 2
        h_px = (np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1])) / 2
        return float((w_px / w_mm + h_px / h_mm) / 2)

    @property
    def pose(self) -> tuple:
        """(x_px, y_px, angle_deg, px_per_mm) of the board centre, for AssemblyPlaced."""
        w_mm, h_mm = self.template.size_mm
        cx, cy = apply_h(self.H, [(w_mm / 2, h_mm / 2)])[0]
        return (round(float(cx), 1), round(float(cy), 1), round(self.tilt_deg, 2), round(self.px_per_mm, 3))

    def to_mm(self, pts_px) -> np.ndarray:
        return apply_h(self.H_inv, pts_px)

    def to_px(self, pts_mm) -> np.ndarray:
        return apply_h(self.H, pts_mm)

    def assign(self, point_px, slack: float = 1.0) -> str | None:
        """The spot a detection centre falls on, or None. Matched in board mm, nearest wins."""
        x, y = self.to_mm([point_px])[0]
        best, best_d = None, math.inf
        for spot in self.template.targets.values():
            d = math.hypot(x - spot.xy[0], y - spot.xy[1])
            if d <= spot.radius_mm * slack and d < best_d:
                best, best_d = spot.id, d
        return best

    def max_shift_px(self, other_corners_px) -> float:
        return float(np.max(np.linalg.norm(self.corners_px - order_corners(other_corners_px), axis=1)))


def locate(corner_points, template: AssemblyTemplate) -> BoardLock:
    """Lock spot positions from the corner detections of one frame.

    `corner_points` are (x, y) or (x, y, confidence). With more than 4, the 4 most
    confident are used.
    """
    if template.placement != "fixed_orientation":
        raise LocateError(f"placement {template.placement!r} needs a marker; not supported yet")
    pts = [tuple(p) for p in corner_points]
    if len(pts) > 4 and all(len(p) >= 3 for p in pts):
        pts = sorted(pts, key=lambda p: -p[2])[:4]
    corners = order_corners([p[:2] for p in pts])
    tilt = check_shape(corners, template)

    marks = {lm.id: lm.xy for lm in template.landmarks}
    board_mm = [marks[i] for i in CORNER_IDS]
    H = homography(board_mm, corners)
    ids = list(template.targets)
    proj = apply_h(H, [template.targets[i].xy for i in ids])
    spots = {i: (float(x), float(y)) for i, (x, y) in zip(ids, proj)}
    return BoardLock(template=template, H=H, corners_px=corners, tilt_deg=tilt, spots_px=spots)


# --------------------------------------------------------------------------- over frames

class BoardLocker:
    """Locks the board once its corners have held still, and emits AssemblyPlaced once.

    Feed it the corner detections of every frame it should look at. Frames with fewer
    than 4 corners (a hand over one, say) or a failed shape check reset the count;
    the lock is never made from a partial view.
    """

    def __init__(self, template: AssemblyTemplate, stable_frames: int = 5,
                 max_jitter_px: float = 4.0, source: str = "camera"):
        self.template = template
        self.stable_frames = stable_frames
        self.max_jitter_px = max_jitter_px
        self.source = source
        self.lock: BoardLock | None = None
        self.last_error: str | None = None
        self._candidate: BoardLock | None = None
        self._count = 0

    def update(self, t: float, corner_points, build_id: str) -> AssemblyPlaced | None:
        if self.lock is not None:
            return None
        try:
            found = locate(corner_points, self.template)
        except LocateError as e:
            self.last_error = str(e)
            self._candidate, self._count = None, 0
            return None
        self.last_error = None
        if self._candidate is not None and \
                self._candidate.max_shift_px(found.corners_px) <= self.max_jitter_px:
            self._count += 1
        else:
            self._candidate, self._count = found, 1
        if self._count < self.stable_frames:
            return None
        self.lock = found
        return AssemblyPlaced(t=t, template_id=self.template.template_id, build_id=build_id,
                              pose=found.pose, source=self.source)

    def reset(self) -> None:
        """Board removed: next build locks afresh."""
        self.lock, self._candidate, self._count = None, None, 0
