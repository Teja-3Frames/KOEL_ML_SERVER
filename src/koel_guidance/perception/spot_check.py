"""Checks that use the detector's spot classes (p<position>c<component>), plus part assignment.

Orientation: the corners alone can't tell a board placed the right way round from one
turned 180 deg; both give the same 4 corner points. The spot detections can: once the
board is locked, a detected `p1c1` must land on C1P1's template position. If it lands
where C1P1 would be on a reversed board, the board is the wrong way round.

Spots are only visible while empty, so run the orientation check when the board is
locked at build start. Later in the build, fitted parts cover them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from .assembly_locator import BoardLock, apply_h
from .detector import Detection


@dataclass(frozen=True)
class Orientation:
    verdict: str                  # "ok", "reversed" or "unknown"
    n_spots: int                  # spot detections used
    err_mm: float                 # mean distance to the template, as placed
    err_reversed_mm: float        # mean distance if the board were turned 180 deg
    residuals_mm: dict[str, tuple[float, float]] = field(default_factory=dict)   # target -> (dx, dy)
    unknown_classes: tuple[str, ...] = ()


def check_orientation(lock: BoardLock, dets: list[Detection], min_spots: int = 3,
                      max_err_mm: float = 15.0) -> Orientation:
    """Compare detected spot centres (corrected px) with the template, as placed and reversed."""
    t = lock.template
    w, h = t.size_mm
    spots = [d for d in dets if d.spot_target]
    unknown = tuple(sorted({d.cls for d in spots if d.spot_target not in t.targets}))
    spots = [d for d in spots if d.spot_target in t.targets]
    # one detection per spot: keep the most confident
    best: dict[str, Detection] = {}
    for d in spots:
        if d.spot_target not in best or d.conf > best[d.spot_target].conf:
            best[d.spot_target] = d
    if len(best) < min_spots:
        return Orientation("unknown", len(best), math.nan, math.nan, {}, unknown)

    ids = list(best)
    seen = lock.to_mm([best[i].xy for i in ids])
    want = np.array([t.targets[i].xy for i in ids], float)
    want_rev = np.stack([w - want[:, 0], h - want[:, 1]], axis=1)
    err = float(np.mean(np.linalg.norm(seen - want, axis=1)))
    err_rev = float(np.mean(np.linalg.norm(seen - want_rev, axis=1)))
    res = {i: (round(float(sx - wx), 1), round(float(sy - wy), 1))
           for i, (sx, sy), (wx, wy) in zip(ids, seen, want)}
    if err <= max_err_mm and err < err_rev:
        verdict = "ok"
    elif err_rev <= max_err_mm and err_rev < err:
        verdict = "reversed"
    else:
        verdict = "unknown"
    return Orientation(verdict, len(best), round(err, 2), round(err_rev, 2), res, unknown)


@dataclass(frozen=True)
class Placement:
    det: Detection
    target: str | None            # spot it sits on, or None (loose on the board, in a hand, ...)
    xy_mm: tuple[float, float]


def assign_components(lock: BoardLock, dets: list[Detection], components, slack: float = 1.0) -> list[Placement]:
    """Each component detection -> the spot under its centre (nearest within the spot radius)."""
    comps = set(components)
    out = []
    for d in dets:
        if d.cls not in comps:
            continue
        x, y = lock.to_mm([d.xy])[0]
        out.append(Placement(d, lock.assign(d.xy, slack=slack), (round(float(x), 1), round(float(y), 1))))
    return out


def best_corners(corner_dets: list[Detection], template, max_candidates: int = 8):
    """Pick the 4 corner detections that make the most plausible board.

    The detector sometimes fires on board-edge features with confidence as high as a real
    corner (seen up to 0.85), so "4 most confident" can pick a wrong set. Every 4-subset of
    the most confident candidates that passes the locator's shape check is scored by total
    confidence minus how far its aspect ratio is from the template's; the best wins.
    Returns (x, y, conf) tuples, or None if no subset passes.
    """
    from itertools import combinations

    from .assembly_locator import LocateError, locate

    cands = sorted(corner_dets, key=lambda d: -d.conf)[:max_candidates]
    if len(cands) < 4:
        return None
    w, h = template.size_mm
    best, best_score = None, -math.inf
    for combo in combinations(cands, 4):
        pts = [(*d.xy, d.conf) for d in combo]
        try:
            lock = locate(pts, template)
        except LocateError:
            continue
        c = lock.corners_px
        wpx = (np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3])) / 2
        hpx = (np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1])) / 2
        score = sum(d.conf for d in combo) - 10 * abs((wpx / hpx) / (w / h) - 1)
        if score > best_score:
            best, best_score = pts, score
    return best


@dataclass(frozen=True)
class SpotRefinement:
    lock: BoardLock                                   # same homography, refined spot positions
    moved_mm: dict[str, tuple[float, float]]          # target -> (dx, dy) applied
    rejected_mm: dict[str, tuple[float, float]]       # seen, but too far from the template: kept as template
    not_seen: tuple[str, ...]                         # too few frames: kept as template


def refine_spots(lock: BoardLock, frames: list[list[Detection]], max_off_mm: float = 8.0,
                 min_frac: float = 0.5) -> SpotRefinement:
    """Correct template spot positions with the detected spot centres at build start.

    `frames` are the mapped detections of the frames used to lock the board (empty board,
    orientation checked). For each spot class, the most confident detection per frame is
    turned into board mm and the per-axis median over the frames is taken. A spot seen in
    at least `min_frac` of the frames and within `max_off_mm` of its template position
    moves there; otherwise it keeps the template position.

    The result is a lock whose template carries the refined mm positions, so spots_px,
    assign() and to_mm() all agree. The homography (from the corners) is unchanged.
    """
    t = lock.template
    seen: dict[str, list] = {}
    for dets in frames:
        best: dict[str, Detection] = {}
        for d in dets:
            tid = d.spot_target
            if tid in t.targets and (tid not in best or d.conf > best[tid].conf):
                best[tid] = d
        for tid, d in best.items():
            seen.setdefault(tid, []).append(d.xy)

    need = max(1, math.ceil(min_frac * len(frames)))
    targets, moved, rejected, missing = dict(t.targets), {}, {}, []
    for tid, spot in t.targets.items():
        pts = seen.get(tid, [])
        if len(pts) < need:
            missing.append(tid)
            continue
        mx, my = np.median(lock.to_mm(pts), axis=0)
        dx, dy = float(mx - spot.xy[0]), float(my - spot.xy[1])
        if math.hypot(dx, dy) > max_off_mm:
            rejected[tid] = (round(dx, 1), round(dy, 1))
            continue
        targets[tid] = replace(spot, xy=(float(mx), float(my)))
        moved[tid] = (round(dx, 1), round(dy, 1))

    new_t = replace(t, targets=targets)
    ids = list(targets)
    proj = apply_h(lock.H, [targets[i].xy for i in ids])
    spots_px = {i: (float(x), float(y)) for i, (x, y) in zip(ids, proj)}
    return SpotRefinement(replace(lock, template=new_t, spots_px=spots_px), moved, rejected, tuple(missing))


def empty_at_start(lock: BoardLock, frames: list[list[Detection]], components, min_frames: int = 2,
                   max_shift_mm: float = 5.0) -> list[str]:
    """Spots seen empty while the board was being locked: evidence they started empty.

    `frames` are the mapped detections of the frames up to the lock (a few seconds). Only
    frames where the board was already in place count: its corners (best_corners) within
    `max_shift_mm` of the lock's. Without that, frames from before the board arrived would
    show "no part" everywhere and a pre-assembled board would pass as empty.
    A spot counts as empty if the spot reader (component-based) read it EMPTY in at least
    `min_frames` of those frames. Send these as EMPTY readings at the lock, so a part fitted
    right after the board goes down is a normal fit, not a part that was already there.
    """
    from .target_reader import read_spots

    tol = max_shift_mm * lock.px_per_mm
    count: dict[str, int] = {}
    for dets in frames:
        pts = best_corners([d for d in dets if d.cls == "corner"], lock.template)
        if pts is None or lock.max_shift_px([p[:2] for p in pts]) > tol:
            continue
        for tid, r in read_spots(lock, dets, components).items():
            if r.reading.value == "EMPTY":
                count[tid] = count.get(tid, 0) + 1
    return [tid for tid in lock.template.targets if count.get(tid, 0) >= min_frames]
