"""One frame's detections -> what each locked spot shows. No time, no smoothing (see event_filter).

Decided from COMPONENT detections at the configured spot positions. Per spot, in order:

    hand box over the spot          -> OCCLUDED  (why="hand")     no information
    component centre on the spot    -> PRESENT + component         (conf >= part_conf)
      (or, for a spot already holding that part, its box still covering the spot while its
       centre is off every spot: a bolt partly hidden by a hand, box shorter, centre shifted)
                                    -> UNCERTAIN                   (something there, not sure what)
    fitted spot under another loose part's box -> OCCLUDED (why="covered"): a part carried over it
    no component on the spot        -> EMPTY
      (but a spot that HOLDS a part needs its empty pen mark seen; otherwise OCCLUDED
       why="unseen": an arm / body / head covering it is not a removal. CHANGED 2026-12-18)

Spot classes (p<m>c<n>) are not used here by default: they proved unreliable as evidence of
an empty spot. With use_spot_classes=True the older rule applies: EMPTY needs the spot class
seen there, and nothing seen -> OCCLUDED (why="unseen"), which the filter turns into
UNCERTAIN after a while.

A missed part for a few frames reads EMPTY here; the event filter's hold time keeps that from
becoming a removal. A hand wins over everything: a part in a hand above a spot is not fitted.
Perception never looks at which part is expected; the engine does that.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from koel_guidance.events.types import Reading

from .assembly_locator import BoardLock
from .detector import Detection
from .spot_check import assign_components


@dataclass(frozen=True)
class SpotReading:
    reading: Reading
    component: str | None = None
    conf: float | None = None
    why: str = ""                 # "hand" / "covered" / "unseen" for OCCLUDED, "low_conf" for UNCERTAIN


def read_spots(lock: BoardLock, dets: list[Detection], components, *, hand_cls: str = "hand",
               part_conf: float = 0.5, spot_conf: float = 0.4, spot_max_mm: float = 8.0,
               hand_margin_mm: float = 5.0, slack: float = 1.0,
               use_spot_classes: bool = False, held: dict[str, str] | None = None,
               removal_needs_mark: bool = True) -> dict[str, SpotReading]:
    """Reading for every spot of the lock's template, from mapped detections of one frame.

    `held`: target -> component for spots whose current stable reading is that part (from the
    event filter). Only those can be kept by a covering box (see below); it never creates a fit.

    `removal_needs_mark` (CHANGED 2026-12-18, see CHANGELOG.md): a spot in `held` reads EMPTY only
    when its spot class (the empty pen mark) is seen there. A part missing with no mark in view
    means something covers the spot (a forearm across the board, a leg, a head over the camera),
    which the detector does not call "hand": OCCLUDED why="unseen", not a removal.
    """
    t = lock.template
    margin = hand_margin_mm * lock.px_per_mm
    hands = [d.cbox for d in dets if d.cls == hand_cls and d.cbox is not None]

    on_spot: dict[str, Detection] = {}
    loose = []
    for p in assign_components(lock, dets, components, slack=slack):
        if p.target and (p.target not in on_spot or p.det.conf > on_spot[p.target].conf):
            on_spot[p.target] = p.det
        elif not p.target:
            loose.append(p.det)
    # A fitted part whose centre is now off its spot but whose box still covers it: a long part
    # (bolt) partly hidden by a hand gets a shorter box, and its centre slides along it (seen:
    # 15-19 mm). It is still there. This only KEEPS a part the spot already holds (same class,
    # from `held`): a loose bolt lying across the board must not create a fit.
    # A fitted spot covered by a DIFFERENT loose part (one carried over it) is hidden, not empty.
    held = held or {}
    hidden: set[str] = set()
    for d in loose:
        if d.cbox is None:
            continue
        x1, y1, x2, y2 = d.cbox
        covered = [tid for tid, (x, y) in lock.spots_px.items()
                   if tid not in on_spot and tid in held and x1 <= x <= x2 and y1 <= y <= y2]
        same = [tid for tid in covered if held[tid] == d.cls]
        if same:
            on_spot[min(same, key=lambda k: math.dist(lock.spots_px[k], d.xy))] = d
        hidden.update(tid for tid in covered if held[tid] != d.cls)

    spot_seen: dict[str, float] = {}
    need_marks = use_spot_classes or (removal_needs_mark and bool(held))   # CHANGED 2026-12-18
    spot_dets = [d for d in dets if need_marks and d.spot_target in t.targets and d.conf >= spot_conf]
    if spot_dets:
        mm = lock.to_mm([d.xy for d in spot_dets])
        for d, (x, y) in zip(spot_dets, mm):
            sx, sy = t.targets[d.spot_target].xy
            if math.hypot(x - sx, y - sy) <= spot_max_mm:
                spot_seen[d.spot_target] = max(spot_seen.get(d.spot_target, 0.0), d.conf)

    out = {}
    for tid in t.targets:
        x, y = lock.spots_px[tid]
        if any(b[0] - margin <= x <= b[2] + margin and b[1] - margin <= y <= b[3] + margin for b in hands):
            out[tid] = SpotReading(Reading.OCCLUDED, why="hand")
        elif tid in on_spot:
            d = on_spot[tid]
            out[tid] = (SpotReading(Reading.PRESENT, d.cls, d.conf) if d.conf >= part_conf
                        else SpotReading(Reading.UNCERTAIN, None, d.conf, "low_conf"))
        elif tid in hidden:
            out[tid] = SpotReading(Reading.OCCLUDED, why="covered")
        elif removal_needs_mark and not use_spot_classes and tid in held:   # CHANGED 2026-12-18
            out[tid] = (SpotReading(Reading.EMPTY, None, spot_seen[tid]) if tid in spot_seen
                        else SpotReading(Reading.OCCLUDED, why="unseen"))
        elif not use_spot_classes:
            out[tid] = SpotReading(Reading.EMPTY)
        elif tid in spot_seen:
            out[tid] = SpotReading(Reading.EMPTY, None, spot_seen[tid])
        else:
            out[tid] = SpotReading(Reading.OCCLUDED, why="unseen")
    return out
