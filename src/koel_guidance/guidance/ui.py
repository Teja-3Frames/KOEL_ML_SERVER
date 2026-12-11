"""Operator screen: the corrected camera frame with spots, parts and the engine's message drawn on it.

Colours (BGR) as in scripts/render_video.py:
  green circle = empty, red ring + name = part fitted (" WRONG" if not the expected part),
  orange = unsure, blue = hand over it, grey = nothing seen.
Bottom bar: the engine's control state and message (green running, red halted, orange review).
"""
from __future__ import annotations

import cv2
import numpy as np

from koel_guidance.events.types import Reading

CONTROL_COL = {"RUNNING": (0, 140, 0), "COMPLETED": (0, 140, 0), "HALTED": (0, 0, 220),
               "REVIEW_REQUIRED": (0, 140, 255), "SYSTEM_FAULT": (120, 0, 120), "NOT_STARTED": (90, 90, 90),
               "ABORTED": (90, 90, 90)}


def put(img, text, org, col, scale, th=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), th + 3)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th)


class Corrector:
    """Raw frame -> corrected, scaled frame for display (precomputed maps: fast enough per frame)."""

    def __init__(self, cam, scale: float):
        self.cam, self.s = cam, scale
        self.maps = (None if cam.K is None else
                     cv2.initUndistortRectifyMap(cam.K, cam.dist, None, cam.K, (cam.w, cam.h), cv2.CV_16SC2))
        self.rot = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                    270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(cam.rotate_deg)

    def __call__(self, raw):
        img = raw if self.maps is None else cv2.remap(raw, *self.maps, cv2.INTER_LINEAR)
        img = cv2.rotate(img, self.rot) if self.rot is not None else img
        return cv2.resize(img, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA)


def draw(img, s: float, dets, lock, readings, proc, view: dict, top: str, notes: list[str] = ()):
    """Draw on `img` (corrected frame scaled by `s`) in place."""
    S = lambda p: (int(p[0] * s), int(p[1] * s))  # noqa: E731
    for d in dets:
        if d.cls == "corner":
            cv2.drawMarker(img, S(d.xy), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
        elif d.cls == "hand" and d.cbox:
            cv2.rectangle(img, S(d.cbox[:2]), S(d.cbox[2:]), (220, 120, 0), 2)
    if lock is not None:
        cv2.polylines(img, [np.array([S(c) for c in lock.corners_px])], True, (0, 255, 255), 2)
        for tid, xy in lock.spots_px.items():
            r = max(int(lock.template.targets[tid].radius_mm * lock.px_per_mm * s), 4)
            c, rd = S(xy), readings.get(tid)
            if rd is None:
                continue
            if rd.reading == Reading.PRESENT:
                good = proc.expected_component(tid) == rd.component
                cv2.circle(img, c, r + 3, (0, 0, 255), 3)
                put(img, f"{rd.component}{'' if good else ' WRONG'}",
                    (c[0] - 20, c[1] - r - 8 if int(tid[1]) % 2 else c[1] + r + 16), (0, 0, 200), 0.4, 1)
            elif rd.reading == Reading.EMPTY:
                cv2.circle(img, c, r, (0, 170, 0), 2)
            elif rd.reading == Reading.UNCERTAIN:
                cv2.circle(img, c, r, (0, 140, 255), 3)
            elif rd.why == "hand":
                cv2.circle(img, c, r, (220, 120, 0), 2)
            else:
                cv2.circle(img, c, r, (150, 150, 150), 2)
    put(img, top, (12, 26), (0, 0, 0), 0.6)
    for i, n in enumerate(notes):
        put(img, n, (12, 56 + 26 * i), (0, 0, 160), 0.55)
    hh, ww = img.shape[:2]
    cv2.rectangle(img, (0, hh - 40), (ww, hh), CONTROL_COL.get(view.get("control"), (60, 60, 60)), -1)
    cv2.putText(img, f"{view.get('control')}: {view.get('message')}"[:150], (12, hh - 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


def has_gui() -> bool:
    """False for opencv-python-headless (no window can be opened)."""
    info = cv2.getBuildInformation()
    gui = info[info.find("GUI:"):].splitlines()[0] if "GUI:" in info else ""
    return "NONE" not in gui.upper()
