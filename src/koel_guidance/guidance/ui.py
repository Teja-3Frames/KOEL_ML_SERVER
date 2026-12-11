"""Operator screen: a message panel on top, the corrected camera frame below with spots, parts and hands.

CHANGED 2026-12-11 (see CHANGELOG.md): panel moved from the bottom to the top, TrueType font without
outline, spot colours changed (green = correct part, red = wrong / too early / already there,
white = empty; before: green = empty, red = any part).

Spot circles (BGR):
  green ring + name        correct part, fitted in the right order
  red ring + WRONG / EARLY wrong part, fitted too early, or already there before the build
  white ring               empty
  orange ring              unsure what is there
  blue ring                a hand is over it
  grey ring                nothing seen
Top panel: the engine's control state and message (colour = state), then the status line and latest note.
Text is drawn with a TrueType font (PIL): system sans-serif, else matplotlib's DejaVu, else PIL's default.
"""
from __future__ import annotations

import os
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from koel_guidance.events.types import Reading

GREEN, RED, ORANGE, BLUE = (0, 170, 0), (0, 0, 220), (0, 140, 255), (220, 120, 0)
WHITE, GREY, YELLOW = (255, 255, 255), (150, 150, 150), (0, 255, 255)
PANEL_BG = (40, 40, 40)
CONTROL_COL = {"RUNNING": (0, 140, 0), "COMPLETED": (0, 140, 0), "HALTED": (0, 0, 200),
               "REVIEW_REQUIRED": (0, 140, 255), "SYSTEM_FAULT": (120, 0, 120), "NOT_STARTED": (90, 90, 90),
               "ABORTED": (90, 90, 90)}
ISSUE_TAG = {"WRONG_COMPONENT": "WRONG", "OUT_OF_SEQUENCE": "TOO EARLY", "PREEXISTING_PART": "ALREADY THERE"}
PANEL_H = 84

# ---------------------------------------------------------------- font

_FONT_DIRS = ["/usr/share/fonts", "/usr/local/share/fonts", os.path.expanduser("~/.fonts"), "C:/Windows/Fonts"]
_REGULAR = ["Ubuntu-R.ttf", "NotoSans-Regular.ttf", "OpenSans-Regular.ttf", "segoeui.ttf", "DejaVuSans.ttf"]
_BOLD = ["Ubuntu-B.ttf", "NotoSans-Bold.ttf", "OpenSans-Bold.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf"]


@lru_cache(maxsize=None)
def _font_path(bold: bool):
    want = _BOLD if bold else _REGULAR
    found = {}
    for d in _FONT_DIRS:
        if os.path.isdir(d):
            for root, _, files in os.walk(d):
                for f in files:
                    if f in want and f not in found:
                        found[f] = os.path.join(root, f)
    for f in want:
        if f in found:
            return found[f]
    try:
        import matplotlib
        p = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", want[-1])
        if os.path.exists(p):
            return p
    except Exception:
        pass
    return None


@lru_cache(maxsize=64)
def font(size: int, bold: bool = False):
    p = _font_path(bold)
    if p:
        return ImageFont.truetype(p, size)
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def tw(s, size, bold=False):
    return int(font(size, bold).getlength(s))


def fit_size(s, max_w, size, bold=False, min_size=11):
    while size > min_size and tw(s, size, bold) > max_w:
        size -= 1
    return size


class Texts:
    """Text is queued while shapes are drawn, then rendered in one PIL pass."""

    def __init__(self):
        self.ops = []

    def add(self, s, xy, size, col, bold=False, anchor="ls"):
        self.ops.append((s, (int(xy[0]), int(xy[1])), size, col, bold, anchor))

    def render(self, img):
        pil = Image.fromarray(img)              # BGR tuples on a BGR array: same order, no swap needed
        d = ImageDraw.Draw(pil)
        for s, xy, size, col, bold, anchor in self.ops:
            d.text(xy, s, font=font(size, bold), fill=tuple(col), anchor=anchor)
        return np.asarray(pil).copy()


# ---------------------------------------------------------------- camera correction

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


# ---------------------------------------------------------------- drawing

def _label(img, T, s, c, r, col, above):
    """Part name in a small filled box next to the spot (white text, no outline)."""
    w, h = tw(s, 13, True) + 10, 19
    x = int(c[0] - w / 2)
    y = c[1] - r - 6 - h if above else c[1] + r + 6
    x = min(max(x, 2), img.shape[1] - w - 2)
    cv2.rectangle(img, (x, y), (x + w, y + h), col, -1)
    T.add(s, (x + w // 2, y + h // 2), 13, WHITE, True, "mm")


def draw(img, s: float, dets, lock, readings, proc, view: dict, top: str, notes: list[str] = ()):
    """Draw on `img` (corrected frame scaled by `s`); return [message panel ; img]."""
    S = lambda p: (int(p[0] * s), int(p[1] * s))  # noqa: E731
    T = Texts()
    issues_at = {}
    for i in view.get("issues", []):
        if i["kind"] in ISSUE_TAG:
            issues_at.setdefault(i["key"], i["kind"])
    tstate = view.get("targets", {})

    for d in dets:
        if d.cls == "corner":
            cv2.drawMarker(img, S(d.xy), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
        elif d.cls == "hand" and d.cbox:
            cv2.rectangle(img, S(d.cbox[:2]), S(d.cbox[2:]), BLUE, 2)
    if lock is not None:
        cv2.polylines(img, [np.array([S(c) for c in lock.corners_px])], True, YELLOW, 2, cv2.LINE_AA)
        for tid, xy in lock.spots_px.items():
            r = max(int(lock.template.targets[tid].radius_mm * lock.px_per_mm * s), 4)
            c, rd = S(xy), readings.get(tid)
            above = int(tid[1]) % 2 == 1
            state = tstate.get(tid, "").replace(" (occluded)", "")
            if tid in issues_at:                                     # wrong / too early / already there
                cv2.circle(img, c, r + 3, RED, 3, cv2.LINE_AA)
                kind = issues_at[tid]
                seen = rd.component if rd is not None and rd.component else None
                if kind == "WRONG_COMPONENT":
                    txt = f"{seen.replace('_', ' ')} WRONG" if seen else "WRONG PART"
                else:
                    txt = f"{(seen or proc.expected_component(tid)).replace('_', ' ')} {ISSUE_TAG[kind]}"
                _label(img, T, txt, c, r + 3, RED, above)
            elif state == "EXPECTED_COMPONENT_PRESENT":               # correct part, right order
                cv2.circle(img, c, r + 3, GREEN, 3, cv2.LINE_AA)
                _label(img, T, proc.expected_component(tid).replace("_", " "), c, r + 3, GREEN, above)
            elif rd is None:
                continue
            elif rd.reading == Reading.PRESENT:                        # seen, not yet confirmed by the engine
                good = proc.expected_component(tid) == rd.component
                cv2.circle(img, c, r + 3, GREEN if good else RED, 3, cv2.LINE_AA)
                _label(img, T, f"{rd.component.replace('_', ' ')}{'' if good else ' WRONG'}", c, r + 3,
                       GREEN if good else RED, above)
            elif rd.reading == Reading.EMPTY:
                cv2.circle(img, c, r, WHITE, 2, cv2.LINE_AA)
            elif rd.reading == Reading.UNCERTAIN:
                cv2.circle(img, c, r, ORANGE, 3, cv2.LINE_AA)
            elif rd.why == "hand":
                cv2.circle(img, c, r, BLUE, 2, cv2.LINE_AA)
            else:
                cv2.circle(img, c, r, GREY, 2, cv2.LINE_AA)

    # message panel on top
    w = img.shape[1]
    panel = np.full((PANEL_H, w, 3), PANEL_BG, np.uint8)
    ctrl = view.get("control") or "NOT_STARTED"
    cv2.rectangle(panel, (0, 0), (w, 50), CONTROL_COL.get(ctrl, (60, 60, 60)), -1)
    state = ctrl.replace("_", " ")
    msg = view.get("message") or ""
    sw = tw(state, 20, True)
    T_p = Texts()
    T_p.add(state, (14, 25), 20, WHITE, True, "lm")
    T_p.add(msg, (14 + sw + 18, 25), fit_size(msg, w - sw - 46, 18), WHITE, False, "lm")
    status = top + ("     " + notes[-1] if notes else "")
    T_p.add(status, (14, 67), fit_size(status, w - 28, 14), (220, 220, 220), False, "lm")
    for s_, (x, y), *rest in T.ops:
        T_p.ops.append((s_, (x, y + PANEL_H), *rest))
    return T_p.render(np.vstack([panel, img]))


def has_gui() -> bool:
    """False for opencv-python-headless (no window can be opened)."""
    info = cv2.getBuildInformation()
    gui = info[info.find("GUI:"):].splitlines()[0] if "GUI:" in info else ""
    return "NONE" not in gui.upper()
