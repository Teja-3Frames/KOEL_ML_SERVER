"""The whole chain after the detector, one frame at a time: what the live loop runs.

    mapped detections of a frame
      -> BoardLocker (+ best_corners)      board found and still  -> AssemblyPlaced
         orientation check                 reversed -> not started, wait for the board to be turned
         refine_spots, empty_at_start      spot positions corrected, spots seen empty sent as EMPTY
      -> read_spots -> EventFilter         stable changes of each spot -> TargetObserved
      -> EventQueue -> Engine              the decisions

Also:
  - board removed: no corner seen near the locked corners for `removed_after_s` -> AssemblyRemoved,
    the build ends and the next board locks afresh.
  - camera stalled: source_fault() / source_restored() -> SourceFault / SourceRestored.
  - operator decisions: review(), new_build().

Times are the caller's (seconds, increasing). Nothing here touches the camera, the GPU or the
screen, so it is the same code on recorded detections and on a live camera.
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field, replace

from koel_guidance.engine import Engine
from koel_guidance.events.queue import EventQueue
from koel_guidance.events.types import (AssemblyRemoved, Event, Reading, ReviewDecision, SourceFault,
                                        SourceRestored, TargetObserved)
from koel_guidance.perception.assembly_locator import BoardLocker
from koel_guidance.perception.event_filter import EventFilter
from koel_guidance.perception.spot_check import (best_corners, check_orientation, empty_at_start,
                                                 refine_spots)
from koel_guidance.perception.target_reader import SpotReading, read_spots

CAMERA = "fixed_top"


@dataclass
class FrameResult:
    """What one frame did, for the display and the log."""
    t: float
    lock: object | None = None                       # BoardLock, once locked
    readings: dict[str, SpotReading] = field(default_factory=dict)
    events: list[Event] = field(default_factory=list)   # events the engine applied this frame
    log: list[dict] = field(default_factory=list)       # engine log entries this frame
    notes: list[str] = field(default_factory=list)      # pipeline messages (lock, orientation, removal)


class BuildPipeline:
    def __init__(self, template, procedure, *, hold_s: float | None = None, refine: bool = True,
                 removed_after_s: float = 3.0, corner_tol_mm: float = 15.0, before_s: float = 3.0,
                 build_id=None):
        self.template, self.proc = template, procedure
        self.refine = refine
        self.removed_after_s, self.corner_tol_mm, self.before_s = removed_after_s, corner_tol_mm, before_s
        self.build_id = build_id or (lambda: time.strftime("%Y%m%d-%H%M%S"))
        self.locker = BoardLocker(template)
        self.flt = EventFilter() if hold_s is None else EventFilter(hold_s=hold_s)
        self.queue = EventQueue(reorder_window_s=self.flt.hold_s + 0.2)
        self.engine = Engine(procedure)
        self.lock = None
        self.orientation = None
        self.refinement = None
        self.reversed_note = False
        self.faulted = False
        self.applied: list[Event] = []                 # every event the engine got, in order
        self._recent: deque = deque(maxlen=self.locker.stable_frames)
        self._before: deque = deque()                  # (t, dets) up to before_s before the lock
        self._corner_seen_t = None
        self._last_t = float("-inf")

    # ------------------------------------------------------------ per frame

    def step(self, t: float, dets, frame_ref: str | None = None) -> FrameResult:
        """One frame's mapped detections (CameraModel.map_detections)."""
        t = max(t, self._last_t)
        self._last_t = t
        res = FrameResult(t)
        if self.faulted:
            self.source_restored(t, res)
        if self.lock is None:
            self._try_lock(t, dets, res)
        else:
            if self._board_gone(t, dets):
                self._remove(t, res, "board removed (no corner seen for "
                                     f"{self.removed_after_s:.0f} s)")
            else:
                res.readings = read_spots(self.lock, dets, self.proc.components, held=self.flt.held())
                self._push(self.flt.update(t, res.readings, evidence_ref=frame_ref), t, res)
        res.lock = self.lock
        return res

    def _try_lock(self, t, dets, res):
        self._recent.append(dets)
        self._before.append((t, dets))
        while self._before and self._before[0][0] < t - self.before_s:
            self._before.popleft()
        corners = best_corners([d for d in dets if d.cls == "corner"], self.template) or []
        placed = self.locker.update(t, corners, build_id="")
        if placed is None:
            return
        placed = replace(placed, build_id=self.build_id())
        lock = self.locker.lock
        orient = check_orientation(lock, [d for fr in self._recent for d in fr])
        if orient.verdict == "reversed":
            if not self.reversed_note:
                res.notes.append("board is the wrong way round: turn it; the build starts when it is right")
                self.reversed_note = True
            self.locker.reset()
            return
        self.reversed_note = False
        self.orientation, self.refinement = orient, None
        if orient.verdict == "ok" and self.refine:
            self.refinement = refine_spots(lock, list(self._recent))
            lock = self.refinement.lock
        self.lock = lock
        self._corner_seen_t = t
        empty = empty_at_start(lock, [d for _, d in self._before], self.proc.components)
        res.notes.append(f"board locked ({placed.build_id}), orientation {orient.verdict}"
                         + (f", {len(self.refinement.moved_mm)} spots refined" if self.refinement else "")
                         + f", {len(empty)}/{len(self.template.targets)} seen empty")
        self.flt.reset()
        self._push([placed] + [TargetObserved(t, target=tid, reading=Reading.EMPTY, evidence_ref="board lock",
                                              source="camera") for tid in empty], t, res)

    def _board_gone(self, t, dets) -> bool:
        """True once no corner detection has been near a locked corner for removed_after_s.

        One corner near its locked place is enough to say the board is still there: hands
        cover corners all the time during a build."""
        tol = self.corner_tol_mm * self.lock.px_per_mm
        if any(math.dist(d.xy, c) <= tol for d in dets if d.cls == "corner" for c in self.lock.corners_px):
            self._corner_seen_t = t
        return t - self._corner_seen_t >= self.removed_after_s

    def _remove(self, t, res, why):
        self._push([AssemblyRemoved(t, source="camera")], t, res, drain=True)
        res.notes.append(why)
        self.lock = None
        self.locker.reset()
        self.flt.reset()
        self._recent.clear()
        self._before.clear()

    def _push(self, events, now, res, drain=False):
        for e in events:
            self.queue.push(e)
        ready = self.queue.drain() if drain else self.queue.pop_ready(now)
        for e in ready:
            self.applied.append(e)
            res.events.append(e)
            res.log += self.engine.handle(e)
        if not drain:
            res.log += self.engine.advance(now - self.queue.window)

    # ------------------------------------------------------------ outside events

    def tick(self, t: float) -> FrameResult:
        """No frame, time moves on (camera stalled): timeouts still run."""
        res = FrameResult(max(t, self._last_t), lock=self.lock)
        self._push([], res.t, res)
        return res

    def source_fault(self, t: float) -> FrameResult:
        res = FrameResult(max(t, self._last_t), lock=self.lock)
        if not self.faulted:
            self.faulted = True
            res.notes.append("camera stalled")
            self._push([SourceFault(res.t, camera=CAMERA, source="camera")], res.t, res)
        return res

    def source_restored(self, t: float, res: FrameResult | None = None) -> FrameResult:
        res = res or FrameResult(t, lock=self.lock)
        if self.faulted:
            self.faulted = False
            res.notes.append("camera back")
            self._push([SourceRestored(t, camera=CAMERA, source="camera")], t, res)
        return res

    def pending_review(self) -> list[str]:
        """Targets the engine can't verify and wants a person to decide on."""
        b = self.engine.build
        if b is None:
            return []
        v = self.engine.view()
        if v.get("control") != "REVIEW_REQUIRED":
            return []
        msg = v["message"]
        if msg.startswith("Cannot verify "):
            return msg.removeprefix("Cannot verify ").removesuffix(". Review needed.").split(", ")
        return []

    def review(self, t: float, approve: bool, reviewer: str = "operator", reason: str = "") -> FrameResult:
        """Decision on the first target waiting for review."""
        res = FrameResult(max(t, self._last_t), lock=self.lock)
        pending = self.pending_review()
        if not pending:
            res.notes.append("nothing to review")
            return res
        target = pending[0]
        res.notes.append(f"{target} {'approved' if approve else 'rejected'} by {reviewer}")
        self._push([ReviewDecision(res.t, target=target, approve=approve, reviewer=reviewer, role="operator",
                                   reason=reason or ("operator approved" if approve else "operator rejected"),
                                   source="operator")], res.t, res)
        return res

    def new_build(self, t: float) -> FrameResult:
        """Operator: end this build now and lock the board afresh."""
        res = FrameResult(max(t, self._last_t))
        if self.lock is not None or self.engine.build is not None:
            self._remove(res.t, res, "new build requested")
        else:
            self.locker.reset()
        return res

    def close(self, t: float) -> FrameResult:
        """End of session: apply everything still queued. The build is left as it is."""
        res = FrameResult(max(t, self._last_t), lock=self.lock)
        self._push([], res.t, res, drain=True)
        return res
