"""Per-frame spot readings -> TargetObserved events, only when a spot's STABLE reading changes.

For each spot, the readings of the last `hold_s` seconds are kept. A reading becomes
stable when it makes up at least `min_frac` of that window (so one or two flickering
frames don't block it) and the spot has been watched for at least `hold_s`. The event
is dated back to the first frame of that reading in the window: its onset, as the engine
expects. Events can therefore come out slightly behind each other in time; feed them
through events.EventQueue with a reorder window longer than hold_s.

"unseen" (neither a part nor the empty spot was detected) counts as OCCLUDED: brief
misses and arms passing over carry no information. If it lasts `unseen_to_uncertain_s`,
it becomes UNCERTAIN: something sits on the spot that the detector can't name, and the
engine will ask for a review instead of waiting forever.
"""
from __future__ import annotations

from collections import Counter, deque

from koel_guidance.events.types import Reading, TargetObserved

from .target_reader import SpotReading


class _Spot:
    __slots__ = ("window", "stable", "known", "first_t", "unseen_since")

    def __init__(self):
        self.window: deque = deque()          # (t, key, conf)
        self.stable = None                    # (Reading, component) last emitted
        self.known = None                     # last emitted reading that wasn't OCCLUDED
        self.first_t = None
        self.unseen_since = None


class EventFilter:
    def __init__(self, hold_s: float = 0.3, min_frac: float = 0.8, unseen_to_uncertain_s: float = 3.0,
                 source: str = "camera"):
        self.hold_s, self.min_frac = hold_s, min_frac
        self.unseen_to_uncertain_s = unseen_to_uncertain_s
        self.source = source
        self.spots: dict[str, _Spot] = {}

    def reset(self) -> None:
        """New build (or board relocked): forget everything, next stable readings are re-sent."""
        self.spots.clear()

    def stable(self, target: str):
        s = self.spots.get(target)
        return s.stable if s else None

    def held(self) -> dict[str, str]:
        """target -> component, for spots whose last informative stable reading is PRESENT.

        A hand over a spot (OCCLUDED) carries no information, so it doesn't clear this: the
        engine also keeps the last state through occlusion. Used by read_spots."""
        return {tid: s.known[1] for tid, s in self.spots.items()
                if s.known and s.known[0] == Reading.PRESENT and s.known[1]}

    def update(self, t: float, readings: dict[str, SpotReading], evidence_ref: str | None = None
               ) -> list[TargetObserved]:
        out = []
        for tid, r in readings.items():
            s = self.spots.setdefault(tid, _Spot())
            if s.first_t is None:
                s.first_t = t
            if r.reading == Reading.OCCLUDED and r.why == "unseen":
                s.unseen_since = t if s.unseen_since is None else s.unseen_since
                long = t - s.unseen_since >= self.unseen_to_uncertain_s
                key = (Reading.UNCERTAIN, None) if long else (Reading.OCCLUDED, None)
            else:
                s.unseen_since = None
                key = (r.reading, r.component if r.reading == Reading.PRESENT else None)
            s.window.append((t, key, r.conf))
            while s.window and s.window[0][0] < t - self.hold_s:
                s.window.popleft()
            if t - s.first_t < self.hold_s:
                continue
            top, n = Counter(k for _, k, _ in s.window).most_common(1)[0]
            if top == s.stable or n < self.min_frac * len(s.window):
                continue
            onset = next(ti for ti, k, _ in s.window if k == top)
            confs = [c for _, k, c in s.window if k == top and c is not None]
            s.stable = top
            if top[0] != Reading.OCCLUDED:
                s.known = top
            out.append(TargetObserved(onset, target=tid, reading=top[0], component=top[1],
                                      confidence=round(sum(confs) / len(confs), 3) if confs else None,
                                      evidence_ref=evidence_ref, source=self.source))
        return out
