"""Ordered event queue.

Events can arrive slightly out of capture-time order (the event filter dates a reading
back to its onset; two cameras have different delays). The queue holds each event for
`reorder_window_s` of arrival-clock time and releases events in capture-time order.
The window must exceed the longest hold time in the event filter.
"""
from __future__ import annotations

import heapq
import itertools

from .types import Event


class EventQueue:
    def __init__(self, reorder_window_s: float = 1.5):
        self.window = reorder_window_s
        self._heap: list = []
        self._seq = itertools.count()
        self._seen: set[str] = set()
        self.released_until = float("-inf")
        self.late: list[Event] = []          # arrived after their time was already released

    def push(self, event: Event) -> None:
        if event.event_id in self._seen:     # duplicate delivery is harmless
            return
        self._seen.add(event.event_id)
        if event.t < self.released_until:
            self.late.append(event)
            return
        heapq.heappush(self._heap, (event.t, next(self._seq), event))

    def pop_ready(self, now: float) -> list[Event]:
        """Release every event older than now - window, in capture-time order."""
        horizon = now - self.window
        out = []
        while self._heap and self._heap[0][0] <= horizon:
            out.append(heapq.heappop(self._heap)[2])
        self.released_until = max(self.released_until, horizon)
        return out

    def drain(self) -> list[Event]:
        out = [heapq.heappop(self._heap)[2] for _ in range(len(self._heap))]
        if out:
            self.released_until = max(self.released_until, out[-1].t)
        return out
