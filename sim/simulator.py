"""Scripted operator: emits the events an ideal perception layer would produce.

    sim = Sim(procedure)
    sim.place_assembly()
    for t in ["L1", "L2", "L3", "L4"]:
        sim.place(t)                    # hand covers the spot, then the washer is seen
    sim.place("S1", "washer")           # wrong part
    sim.remove("S1")
    ...
    engine = sim.run()

Perception's event filter only reports CHANGES of a spot's stable reading, and a
reading becomes stable after the hand leaves. The simulator follows the same rule.
"""
from __future__ import annotations

from koel_guidance.config.schema import Procedure
from koel_guidance.engine import Engine
from koel_guidance.events import types as ev
from koel_guidance.events.types import Reading


class Sim:
    def __init__(self, procedure: Procedure, start: float = 0.0, work_s: float = 1.5,
                 gap_s: float = 0.5, build_id: str = "B1"):
        self.proc = procedure
        self.t = start
        self.work_s = work_s
        self.gap_s = gap_s
        self.build_id = build_id
        self.events: list[ev.Event] = []
        self.truth: dict[str, tuple[Reading, str | None]] = {}   # what is physically at each spot

    # ---------------------------------------------------------------- helpers

    def _emit(self, event: ev.Event) -> None:
        self.events.append(event)

    def _see(self, target: str, t: float) -> None:
        reading, comp = self.truth.get(target, (Reading.EMPTY, None))
        self._emit(ev.TargetObserved(t, target=target, reading=reading, component=comp))

    def wait(self, seconds: float) -> "Sim":
        self.t = round(self.t + seconds, 3)
        return self

    # ---------------------------------------------------------------- assembly

    def place_assembly(self, parts: dict[str, str] | None = None, template_id: str | None = None,
                       build_id: str | None = None) -> "Sim":
        """Put a plate on the table. `parts` are already on it, e.g. {"L1": "washer"}."""
        self.truth = {tid: (Reading.EMPTY, None) for tid in self.proc.step_of_target}
        for tid, comp in (parts or {}).items():
            self.truth[tid] = (Reading.PRESENT, comp)
        self._emit(ev.AssemblyPlaced(self.t, template_id=template_id or self.proc.template_id,
                                     build_id=build_id or self.build_id))
        self.wait(0.5)
        for tid in self.truth:
            self._see(tid, self.t)
        return self.wait(self.gap_s)

    def remove_assembly(self) -> "Sim":
        self._emit(ev.AssemblyRemoved(self.t))
        return self.wait(self.gap_s)

    def shift(self) -> "Sim":
        self._emit(ev.AssemblyShifted(self.t))
        return self.wait(self.gap_s)

    def relock(self) -> "Sim":
        self._emit(ev.AssemblyRelocked(self.t))
        self.wait(0.2)
        for tid in self.truth:                 # every spot is read again after re-locking
            self._see(tid, self.t)
        return self.wait(self.gap_s)

    # ---------------------------------------------------------------- operator actions

    def place(self, target: str, component: str | None = None, uncertain: bool = False) -> "Sim":
        """Hand covers the spot, leaves a part, and the spot is read again."""
        comp = component or self.proc.expected_component(target)
        self._emit(ev.TargetObserved(self.t, target=target, reading=Reading.OCCLUDED))
        self.wait(self.work_s)
        self.truth[target] = (Reading.UNCERTAIN, None) if uncertain else (Reading.PRESENT, comp)
        self._see(target, self.t)
        return self.wait(self.gap_s)

    def remove(self, target: str) -> "Sim":
        self._emit(ev.TargetObserved(self.t, target=target, reading=Reading.OCCLUDED))
        self.wait(self.work_s)
        self.truth[target] = (Reading.EMPTY, None)
        self._see(target, self.t)
        return self.wait(self.gap_s)

    def reveal(self, target: str, component: str | None = None) -> "Sim":
        """A spot that read UNCERTAIN becomes clear (e.g. a better frame)."""
        comp = component or self.proc.expected_component(target)
        self.truth[target] = (Reading.PRESENT, comp)
        self._see(target, self.t)
        return self.wait(self.gap_s)

    def occlude(self, targets: list[str], seconds: float) -> "Sim":
        """A hand rests over spots without changing anything."""
        for tid in targets:
            self._emit(ev.TargetObserved(self.t, target=tid, reading=Reading.OCCLUDED))
        self.wait(seconds)
        for tid in targets:
            self._see(tid, self.t)
        return self.wait(self.gap_s)

    def misread(self, target: str, reading: Reading, component: str | None = None) -> "Sim":
        """Perception reports something that is not physically true (one stable misreading)."""
        self._emit(ev.TargetObserved(self.t, target=target, reading=reading, component=component))
        return self.wait(self.gap_s)

    def review(self, target: str, approve: bool, role: str = "operator", reviewer: str = "op1",
               reason: str = "checked by eye") -> "Sim":
        self._emit(ev.ReviewDecision(self.t, target=target, approve=approve, reviewer=reviewer,
                                     role=role, reason=reason, source="panel"))
        if approve and self.truth.get(target, (None,))[0] == Reading.UNCERTAIN:
            self.truth[target] = (Reading.PRESENT, self.proc.expected_component(target))
        return self.wait(self.gap_s)

    def camera_fault(self, seconds: float, camera: str = "fixed_top") -> "Sim":
        self._emit(ev.SourceFault(self.t, camera=camera))
        self.wait(seconds)
        self._emit(ev.SourceRestored(self.t, camera=camera))
        return self.wait(self.gap_s)

    # ---------------------------------------------------------------- shortcuts

    def do_step(self, step_id: str, order: list[str] | None = None) -> "Sim":
        for tid in order or self.proc.step_by_id[step_id].targets:
            self.place(tid)
        return self

    def do_all(self) -> "Sim":
        for s in self.proc.steps:
            self.do_step(s.id)
        return self

    # ---------------------------------------------------------------- run

    def run(self, engine: Engine | None = None, until: float | None = None) -> Engine:
        """Feed events in time order up to `until` (default: everything), then advance the clock there."""
        engine = engine or Engine(self.proc)
        until = self.t if until is None else until
        for e in sorted(self.events, key=lambda e: e.t):     # stable: keeps emit order on ties
            if e.t > until:
                break
            engine.handle(e)
        engine.advance(until)
        return engine
