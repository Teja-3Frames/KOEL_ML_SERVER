"""Generic assembly state engine.

One engine instance owns the state of the build at one station. It accepts events in
capture-time order (see events.queue), updates target states from them, and derives
step states, open issues and the control state. Nothing here is specific to one
assembly: all of that is in the procedure config.

Core rules
  Credit      a step is COMPLETED when every one of its targets holds the expected
              part (not placed early, not pre-existing) and its critical prerequisites
              are COMPLETED.
  Halt        a wrong part at any target, a part placed while a critical prerequisite
              was open, or a part already present at build start.
  Clear       the offending part is seen removed (target EMPTY_VERIFIED).
  Rework      removing a verified part makes its step, and every step gated on it,
              lose credit (INVALIDATED). Refitting re-evaluates them from current targets.
  Unknown     occlusion and uncertain readings never change a verified state. A target
              that stays unidentified for verify_timeout_s needs review.
  Completion  every step COMPLETED, no open halt, nothing awaiting review.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..config.schema import Procedure
from ..events import types as ev
from .rules import issue_message, needs_review, step_status
from .states import (FAULT_KINDS, Conformance, Control, Issue, IssueKind, Lifecycle, StepState,
                     Target, TargetState)

PREEXIST_S = 2.0   # a part seen in its first reading this soon after build start was already there
EPS = 1e-9


@dataclass
class Build:
    build_id: str
    template_id: str
    started_at: float
    pose: tuple
    targets: dict[str, Target]
    steps: dict[str, StepState]
    ever_completed: set = field(default_factory=set)
    completed_at: dict = field(default_factory=dict)
    issues: list[Issue] = field(default_factory=list)
    faults: dict = field(default_factory=dict)            # (IssueKind, key) -> detail
    warnings: list[dict] = field(default_factory=list)
    reviews: list[dict] = field(default_factory=list)
    log: list[dict] = field(default_factory=list)
    control: Control = Control.RUNNING
    lifecycle: Lifecycle = Lifecycle.ACTIVE
    conformance: Conformance = Conformance.UNKNOWN
    ended_at: float | None = None
    end_reason: str | None = None


class Engine:
    def __init__(self, procedure: Procedure, versions: dict | None = None):
        self.proc = procedure
        self.versions = {"procedure": procedure.procedure_id, **(versions or {})}
        self.now = float("-inf")
        self.build: Build | None = None
        self.finished: list[Build] = []
        self.titles = {s.id: s.title for s in procedure.steps}

    # ------------------------------------------------------------ public API

    def handle(self, event: ev.Event) -> list[dict]:
        """Apply one event. Returns the log entries it produced."""
        b = self.build
        mark = len(b.log) if b else 0
        if event.t < self.now - EPS:
            entry = {"t": event.t, "kind": "LATE_EVENT_IGNORED", "event": type(event).__name__}
            if b:
                b.log.append(entry)
            return [entry]
        self._advance(event.t)

        if isinstance(event, ev.AssemblyPlaced):
            return self._start(event)
        if b is None or b.lifecycle != Lifecycle.ACTIVE:
            return []                                   # nothing to apply it to

        if isinstance(event, ev.AssemblyRemoved):
            self._end(event.t, "assembly_removed")
        elif isinstance(event, ev.AssemblyShifted):
            b.faults[(IssueKind.ASSEMBLY_SHIFTED, "assembly")] = {}
        elif isinstance(event, ev.AssemblyRelocked):
            b.faults.pop((IssueKind.ASSEMBLY_SHIFTED, "assembly"), None)
            b.pose = event.pose or b.pose
        elif isinstance(event, ev.SourceFault):
            b.faults[(IssueKind.SOURCE_FAULT, event.camera)] = {}
        elif isinstance(event, ev.SourceRestored):
            b.faults.pop((IssueKind.SOURCE_FAULT, event.camera), None)
        elif isinstance(event, ev.TargetObserved):
            self._on_target(event)
        elif isinstance(event, ev.ReviewDecision):
            self._on_review(event)

        if b.lifecycle == Lifecycle.ACTIVE:
            self._recompute()
        return b.log[mark:]

    def advance(self, t: float) -> list[dict]:
        """Move time forward with no event (for timeouts). Call it from the live loop."""
        b = self.build
        mark = len(b.log) if b else 0
        if t > self.now:
            self._advance(t)
            if b and b.lifecycle == Lifecycle.ACTIVE:
                self._recompute()
        return b.log[mark:] if b else []

    def view(self) -> dict:
        """Everything the operator panel and the controller need right now."""
        b = self.build
        if b is None:
            return {"control": Control.NOT_STARTED.value, "message": "Place the assembly to start.",
                    "stack_light": "green", "buzzer": False}
        open_issues = [i for i in b.issues if i.open]
        halts = [i for i in open_issues if i.reaction in ("halt", "fault")]
        current = next((s for s in self.proc.steps if b.steps[s.id] != StepState.COMPLETED), None)

        steps_view = []
        for s in self.proc.steps:
            good = [t for t in s.targets if b.targets[t].good]
            steps_view.append({"id": s.id, "title": s.title, "state": b.steps[s.id].value,
                               "verified": len(good), "required": len(s.targets),
                               "missing": [t for t in s.targets if t not in good]})

        if b.lifecycle != Lifecycle.ACTIVE:
            msg = f"Build {b.build_id} {b.lifecycle.value.lower()}. Place the next assembly."
        elif halts:
            msg = issue_message(halts[0], self.titles)
        elif b.control == Control.REVIEW_REQUIRED:
            pending = [t.id for t in b.targets.values() if needs_review(t, self.now, self.proc.policy.verify_timeout_s)]
            msg = f"Cannot verify {', '.join(pending)}. Review needed."
        elif current is None:
            msg = "Assembly complete. Remove the assembly."
        else:
            sv = next(v for v in steps_view if v["id"] == current.id)
            n = [s.id for s in self.proc.steps].index(current.id) + 1
            prefix = "Rework: " if b.steps[current.id] == StepState.INVALIDATED else ""
            msg = (f"{prefix}Step {n}/{len(self.proc.steps)}: {current.title} "
                   f"({sv['verified']}/{sv['required']} verified). Remaining: {', '.join(sv['missing'])}")

        warn_open = any(i.reaction == "warn" for i in open_issues)
        recent_warn = any(self.now - w["t"] <= 5.0 for w in b.warnings)
        light = ("red" if halts else "amber" if (b.control == Control.REVIEW_REQUIRED or warn_open or recent_warn)
                 else "green")
        return {
            "build_id": b.build_id,
            "control": b.control.value,
            "lifecycle": b.lifecycle.value,
            "current_step": current.id if current else None,
            "message": msg,
            "issues": [{"kind": i.kind.value, "key": i.key, "reaction": i.reaction,
                        "message": issue_message(i, self.titles)} for i in open_issues],
            "warnings": [w for w in b.warnings if self.now - w["t"] <= 5.0],
            "steps": steps_view,
            "targets": {t.id: t.state.value + (" (occluded)" if t.occluded else "") for t in b.targets.values()},
            "stack_light": light,
            "buzzer": bool(halts),
        }

    # ------------------------------------------------------------ build lifecycle

    def _start(self, e: ev.AssemblyPlaced) -> list[dict]:
        if self.build and self.build.lifecycle == Lifecycle.ACTIVE:
            self._end(e.t, "new_assembly_without_removal")
        if e.template_id != self.proc.template_id:
            entry = {"t": e.t, "kind": "WRONG_TEMPLATE_IGNORED", "template": e.template_id}
            return [entry]
        targets = {tid: Target(id=tid, step=sid, expected=self.proc.step_by_id[sid].component)
                   for tid, sid in self.proc.step_of_target.items()}
        self.build = Build(build_id=e.build_id, template_id=e.template_id, started_at=e.t, pose=e.pose,
                           targets=targets, steps={s.id: StepState.PENDING for s in self.proc.steps})
        self.build.log.append({"t": e.t, "kind": "BUILD_STARTED", "build": e.build_id})
        self._recompute()
        return list(self.build.log)

    def _end(self, t: float, reason: str) -> None:
        b = self.build
        self._recompute()
        b.conformance = self._conformance()
        all_done = all(st == StepState.COMPLETED for st in b.steps.values())
        b.lifecycle = Lifecycle.COMPLETED if (all_done and b.conformance == Conformance.SATISFIED) else Lifecycle.ABORTED
        b.control = Control.COMPLETED if b.lifecycle == Lifecycle.COMPLETED else Control.ABORTED
        b.ended_at, b.end_reason = t, reason
        for i in b.issues:
            if i.open:
                i.closed_at = t
                i.detail["closed_by"] = "build_ended"
        b.log.append({"t": t, "kind": "BUILD_ENDED", "lifecycle": b.lifecycle.value,
                      "conformance": b.conformance.value, "reason": reason})
        self.finished.append(b)

    # ------------------------------------------------------------ target readings

    def _on_target(self, e: ev.TargetObserved) -> None:
        b = self.build
        t = b.targets.get(e.target)
        if t is None:
            b.log.append({"t": e.t, "kind": "UNKNOWN_TARGET_IGNORED", "target": e.target})
            return
        if (IssueKind.ASSEMBLY_SHIFTED, "assembly") in b.faults:
            return                                       # locked positions are wrong right now
        if e.reading == ev.Reading.OCCLUDED:
            t.occluded = True                            # no information: keep the last state
            return
        t.occluded = False
        first = not t.seen
        t.seen = True
        prev = t.state

        if e.reading == ev.Reading.EMPTY:
            if prev in (TargetState.EXPECTED_COMPONENT_PRESENT, TargetState.PRESENT_UNVERIFIED,
                        TargetState.WRONG_COMPONENT_PRESENT):
                t.revision += 1
                b.log.append({"t": e.t, "kind": "REMOVED", "target": t.id, "component": t.component,
                              "revision": t.revision})
            t.state, t.component = TargetState.EMPTY_VERIFIED, None
            t.occupied_since = t.unverified_since = None
            t.early = t.tainted = t.preexisting = t.attested = t.rejected = False
            t.waiting_for = ()

        elif e.reading == ev.Reading.PRESENT and e.component is not None:
            self._occupy(t, e.t, first)
            if e.component == t.expected:
                if prev != TargetState.EXPECTED_COMPONENT_PRESENT:
                    t.state, t.component = TargetState.EXPECTED_COMPONENT_PRESENT, e.component
                    t.attested = t.rejected = False
                    t.tainted = t.early
            else:
                t.state, t.component = TargetState.WRONG_COMPONENT_PRESENT, e.component
                t.attested = t.rejected = False
            t.unverified_since = None

        else:                                            # UNCERTAIN, or PRESENT with no class
            if prev in (TargetState.EXPECTED_COMPONENT_PRESENT, TargetState.WRONG_COMPONENT_PRESENT):
                return                                   # missing information is not negative evidence
            self._occupy(t, e.t, first)
            if prev != TargetState.PRESENT_UNVERIFIED:
                t.state, t.unverified_since = TargetState.PRESENT_UNVERIFIED, e.t

        if t.state != prev:
            b.log.append({"t": e.t, "kind": "TARGET", "target": t.id, "from": prev.value, "to": t.state.value,
                          "component": t.component})

    def _occupy(self, t: Target, now: float, first: bool) -> None:
        """Called when a target shows something. Runs the order checks once per placement."""
        if t.occupied_since is not None:
            return
        b, pol = self.build, self.proc.policy
        t.occupied_since = now
        if first and now - b.started_at <= PREEXIST_S + EPS:
            if pol.on_preexisting_part == "halt":
                t.preexisting = True
            else:
                self._warn(now, "PREEXISTING_PART", target=t.id)
            return
        hard = self.proc.hard_ancestors[t.step]
        waiting = tuple(sorted(a for a in hard if b.steps[a] != StepState.COMPLETED))
        if waiting:
            t.early, t.waiting_for = True, waiting
        soft = tuple(sorted(a for a in self.proc.ancestors[t.step] - hard if b.steps[a] != StepState.COMPLETED))
        if soft:
            self._warn(now, "ORDER", target=t.id, step=t.step, before=list(soft))

    def _warn(self, t: float, kind: str, **detail) -> None:
        w = {"t": t, "kind": kind, **detail}
        self.build.warnings.append(w)
        self.build.log.append({"t": t, "kind": "WARNING", "warning": kind, **detail})

    # ------------------------------------------------------------ review

    def _on_review(self, e: ev.ReviewDecision) -> None:
        b = self.build
        t = b.targets.get(e.target)
        record = {"t": e.t, "target": e.target, "approve": e.approve, "reviewer": e.reviewer,
                  "role": e.role, "reason": e.reason, "evidence_ref": e.evidence_ref}
        if e.role not in self.proc.policy.review_roles or not e.reviewer.strip() or not e.reason.strip():
            b.log.append({"t": e.t, "kind": "REVIEW_REFUSED", **record})
            return
        if t is None or t.state != TargetState.PRESENT_UNVERIFIED:
            b.log.append({"t": e.t, "kind": "REVIEW_IGNORED", **record,
                          "state": t.state.value if t else None})
            return
        b.reviews.append({**record, "model_state_before": t.state.value})
        if e.approve:
            t.state, t.component, t.attested = TargetState.EXPECTED_COMPONENT_PRESENT, t.expected, True
            t.tainted = t.early
        else:
            t.state, t.component, t.rejected = TargetState.WRONG_COMPONENT_PRESENT, "unidentified part", True
        t.unverified_since = None
        b.log.append({"t": e.t, "kind": "REVIEW", **record})

    # ------------------------------------------------------------ derivation

    def _advance(self, t: float) -> None:
        self.now = max(self.now, t)

    def _recompute(self) -> None:
        b, pol, now = self.build, self.proc.policy, self.now

        # 1. steps, in prerequisite order so gates see this pass's results
        for s in self.proc.steps:
            gate = all(b.steps[a] == StepState.COMPLETED for a in self.proc.hard_ancestors[s.id])
            new = step_status([b.targets[t] for t in s.targets], gate, s.id in b.ever_completed,
                              now, pol.verify_timeout_s)
            if new != b.steps[s.id]:
                b.log.append({"t": now, "kind": "STEP", "step": s.id, "from": b.steps[s.id].value, "to": new.value})
                b.steps[s.id] = new
                if new == StepState.COMPLETED:
                    b.ever_completed.add(s.id)
                    b.completed_at[s.id] = now

        # 2. issues: open what is true now, close what no longer is
        want: dict = {}
        for t in b.targets.values():
            if t.state == TargetState.WRONG_COMPONENT_PRESENT:
                want[(IssueKind.WRONG_COMPONENT, t.id)] = (pol.on_wrong_component, {
                    "found": t.component, "expected": t.expected, "review": t.rejected})
            elif t.tainted or (t.early and t.state == TargetState.PRESENT_UNVERIFIED):
                want[(IssueKind.OUT_OF_SEQUENCE, t.id)] = ("halt", {
                    "component": t.component or "part", "step": t.step, "waiting_for": list(t.waiting_for)})
            if t.preexisting:
                want[(IssueKind.PREEXISTING_PART, t.id)] = ("halt", {"component": t.component})
        for key, detail in b.faults.items():
            want[key] = ("fault", dict(detail))
        for i in b.issues:
            if i.open and (i.kind, i.key) not in want:
                i.closed_at = now
                b.log.append({"t": now, "kind": "ISSUE_CLOSED", "issue": i.kind.value, "key": i.key})
        open_keys = {(i.kind, i.key) for i in b.issues if i.open}
        for (kind, key), (reaction, detail) in want.items():
            if (kind, key) not in open_keys:
                b.issues.append(Issue(kind, key, reaction, now, detail))
                b.log.append({"t": now, "kind": "ISSUE_OPENED", "issue": kind.value, "key": key,
                              "reaction": reaction, **detail})

        # 3. control
        open_issues = [i for i in b.issues if i.open]
        if any(i.kind in FAULT_KINDS for i in open_issues):
            control = Control.SYSTEM_FAULT
        elif any(i.reaction == "halt" for i in open_issues):
            control = Control.HALTED
        elif any(needs_review(t, now, pol.verify_timeout_s) for t in b.targets.values()):
            control = Control.REVIEW_REQUIRED
        elif all(st == StepState.COMPLETED for st in b.steps.values()):
            control = Control.COMPLETED
        else:
            control = Control.RUNNING
        if control != b.control:
            b.log.append({"t": now, "kind": "CONTROL", "from": b.control.value, "to": control.value})
            b.control = control

    def _conformance(self) -> Conformance:
        b = self.build
        open_issues = [i for i in b.issues if i.open]
        if (all(st == StepState.COMPLETED for st in b.steps.values()) and not open_issues
                and b.control == Control.COMPLETED):
            return Conformance.SATISFIED
        if any(i.kind not in FAULT_KINDS for i in open_issues):     # wrong / early / pre-existing part
            return Conformance.VIOLATED
        unresolved = [b.targets[t] for s in self.proc.steps if b.steps[s.id] != StepState.COMPLETED
                      for t in s.targets if not b.targets[t].good]
        if open_issues or any(t.state in (TargetState.UNKNOWN, TargetState.PRESENT_UNVERIFIED) for t in unresolved):
            return Conformance.UNKNOWN
        return Conformance.VIOLATED
