"""Pure rules: step status from target states, and the operator message for an issue.

Step status is DERIVED from current target states and prerequisites, never stored as
independent truth. That is what makes rework automatic: if a washer is removed, the
washer step stops being complete, every step gated on it loses credit, and when the
washer is refitted they are re-evaluated from what is on the plate now.
"""
from __future__ import annotations

from .states import Issue, IssueKind, StepState, Target, TargetState


def needs_review(t: Target, now: float, timeout_s: float) -> bool:
    return (t.state == TargetState.PRESENT_UNVERIFIED and t.unverified_since is not None
            and now - t.unverified_since >= timeout_s - 1e-9)


def step_status(targets: list[Target], gate_open: bool, ever_completed: bool,
                now: float, timeout_s: float) -> StepState:
    if gate_open and all(t.good for t in targets):
        return StepState.COMPLETED
    if any(needs_review(t, now, timeout_s) for t in targets):
        return StepState.UNVERIFIED
    if ever_completed:
        return StepState.INVALIDATED
    if not gate_open:
        return StepState.PENDING
    if any(t.state == TargetState.PRESENT_UNVERIFIED for t in targets):
        return StepState.VERIFYING
    if any(t.state not in (TargetState.UNKNOWN, TargetState.EMPTY_VERIFIED) for t in targets):
        return StepState.IN_PROGRESS
    return StepState.READY


def issue_message(issue: Issue, titles: dict[str, str]) -> str:
    d = issue.detail
    if issue.kind == IssueKind.WRONG_COMPONENT:
        why = " (rejected in review)" if d.get("review") else ""
        return (f"Wrong part at {issue.key}: found {d.get('found')}, expected {d.get('expected')}{why}. "
                f"Remove it.")
    if issue.kind == IssueKind.OUT_OF_SEQUENCE:
        first = ", ".join(titles.get(s, s) for s in d.get("waiting_for", ()))
        return f"{d.get('component')} at {issue.key} was fitted too early: finish '{first}' first. Remove it."
    if issue.kind == IssueKind.PREEXISTING_PART:
        return f"A part was already at {issue.key} when the build started. Remove it."
    if issue.kind == IssueKind.ASSEMBLY_SHIFTED:
        return "Assembly moved. Put it back in place to re-align."
    if issue.kind == IssueKind.SOURCE_FAULT:
        return f"Camera {issue.key} is not available. Assembly checks are paused."
    return issue.kind.value
