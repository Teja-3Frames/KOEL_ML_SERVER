"""The three independent state dimensions, plus issues and per-target memory."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class TargetState(str, Enum):
    UNKNOWN = "UNKNOWN"                                  # never seen clearly in this build
    EMPTY_VERIFIED = "EMPTY_VERIFIED"
    PRESENT_UNVERIFIED = "PRESENT_UNVERIFIED"            # something there, identity unclear
    EXPECTED_COMPONENT_PRESENT = "EXPECTED_COMPONENT_PRESENT"
    WRONG_COMPONENT_PRESENT = "WRONG_COMPONENT_PRESENT"


class StepState(str, Enum):
    PENDING = "PENDING"            # a critical prerequisite is not complete
    READY = "READY"                # can be worked on, nothing placed yet
    IN_PROGRESS = "IN_PROGRESS"    # some targets verified
    VERIFYING = "VERIFYING"        # a target is present but not yet identified
    COMPLETED = "COMPLETED"
    UNVERIFIED = "UNVERIFIED"      # verification timed out: needs review
    INVALIDATED = "INVALIDATED"    # was complete, then lost a part or a prerequisite: rework


class Control(str, Enum):
    NOT_STARTED = "NOT_STARTED"
    RUNNING = "RUNNING"
    HALTED = "HALTED"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    COMPLETED = "COMPLETED"        # all steps done; build ends when the assembly is removed
    ABORTED = "ABORTED"
    SYSTEM_FAULT = "SYSTEM_FAULT"


class Lifecycle(str, Enum):
    ACTIVE = "ACTIVE"
    COMPLETED = "COMPLETED"
    ABORTED = "ABORTED"


class Conformance(str, Enum):
    SATISFIED = "SATISFIED"
    VIOLATED = "VIOLATED"
    UNKNOWN = "UNKNOWN"


class IssueKind(str, Enum):
    WRONG_COMPONENT = "WRONG_COMPONENT"
    OUT_OF_SEQUENCE = "OUT_OF_SEQUENCE"
    PREEXISTING_PART = "PREEXISTING_PART"
    ASSEMBLY_SHIFTED = "ASSEMBLY_SHIFTED"
    SOURCE_FAULT = "SOURCE_FAULT"


FAULT_KINDS = {IssueKind.ASSEMBLY_SHIFTED, IssueKind.SOURCE_FAULT}


@dataclass
class Issue:
    kind: IssueKind
    key: str                      # target id or camera id
    reaction: str                 # halt | warn | fault
    opened_at: float
    detail: dict = field(default_factory=dict)
    closed_at: float | None = None

    @property
    def open(self) -> bool:
        return self.closed_at is None


@dataclass
class Target:
    id: str
    step: str
    expected: str
    state: TargetState = TargetState.UNKNOWN
    component: str | None = None      # last identified component
    occluded: bool = False
    occupied_since: float | None = None
    early: bool = False               # occupied while a critical prerequisite was open
    waiting_for: tuple = ()           # the open prerequisites at that moment
    tainted: bool = False             # early AND identified as the expected part: must be removed
    preexisting: bool = False
    attested: bool = False            # accepted by a reviewer, not by the model
    rejected: bool = False            # rejected by a reviewer: treated as a wrong part
    seen: bool = False                # has had at least one non-occluded reading
    unverified_since: float | None = None
    revision: int = 0                 # +1 on every confirmed removal

    @property
    def good(self) -> bool:
        return (self.state == TargetState.EXPECTED_COMPONENT_PRESENT
                and not self.tainted and not self.preexisting)
