"""Events: the only input the state engine accepts.

Perception (or the simulator, or a reviewer) produces these. Perception never knows
which step is expected; it only reports what it sees at each spot.

Time `t` is camera capture time in seconds, and for a target reading it is the ONSET
of the stable reading (the event filter emits it after its hold time, dated back).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from enum import Enum

_ids = itertools.count(1)


def _next_id() -> str:
    return f"ev{next(_ids)}"


class Reading(str, Enum):
    EMPTY = "EMPTY"            # spot clearly visible and nothing there
    PRESENT = "PRESENT"        # a component is there; `component` says which
    UNCERTAIN = "UNCERTAIN"    # visible, but blur / low confidence: cannot say what
    OCCLUDED = "OCCLUDED"      # hand or tool covers it: no information


@dataclass(frozen=True)
class Event:
    t: float
    event_id: str = field(default_factory=_next_id, kw_only=True)
    source: str = field(default="sim", kw_only=True)


@dataclass(frozen=True)
class AssemblyPlaced(Event):
    """Plate found and stable; target positions are now locked for this build."""
    template_id: str
    build_id: str
    pose: tuple = ()                 # (x_px, y_px, angle_deg, scale) from the locator


@dataclass(frozen=True)
class AssemblyRemoved(Event):
    """Plate left the station: the build ends."""


@dataclass(frozen=True)
class AssemblyShifted(Event):
    """Landmarks moved beyond tolerance mid-build: locked positions are no longer valid."""


@dataclass(frozen=True)
class AssemblyRelocked(Event):
    """Plate re-located after a shift; positions locked again."""
    pose: tuple = ()


@dataclass(frozen=True)
class TargetObserved(Event):
    """Stable reading of one spot changed."""
    target: str
    reading: Reading
    component: str | None = None     # set when reading is PRESENT
    confidence: float | None = None
    evidence_ref: str | None = None  # frame / clip reference


@dataclass(frozen=True)
class SourceFault(Event):
    """Camera lost or stale."""
    camera: str


@dataclass(frozen=True)
class SourceRestored(Event):
    camera: str


@dataclass(frozen=True)
class ReviewDecision(Event):
    """A person's decision on an UNVERIFIED spot. Never overwrites the ML history."""
    target: str
    approve: bool
    reviewer: str
    role: str
    reason: str
    evidence_ref: str | None = None
