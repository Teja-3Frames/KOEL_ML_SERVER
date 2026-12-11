"""Typed, validated configuration objects. Built only by loader.py."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Landmark:
    id: str
    xy: tuple[float, float]
    asymmetric: bool = False


@dataclass(frozen=True)
class TargetSpot:
    id: str
    xy: tuple[float, float]
    radius_mm: float


@dataclass(frozen=True)
class AssemblyTemplate:
    template_id: str
    size_mm: tuple[float, float]
    landmarks: tuple[Landmark, ...]
    targets: dict[str, TargetSpot]
    placement: str = "fixed_orientation"   # fixed_orientation | any_orientation
    max_rotation_deg: float = 30.0


@dataclass(frozen=True)
class Step:
    id: str
    title: str
    component: str
    targets: tuple[str, ...]
    requires: tuple[str, ...] = ()
    critical: bool = False


@dataclass(frozen=True)
class Policy:
    on_wrong_component: str = "halt"
    on_preexisting_part: str = "halt"
    verify_timeout_s: float = 10.0
    review_roles: tuple[str, ...] = ("quality_inspector",)


@dataclass(frozen=True)
class Procedure:
    procedure_id: str
    template_id: str
    components: tuple[str, ...]
    steps: tuple[Step, ...]                         # in topological order
    policy: Policy
    # derived lookups, filled by the loader
    step_by_id: dict[str, Step] = field(default_factory=dict)
    step_of_target: dict[str, str] = field(default_factory=dict)
    ancestors: dict[str, frozenset[str]] = field(default_factory=dict)       # all prerequisites (closure)
    hard_ancestors: dict[str, frozenset[str]] = field(default_factory=dict)  # critical ones: gates
    dependents: dict[str, frozenset[str]] = field(default_factory=dict)      # steps that require it (closure)

    def expected_component(self, target_id: str) -> str:
        return self.step_by_id[self.step_of_target[target_id]].component
