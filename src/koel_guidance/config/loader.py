"""Strict loaders for assembly templates and procedures.

A config that loads must mean exactly what it says: unknown keys, duplicate ids,
unknown references, cycles and bad values all raise ConfigError. A misspelt key
must never silently weaken a requirement.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from .schema import AssemblyTemplate, Landmark, Policy, Procedure, Step, TargetSpot

TEMPLATE_SCHEMA = "assembly_template_v1"
PROCEDURE_SCHEMA = "procedure_v1"


class ConfigError(ValueError):
    pass


# ---------------------------------------------------------------- helpers

def _keys(where: str, d, required: set[str], optional: set[str] = frozenset()) -> None:
    if not isinstance(d, dict):
        raise ConfigError(f"{where}: expected a mapping, got {type(d).__name__}")
    unknown = set(d) - required - set(optional)
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {sorted(unknown)}")
    missing = required - set(d)
    if missing:
        raise ConfigError(f"{where}: missing key(s) {sorted(missing)}")


def _id(where: str, v) -> str:
    if not isinstance(v, str) or not v.strip():
        raise ConfigError(f"{where}: id must be a non-empty string")
    return v


def _xy(where: str, v) -> tuple[float, float]:
    if (not isinstance(v, (list, tuple)) or len(v) != 2
            or not all(isinstance(n, (int, float)) and not isinstance(n, bool) for n in v)):
        raise ConfigError(f"{where}: expected [x, y] numbers")
    return float(v[0]), float(v[1])


def _positive(where: str, v) -> float:
    if not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0:
        raise ConfigError(f"{where}: expected a positive number")
    return float(v)


def _bool(where: str, v) -> bool:
    if not isinstance(v, bool):
        raise ConfigError(f"{where}: expected true or false")
    return v


def _str_list(where: str, v) -> tuple[str, ...]:
    if not isinstance(v, list) or not v:
        raise ConfigError(f"{where}: expected a non-empty list")
    out = tuple(_id(where, x) for x in v)
    dup = {x for x in out if out.count(x) > 1}
    if dup:
        raise ConfigError(f"{where}: duplicate entries {sorted(dup)}")
    return out


def _read(path) -> dict:
    with open(path) as fh:
        doc = yaml.safe_load(fh)
    if not isinstance(doc, dict):
        raise ConfigError(f"{path}: file is empty or not a mapping")
    return doc


# ---------------------------------------------------------------- template

def parse_template(doc: dict) -> AssemblyTemplate:
    _keys("template", doc, {"schema_version", "template_id", "units", "size_mm", "landmarks", "targets",
                            "placement"}, {"max_rotation_deg"})
    if doc["schema_version"] != TEMPLATE_SCHEMA:
        raise ConfigError(f"template: schema_version must be {TEMPLATE_SCHEMA}")
    if doc["units"] != "mm":
        raise ConfigError("template: units must be mm")
    size = _xy("template.size_mm", doc["size_mm"])
    if min(size) <= 0:
        raise ConfigError("template.size_mm: must be positive")

    landmarks, seen = [], set()
    for i, lm in enumerate(doc["landmarks"] or []):
        w = f"template.landmarks[{i}]"
        _keys(w, lm, {"id", "xy"}, {"asymmetric"})
        lid = _id(w, lm["id"])
        if lid in seen:
            raise ConfigError(f"{w}: duplicate landmark id {lid}")
        seen.add(lid)
        landmarks.append(Landmark(lid, _xy(w, lm["xy"]), _bool(w, lm.get("asymmetric", False))))
    placement = doc["placement"]
    if placement == "fixed_orientation":
        # corners are ordered by image position: exactly 4, in TL, TR, BR, BL order
        if [lm.id for lm in landmarks] != ["corner_tl", "corner_tr", "corner_br", "corner_bl"]:
            raise ConfigError("template.landmarks: fixed_orientation needs exactly "
                              "corner_tl, corner_tr, corner_br, corner_bl in that order")
        max_rot = doc.get("max_rotation_deg", 30)
        if not isinstance(max_rot, (int, float)) or isinstance(max_rot, bool) or not 0 < max_rot < 45:
            raise ConfigError("template.max_rotation_deg: must be between 0 and 45 "
                              "(corner sorting fails beyond 45 degrees)")
    elif placement == "any_orientation":
        if "max_rotation_deg" in doc:
            raise ConfigError("template.max_rotation_deg: only used with fixed_orientation")
        if len(landmarks) < 4:
            raise ConfigError("template.landmarks: at least 4 are needed for a homography")
        if not any(lm.asymmetric for lm in landmarks):
            raise ConfigError("template.landmarks: any_orientation needs one landmark with asymmetric: true")
        max_rot = 180.0
    else:
        raise ConfigError("template.placement: must be fixed_orientation or any_orientation")

    targets: dict[str, TargetSpot] = {}
    for i, t in enumerate(doc["targets"] or []):
        w = f"template.targets[{i}]"
        _keys(w, t, {"id", "xy", "radius_mm"})
        tid = _id(w, t["id"])
        if tid in targets:
            raise ConfigError(f"{w}: duplicate target id {tid}")
        x, y = _xy(w, t["xy"])
        if not (0 <= x <= size[0] and 0 <= y <= size[1]):
            raise ConfigError(f"{w}: {tid} lies outside the plate")
        targets[tid] = TargetSpot(tid, (x, y), _positive(w + ".radius_mm", t["radius_mm"]))
    if not targets:
        raise ConfigError("template.targets: at least one target is needed")

    return AssemblyTemplate(_id("template.template_id", doc["template_id"]), size, tuple(landmarks), targets,
                            placement, float(max_rot))


# ---------------------------------------------------------------- procedure

def parse_procedure(doc: dict, template: AssemblyTemplate) -> Procedure:
    _keys("procedure", doc, {"schema_version", "procedure_id", "template", "components", "steps"}, {"policy"})
    if doc["schema_version"] != PROCEDURE_SCHEMA:
        raise ConfigError(f"procedure: schema_version must be {PROCEDURE_SCHEMA}")
    if doc["template"] != template.template_id:
        raise ConfigError(f"procedure: template {doc['template']!r} does not match {template.template_id!r}")
    components = _str_list("procedure.components", doc["components"])

    raw_steps, ids = [], set()
    for i, s in enumerate(doc["steps"] or []):
        w = f"procedure.steps[{i}]"
        _keys(w, s, {"id", "component", "targets"}, {"title", "requires", "critical"})
        sid = _id(w, s["id"])
        if sid in ids:
            raise ConfigError(f"{w}: duplicate step id {sid}")
        ids.add(sid)
        if s["component"] not in components:
            raise ConfigError(f"{w}: component {s['component']!r} is not in components")
        raw_steps.append(Step(
            id=sid,
            title=str(s.get("title", sid)),
            component=s["component"],
            targets=_str_list(w + ".targets", s["targets"]),
            requires=_str_list(w + ".requires", s["requires"]) if "requires" in s else (),
            critical=_bool(w + ".critical", s.get("critical", False)),
        ))
    if not raw_steps:
        raise ConfigError("procedure.steps: at least one step is needed")

    step_of_target: dict[str, str] = {}
    for st in raw_steps:
        for t in st.targets:
            if t not in template.targets:
                raise ConfigError(f"step {st.id}: target {t} is not in template {template.template_id}")
            if t in step_of_target:
                raise ConfigError(f"target {t} is used by both {step_of_target[t]} and {st.id}")
            step_of_target[t] = st.id
        for r in st.requires:
            if r not in ids:
                raise ConfigError(f"step {st.id}: requires unknown step {r}")

    # transitive closure of prerequisites, with cycle detection
    by_id = {s.id: s for s in raw_steps}
    anc: dict[str, set[str]] = {}

    def closure(sid: str, stack: tuple[str, ...]) -> set[str]:
        if sid in stack:
            raise ConfigError(f"requires contains a cycle: {' -> '.join(stack + (sid,))}")
        if sid not in anc:
            out: set[str] = set()
            for r in by_id[sid].requires:
                out |= {r} | closure(r, stack + (sid,))
            anc[sid] = out
        return anc[sid]

    for s in raw_steps:
        closure(s.id, ())
    # stable topological order: fewer prerequisites first, then file order
    order = sorted(raw_steps, key=lambda s: (len(anc[s.id]), raw_steps.index(s)))

    pol = doc.get("policy", {}) or {}
    _keys("procedure.policy", pol, set(),
          {"on_wrong_component", "on_preexisting_part", "verify_timeout_s", "review_roles"})
    for k in ("on_wrong_component", "on_preexisting_part"):
        if k in pol and pol[k] not in ("halt", "warn"):
            raise ConfigError(f"procedure.policy.{k}: must be halt or warn")
    policy = Policy(
        on_wrong_component=pol.get("on_wrong_component", "halt"),
        on_preexisting_part=pol.get("on_preexisting_part", "halt"),
        verify_timeout_s=_positive("procedure.policy.verify_timeout_s", pol.get("verify_timeout_s", 10.0)),
        review_roles=_str_list("procedure.policy.review_roles", pol["review_roles"])
        if "review_roles" in pol else ("quality_inspector",),
    )

    return Procedure(
        procedure_id=_id("procedure.procedure_id", doc["procedure_id"]),
        template_id=template.template_id,
        components=components,
        steps=tuple(order),
        policy=policy,
        step_by_id=by_id,
        step_of_target=step_of_target,
        ancestors={s: frozenset(a) for s, a in anc.items()},
        hard_ancestors={s: frozenset(a for a in anc[s] if by_id[a].critical) for s in anc},
        dependents={s: frozenset(d for d in anc if s in anc[d]) for s in anc},
    )


def load_template(path) -> AssemblyTemplate:
    return parse_template(_read(path))


def load_procedure(path, template: AssemblyTemplate | None = None, template_dir=None) -> Procedure:
    """Load a procedure. Without `template`, its template is read from template_dir
    (default: configs/assemblies next to the procedure's folder)."""
    doc = _read(path)
    if template is None:
        folder = Path(template_dir) if template_dir else Path(path).resolve().parent.parent / "assemblies"
        matches = [p for p in folder.glob("*.yaml") if _read(p).get("template_id") == doc.get("template")]
        if len(matches) != 1:
            raise ConfigError(f"{path}: expected one template {doc.get('template')!r} in {folder}, "
                              f"found {len(matches)}")
        template = load_template(matches[0])
    return parse_procedure(doc, template)
