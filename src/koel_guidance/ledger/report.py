"""Per-build report: JSON is the source of truth (a PDF can be rendered from it later)."""
from __future__ import annotations

import json

from ..engine.engine import Build, Engine


def build_report(engine: Engine, build: Build) -> dict:
    proc = engine.proc
    steps = []
    for s in proc.steps:
        good = [t for t in s.targets if build.targets[t].good]
        steps.append({
            "id": s.id, "title": s.title, "status": build.steps[s.id].value,
            "completed_at": build.completed_at.get(s.id),
            "count": {"verified": len(good), "required": len(s.targets)},
            "targets": {t: {"state": build.targets[t].state.value, "component": build.targets[t].component,
                            "attested": build.targets[t].attested, "revision": build.targets[t].revision}
                        for t in s.targets},
        })
    halts = [{"kind": i.kind.value, "target": i.key, "reaction": i.reaction, "start": i.opened_at,
              "duration_s": None if i.closed_at is None else round(i.closed_at - i.opened_at, 3),
              "cleared_by": i.detail.get("closed_by", "corrected"), "detail": {k: v for k, v in i.detail.items()
                                                                              if k != "closed_by"}}
             for i in build.issues]
    return {
        "build_id": build.build_id,
        "template_id": build.template_id,
        "versions": engine.versions,
        "time": {"start": build.started_at, "end": build.ended_at},
        "result": {"lifecycle": build.lifecycle.value, "conformance": build.conformance.value,
                   "end_reason": build.end_reason},
        "steps": steps,
        "halts": halts,
        "warnings": build.warnings,
        "reviews": build.reviews,
        "log": build.log,
    }


def write_report(engine: Engine, build: Build, path) -> None:
    with open(path, "w") as fh:
        json.dump(build_report(engine, build), fh, indent=2, default=str)
