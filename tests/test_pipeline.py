"""BuildPipeline: the live chain after the detector, on synthetic frames."""
from pathlib import Path

import numpy as np

from koel_guidance.config import load_procedure, load_template
from koel_guidance.engine import Control
from koel_guidance.events.types import AssemblyRemoved, ReviewDecision, SourceFault
from koel_guidance.perception.assembly_locator import apply_h
from koel_guidance.perception.detector import Detection
from koel_guidance.pipeline import BuildPipeline

ROOT = Path(__file__).resolve().parent.parent
MSL = load_template(ROOT / "configs/assemblies/msl_board_template.yaml")
PROC = load_procedure(ROOT / "configs/procedures/msl_board_v2.yaml")
W, H = MSL.size_mm
HM = np.array([[2.2, -0.1, 100], [0.1, 2.2, 80], [0, 0, 1]])
ORDER = [f"C{n}P{m}" for n in range(1, 6) for m in range(1, 5)]
FPS = 15


def px(x, y):
    return tuple(apply_h(HM, [(x, y)])[0])


def corners(n=4):
    return [Detection("corner", 0.9, (0, 0, 0, 0), px(x, y))
            for x, y in [(0, 0), (W, 0), (W, H), (0, H)][:n]]


def spots(fitted=(), reversed_=False):
    out = []
    for tid, tg in MSL.targets.items():
        if tid in fitted:
            continue
        x, y = tg.xy
        if reversed_:
            x, y = W - x, H - y
        out.append(Detection(f"p{tid[3]}c{tid[1]}", 0.8, (0, 0, 0, 0), px(x, y)))
    return out


def parts(fitted):
    return [Detection(PROC.expected_component(tid), 0.9, (0, 0, 0, 0), px(*MSL.targets[tid].xy)) for tid in fitted]


class Clock:
    def __init__(self, pipe):
        self.pipe, self.t, self.results = pipe, 0.0, []

    def run(self, seconds, dets):
        for _ in range(int(round(seconds * FPS))):
            self.results.append(self.pipe.step(self.t, dets))
            self.t += 1 / FPS

    @property
    def notes(self):
        return [n for r in self.results for n in r.notes]


def new_pipe():
    n = iter(range(100))
    return BuildPipeline(MSL, PROC, build_id=lambda: f"b{next(n)}")


def build(c, fitted_upto=len(ORDER)):
    fitted = []
    for tid in ORDER[:fitted_upto]:
        fitted.append(tid)
        c.run(1.0, corners() + spots(fitted) + parts(fitted))
    return fitted


def test_live_chain_completes_a_correct_build():
    p = new_pipe()
    c = Clock(p)
    c.run(1.0, corners() + spots())
    assert p.lock is not None and "20/20 seen empty" in c.notes[0]
    build(c)
    c.run(1.0, corners() + parts(ORDER))
    assert p.engine.build.control == Control.COMPLETED, p.engine.view()["message"]


def test_board_removed_ends_the_build_and_the_next_board_starts_a_new_one():
    p = new_pipe()
    c = Clock(p)
    c.run(1.0, corners() + spots())
    build(c, 4)
    c.run(2.0, corners(1) + parts(ORDER[:4]))          # three corners under hands: still there
    assert p.lock is not None
    c.run(4.0, [])                                      # board gone
    assert p.lock is None and any(isinstance(e, AssemblyRemoved) for e in p.applied)
    assert p.engine.finished and p.engine.finished[0].build_id == "b0"
    c.run(1.0, corners() + spots())                     # next board
    assert p.lock is not None and p.engine.build.build_id == "b1"
    assert p.engine.view()["control"] == "RUNNING"


def test_reversed_board_does_not_start_until_turned():
    p = new_pipe()
    c = Clock(p)
    c.run(2.0, corners() + spots(reversed_=True))
    assert p.lock is None and p.engine.build is None
    assert sum("wrong way round" in n for n in c.notes) == 1     # said once, not every frame
    c.run(1.0, corners() + spots())
    assert p.lock is not None and p.engine.build is not None


def test_camera_stall_faults_and_recovers():
    p = new_pipe()
    c = Clock(p)
    c.run(1.0, corners() + spots())
    p.source_fault(c.t + 2.0)
    p.tick(c.t + 3.0)
    assert p.engine.view()["control"] == "SYSTEM_FAULT"
    assert any(isinstance(e, SourceFault) for e in p.applied)
    c.t += 3.0
    c.run(1.0, corners() + spots())
    assert p.engine.view()["control"] == "RUNNING"


def test_review_keys_and_new_build():
    p = new_pipe()
    c = Clock(p)
    c.run(1.0, corners() + spots())
    assert "nothing to review" in p.review(c.t, approve=True).notes
    assert not any(isinstance(e, ReviewDecision) for e in p.applied)
    p.new_build(c.t)
    assert p.lock is None and p.engine.finished
    c.run(1.0, corners() + spots())
    assert p.engine.build.build_id == "b1"
