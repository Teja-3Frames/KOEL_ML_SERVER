"""Spot reader + event filter on made-up detections, then frames -> events -> engine end to end."""
from pathlib import Path

import numpy as np
import pytest

from koel_guidance.config import load_procedure, load_template
from koel_guidance.engine import Control, Engine, TargetState
from koel_guidance.events.queue import EventQueue
from koel_guidance.events.types import AssemblyPlaced, Reading
from koel_guidance.perception.assembly_locator import apply_h, locate
from koel_guidance.perception.detector import Detection
from koel_guidance.perception.event_filter import EventFilter
from koel_guidance.perception.target_reader import SpotReading, read_spots

ROOT = Path(__file__).resolve().parent.parent
MSL = load_template(ROOT / "configs/assemblies/msl_board_template.yaml")
PROC = load_procedure(ROOT / "configs/procedures/msl_board_v2.yaml")
W, H = MSL.size_mm
HM = np.array([[2.2, -0.1, 100], [0.1, 2.2, 80], [0, 0, 1]])
LOCK = locate(apply_h(HM, [(0, 0), (W, 0), (W, H), (0, H)]), MSL)
COMP = {1: "bolt", 2: "washer", 3: "small_bolt", 4: "tnut", 5: "pulley"}


def px(x, y):
    return tuple(apply_h(HM, [(x, y)])[0])


def spot_det(tid, conf=0.8):
    return Detection(f"p{tid[3]}c{tid[1]}", conf, (0, 0, 0, 0), px(*MSL.targets[tid].xy))


def part_det(cls, tid, conf=0.9, off=(1.0, -0.5)):
    x, y = MSL.targets[tid].xy
    return Detection(cls, conf, (0, 0, 0, 0), px(x + off[0], y + off[1]))


def hand_det(x0, x1):
    """A hand covering board x0..x1 mm across the spot line."""
    (a, b), (c, d) = px(x0, 100), px(x1, 165)
    return Detection("hand", 0.9, (0, 0, 0, 0), ((a + c) / 2, (b + d) / 2), (a, b, c, d))


# --------------------------------------------------------------------------- reader

def test_reader_component_based_by_default():
    dets = [spot_det(t) for t in MSL.targets if t not in ("C1P1", "C2P1", "C3P1")]
    dets += [part_det("bolt", "C1P1"), part_det("washer", "C2P1", conf=0.3)]   # C3P1: nothing at all
    r = read_spots(LOCK, dets, PROC.components)
    assert r["C1P1"] == SpotReading(Reading.PRESENT, "bolt", 0.9)
    assert r["C2P1"].reading == Reading.UNCERTAIN and r["C2P1"].why == "low_conf"
    assert r["C3P1"] == SpotReading(Reading.EMPTY)                 # no part there: empty, spot class not needed
    assert read_spots(LOCK, [], PROC.components)["C5P4"].reading == Reading.EMPTY


def test_reader_with_spot_classes():
    dets = [spot_det(t) for t in MSL.targets if t not in ("C1P1", "C2P1", "C3P1", "C4P1")]
    dets += [part_det("bolt", "C1P1"), part_det("washer", "C2P1", conf=0.3)]   # C3P1: nothing
    dets += [spot_det("C4P1", conf=0.2)]                                        # below spot_conf
    r = read_spots(LOCK, dets, PROC.components, use_spot_classes=True)
    assert r["C1P1"] == SpotReading(Reading.PRESENT, "bolt", 0.9)
    assert r["C2P1"].reading == Reading.UNCERTAIN and r["C2P1"].why == "low_conf"
    assert r["C3P1"] == SpotReading(Reading.OCCLUDED, why="unseen")
    assert r["C4P1"].why == "unseen"
    assert r["C5P1"].reading == Reading.EMPTY
    assert sum(v.reading == Reading.EMPTY for v in r.values()) == 16


def test_reader_hand_wins_and_part_beats_spot():
    dets = [spot_det(t) for t in MSL.targets] + [part_det("bolt", "C1P3")]     # both on C1P3
    dets += [hand_det(20, 110)]                                                 # over all of P1
    r = read_spots(LOCK, dets, PROC.components)
    assert all(r[f"C{n}P1"].why == "hand" for n in range(1, 6))
    assert r["C1P2"].reading == Reading.EMPTY
    assert r["C1P3"] == SpotReading(Reading.PRESENT, "bolt", 0.9)


def test_reader_ignores_a_spot_class_far_from_its_spot():
    far = Detection("p1c1", 0.9, (0, 0, 0, 0), px(260, 40))
    r = read_spots(LOCK, [far], PROC.components, use_spot_classes=True)
    assert r["C1P1"].why == "unseen"


# --------------------------------------------------------------------------- filter

def R(reading, comp=None, why=""):
    return SpotReading(reading, comp, 0.9 if reading != Reading.OCCLUDED else None, why)


def run_filter(f, seq, fps=15):
    """seq: list of (seconds, SpotReading) for one spot 'X'. Returns emitted events."""
    out, t = [], 0.0
    for dur, r in seq:
        for _ in range(int(round(dur * fps))):
            out += f.update(round(t, 4), {"X": r})
            t += 1 / fps
    return out


def test_filter_emits_changes_once_dated_back_to_onset():
    ev = run_filter(EventFilter(), [(2, R(Reading.EMPTY)), (2, R(Reading.PRESENT, "bolt"))])
    assert [(e.reading, e.component) for e in ev] == [(Reading.EMPTY, None), (Reading.PRESENT, "bolt")]
    assert ev[0].t < 0.1 and abs(ev[1].t - 2.0) < 0.1           # onset within a frame


def test_filter_ignores_flicker_but_tolerates_it_in_a_reading():
    bolt, empty = R(Reading.PRESENT, "bolt"), R(Reading.EMPTY)
    seq = [(2, empty)] + [(0.2, R(Reading.PRESENT, "washer")), (2, empty)]          # brief false part
    seq += [(1 / 15, bolt) for _ in range(4)] + [(1 / 15, R(Reading.PRESENT, "washer"))] + [(2, bolt)]
    ev = run_filter(EventFilter(), seq)
    assert [(e.reading, e.component) for e in ev] == [(Reading.EMPTY, None), (Reading.PRESENT, "bolt")]


def test_filter_unseen_is_occluded_then_uncertain():
    unseen = R(Reading.OCCLUDED, why="unseen")
    ev = run_filter(EventFilter(), [(2, R(Reading.EMPTY)), (1.5, unseen), (2, R(Reading.EMPTY))])
    assert [e.reading for e in ev] == [Reading.EMPTY, Reading.OCCLUDED, Reading.EMPTY]
    ev = run_filter(EventFilter(), [(2, R(Reading.EMPTY)), (5, unseen)])
    assert [e.reading for e in ev] == [Reading.EMPTY, Reading.OCCLUDED, Reading.UNCERTAIN]
    assert abs(ev[2].t - 5.0) < 0.1                     # 3 s after the spot went unseen


# --------------------------------------------------------------------------- end to end

def simulate(script, fps=15):
    """script: list of (seconds, fitted dict, hand x-range or None). Frames -> engine."""
    eng, flt, q = Engine(PROC), EventFilter(), EventQueue(reorder_window_s=1.5)
    q.push(AssemblyPlaced(0.0, template_id=MSL.template_id, build_id="T1", source="camera"))
    t = 0.0
    for dur, fitted, hand in script:
        for _ in range(int(round(dur * fps))):
            dets = [part_det(fitted[tid], tid) if tid in fitted else spot_det(tid) for tid in MSL.targets]
            if hand:
                dets.append(hand_det(*hand))
            for e in flt.update(t, read_spots(LOCK, dets, PROC.components)):
                q.push(e)
            for e in q.pop_ready(t):
                eng.handle(e)
            eng.advance(t - q.window)
            t = round(t + 1 / fps, 4)
    for e in q.drain():
        eng.handle(e)
    return eng


def build_script(order, wrong=None):
    """Fit targets in `order`; a hand covers each position for 1 s while its part goes on."""
    script, fitted = [(1.0, {}, None)], {}
    for tid in order:
        p = int(tid[3])
        x0 = MSL.targets[f"C1P{p}"].xy[0] - 15
        script.append((1.0, dict(fitted), (x0, x0 + 90)))
        fitted[tid] = (wrong or {}).get(tid, COMP[int(tid[1])])
        script.append((1.0, dict(fitted), None))
    return script


ORDER = [f"C{n}P{m}" for n in range(1, 6) for m in range(1, 5)]


def test_end_to_end_correct_build_completes():
    eng = simulate(build_script(ORDER))
    assert eng.build.control == Control.COMPLETED, eng.view()["message"]
    assert eng.build.issues == []


def test_end_to_end_wrong_part_halts():
    eng = simulate(build_script(ORDER[:6], wrong={"C2P2": "bolt"}))
    assert eng.build.control == Control.HALTED
    assert eng.build.targets["C2P2"].state == TargetState.WRONG_COMPONENT_PRESENT
    assert "C2P2" in eng.view()["message"]


def test_end_to_end_out_of_order_halts():
    eng = simulate(build_script(["C1P1", "C1P3"]))
    assert eng.build.control == Control.HALTED
    assert "too early" in eng.view()["message"]


def test_reader_partly_hidden_bolt_still_on_its_spot():
    """A hand over the lower part of a bolt: shorter box, centre 15 mm along the slot (seen on video)."""
    x, y = MSL.targets["C1P4"].xy
    (a, b), (c, d) = px(x - 3, y - 35), px(x + 3, y + 5)            # box covers the spot, centre 15 mm off
    bolt = Detection("bolt", 0.91, (0, 0, 0, 0), px(x, y - 15), (min(a, c), min(b, d), max(a, c), max(b, d)))
    r = read_spots(LOCK, [bolt], PROC.components, held={"C1P4": "bolt"})
    assert r["C1P4"] == SpotReading(Reading.PRESENT, "bolt", 0.91)
    # not already fitted there (e.g. a loose bolt lying across the board): no fit created
    assert read_spots(LOCK, [bolt], PROC.components)["C1P4"].reading == Reading.EMPTY
    # a different part fitted there: the bolt box hides it (not a bolt fit, not empty)
    assert read_spots(LOCK, [bolt], PROC.components, held={"C1P4": "washer"})["C1P4"].why == "covered"
    # a centred part on a spot is never displaced by a covering box
    other = part_det("washer", "C2P4")
    big = Detection("pulley", 0.9, (0, 0, 0, 0), px(MSL.targets["C2P4"].xy[0] + 12, y),
                    (*px(MSL.targets["C2P4"].xy[0] - 10, y - 10), *px(MSL.targets["C2P4"].xy[0] + 30, y + 10)))
    r = read_spots(LOCK, [other, big], PROC.components)
    assert r["C2P4"].component == "washer"


def test_filter_held_survives_occlusion():
    f, t = EventFilter(), 0.0

    def feed(seconds, r):
        nonlocal t
        for _ in range(int(round(seconds * 15))):
            f.update(round(t, 4), {"X": r})
            t += 1 / 15

    feed(1, R(Reading.PRESENT, "bolt"))
    assert f.held() == {"X": "bolt"}
    feed(1, R(Reading.OCCLUDED, why="hand"))
    assert f.stable("X")[0] == Reading.OCCLUDED and f.held() == {"X": "bolt"}
    feed(1, R(Reading.EMPTY))
    assert f.held() == {}


def test_reader_part_carried_over_a_fitted_spot_hides_it():
    """A pulley carried just over a fitted T-nut (seen on video): hidden, not empty."""
    x, y = MSL.targets["C4P1"].xy
    (a, b), (c, d) = px(x - 2, y - 7), px(x + 16, y + 11)
    pulley = Detection("pulley", 0.75, (0, 0, 0, 0), px(x + 7, y + 2), (min(a, c), min(b, d), max(a, c), max(b, d)))
    r = read_spots(LOCK, [pulley], PROC.components, held={"C4P1": "tnut"})
    assert r["C4P1"] == SpotReading(Reading.OCCLUDED, why="covered")
    assert read_spots(LOCK, [pulley], PROC.components)["C4P1"].reading == Reading.EMPTY   # nothing fitted: empty


def test_reader_removal_needs_the_empty_mark():
    """CHANGED 2026-12-18: a fitted part that disappears with its empty pen mark NOT in view is
    covered (forearm across the board, a leg, a head over the camera), not removed. Seen live
    17 Dec: 159 false removals, mostly under a forearm the detector did not call "hand"."""
    held = {"C1P4": "bolt"}
    r = read_spots(LOCK, [], PROC.components, held=held)
    assert r["C1P4"] == SpotReading(Reading.OCCLUDED, why="unseen")          # nothing seen: covered
    assert r["C1P3"].reading == Reading.EMPTY                                # empty spots work as before
    r = read_spots(LOCK, [spot_det("C1P4")], PROC.components, held=held)
    assert r["C1P4"].reading == Reading.EMPTY                                # mark seen: really removed
    assert read_spots(LOCK, [], PROC.components, held=held,
                      removal_needs_mark=False)["C1P4"].reading == Reading.EMPTY   # old behaviour
