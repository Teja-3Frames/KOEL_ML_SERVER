"""POC test cases, run on scripted events (no camera).

Numbers follow the POC execution plan, Phase 7. Case 3 (unexpected-bin access) was
dropped with the bins; a pre-existing-part case replaces it.
"""
import itertools

import pytest

from koel_guidance.config import parse_procedure
from koel_guidance.engine import Conformance, Control, Lifecycle, StepState, TargetState
from koel_guidance.events.types import Reading
from koel_guidance.ledger import build_report
from sim.simulator import Sim

WASHERS = ["L1", "L2", "L3", "L4"]


def issues(engine, kind=None):
    b = engine.build
    return [i for i in b.issues if kind is None or i.kind.value == kind]


def finish(sim):
    """Do whatever steps are left, in order, using spots that are still empty."""
    for s in sim.proc.steps:
        for tid in s.targets:
            if sim.truth.get(tid, (Reading.EMPTY,))[0] == Reading.EMPTY:
                sim.place(tid)
    return sim


# ------------------------------------------------------------------ 1. correct assembly

def test_01_correct_assembly(proc):
    sim = Sim(proc).place_assembly().do_all()
    eng = sim.run()
    assert eng.build.control == Control.COMPLETED
    assert eng.view()["message"].startswith("Assembly complete")
    eng = sim.remove_assembly().run()
    b = eng.finished[-1]
    assert (b.lifecycle, b.conformance) == (Lifecycle.COMPLETED, Conformance.SATISFIED)
    assert b.issues == [] and b.warnings == []
    report = build_report(eng, b)
    assert report["result"] == {"lifecycle": "COMPLETED", "conformance": "SATISFIED", "end_reason": "assembly_removed"}
    assert all(s["count"]["verified"] == s["count"]["required"] for s in report["steps"])


def test_01b_guidance_moves_step_by_step(proc):
    sim = Sim(proc).place_assembly()
    assert "Step 1/3: Place 4 washers (0/4" in sim.run().view()["message"]
    sim.place("L1").place("L2").place("L3")
    v = sim.run().view()
    assert "(3/4 verified). Remaining: L4" in v["message"] and v["stack_light"] == "green"
    sim.place("L4")
    assert "Step 2/3: Place 4 springs" in sim.run().view()["message"]


# ------------------------------------------------------------------ 2. repeated parts, any order

@pytest.mark.parametrize("order", list(itertools.permutations(WASHERS)))
def test_02_washers_in_any_order(proc, order):
    sim = Sim(proc).place_assembly().do_step("washers", list(order)).do_step("springs").do_step("bolts")
    eng = sim.remove_assembly().run()
    assert eng.finished[-1].conformance == Conformance.SATISFIED
    assert eng.finished[-1].issues == []


# ------------------------------------------------------------------ 3. part already there at start

def test_03_preexisting_part_halts_until_removed(proc):
    sim = Sim(proc).place_assembly(parts={"L1": "washer"})
    eng = sim.run()
    assert eng.build.control == Control.HALTED
    assert "already at L1" in eng.view()["message"]
    sim.remove("L1")
    assert sim.run().build.control == Control.RUNNING
    eng = finish(sim).remove_assembly().run()
    assert eng.finished[-1].conformance == Conformance.SATISFIED


# ------------------------------------------------------------------ 4 + 9. wrong part, corrected

def test_04_wrong_component_halts_then_correction_resumes(proc):
    sim = Sim(proc).place_assembly().place("L1").place("L2", "spring")
    eng = sim.run()
    v = eng.view()
    assert eng.build.control == Control.HALTED
    assert v["stack_light"] == "red" and v["buzzer"] is True
    assert "Wrong part at L2: found spring, expected washer" in v["message"]
    # placing more washers elsewhere does not clear the halt
    sim.place("L3")
    assert sim.run().build.control == Control.HALTED
    sim.remove("L2")
    eng = sim.run()
    assert eng.build.control == Control.RUNNING
    assert eng.build.targets["L1"].state == TargetState.EXPECTED_COMPONENT_PRESENT   # unaffected spots kept
    sim.place("L2")
    eng = finish(sim).remove_assembly().run()
    b = eng.finished[-1]
    assert b.conformance == Conformance.SATISFIED
    [halt] = [i for i in b.issues if i.kind.value == "WRONG_COMPONENT"]
    assert halt.closed_at is not None                                              # halt kept in history


# ------------------------------------------------------------------ 5. right part, wrong spot

def test_05_correct_part_at_wrong_target(proc):
    sim = Sim(proc).place_assembly().place("L1").place("S1", "washer")
    eng = sim.run()
    assert eng.build.control == Control.HALTED
    assert "Wrong part at S1: found washer, expected spring" in eng.view()["message"]


# ------------------------------------------------------------------ 6. later step too early

def test_06_later_step_too_early_must_be_removed(proc):
    sim = Sim(proc).place_assembly().place("L1").place("L2").place("S1")
    eng = sim.run()
    assert eng.build.control == Control.HALTED
    assert "fitted too early: finish 'Place 4 washers' first" in eng.view()["message"]
    # finishing the washers does NOT legitimise the early spring
    sim.place("L3").place("L4")
    eng = sim.run()
    assert eng.build.steps["washers"] == StepState.COMPLETED
    assert eng.build.control == Control.HALTED
    sim.remove("S1")
    assert sim.run().build.control == Control.RUNNING
    eng = finish(sim).remove_assembly().run()
    assert eng.finished[-1].conformance == Conformance.SATISFIED


def test_06b_early_bolt_names_the_first_open_step(proc):
    sim = Sim(proc).place_assembly().do_step("washers").place("B1")
    i = issues(sim.run(), "OUT_OF_SEQUENCE")[0]
    assert i.detail["waiting_for"] == ["springs"]


# ------------------------------------------------------------------ 7. missing part

def test_07_missing_component(proc):
    sim = Sim(proc).place_assembly().place("L1").place("L2").place("L3")
    eng = sim.remove_assembly().run()
    b = eng.finished[-1]
    assert (b.lifecycle, b.conformance) == (Lifecycle.ABORTED, Conformance.VIOLATED)
    report = build_report(eng, b)
    assert report["steps"][0]["count"] == {"verified": 3, "required": 4}


# ------------------------------------------------------------------ 8. removal after verification

def test_08_removal_invalidates_step_and_dependents_then_recovers(proc):
    sim = Sim(proc).place_assembly().do_step("washers").do_step("springs").place("B1")
    assert sim.run().build.steps["springs"] == StepState.COMPLETED
    sim.remove("L1")
    eng = sim.run()
    b = eng.build
    assert b.targets["L1"].revision == 1
    assert b.steps["washers"] == StepState.INVALIDATED
    assert b.steps["springs"] == StepState.INVALIDATED          # depends on washers
    assert eng.view()["current_step"] == "washers"
    assert eng.view()["message"].startswith("Rework: Step 1/3: Place 4 washers (3/4 verified). Remaining: L1")
    sim.place("L1")
    b = sim.run().build
    assert b.steps["washers"] == b.steps["springs"] == StepState.COMPLETED   # springs still on: re-credited
    eng = sim.place("B2").remove_assembly().run()
    assert eng.finished[-1].conformance == Conformance.SATISFIED


# ------------------------------------------------------------------ 10. temporary occlusion

def test_10_occlusion_never_reads_as_removal(proc):
    sim = Sim(proc).place_assembly().do_step("washers").occlude(WASHERS, 4.0)
    eng = sim.run()
    assert eng.build.steps["washers"] == StepState.COMPLETED
    assert eng.build.issues == []
    assert all(eng.build.targets[t].revision == 0 for t in WASHERS)


def test_10b_uncertain_reading_does_not_undo_a_verified_part(proc):
    sim = Sim(proc).place_assembly().do_step("washers").misread("L2", Reading.UNCERTAIN)
    assert sim.run().build.steps["washers"] == StepState.COMPLETED


# ------------------------------------------------------------------ 11. insufficient evidence

def test_11_uncertain_resolves_before_timeout(proc):
    sim = Sim(proc).place_assembly().place("L1").place("L2", uncertain=True)
    eng = sim.run()
    assert eng.build.steps["washers"] == StepState.VERIFYING
    sim.wait(3).reveal("L2")
    eng = finish(sim).remove_assembly().run()
    assert eng.finished[-1].conformance == Conformance.SATISFIED


def test_11b_timeout_needs_review_then_approval(proc):
    sim = Sim(proc).place_assembly().place("L1").place("L2", uncertain=True).wait(11)
    eng = sim.run()
    assert eng.build.control == Control.REVIEW_REQUIRED
    assert eng.build.steps["washers"] == StepState.UNVERIFIED
    assert eng.view()["stack_light"] == "amber"
    sim.review("L2", approve=True)
    eng = sim.run()
    assert eng.build.targets["L2"].attested
    eng = finish(sim).remove_assembly().run()
    b = eng.finished[-1]
    assert b.conformance == Conformance.SATISFIED
    [r] = b.reviews
    assert r["model_state_before"] == "PRESENT_UNVERIFIED" and r["reviewer"] == "op1"


def test_11c_review_rejection_halts_until_removed(proc):
    sim = Sim(proc).place_assembly().place("L2", uncertain=True).wait(11).review("L2", approve=False)
    eng = sim.run()
    assert eng.build.control == Control.HALTED
    assert "rejected in review" in eng.view()["message"]
    sim.remove("L2")
    assert sim.run().build.control == Control.RUNNING


def test_11d_review_refused_without_role_or_reason(proc):
    sim = Sim(proc).place_assembly().place("L2", uncertain=True).wait(11)
    sim.review("L2", approve=True, role="visitor").review("L2", approve=True, reason="  ")
    eng = sim.run()
    assert eng.build.control == Control.REVIEW_REQUIRED
    assert [e["kind"] for e in eng.build.log].count("REVIEW_REFUSED") == 2


def test_11e_ending_with_unverified_part_is_unknown(proc):
    sim = Sim(proc).place_assembly().place("L1").place("L2", uncertain=True).wait(11)
    eng = sim.remove_assembly().run()
    assert eng.finished[-1].conformance == Conformance.UNKNOWN


def test_11f_approval_does_not_protect_against_later_removal(proc):
    sim = Sim(proc).place_assembly().place("L2", uncertain=True).wait(11).review("L2", approve=True)
    sim.remove("L2")
    t = sim.run().build.targets["L2"]
    assert t.state == TargetState.EMPTY_VERIFIED and not t.attested


# ------------------------------------------------------------------ faults

def test_assembly_shift_faults_and_ignores_readings_until_relocked(proc):
    sim = Sim(proc).place_assembly().place("L1").shift()
    sim.misread("L1", Reading.EMPTY)           # stale positions: must not count as removal
    eng = sim.run()
    assert eng.build.control == Control.SYSTEM_FAULT
    assert eng.build.targets["L1"].state == TargetState.EXPECTED_COMPONENT_PRESENT
    sim.relock()
    eng = sim.run()
    assert eng.build.control == Control.RUNNING
    assert eng.build.targets["L1"].revision == 0


def test_camera_fault_is_system_fault_then_recovers(proc):
    sim = Sim(proc).place_assembly().place("L1").camera_fault(3.0)
    eng = sim.run(until=sim.t - 3.0)          # mid-fault
    assert eng.build.control == Control.SYSTEM_FAULT
    assert sim.run().build.control == Control.RUNNING


# ------------------------------------------------------------------ build boundaries

def test_two_builds_in_a_row(proc):
    sim = Sim(proc).place_assembly(build_id="B1").do_all().remove_assembly()
    sim.place_assembly(build_id="B2").place("L1").remove_assembly()
    eng = sim.run()
    assert [(b.build_id, b.conformance.value) for b in eng.finished] == [("B1", "SATISFIED"), ("B2", "VIOLATED")]


def test_new_assembly_without_removal_aborts_previous(proc):
    sim = Sim(proc).place_assembly(build_id="B1").place("L1").place_assembly(build_id="B2")
    eng = sim.run()
    assert eng.finished[0].end_reason == "new_assembly_without_removal"
    assert eng.build.build_id == "B2" and eng.build.control == Control.RUNNING


# ------------------------------------------------------------------ generality: a second procedure

SECOND = {
    "schema_version": "procedure_v1",
    "procedure_id": "two_bolts_then_cover_marker",
    "template": "surrogate_plate_v1",
    "components": ["bolt", "washer"],
    "steps": [
        {"id": "left_bolt", "component": "bolt", "targets": ["B1"]},          # not critical
        {"id": "right_bolt", "component": "bolt", "targets": ["B2"], "requires": ["left_bolt"]},
        {"id": "markers", "component": "washer", "targets": ["L1", "L4"],
         "requires": ["right_bolt"], "critical": True},
    ],
    "policy": {"on_wrong_component": "warn"},
}


def test_second_procedure_same_engine(template):
    proc2 = parse_procedure(SECOND, template)
    sim = Sim(proc2).place_assembly().place("B2").place("B1")       # non-critical order: warning only
    eng = sim.run()
    assert eng.build.control == Control.RUNNING
    assert [w["kind"] for w in eng.build.warnings] == ["ORDER"]
    sim.place("L1", "bolt")                                           # wrong part, policy says warn
    eng = sim.run()
    assert eng.build.control == Control.RUNNING and eng.view()["stack_light"] == "amber"
    sim.remove("L1").place("L1").place("L4")
    eng = sim.remove_assembly().run()
    assert eng.finished[-1].conformance == Conformance.SATISFIED


# ------------------------------------------------------------------ the real board

def test_msl_board_correct_build_and_wrong_order():
    from conftest import ROOT
    from koel_guidance.config import load_procedure
    proc = load_procedure(ROOT / "configs/procedures/msl_board_v1.yaml")
    eng = Sim(proc).place_assembly().do_all().remove_assembly().run()
    assert eng.finished[-1].conformance == Conformance.SATISFIED
    sim = Sim(proc).place_assembly().place("C1P1").place("C2P1")     # washer before all 4 bolts
    eng = sim.run()
    assert eng.build.control == Control.HALTED
    assert "finish 'Fit 4 bolts' first" in eng.view()["message"]
