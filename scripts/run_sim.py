"""Print what the operator panel would show, event by event, for a scripted build.

    .venv/bin/python scripts/run_sim.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from koel_guidance.config import load_procedure  # noqa: E402
from koel_guidance.engine import Engine  # noqa: E402
from sim.simulator import Sim  # noqa: E402

proc = load_procedure(ROOT / "configs/procedures/msl_board_v1.yaml")
sim = (Sim(proc).place_assembly()
       .place("C1P1").place("C1P2", "washer")      # wrong part -> halt
       .remove("C1P2").place("C1P2")               # corrected
       .place("C2P1")                              # washer before all bolts -> halt
       .remove("C2P1").place("C1P3").place("C1P4")
       .do_step("washers").do_step("small_bolts")
       .remove("C1P1").place("C1P1")               # bolt removed later -> rework
       .do_step("tnuts").do_step("pulleys").remove_assembly())

engine, last = Engine(proc), None
for e in sorted(sim.events, key=lambda e: e.t):
    engine.handle(e)
    v = engine.view()
    line = f"[{v['control']:<15}] {v['stack_light']:<5} {v['message']}"
    if line != last:
        print(f"{e.t:6.1f}s  {line}")
        last = line
b = engine.finished[-1]
print(f"\nResult: lifecycle={b.lifecycle.value}  conformance={b.conformance.value}  halts={len(b.issues)}")
