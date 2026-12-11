"""Live and replay must agree: same events in, same result out."""
import random

from koel_guidance.engine import Engine
from koel_guidance.events import EventQueue
from koel_guidance.ledger import build_report
from sim.simulator import Sim


def scenario(proc):
    sim = Sim(proc).place_assembly().place("L1").place("L2", "spring").remove("L2")
    sim.do_step("washers", ["L2", "L3", "L4"]).do_step("springs").remove("L3").place("L3")
    return sim.do_step("bolts").remove_assembly()


def strip_ids(report):
    """Readings with the same capture time may be applied in either order; the log is
    compared as a set of entries, everything else exactly."""
    out = {k: v for k, v in report.items() if k not in ("versions", "log")}
    out["log"] = sorted(repr(sorted(e.items())) for e in report["log"])
    return out


def test_replay_is_deterministic(proc):
    a = scenario(proc).run()
    b = scenario(proc).run()
    assert strip_ids(build_report(a, a.finished[0])) == strip_ids(build_report(b, b.finished[0]))


def test_queue_restores_order_within_reorder_window(proc):
    events = scenario(proc).events
    reference = Engine(proc)
    for e in sorted(events, key=lambda e: e.t):
        reference.handle(e)

    rng = random.Random(7)
    for _ in range(20):
        # each event arrives up to 1.0 s after its capture time, so arrival order is shuffled
        arrivals = sorted(((e.t + rng.uniform(0, 1.0), i, e) for i, e in enumerate(events)))
        q, live = EventQueue(reorder_window_s=1.5), Engine(proc)
        for arrival, _, e in arrivals:
            q.push(e)
            q.push(e)                                 # duplicate delivery is harmless
            for ready in q.pop_ready(arrival):
                live.handle(ready)
        for ready in q.drain():
            live.handle(ready)
        assert not q.late
        assert strip_ids(build_report(live, live.finished[0])) == strip_ids(build_report(reference, reference.finished[0]))
