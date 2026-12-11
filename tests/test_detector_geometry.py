"""Detector-side geometry: raw->corrected point mapping, spot classes, orientation, assignment.
No model needed: detections are made up."""
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from koel_guidance.config import load_procedure, load_template
from koel_guidance.perception.assembly_locator import apply_h, locate
from koel_guidance.perception.detector import CameraModel, Detection
from koel_guidance.perception.spot_check import assign_components, check_orientation

ROOT = Path(__file__).resolve().parent.parent
MSL = load_template(ROOT / "configs/assemblies/msl_board_template.yaml")
PROC = load_procedure(ROOT / "configs/procedures/msl_board_v1.yaml")
W, H = MSL.size_mm
K = [[1200.0, 0, 640], [0, 1200.0, 360], [0, 0, 1]]
DIST = [-0.35, 0.12, 0.0, 0.0, 0.0]


def board_H(tilt=4.0, scale=2.2, off=(100, 80)):
    a = np.radians(tilt)
    return np.array([[scale * np.cos(a), -scale * np.sin(a), off[0]],
                     [scale * np.sin(a), scale * np.cos(a), off[1]], [0, 0, 1]])


def det(cls, xy, conf=0.9):
    return Detection(cls, conf, (0, 0, 0, 0), tuple(map(float, xy)))


@pytest.mark.parametrize("rot", [0, 90, 180, 270])
def test_point_mapping_matches_image_correction(rot):
    cam = CameraModel((1280, 720), K, DIST, rot)
    pts = [(200.4, 150.2), (640, 360), (1100.7, 600.3), (900, 120)]
    raw = np.zeros((720, 1280), np.uint8)
    for x, y in pts:
        cv2.circle(raw, (int(round(x)), int(round(y))), 4, 255, -1)
    img = cam.correct_image(raw)
    mapped = cam.correct_points(pts)
    for (mx, my) in mapped:
        x0, y0 = int(mx) - 15, int(my) - 15
        patch = img[y0:y0 + 31, x0:x0 + 31].astype(float)
        assert patch.sum() > 0, "dot not found where the point was mapped"
        ys, xs = np.mgrid[0:31, 0:31]
        cx, cy = (xs * patch).sum() / patch.sum() + x0, (ys * patch).sum() / patch.sum() + y0
        assert np.hypot(cx - mx, cy - my) < 1.5


def test_spot_class_names_map_to_targets():
    assert det("p1c1", (0, 0)).spot_target == "C1P1"
    assert det("p4c3", (0, 0)).spot_target == "C3P4"
    assert det("bolt", (0, 0)).spot_target is None
    assert det("corner", (0, 0)).spot_target is None


def _lock_and_spots(reversed_board=False):
    Hm = board_H()
    lock = locate(apply_h(Hm, [(0, 0), (W, 0), (W, H), (0, H)]), MSL)
    dets = []
    for tid, spot in MSL.targets.items():
        x, y = spot.xy
        if reversed_board:
            x, y = W - x, H - y
        c, p = tid[1], tid[3]
        dets.append(det(f"p{p}c{c}", apply_h(Hm, [(x + 0.8, y - 0.5)])[0]))
    return lock, dets


def test_orientation_ok():
    lock, dets = _lock_and_spots()
    o = check_orientation(lock, dets)
    assert o.verdict == "ok" and o.n_spots == 20 and o.err_mm < 2 and o.err_reversed_mm > 100


def test_orientation_reversed():
    lock, dets = _lock_and_spots(reversed_board=True)
    assert check_orientation(lock, dets).verdict == "reversed"


def test_orientation_unknown_with_too_few_spots():
    lock, dets = _lock_and_spots()
    assert check_orientation(lock, dets[:2]).verdict == "unknown"


def test_orientation_keeps_most_confident_duplicate():
    lock, dets = _lock_and_spots()
    far = det("p1c1", apply_h(board_H(), [(250, 30)])[0], conf=0.3)
    o = check_orientation(lock, dets + [far])
    assert o.verdict == "ok" and abs(o.residuals_mm["C1P1"][0]) < 2


def test_components_assigned_to_spots():
    Hm = board_H()
    lock = locate(apply_h(Hm, [(0, 0), (W, 0), (W, H), (0, H)]), MSL)
    x, y = MSL.targets["C2P3"].xy
    dets = [det("washer", apply_h(Hm, [(x + 2, y + 1)])[0]),
            det("bolt", apply_h(Hm, [(x, y)])[0]),                # wrong part on C2P3
            det("pulley", apply_h(Hm, [(260, 40)])[0]),           # loose on the board
            det("corner", apply_h(Hm, [(0, 0)])[0])]              # not a component
    got = [(p.det.cls, p.target) for p in assign_components(lock, dets, PROC.components)]
    assert got == [("washer", "C2P3"), ("bolt", "C2P3"), ("pulley", None)]
    assert PROC.expected_component("C2P3") == "washer"


def test_best_corners_ignores_a_confident_false_corner():
    from koel_guidance.perception.spot_check import best_corners
    Hm = board_H()
    true = [det("corner", p, c) for p, c in zip(apply_h(Hm, [(0, 0), (W, 0), (W, H), (0, H)]), (0.9, 0.85, 0.8, 0.75))]
    false = det("corner", apply_h(Hm, [(160, H)])[0], 0.88)        # on the bottom edge, as seen in the video
    pts = best_corners(true + [false], MSL)
    got = sorted((round(x), round(y)) for x, y, _ in pts)
    assert got == sorted((round(d.xy[0]), round(d.xy[1])) for d in true)
    assert best_corners(true[:3], MSL) is None


def test_refine_spots_moves_close_spots_and_keeps_the_rest():
    from koel_guidance.perception.spot_check import refine_spots
    Hm = board_H()
    lock = locate(apply_h(Hm, [(0, 0), (W, 0), (W, H), (0, H)]), MSL)
    rng = np.random.default_rng(0)
    frames = []
    for _ in range(5):
        dets = []
        for tid, spot in MSL.targets.items():
            if tid == "C5P4":
                continue                                          # never seen
            x, y = spot.xy
            dx = 20.0 if tid == "C1P2" else 2.0                   # C1P2: a false spot 20 mm off
            dets.append(det(f"p{tid[3]}c{tid[1]}", apply_h(Hm, [(x + dx + rng.normal(0, .3), y - 1.0)])[0]))
        frames.append(dets)
    r = refine_spots(lock, frames)
    assert r.not_seen == ("C5P4",) and set(r.rejected_mm) == {"C1P2"}
    assert len(r.moved_mm) == 18
    dx, dy = r.moved_mm["C3P3"]
    assert abs(dx - 2.0) < 0.5 and abs(dy + 1.0) < 0.2
    # positions, spots_px and assign() agree on the refined spot; untouched spots stay on the template
    x, y = MSL.targets["C3P3"].xy
    px = apply_h(Hm, [(x + 2.0, y - 1.0)])[0]
    assert np.hypot(*(np.array(r.lock.spots_px["C3P3"]) - px)) < 1.5
    assert r.lock.assign(px) == "C3P3"
    assert r.lock.template.targets["C1P2"].xy == MSL.targets["C1P2"].xy
    assert lock.template.targets["C3P3"].xy == MSL.targets["C3P3"].xy    # original untouched


def test_ordered_procedure_c_then_p():
    p2 = load_procedure(ROOT / "configs/procedures/msl_board_v2.yaml")
    order = [s.targets[0] for s in p2.steps]
    assert order == [f"C{n}P{m}" for n in range(1, 6) for m in range(1, 5)]
    assert p2.hard_ancestors["c1p3"] == {"c1p1", "c1p2"}
    assert p2.expected_component("C3P2") == "small_bolt"


def test_ordered_procedure_in_the_engine():
    import sys
    sys.path.insert(0, str(ROOT))
    from koel_guidance.engine import Control
    from sim.simulator import Sim
    p2 = load_procedure(ROOT / "configs/procedures/msl_board_v2.yaml")
    eng = Sim(p2).place_assembly().do_all().run()
    assert eng.build.control == Control.COMPLETED
    sim = Sim(p2).place_assembly().place("C1P1", "bolt").place("C1P3", "bolt")    # skipped C1P2
    assert sim.run().build.control == Control.HALTED
    sim.place("C1P2", "bolt")
    assert sim.run().build.control == Control.HALTED                                # early part must come off
    sim.remove("C1P3").place("C1P3", "bolt")                                        # refit in order -> runs again
    eng = sim.run()
    assert eng.build.control == Control.RUNNING, eng.view()["message"]


def test_empty_at_start_only_counts_frames_with_the_board_in_place():
    from koel_guidance.perception.spot_check import empty_at_start
    Hm = board_H()
    lock = locate(apply_h(Hm, [(0, 0), (W, 0), (W, H), (0, H)]), MSL)
    corners = [det("corner", p) for p in apply_h(Hm, [(0, 0), (W, 0), (W, H), (0, H)])]
    x, y = MSL.targets["C1P1"].xy
    bolt = det("bolt", apply_h(Hm, [(x, y)])[0])
    got = empty_at_start(lock, [corners, corners + [bolt], corners], PROC.components)
    assert "C1P1" in got and len(got) == 20                       # empty in 2 of 3 frames
    assert "C1P1" not in empty_at_start(lock, [corners + [bolt]] * 3, PROC.components)
    # frames before the board arrived (no corners, or corners elsewhere) are not evidence
    assert empty_at_start(lock, [[], []], PROC.components) == []
    moved = [det("corner", p) for p in apply_h(board_H(off=(160, 80)), [(0, 0), (W, 0), (W, H), (0, H)])]
    assert empty_at_start(lock, [moved, moved], PROC.components) == []
