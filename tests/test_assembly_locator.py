"""Locator: corners -> ordering -> shape check -> homography -> spot positions."""
import math
import random
from pathlib import Path

import numpy as np
import pytest

from koel_guidance.config import load_template
from koel_guidance.events.types import AssemblyPlaced
from koel_guidance.perception.assembly_locator import (
    BoardLocker, LocateError, apply_h, homography, locate, order_corners,
)

ROOT = Path(__file__).resolve().parent.parent
MSL = load_template(ROOT / "configs/assemblies/msl_board_template.yaml")
W_MM, H_MM = MSL.size_mm
BOARD_MM = [(0, 0), (W_MM, 0), (W_MM, H_MM), (0, H_MM)]


def camera(tilt_deg=0.0, scale=2.8, offset=(400, 100), keystone=0.0):
    """A board mm -> px homography: rotation, scale, shift, plus a little perspective."""
    a = math.radians(tilt_deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[scale * c, -scale * s, offset[0]],
                     [scale * s,  scale * c, offset[1]],
                     [keystone, 0.0, 1.0]])


def corners_for(H):
    return apply_h(H, BOARD_MM)


@pytest.mark.parametrize("tilt", [-25, -8, 0, 2.3, 8.3, 25])
@pytest.mark.parametrize("keystone", [0.0, 5e-5])
def test_spots_match_the_true_projection(tilt, keystone):
    H = camera(tilt, keystone=keystone, offset=(900, 300))
    pts = list(corners_for(H))
    random.Random(1).shuffle(pts)                       # detector gives them in any order
    lock = locate(pts, MSL)
    for sid, spot in MSL.targets.items():
        want = apply_h(H, [spot.xy])[0]
        assert np.allclose(lock.spots_px[sid], want, atol=1e-6), sid
    if not keystone:                                   # perspective changes the top edge's angle
        assert lock.tilt_deg == pytest.approx(tilt)


def test_order_corners_tl_tr_br_bl():
    c = order_corners([(500, 500), (100, 120), (520, 90), (90, 480)])
    assert c.tolist() == [[100, 120], [520, 90], [500, 500], [90, 480]]


def test_wrong_number_of_corners():
    with pytest.raises(LocateError, match="exactly 4"):
        locate(corners_for(camera())[:3], MSL)


def test_extra_corners_keep_the_most_confident():
    pts = [(x, y, 0.9) for x, y in corners_for(camera())] + [(700, 200, 0.3)]
    lock = locate(pts, MSL)
    assert np.allclose(lock.corners_px, corners_for(camera()))


def test_too_much_tilt_is_rejected():
    with pytest.raises(LocateError, match="tilted"):
        locate(corners_for(camera(35)), MSL)


def test_wrong_aspect_is_rejected():
    # a square: not a 2:1 board, e.g. one corner detection is on the wrong thing
    with pytest.raises(LocateError, match="aspect"):
        locate([(0, 0), (500, 0), (500, 500), (0, 500)], MSL)


def test_misplaced_corner_is_rejected():
    c = corners_for(camera())
    c[2] = c[2] + (-300, -200)                         # BR detected far inside the board
    with pytest.raises(LocateError):
        locate(c, MSL)


def test_assign_part_to_spot():
    lock = locate(corners_for(camera(8.3)), MSL)
    H = camera(8.3)
    # a part 3 mm off C3P3's centre goes to C3P3; one midway between C3P3 and C4P3 to neither
    (x3, y3), (x4, _) = MSL.targets["C3P3"].xy, MSL.targets["C4P3"].xy
    on = apply_h(H, [(x3 + 3, y3)])[0]
    between = apply_h(H, [((x3 + x4) / 2, y3)])[0]
    assert lock.assign(on) == "C3P3"
    assert lock.assign(between) is None
    assert lock.assign(apply_h(H, [(260, 50)])[0]) is None


def test_pose_is_board_centre():
    H = camera(0, scale=2.0, offset=(100, 50))
    x, y, angle, ppm = locate(corners_for(H), MSL).pose
    assert (x, y, angle, ppm) == (100 + W_MM, 50 + H_MM, 0.0, 2.0)


# ---------------------------------------------------------------- locking over frames

def test_locker_needs_stable_frames_then_emits_once():
    lk = BoardLocker(MSL, stable_frames=3, max_jitter_px=4)
    c = corners_for(camera(2))
    out = [lk.update(t, c + (t % 2), "b1") for t in range(5)]   # 1 px jitter is fine
    assert out[:2] == [None, None]
    assert isinstance(out[2], AssemblyPlaced) and out[2].build_id == "b1"
    assert out[3:] == [None, None]                     # locked: no repeat
    assert lk.lock is not None


def test_locker_restarts_count_on_movement_or_hidden_corner():
    lk = BoardLocker(MSL, stable_frames=3)
    c = corners_for(camera(2))
    assert lk.update(0, c, "b") is None
    assert lk.update(1, c + 20, "b") is None           # board still being pushed in
    assert lk.update(2, c[:3], "b") is None            # hand over a corner
    assert lk.last_error and "4 corners" in lk.last_error
    assert lk.update(3, c, "b") is None
    assert lk.update(4, c, "b") is None
    assert isinstance(lk.update(5, c, "b"), AssemblyPlaced)


def test_locker_reset_allows_next_build():
    lk = BoardLocker(MSL, stable_frames=1)
    c = corners_for(camera())
    assert lk.update(0, c, "b1") is not None
    lk.reset()
    assert lk.update(1, c, "b2").build_id == "b2"


def test_homography_round_trip():
    H = homography(BOARD_MM, corners_for(camera(5, keystone=3e-4)))
    back = apply_h(np.linalg.inv(H), apply_h(H, [(123, 45)]))
    assert np.allclose(back, [(123, 45)])
