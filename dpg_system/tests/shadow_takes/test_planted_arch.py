"""planted_arch in shadow_take_corrections.py: feet and hands of a bridge stand on one floor.
Run: python tests/shadow_takes/test_planted_arch.py   (or pytest)"""
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'smpl_utilities'))
import convert_shadow_takes as C
import shadow_take_corrections as F

REST = C.rest_body('neutral', np.zeros(10))[0]
N = 60


def pose(**world):
    """a held pose from each segment's direction in the sagittal plane: degrees leaned back from upright (legs: knee or foot end swung forward)"""
    a = dict(pelvis=0, chest=0, thigh=0, shin=0, foot=0, arm=0)
    a.update(world)
    g = {0: a['pelvis'], 3: a['pelvis'], 6: a['chest'], 1: a['thigh'], 2: a['thigh'], 4: a['shin'], 5: a['shin'],
         7: a['foot'], 8: a['foot'], 10: a['foot'], 11: a['foot'], 9: a['chest'], 12: a['chest'], 15: a['chest'],
         13: a['chest'], 14: a['chest'], 16: a['arm'], 17: a['arm'], 18: a['arm'], 19: a['arm'], 20: a['arm'], 21: a['arm']}
    base = R.from_euler('x', 90, degrees=True)
    G = [R.from_euler('z', 25, degrees=True) * base * R.from_euler('x', -g[j], degrees=True) for j in range(22)]
    # arms rest pointing sideways: swing them down along the segment's own line
    for s, j in ((-1, 16), (-1, 18), (-1, 20), (1, 17), (1, 19), (1, 21)):
        G[j] = G[j] * R.from_euler('z', s * 90, degrees=True)
    G = [R.concatenate([x] * N) for x in G]
    local = [G[j] if C.PARENT[j] < 0 else G[C.PARENT[j]].inv() * G[j] for j in range(22)]
    return local + [R.identity(N)] * 2


def run(local, **k):
    new, said = F.planted_arch(local, REST, 100.0, **k)
    A, B = F.world_rotations(local), F.world_rotations(new)
    for j in range(22):                                          # only the pelvis and the lower spine may turn
        if j not in (0, 3):
            assert np.degrees((A[j].inv() * B[j]).magnitude()).max() < 1e-4, j
    P = F._positions(B, REST)[N // 2]
    legs, arms = (min(P[j, 2] - r for j, r in e) for e in (F._LEG_ENDS, F._ARM_ENDS))
    return np.degrees((A[0].inv() * B[0]).magnitude())[N // 2], 100 * (legs - arms)


BRIDGE = dict(chest=125, thigh=45, shin=-40, foot=-20, arm=0)    # legs as measured in Subject 15 take 14 near frame 2000


def level_pelvis():
    """the pelvis angle at which this bridge stands level: the truth the correction should find again"""
    t = np.arange(20, 125.0)
    h = []
    for x in t:
        P = F._positions(F.world_rotations(pose(pelvis=x, **BRIDGE)), REST)[0]
        h.append(min(P[j, 2] - r for j, r in F._LEG_ENDS) - min(P[j, 2] - r for j, r in F._ARM_ENDS))
    assert np.abs(h).min() < .01
    return t[np.abs(h).argmin()]


def test_bridge_is_levelled():
    true = level_pelvis()
    for error in (10, 20, 45):                                   # the pelvis read too far toward the ribs
        turn, gap = run(pose(pelvis=true + error, **BRIDGE))
        assert abs(turn - error) < 3 and abs(gap) < 1, (true, error, turn, gap)


def test_frog_pose_is_not_a_bridge():
    """face down, knees straight out to the sides (Subject 15 take 2 near 12500): no back-bend to correct"""
    local = pose(pelvis=-80, chest=-80, arm=0)
    G = F.world_rotations(local)
    for j, sign in ((1, 1), (2, -1)):
        for tilt in (-8, 0, 8):                                  # the measured angle flips from fold to arch across 0
            thigh = G[0] * R.from_euler('zx', [sign * 88, tilt], degrees=True)
            new = F.turn_segment(local, j, thigh)
            other = 3 - j
            new = F.turn_segment(new, other, G[0] * R.from_euler('zx', [-sign * 88, tilt], degrees=True))
            assert run(new)[0] < 3, (tilt, run(new)[0])


def test_free_hands_are_not_pulled_to_the_floor():
    local = pose(pelvis=35, chest=60, thigh=10, shin=0, arm=180)   # leaning back on the feet, arms overhead
    turn, gap = run(local)
    assert gap < -30 and turn < 15, (turn, gap)


def test_standing_and_folding_are_untouched():
    for p in (dict(), dict(pelvis=-60, chest=-100, arm=-10), dict(thigh=70), dict(pelvis=-90, chest=-90, thigh=0, arm=0)):
        assert run(pose(**p))[0] < .01, p


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f()
            print('ok    ', name)
