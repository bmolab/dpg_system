"""shared_arch in shadow_take_corrections.py: hips and spine share a back-bend.
Run: python tests/shadow_takes/test_shared_arch.py   (or pytest)"""
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'smpl_utilities'))
import shadow_take_corrections as F


def body(hips, spine, apart=0.0, out=0.0):
    """hips and spine bent back by so many degrees; legs apart front to back; both legs out to one side"""
    hips = np.atleast_1d(np.asarray(hips, float))
    n = len(hips)
    x = lambda a: R.from_euler('x', np.broadcast_to(np.asarray(a, float), n), degrees=True)
    local = [R.identity(n) for _ in range(24)]
    side = R.from_euler('z', np.full(n, float(out)), degrees=True)
    local[0] = R.from_euler('zyx', [[30, 20, 50]] * n, degrees=True)
    local[1], local[2] = side * x(hips + apart), side * x(hips - apart)
    for j in (3, 6, 9):
        local[j] = x(-np.asarray(spine, float) / 3)
    return local


def run(*a, **k):
    local = body(*a, **k)
    new, _ = F.shared_arch(local, None, 100.0)
    G, H = F.world_rotations(local), F.world_rotations(new)
    for j in range(22):                                          # only pelvis and the two spine segments may turn
        if j not in (0, 3, 6):
            assert np.degrees((G[j].inv() * H[j]).magnitude()).max() < 1e-4, j
    return np.degrees((G[0].inv() * H[0]).as_rotvec())[:, 0], new


def test_deep_bend_is_shared():
    turn, new = run(120, 5)
    assert abs(turn[0] - 45) < .5                                # 40% of 125 less the 5 it had
    spine = sum(np.degrees(new[j].as_rotvec())[0, 0] for j in (3, 6, 9))
    assert abs(spine + 50) < .5


def test_other_poses_are_left_alone():
    assert abs(run(0, 0)[0][0]) < .5 and abs(run(-110, -50)[0][0]) < .01     # upright, folded forward
    assert abs(run(-190, 0)[0][0]) < .01                         # a high kick is not a back-bend
    assert abs(run(60, 5, apart=85)[0][0]) < 1                   # a split
    for hips in (-10, 0, 10):                                    # near sideways; it fades, so not exactly nothing
        assert abs(run(hips, 0, out=88)[0][0]) < 1.5             # legs out to the side


def test_it_comes_in_gradually():
    arch = np.arange(-180, 135, .5)
    turn, _ = run(arch, np.zeros(len(arch)))
    assert np.abs(np.diff(turn)).max() < 1.0                     # at most twice the hips' own movement


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f()
            print('ok    ', name)
