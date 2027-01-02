"""The test version smpl_torque_landing: a calibration of the suit starts it afresh (spot_calibration).
Run: python tests/torque/test_landing_calibration.py   (or pytest)"""
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'smpl_utilities'))
import test_steady_torque as base
from dpg_system.smpl_torque_landing import _ARMS, LandingSMPLProcessor, off_calibration


def converted():
    """the suit's identity pose as it reaches the node, (24, 3)"""
    pose = np.zeros((24, 3))
    pose[1:22] = _ARMS.as_rotvec()
    pose[0] = .3, 1.1, -.2                          # the root may face anywhere
    return pose


def new():
    return base.quiet(LandingSMPLProcessor, framerate=100., **base.KW)


def test_arm_turns_are_those_of_the_converter():
    from shadow_to_smpl_aligned import _BIND_OFFSETS
    for j in range(1, 22):
        true = _BIND_OFFSETS.get(j, R.identity())
        assert np.degrees((true * _ARMS[j - 1].inv()).magnitude()) < .01, j


def test_the_pose_is_known_in_every_format():
    o = base.options(100)
    pose = converted()
    for p in (pose, pose[None], pose.reshape(1, 72), pose[:22], np.zeros((24, 3)), np.r_[pose.ravel(), np.ones(84)][None]):
        assert off_calibration(p, o) < 1e-6
    q = R.from_rotvec(pose).as_quat()
    assert off_calibration(q, base.options(100, input_type='quat', quat_format='xyzw')) < 1e-6
    assert off_calibration(-np.roll(q, 1, 1), base.options(100, input_type='quat', quat_format='wxyz')) < 1e-6
    for j in range(1, 22):                          # one joint away is enough
        bent = pose.copy()
        bent[j, 0] += .1
        assert off_calibration(bent, o) > .09, j
    pose[4] = np.nan
    assert off_calibration(pose, o) is None
    assert off_calibration(np.zeros((5, 24, 3)), o) is None


def snap(n=150):
    """swaying, then calibrated standing still"""
    pose, trans = base.movement(100, 3)
    pose[n:], trans[n:] = converted(), trans[n - 1]
    pose[n:, 0] = pose[n - 1, 0]
    return pose, trans, n


def test_after_a_calibration_it_is_as_new():
    pose, trans, n = snap()
    for method in ('standard', 'steady'):
        o = base.options(100, method)
        got = base.play(new(), pose, trans, o)[n:]
        want = base.play(new(), np.r_[pose[n:n + 1], pose[n:]], np.r_[trans[n:n + 1], trans[n:]], o)[1:]
        assert np.allclose(got, want, atol=1e-9), method


def test_load_goes_on():
    pose, trans, n = snap()
    o, load = base.options(100, 'standard'), {}
    for on in (True, False):
        p = new()
        p.spot_calibration = on
        load[on] = []
        for i in range(len(pose)):
            base.quiet(p.process_frame, pose[i:i + 1].copy(), trans[i:i + 1].copy(), o)
            load[on].append(np.ravel(p.contact_mass).sum() / 75)
    assert abs(np.array(load[True][n:]) - 1).max() < .1
    assert np.array_equal(load[True][:n], load[False][:n])


def test_only_a_jump_into_the_pose_counts():
    pose, trans = base.movement(100, 2)
    still = np.repeat(converted()[None], 200, 0)
    bend = np.r_[np.linspace(.5, 0, 100), np.linspace(0, .5, 100)]
    slow = still.copy()
    slow[:, [4, 5], 0] = bend[:, None]              # drifts into the pose and out again
    for p in (pose, still, slow):
        a, b = new(), new()
        b.spot_calibration = False
        o = base.options(100, 'standard')
        assert np.array_equal(base.play(a, p, trans, o), base.play(b, p, trans, o))


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f()
            print('ok    ', name)
