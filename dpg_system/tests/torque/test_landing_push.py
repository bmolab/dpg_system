"""The test version smpl_torque_landing: floor load on made-up hops, where the true push is known.
Run: python tests/torque/test_landing_push.py   (or pytest)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_steady_torque as base
from dpg_system.smpl_torque_landing import LandingPush, LandingSMPLProcessor, RemoteLandingSMPLProcessor


def hops(fps, period, floor, seconds=6):
    """height and true push (body weights) of a body hopping on springs"""
    d = .0005
    t = np.arange(int(seconds / d)) * d
    ph = t % period
    push = np.where(ph < floor, np.sin(np.pi * ph / floor) * np.pi * period / (2 * floor), 0)
    v = np.cumsum((push - 1) * 9.81) * d
    h = np.cumsum(v - v.mean()) * d
    k = np.round(np.arange(int(seconds * fps)) / fps / d).astype(int)
    return .9 + h[k], push[k]


def follow(h, down, fps):
    p = LandingPush()
    return np.array([p.step(a, b, 1 / fps) for a, b in zip(h, down)])


def test_hops():
    for fps in (60, 100, 120):
        for period, floor in ((.42, .24), (.55, .27), (.8, .3)):
            h, true = hops(fps, period, floor)
            got = follow(h, true > .02, fps)
            m = slice(2 * fps, None)
            on, air = true[m] > .5, true[m] == 0
            given = got[m][on].sum() / true[m][on].sum()
            late = max(range(12), key=lambda k: (true[m][:-12] * got[m][k:len(got[m]) - 12 + k]).sum()) / fps
            assert .85 < given < 1.15, (fps, period, given)
            assert got[m][air].mean() < .15, (fps, period, got[m][air].mean())
            assert late <= .025, (fps, period, late)


def test_standing_and_broken_frames():
    h = .9 + np.random.default_rng(0).normal(0, .0005, 600)
    assert abs(follow(h, np.ones(600), 100)[100:] - 1).max() < .2
    h[300] = np.nan
    got = follow(h, np.ones(600), 100)
    assert np.isfinite(got).all() and abs(got[100:] - 1).max() < .25
    h[300:] += 1.0                                  # a cut in the stream
    assert abs(follow(np.nan_to_num(h, nan=.9), np.ones(600), 100)[420:] - 1).max() < .25


def test_only_shared_body_changes():
    pose, trans = base.movement(100, 2)
    new = lambda: base.quiet(LandingSMPLProcessor, framerate=100., **base.KW)
    for c in ('logodds_valved', 'support_balance', 'shared_body'):
        o = base.options(100, 'standard', contact_method=c)
        same = np.array_equal(base.play(base.new(100), pose, trans, o), base.play(new(), pose, trans, o))
        assert same == (c != 'shared_body'), c


def test_worker_process():
    pose, trans = base.movement(100, 1)
    o = base.options(100, 'standard')
    a = base.play(base.quiet(LandingSMPLProcessor, framerate=100., **base.KW), pose, trans, o)
    far = RemoteLandingSMPLProcessor(framerate=100., **base.KW)
    try:
        assert np.allclose(a, base.play(far, pose, trans, o), atol=1e-9)
    finally:
        far.close()


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f()
            print('ok    ', name)
