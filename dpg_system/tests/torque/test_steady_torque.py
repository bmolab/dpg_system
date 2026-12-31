"""torque_method 'steady' under the conditions of live use, on made-up movement.
Run: python tests/torque/test_steady_torque.py   (or pytest)"""
import contextlib
import io
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(PACKAGE))
from dpg_system.smpl_processor import RemoteSMPLProcessor, SMPLProcessingOptions, SMPLProcessor

KW = dict(betas=None, gender='neutral', total_mass_kg=75.0, exact_mass=True, model_path=PACKAGE)


def movement(fps, seconds, noise=0.0, seed=0):
    """standing, shifting from foot to foot, arms swinging"""
    t = np.arange(int(seconds * fps)) / fps
    pose, trans = np.zeros((len(t), 24, 3)), np.zeros((len(t), 3))
    s = np.sin(2 * np.pi * .7 * t)
    pose[:, 1, 0], pose[:, 4, 0] = -.25 * np.maximum(s, 0), .5 * np.maximum(s, 0)
    pose[:, 2, 0], pose[:, 5, 0] = -.25 * np.maximum(-s, 0), .5 * np.maximum(-s, 0)
    pose[:, 16, 2], pose[:, 17, 2] = -1.0 + .5 * s, 1.0 + .5 * s
    pose[:, 3, 2] = .05 * s
    trans[:, 0], trans[:, 1] = -.05 * s, .95
    if noise:
        # wobble of sensors that does not depend on the frame rate
        r, grid = np.random.default_rng(seed), np.arange(0, seconds + .1, .02)
        w = r.normal(size=(len(grid), 72)) * np.radians(noise)
        pose += np.stack([np.interp(t, grid, w[:, i]) for i in range(72)], 1).reshape(-1, 24, 3)
    return pose, trans


def options(fps, method='steady', **k):
    d = dict(input_type='axis_angle', axis_permutation=None, dt=1.0 / fps, contact_method='shared_body',
             tracker_place='belt', torque_method=method, world_frame_dynamics=True, enable_body_contacts=True,
             com_pos_min_cutoff=999., com_pos_beta=1., com_vel_min_cutoff=20., com_vel_beta=.1,
             com_acc_min_cutoff=5., com_acc_beta=.8, smooth_trans_window_ms=50.)
    d.update(k)
    return SMPLProcessingOptions(**d)


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def play(pr, pose, trans, opt, start=0, n=None):
    """opt: options, or a function of the frame number"""
    out = []
    for i in range(start, len(pose) if n is None else start + n):
        r = quiet(pr.process_frame, pose[i:i + 1].copy(), trans[i:i + 1].copy(), opt(i) if callable(opt) else opt)
        out.append(np.array(r['torques_vec'][0, :22]))
    return np.array(out)


def new(fps):
    return quiet(SMPLProcessor, framerate=float(fps), **KW)


def size(x):
    return np.linalg.norm(x, axis=2)


def test_switching_leaves_nothing_behind():
    """on and off in mid-movement: no jump, and standard is itself again"""
    pose, trans = movement(100, 8)
    a, b = options(100, 'standard'), options(100)
    ref = play(new(100), pose, trans, a)
    got = play(new(100), pose, trans, lambda i: b if 300 <= i < 500 else a)
    assert np.array_equal(ref[:300], got[:300])
    assert np.abs(got[700:] - ref[700:]).max() < .5, np.abs(got[700:] - ref[700:]).max()
    assert size(got).max() < 1.3 * size(ref).max() + 20, (size(got).max(), size(ref).max())


def test_reset_starts_afresh():
    pose, trans = movement(100, 3)
    pr = new(100)
    play(pr, pose, trans, options(100))
    pr.reset_physics_state()
    assert pr._steady_method is None


def test_a_broken_frame_does_no_lasting_harm():
    """The processor refuses a not-a-number pose; the node catches that and goes on.
    A bad number that gets as far as the steady part must not stay in its memory."""
    pose, trans = movement(100, 6)
    hurt = pose.copy()
    hurt[250, 18, 1] = np.nan
    for method in ('standard', 'steady'):
        ref, pr, got = play(new(100), pose, trans, options(100, method)), new(100), []
        for i in range(len(hurt)):
            try:
                got.append(play(pr, hurt, trans, options(100, method), i, 1)[0])
            except ValueError:
                assert i == 250, (method, i)
                got.append(np.zeros((22, 3)))
        d = np.abs(np.array(got)[500:] - ref[500:]).max()
        assert d < 1, (method, d)

    pr = new(100)
    play(pr, pose, trans, options(100), 0, 200)
    steady, pos = pr._steady_method, pr.last_world_pos.reshape(-1, 3)
    rot, load, stories = pr._prev_global_rots, pr.contact_mass[0], pr._shared_body.stories
    before = steady.movement(pos, rot, load, stories).copy()
    bad = pos.copy()
    bad[18] = np.nan
    assert np.array_equal(steady.movement(bad, rot, load, stories), before)
    assert np.array_equal(steady.load(load, bad, stories, load / 75, 1.0, 75.0), load)
    assert np.isfinite(steady.smooth(np.full((24, 3), np.nan))[:22]).all()
    assert np.isfinite(steady.movement(pos, rot, load, stories)).all()


def test_every_contact_method():
    pose, trans = movement(100, 3)
    for c in ('shared_body', 'support_balance', 'logodds', 'logodds_valved', 'stability_v2'):
        for place in ('belt', 'right_thigh'):
            x = play(new(100), pose, trans, options(100, contact_method=c, tracker_place=place))
            assert np.isfinite(x).all() and size(x[100:]).max() < 600, (c, place, size(x[100:]).max())


def test_the_first_pose_does_not_matter():
    """the weight is spread the same whether a take starts upright or bent"""
    from dpg_system.steady_torque import spread_vectors
    pr = new(100)
    pose, trans = movement(100, .03)
    vectors = []
    for bend in (0, 1.4):
        pose[:, 0, 0] = bend
        pose[:, 3, 0] = bend / 2
        pr.reset_physics_state()
        play(pr, pose, trans, options(100))
        vectors.append(pr._steady_method.spread)
    assert np.abs(vectors[0] - vectors[1]).max() < 1e-9


def test_frame_rate():
    """the same movement at another rate gives about the same torques"""
    ref = None
    for fps in (100, 60, 120):
        pose, trans = movement(fps, 8, noise=.3)
        x = size(play(new(fps), pose, trans, options(fps)))[2 * fps:]
        q = np.array([np.median(x, 0), np.percentile(x, 95, axis=0)])[:, [1, 2, 4, 5, 9, 16, 17]]
        ref = q if ref is None else ref
        assert (np.abs(q - ref) < .15 * ref + 3).all(), (fps, q.round(1), ref.round(1))


def test_worker_process():
    pose, trans = movement(100, 1)
    here = play(new(100), pose, trans, options(100))
    pr = quiet(RemoteSMPLProcessor, framerate=100.0, **KW)
    try:
        there = play(pr, pose, trans, options(100))
    finally:
        pr.close()
    assert np.allclose(here, there, atol=1e-9)


if __name__ == '__main__':
    names = [n for n in list(globals()) if n.startswith('test_') and (len(sys.argv) < 2 or sys.argv[1] in n)]
    bad = 0
    for n in names:
        try:
            globals()[n]()
            print('ok    ', n)
        except AssertionError as e:
            bad += 1
            print('FAILED', n, str(e)[:900])
    sys.exit(bad > 0)
