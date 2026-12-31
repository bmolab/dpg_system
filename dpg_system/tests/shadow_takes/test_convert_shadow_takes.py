"""convert_shadow_takes.py against known truth: optical AMASS takes rewritten as suit files with a known room turn,
tracker offset, jitter, spikes, repeats and a gap. Needs the AMASS folder; run directly:

    python dpg_system/tests/shadow_takes/test_convert_shadow_takes.py
"""
import glob
import os
import sys
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation as R

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, 'dpg_system', 'smpl_utilities'))
import convert_shadow_takes as C                                                      # noqa: E402
import shadow_take_corrections as F                                                   # noqa: E402
from shadow_to_smpl_aligned import ACTIVE_TO_SMPL, _BIND_OFFSETS                       # noqa: E402

BACK_JOINT = C.SEGMENTS[C.ON_BACK][0]

TAKES = ['BMLmovi/**/*F_1_poses.npz', 'EKUT/**/*alk*poses.npz', 'DanceDB/**/*poses.npz', 'CMU/**/*poses.npz',
         'ACCAD/**/*alk*poses.npz', 'BioMotionLab_NTroje/**/*poses.npz', 'Eyes_Japan_Dataset/**/*poses.npz']


def takes(per_set=2, least_s=20.0):
    out = []
    for pat in TAKES:
        n = 0
        for f in sorted(glob.glob(os.path.join(ROOT, 'AMASS', pat), recursive=True))[::7]:
            try:
                z = np.load(f, allow_pickle=True)
                if len(z['poses']) / float(z['mocap_framerate']) >= least_s:
                    out.append(f)
                    n += 1
            except Exception:
                continue
            if n == per_set:
                break
    return out


def fake_suit(f, turn=-82.0, offset=(.02, .07, -.13), floor=-1.3, seed=0, shift=None, dirt=True, joint=BACK_JOINT):
    """-> suit fields, truth"""
    z = np.load(f, allow_pickle=True)
    every = max(1, int(round(float(z['mocap_framerate']) / 100)))
    fps = float(z['mocap_framerate']) / every
    p = z['poses'][::every][:int(90 * fps), :66].reshape(-1, 22, 3).astype(float)
    n = len(p)
    p[:, 10:12] = 0
    g = C._gender(z['gender'])
    J, sole = C.rest_body(g, z['betas'])
    local = [R.from_rotvec(p[:, j]) for j in range(22)]
    pelvis = z['trans'][::every][:n].astype(float) + J[0]
    G = C.world_rotations(local)
    P = C.joints_from_pelvis(G, J)
    q = np.zeros((n, 20, 4))
    for a, j in ACTIVE_TO_SMPL.items():
        r = C.Y_UP_TO_Z_UP.inv() * local[j] if j == 0 else _BIND_OFFSETS[j].inv() * local[j] if j in _BIND_OFFSETS \
            else local[j]
        q[:, a] = r.as_quat()[:, [3, 0, 1, 2]]
    o = np.array(offset) + J[0] - J[joint]
    back = R.from_euler('z', turn, degrees=True).inv()
    v = back.apply(pelvis + P[:, joint] + G[joint].apply(o))
    t = np.stack([v[:, 0], v[:, 2], -v[:, 1]], -1)
    t[:, 1] += floor
    if shift:
        t[int(shift[0] * fps):] += shift[1]
    rng = np.random.default_rng(seed)
    if dirt:
        t += rng.normal(0, .0015, t.shape)
        for k in rng.integers(50, n - 50, 6):
            t[k:k + 2] += rng.normal(0, .2, 3)
        for k in rng.integers(1, n, n // 100):
            t[k] = t[k - 1]
        t[n // 2:n // 2 + 20] = t[n // 2]
    ori = C.Y_UP_TO_Z_UP.inv() * back * G[joint]
    suit = dict(quats=q, trans=t.astype(np.float32), trans_raw=t, trans_ori=ori.as_quat()[:, [3, 0, 1, 2]],
                length=np.int64(787))
    h = (pelvis[:, 2, None] + P[:, C.FEET, 2] - sole).min(1)
    return suit, dict(local=local, pelvis=pelvis, J=J, fps=fps, betas=z['betas'], gender=g, floor=C.floor_height(h),
                      turn=turn)


def run(f, folder, **kw):
    settings = {k: kw.pop(k) for k in ('fix', 'shifts', 'turn_given', 'tracker_on', 'tracker_at') if k in kw}
    suit, true = fake_suit(f, **kw)
    src, out = os.path.join(folder, 'a.npz'), os.path.join(folder, 'b.npz')
    np.savez(src, **suit)
    if 'turn_given' in settings:
        settings['turn'] = settings.pop('turn_given')
    text, _ = C.convert(src, out, body=dict(betas=true['betas'], gender=true['gender']), fps=true['fps'], **settings)
    return dict(np.load(out)), true, text


def measure(got, true):
    rot = max(np.degrees((R.from_rotvec(got['poses'].reshape(-1, 52, 3)[:, j]).inv() * true['local'][j]).magnitude().max())
              for j in range(22))
    e = got['trans'] + true['J'][0] - (true['pelvis'] - [0, 0, true['floor']])
    err = float(got['_room_turn_deg']) - true['turn']
    e[:, :2] -= np.median(e[:, :2], 0)                                       # the room's origin is not recoverable
    return rot, err, np.degrees(0) + 100 * np.median(np.linalg.norm(e[:, :2], axis=1)), 100 * np.median(np.abs(e[:, 2]))


def one(f):
    with tempfile.TemporaryDirectory() as d:
        got, true, text = run(f, d)
        given, true2, _ = run(f, d, turn_given=true['turn'])
    travel = np.ptp(true['pelvis'][:, :2], axis=0).max()
    return (os.path.relpath(f, os.path.join(ROOT, 'AMASS')), len(true['pelvis']) / true['fps'], travel, *measure(got, true),
            measure(given, true2), [l.strip() for l in text.splitlines() if 'room turn' in l][0], 'off their hinge' in text)


def check_shift(f):
    with tempfile.TemporaryDirectory() as d:
        t0 = len(fake_suit(f)[1]['pelvis']) / fake_suit(f)[1]['fps'] * .4
        s = (t0, np.array([.02, -.09, .03]))
        broken = measure(*run(f, d, shift=s, turn_given=-82.0)[:2])
        mended = measure(*run(f, d, shift=s, turn_given=-82.0, shifts=[t0])[:2])
    return broken, mended


def check_thigh(f):
    """tracker strapped to the left thigh: placed right when told so, and noticed when not told"""
    at = (.18, -.28, -.03)
    with tempfile.TemporaryDirectory() as d:
        got, true, _ = run(f, d, joint=1, offset=at, turn_given=-82.0, tracker_on='left_thigh',
                           tracker_at=[100 * v for v in at])
        told = measure(got, true)
        got, true, text = run(f, d, joint=1, offset=at, turn_given=-82.0)
    return told, measure(got, true), 'the tracker turns with the left thigh' in text


def check_still(f):
    suit, true = fake_suit(f)
    suit['trans_raw'] = suit['trans_raw'][:1] + np.random.default_rng(0).normal(0, .0005, suit['trans_raw'].shape)
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, 'a.npz')
        np.savez(src, **suit)
        try:
            C.convert(src, None, body=dict(betas=true['betas'], gender=true['gender']), fps=true['fps'])
        except ValueError as e:
            return 'stayed in one place' in str(e)
    return False


def check_fixes(f):
    """a fault put in with the opposite sign and corrected gives the original back; the far segments never move"""
    suit, true = fake_suit(f, dirt=False)
    q = np.zeros((len(suit['quats']), 37, 4))
    q[..., 0] = 1
    q[:, C.ACTIVE_TO_SHADOW] = suit['quats']
    local = C.suit_to_smpl(q)
    G = C.world_rotations(local)
    worst = 0
    for args in (dict(segment='right_shin', bone=12), dict(segment='chest', z=9, frame='world'),
                 dict(segment='left_upper_arm', x=5, y=-3, z=8), dict(segment='pelvis', y=6)):
        there, _ = F.segment_offset(local, true['J'], 100.0, **args)
        H = C.world_rotations(there)
        j = F.SEGMENTS[args['segment']][0]
        size = np.degrees((G[j].inv() * H[j]).magnitude())
        want = np.linalg.norm([v for k, v in args.items() if k in 'x y z bone'.split()])
        assert np.allclose(size, want, atol=1e-6), (args, size[:3], want)
        for k in range(22):
            if k != j:
                worst = max(worst, np.degrees((G[k].inv() * H[k]).magnitude().max()))
        minus = {k: -v if isinstance(v, (int, float)) else v for k, v in args.items()}
        back, _ = F.segment_offset(there, true['J'], 100.0, **minus)
        worst = max(worst, max(np.degrees((back[k].inv() * local[k]).magnitude().max()) for k in range(22)))
    assert worst < 1e-4, worst
    turned, _ = F.elbow_turn(local, true['J'], 100.0, left=20, right=-15)
    a = [F.read_elbow_turn(x, true['J'], s)[0] for x in (local, turned) for s in ('left', 'right')]
    if np.isfinite(a).all():
        d = np.array([a[2] - a[0], a[3] - a[1]])
        assert np.allclose(np.abs(d), [20, 15], atol=3) and d[0] < 0 < d[1], d      # a turn is what the reading falls by
    return worst


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    fs = takes()
    if not fs:
        sys.exit('no AMASS takes found under %s' % ROOT)
    print('rotation error (deg, worst joint and frame) | turn error (deg) | position error, cm: level, height | the same with the turn given')
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(one, fs))
        fixed = list(ex.map(check_fixes, fs[:6]))
        shifts = list(ex.map(check_shift, fs[:6]))
        thigh = list(ex.map(check_thigh, fs[:6]))
        still = list(ex.map(check_still, fs[:2]))
    for r in rows:
        print('%-62s %3.0f s %4.1f m | %.4f | %+5.1f | %4.1f %4.1f | %4.1f %4.1f | knee flag %s | %s' % (
            r[0][-62:], r[1], r[2], r[3], r[4], r[5], r[6], r[7][2], r[7][3], 'YES' if r[9] else 'no', r[8]))
    print('one-frame shift of 9.7 cm: level / height error before and after closing it:')
    for b, m in shifts:
        print('   %.1f %.1f -> %.1f %.1f' % (b[2], b[3], m[2], m[3]))
    print('tracker on the left thigh: level / height error when told, when taken for the back, and noticed or not:')
    for t, w, seen in thigh:
        print('   %.1f %.1f | %.1f %.1f | %s' % (t[2], t[3], w[2], w[3], 'noticed' if seen else 'not noticed'))
    assert np.median([t[3] for t, _, _ in thigh]) < 1, 'tracker_at'
    assert all(still), 'a tracker that never moved was converted'
    assert max(r[3] for r in rows) < .001, 'joint rotations changed'
    assert np.median([abs(r[4]) for r in rows]) < 4, 'room turn'
    assert np.median([r[7][3] for r in rows]) < 3, 'height'
    print('ok; corrections reversible to %.1e deg' % max(fixed))
