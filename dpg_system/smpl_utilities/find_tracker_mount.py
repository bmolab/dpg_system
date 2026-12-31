#!/usr/bin/env python3
"""Where was the tracker strapped in this session? For convert_shadow_takes.py recipes; writes nothing.

    python find_tracker_mount.py SESSION_FOLDER [--skip NAME_PART ...] [--on left_thigh]

1. The segment: the tracker keeps a steady attitude on the segment it is strapped to, and on no other.
2. The place on it: some part of the body rests on the floor nearly all the time, feet, hands, elbows or belly.
   The height of the lowest point of the body depends linearly on where the tracker sits, so the place is the one
   that keeps that height steady through all takes together. Each take has its own floor height.
The height above the pelvis is only known if the performer goes upside down or level: a performer who stays upright
gives a loose answer, and does not need a better one. Fingers are left out, they have no sensors.
"""
import argparse
import glob
import os
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_shadow_takes as C                                                      # noqa: E402

STEP = 25                               # frames between the poses used


def load(path, body, fix=()):
    take = C.read_take(path)
    if take['tracker'] is None:
        return None
    fps = float(take.get('fps', 100.0))
    clean, _, gaps, _ = C.clean_tracker(take['tracker'], fps, 8.0)
    ok = np.ones(len(clean), bool)
    for a, b in gaps:
        ok[max(0, a - int(fps / 2)):b + int(fps / 2)] = False
    s = np.arange(0, len(clean), STEP)
    s = s[ok[s]]
    betas = body.get('betas', take.get('betas'))
    gender = body.get('gender', take.get('gender', 'neutral'))
    J, _ = C.rest_body(gender, betas)
    local = C.suit_to_smpl(take['quats'][s])
    for name, args in map(C.fixes.parse, fix):
        local, _ = C.fixes.ON_SMPL[name](local, J, fps / STEP, **args)
    G = C.world_rotations(local)
    return dict(name=take['name'], z=C.z_up(clean)[s][:, 2], G=G, P=C.joints_from_pelvis(G, J), J=J,
                low=C.lowest_point(local, gender, betas), ori=None if take['ori'] is None else take['ori'][s],
                tilt=G[0].apply([0, 1.0, 0])[:, 2], fps=fps, room='new' if take['live'] is not None else 'old')


def fit(ts, seg):
    """-> place on the body (m from the pelvis joint: left, up, forward), floors, misses of each take"""
    j = C.SEGMENTS[seg][0]
    A = np.concatenate([t['G'][j].as_matrix()[:, 2] for t in ts])
    y = np.concatenate([t['z'] + t['low'] - t['P'][:, j, 2] for t in ts])
    k = np.concatenate([np.full(len(t['z']), i) for i, t in enumerate(ts)])
    miss = lambda x: y - A @ x[:3] - x[3:][k]
    x = least_squares(miss, np.r_[0, 0, 0, [np.median(y[k == i]) for i in range(len(ts))]], loss='cauchy', f_scale=.03).x
    e = miss(x)
    return x[:3] + ts[0]['J'][j] - ts[0]['J'][0], x[3:], [e[k == i] for i in range(len(ts))]


def by_tilt(e, tilt):
    return ' '.join('%s %+.0f' % (n, 100 * np.median(e[m])) if m.sum() >= 5 else '%s .' % n for n, m in (
        ('upright', tilt > .7), ('level', np.abs(tilt) < .5), ('upside down', tilt < -.7)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('folder')
    p.add_argument('--skip', nargs='*', default=[], help='leave out takes whose name contains this')
    p.add_argument('--on', nargs='*', default=['pelvis', 'lower_spine', 'middle_spine', 'chest', 'left_thigh', 'right_thigh'],
                   choices=sorted(C.SEGMENTS))
    p.add_argument('--fix', action='append', default=[], help='as in convert_shadow_takes.py, SMPL corrections only')
    a = p.parse_args()
    betas = glob.glob(os.path.join(glob.escape(a.folder), '*betas*.npy'))
    body = C.load_betas(betas[0]) if len(betas) == 1 else {}
    ts = [load(f, body, a.fix) for f in sorted(glob.glob(os.path.join(glob.escape(a.folder), '*.npz')))
          if not any(s in os.path.basename(f) for s in a.skip)]
    ts = [t for t in ts if t is not None]
    tilt = np.concatenate([t['tilt'] for t in ts])
    print('1. how far the tracker strays from its usual attitude on each segment (deg, median)')
    for t in ts:
        near = {} if t['ori'] is None else C.follows(t['ori'], t['G'], np.radians(C.ROOMS[t['room']][0]), t['fps'] / STEP)
        print('  %-40s %s' % (t['name'][:40], ', '.join('%s %.0f' % kv for kv in near.items())))
    print('2. one place for all takes, cm from the pelvis joint (left, up, forward), and how far the body misses the floor')
    for seg in a.on:
        at, floors, e = fit(ts, seg)
        every = np.concatenate(e)
        print('  %-13s [%.0f, %.0f, %.0f]  miss %.1f cm median, %.1f at 80%%; %s' % (
            seg, *(100 * at), 100 * np.median(abs(every)), 100 * np.percentile(abs(every), 80), by_tilt(every, tilt)))
        if len(a.on) == 1:
            for t, f, m in zip(ts, floors, e):
                own, _, _ = fit([t], seg)
                print('     %-40s floor %.2f m, miss %.1f; %s; alone [%.0f, %.0f, %.0f]' % (
                    t['name'][:40], f, 100 * np.median(abs(m)), by_tilt(m, t['tilt']), *(100 * own)))


if __name__ == '__main__':
    main()
