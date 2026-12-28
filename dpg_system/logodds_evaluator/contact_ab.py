#!/usr/bin/env python3
"""
A/B two floor-contact methods on a take and list where they differ.

    python contact_ab.py take.npz [--start 0] [--count 6000] [--no-body]
                         [--a logodds_valved] [--b support_balance] [--top 5]

Each method streams the take through its own SMPLProcessor with the smpl_torque
node's defaults. Frame numbers printed are frames of the file.

The reference ("needed") is the support implied by the vertical acceleration
of the centre of mass, fitted with hindsight over 120 ms. It uses the same root
position as the pipeline, so a sharp root error can fool it too.

LOST      supported body carrying under half its weight, by one method only
FLIGHT    load kept while the body is falling freely for 80 ms or more
MOVING    load on joints travelling faster than under the other method
BALANCE   centre of pressure further from the balance point
FLICKER   frame-to-frame change of leg torque
"""
import argparse
import contextlib
import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import label, uniform_filter1d
from scipy.signal import savgol_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import muscle_activation_tester as T

MASS = 75.0
SIDES = {'Lfoot': [7, 10, 24, 28], 'Rfoot': [8, 11, 25, 29],
         'hands': [20, 21, 22, 23, 26, 27]}


def run(job):
    path, method, start, count, body = job
    poses, trans, fps, betas, gender = T.load_data(path)
    end = len(poses) if count is None else min(len(poses), start + count)
    out = {k: [] for k in ('pos', 'com', 'floor', 'load', 'torque')}
    with contextlib.redirect_stdout(io.StringIO()):
        proc = T.make_processor(fps, betas, gender)
        opts = T.make_options(
            fps, contact_method=method, enable_body_contacts=body,
            smooth_input_window=0, smooth_trans_window_ms=50.0,
            acc_smooth_window=0, logodds_weight_kinematic=0.5,
            logodds_fe_relief_enable=False)
        for f in range(start, end):
            res = proc.process_frame(T.reshape_pose(poses[f]), trans[f:f + 1], opts)
            out['pos'].append(proc.last_world_pos[-1].copy())
            out['com'].append(np.array(proc.prob_prev_com))
            out['floor'].append(proc._inferred_floor_height)
            out['load'].append(proc.contact_mass[0] / MASS)
            out['torque'].append(res['torques_vec'][0][:22])
    out = {k: np.array(v, dtype=float) for k, v in out.items()}
    out['fps'] = fps
    return out


def runs_of(mask, shortest):
    lab, n = label(mask)
    idx = [np.where(lab == i)[0] for i in range(1, n + 1)]
    return [i for i in idx if len(i) >= shortest]


def reference(d):
    fps = d['fps']
    win = max(5, int(round(.12 * fps)) | 1)
    acc = savgol_filter(d['com'], win, 2, deriv=2, delta=1 / fps, axis=0)
    needed = np.clip(1 + acc[:, 1] / 9.81, 0, 4)
    flight = np.zeros(len(needed), bool)
    for r in runs_of(needed < .3, .08 * fps):
        flight[r] = True
    warm = np.arange(len(needed)) > .5 * fps
    height = d['com'][:, 1] - d['floor']
    balance = d['com'][:, [0, 2]] - (
        height / np.maximum(9.81 + acc[:, 1], 4))[:, None] * acc[:, [0, 2]]
    return needed, flight & warm, (needed > .7) & warm, balance


def measure(d, balance):
    load, fps = d['load'], d['fps']
    total = load.sum(1)
    safe = np.maximum(total, 1e-6)
    cop = (load[:, :, None] * d['pos'][:, :, [0, 2]]).sum(1) / safe[:, None]
    speed = np.linalg.norm(np.gradient(d['pos'][:, :, [0, 2]], 1 / fps, axis=0), axis=2)
    legs = np.linalg.norm(d['torque'][:, [1, 2, 4, 5, 7, 8]], axis=2)
    return dict(total=total,
                balance=100 * np.linalg.norm(cop - balance, axis=1),
                moving=(load * speed).sum(1) / safe,
                flicker=np.r_[0, np.abs(np.diff(legs, axis=0)).mean(1)])


def who(load, r):
    m = load[r].mean(0)
    s = {k: m[v].sum() for k, v in SIDES.items()}
    s['body'] = m.sum() - sum(s.values())
    return ' '.join(f'{k} {v:.2f}' for k, v in s.items() if v > .05) or 'nothing'


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('file')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--count', type=int)
    ap.add_argument('--a', default='logodds_valved')
    ap.add_argument('--b', default='support_balance')
    ap.add_argument('--no-body', action='store_true')
    ap.add_argument('--top', type=int, default=5)
    o = ap.parse_args()
    jobs = [(o.file, m, o.start, o.count, not o.no_body) for m in (o.a, o.b)]
    with ProcessPoolExecutor(2) as ex:
        A, B = ex.map(run, jobs)
    needed, flight, held, balance = reference(A)
    a, b = measure(A, balance), measure(B, balance)
    fps = A['fps']

    print(f'\n{os.path.basename(o.file)}  {fps:g} fps  A={o.a}  B={o.b}')
    both = held & (a['total'] > .1) & (b['total'] > .1)
    for name, x in (('A', a), ('B', b)):
        lost = 100 * (held & (x['total'] < .5)).sum() / max(1, held.sum())
        fl = f"{x['total'][flight].mean():.2f}" if flight.any() else '-'
        print(f"  {name}: support lost {lost:4.1f}% | load in flight {fl} | "
              f"balance error {np.median(x['balance'][both]):.1f} cm | "
              f"loaded-joint speed {x['moving'][both].mean():.2f} m/s | "
              f"leg flicker {x['flicker'][held].mean():.1f} Nm")

    def show(title, regions, score, text):
        regions = sorted(regions, key=lambda r: -score(r))[:o.top]
        print(f'\n{title}' + ('' if regions else ': none'))
        for r in regions:
            print(f'  {r[0] + o.start}-{r[-1] + o.start}: {text(r)}\n'
                  f"      A {who(A['load'], r)}  |  B {who(B['load'], r)}")

    def totals(r):
        return (f"needed {needed[r].mean():.2f}, A {a['total'][r].mean():.2f}, "
                f"B {b['total'][r].mean():.2f}")

    brief = max(3, .06 * fps)
    for n1, x, n2, y in (('B', a, 'A', b), ('A', b, 'B', a)):
        show(f'LOST by {n2}, kept by {n1}',
             [r for r in runs_of(held & (x['total'] < .5), brief)
              if y['total'][r].mean() > .7], len, totals)
    show('FLIGHT: B keeps more load than A',
         [r for r in runs_of(flight, 1)
          if (b['total'] - a['total'])[r].mean() > .15],
         lambda r: (b['total'] - a['total'])[r].sum(), totals)

    width = max(3, int(.25 * fps))
    for title, key, unit, least in (('MOVING', 'moving', 'm/s', .5),
                                    ('BALANCE', 'balance', 'cm', 8),
                                    ('FLICKER', 'flicker', 'Nm/frame', 8)):
        diff = uniform_filter1d(np.where(both, b[key] - a[key], 0), width)
        for better, sign in (('B worse', 1), ('B better', -1)):
            show(f'{title}: {better}', runs_of(sign * diff > least, brief),
                 lambda r: (sign * diff[r]).max() * len(r) ** .5,
                 lambda r: f"A {a[key][r].mean():.1f}, B {b[key][r].mean():.1f} {unit}")


if __name__ == '__main__':
    main()
