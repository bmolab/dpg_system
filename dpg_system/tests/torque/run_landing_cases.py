"""The difficult moments behind smpl_torque_landing, as one set to run against every change.

    python tests/torque/run_landing_cases.py                     all cases
    python tests/torque/run_landing_cases.py S19 S24             those whose name holds one of these
    python tests/torque/run_landing_cases.py --set sliding=False with a part of the node switched off
    python tests/torque/run_landing_cases.py --taps              Subject 19's taps against their sound as well
    python tests/torque/run_landing_cases.py --save              take today's numbers as the ones to compare with

Each case in landing_cases.json is a stretch of a real take with what has to be true there, and why: seen by David, or
impossible for a body.  A case marked "open" is known not to be right yet.  Apart from that, every number is compared with
the saved one, so that a change shows also where it breaks nothing.
The takes are not in the repository.  They are looked for in $SHADOW_TAKES; cases whose take is missing are skipped.
"""
import argparse
import contextlib
import glob
import io
import json
import multiprocessing
import os
import sys
import time

for name in ('OMP_NUM_THREADS', 'NUMBA_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '1')
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE = os.path.dirname(os.path.dirname(HERE))
CASES, TAPS = os.path.join(HERE, 'landing_cases.json'), os.path.join(HERE, 'landing_taps.json')
LABELS = os.path.join(PACKAGE, 'logodds_evaluator', 'contact_labels', 'contact_labels.json')
TAKES = os.environ.get('SHADOW_TAKES', '/Users/drokeby/Projects/BMO_Lab/GRANTS/NFRF_2023/Anonomized_shadow')
G, MASS = 9.81, 75.0
LEFT, RIGHT = [7, 10, 24, 28], [8, 11, 25, 29]
PARTS = dict(left=LEFT, right=RIGHT, feet=LEFT + RIGHT, hands=[20, 21, 22, 23, 26, 27], hand=[20, 22, 26], seat=[0, 1, 2], trunk=[9, 16, 17],
             head=[15], knees=[4, 5], elbows=[18, 19])


def find(take):
    return next(iter(sorted(glob.glob(os.path.join(TAKES, take), recursive=True))), None)


def node():
    """The module of the node, or the changed copy of it named by --code"""
    if not os.environ.get('LANDING_CODE'):
        from dpg_system import smpl_torque_landing
        return smpl_torque_landing
    import types
    module = sys.modules['landing_copy'] = types.ModuleType('landing_copy')
    module.__file__ = os.path.join(PACKAGE, 'smpl_torque_landing.py')
    with open(os.environ['LANDING_CODE']) as f:                      # never cached: a copy would spoil the cache of the real one
        exec(compile(f.read().replace('cache=True', 'cache=False'), 'landing_copy', 'exec'), module.__dict__)
    return module


def record(path, start, stop, place='belt', settings=None, options=None):
    """What the node decides for the frames start..stop of a take, as arrays; loads in body weights."""
    sys.path.insert(0, os.path.dirname(PACKAGE))
    from dpg_system.smpl_processor import SMPLProcessingOptions
    landing = node()
    take = np.load(path, allow_pickle=True)
    poses, trans, fps = take['poses'], take['trans'], float(take.get('mocap_framerate', 100.0))
    settings = dict(settings or {})
    for name in [k for k in settings if k.isupper()]:                # a constant of the module
        assert hasattr(landing, name), name
        assert landing.__name__ == 'landing_copy' or not any(name in f.py_func.__code__.co_names for f in vars(landing).values()
                                                             if hasattr(f, 'py_func')), f'{name} is compiled in: use --code'
        setattr(landing, name, settings.pop(name))
    assert all(hasattr(landing.LandingSMPLProcessor, k) for k in settings), settings
    kind = type('Landing', (landing.LandingSMPLProcessor,), settings)
    out = {k: [] for k in 'frame load stories points com lift torque'.split()}
    with contextlib.redirect_stdout(io.StringIO()):
        body = kind(framerate=fps, betas=take['betas'], gender=str(take['gender']), total_mass_kg=MASS, exact_mass=True,
                    model_path=PACKAGE)
        opts = SMPLProcessingOptions(**{**dict(
            input_type='axis_angle', input_up_axis='Y', axis_permutation='x,z,-y', quat_format='wxyz', dt=1.0 / fps,
            contact_method='shared_body', tracker_place=place, enable_body_contacts=True, world_frame_dynamics=True,
            com_pos_min_cutoff=999.0, com_pos_beta=1.0, com_vel_min_cutoff=20.0, com_vel_beta=0.1, com_acc_min_cutoff=5.0,
            com_acc_beta=0.8, smooth_trans_window_ms=50.0), **(options or {})})
        for i in range(max(start, 0), min(stop, len(poses))):
            result = body.process_frame(poses[i, :72].reshape(1, 24, 3), trans[i:i + 1].copy(), opts)
            model = body._shared_body
            points = model.fixed.H[-1]
            out['frame'].append(i)
            out['load'].append(np.ravel(body.contact_mass)[:30] / MASS)
            out['stories'].append(np.array(model.stories))
            out['points'].append(points.copy())
            out['com'].append(model.fixed.com.copy())
            out['lift'].append(points[0, 1] - model.raw.H[-1][0, 1])
            out['torque'].append(np.linalg.norm(np.array(result['torques_vec'])[0, :22], axis=1))
    return {**{k: np.array(v) for k, v in out.items()}, 'fps': fps}


def needed(r, seconds=.21):
    """Body weights that the movement asks for, with hindsight: 1 + upward acceleration of the centre of mass / g"""
    from scipy.signal import savgol_filter
    n = max(int(round(seconds * r['fps'])) // 2 * 2 + 1, 5)
    return 1 + savgol_filter(r['com'][:, 1], n, 2, deriv=2, delta=1 / r['fps']) / G


def astray(r, seconds=.35):
    """m, level distance from where the load is to the balance point of the movement, with hindsight"""
    from scipy.signal import savgol_filter
    n = max(int(round(seconds * r['fps'])) // 2 * 2 + 1, 5)
    acc = savgol_filter(r['com'], n, 2, deriv=2, delta=1 / r['fps'], axis=0)
    high = r['com'][:, 1] - r['points'][:, list(range(24)) + [28, 29], 1].min(1)
    balance = r['com'] - (high / np.maximum(G + acc[:, 1], 3))[:, None] * acc
    load = np.einsum('tj,tjc->tc', r['load'], r['points']) / np.maximum(r['load'].sum(1), 1e-3)[:, None]
    return np.linalg.norm((load - balance)[:, [0, 2]], axis=1)


def measure(name, r, w):
    """One number for the frames w (a mask) of a recording"""
    load = r['load'][w]
    total = load.sum(1)
    part, _, how = name.partition(' ')
    if part == 'load':
        return {'': np.mean, 'top': np.max, 'least': np.min}[how](total)
    if part == 'miss':                                               # average distance from what the movement asks for
        return np.abs(total - needed(r)[w]).mean()
    if part == 'astray':                                             # average, where something is held
        return astray(r)[w][total > .5].mean()
    if part == 'moves':                                              # body weights per second that change from part to part
        parts = np.stack([load[:, k].sum(1) for k in (LEFT, RIGHT, [20, 22, 26], [21, 23, 27], [0, 1, 2, 4, 5, 9, 15, 16, 17, 18, 19])])
        return np.abs(np.diff(parts, axis=1)).sum(0).mean() * r['fps']
    if part == 'over':                                               # the average given over what is needed
        return total.mean() - needed(r)[w].mean()
    if part == 'torque':                                             # N m at 75 kg, the joint that has most
        return {'top': np.max, 'middle': np.median}[how](r['torque'][w].max(1))
    if part == 'ankle':
        return np.median(r['torque'][w][:, [7, 8]].max(1))
    if part == 'lift':                                               # m, how far the body was moved up, at the most
        return np.abs(r['lift'][w]).max()
    if part == 'raised':                                             # share on a foot 2.5-8 cm higher than the other
        low = r['points'][w][:, [10, 28, 11, 29], 1].reshape(-1, 2, 2).min(2)
        higher = low - low[:, ::-1]
        feet = np.stack([load[:, LEFT].sum(1), load[:, RIGHT].sum(1)], 1)
        up = (higher > .025) & (higher < .08) & (feet.sum(1, keepdims=True) > .3)
        return (feet / np.maximum(feet.sum(1, keepdims=True), 1e-9))[up].mean()
    if part == 'heel':                                               # share of a foot's load on a heel 3-8 cm above the ball
        up, share = [], []
        for ball, heel in ((10, 28), (11, 29)):
            gap = r['points'][w][:, heel, 1] - r['points'][w][:, ball, 1]
            both = load[:, [ball, ball + 14, heel]].sum(1)
            up.append((gap > .03) & (gap < .08) & (both > .2))
            share.append(load[:, heel] / np.maximum(both, 1e-9))
        return np.concatenate(share)[np.concatenate(up)].mean()
    here = load[:, PARTS[part]].sum(1)
    if how == 'share':                                               # of the weight on both feet
        return here.sum() / max(load[:, PARTS['feet']].sum(), 1e-9)
    if how == 'part':                                                # of all weight
        return here.sum() / max(total.sum(), 1e-9)
    return {'': np.mean, 'top': np.max}[how](here)


def run(job):
    case, settings = job
    path = find(case['take'])
    if path is None:
        return case['name'], None
    first, last = case['frames']
    r = record(path, case.get('start', max(first - 800, 0)), last + 15, case.get('place', 'belt'), settings, case.get('options'))
    if 'marks' in case:
        return case['name'], marks(case['marks'], r)
    w = (r['frame'] >= first) & (r['frame'] <= last)
    return case['name'], {k: float(measure(k, r, w)) for k in case['expect']}


def marks(key, r):
    """Share of the weight on the marked foot while the other is marked carrying, by what the foot is marked as"""
    label = json.load(open(LABELS))['labels'][key]
    strips = label['L']['strip'], label['R']['strip']
    middle, half = int(float(label.get('frame') or key.split('@')[1].split('#')[0])), len(strips[0]) // 2
    at, out = {int(f): i for i, f in enumerate(r['frame'])}, {c: [] for c in 'tdlc'}
    for i in range(len(strips[0])):
        k = at.get(middle - half + i)
        if k is None or r['load'][k].sum() < .1:
            continue
        feet = r['load'][k][LEFT].sum(), r['load'][k][RIGHT].sum()
        for foot in (0, 1):
            if strips[1 - foot][i] == 'c' and strips[foot][i] in out:
                out[strips[foot][i]].append(feet[foot] / max(sum(feet), 1e-9))
    return out


def taps(job):
    """Strikes of one take heard in the sound: how many came with new weight on the foot, had weight already, were missed"""
    tap, settings = job
    path = find(tap['take'])
    if path is None:
        return None
    r = record(path, tap['start'], tap['stop'], 'belt', settings)
    feet = np.stack([r['load'][:, LEFT].sum(1), r['load'][:, RIGHT].sum(1)], 1) > .08
    count = np.zeros(3, int)
    for frame, foot in tap['strikes']:
        i = int(round(frame)) - tap['start']
        on = feet[:, foot]
        begins = [k for k in range(max(i - 8, 2), i + 9) if on[k] and not on[k - 2:k].any() and abs(k + tap['start'] - frame) <= 6]
        count[0 if begins else 1 if on[i - 1:i + 2].any() else 2] += 1
    return count


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('names', nargs='*')
    a.add_argument('--set', action='append', default=[], metavar='SWITCH=VALUE')
    a.add_argument('--code', metavar='FILE', help='run a changed copy of smpl_torque_landing.py')
    a.add_argument('--taps', action='store_true')
    a.add_argument('--save', action='store_true')
    a.add_argument('--out', help='write the numbers to this file')
    a.add_argument('--workers', type=int, default=8)
    a = a.parse_args()
    if a.code:
        os.environ['LANDING_CODE'] = os.path.abspath(a.code)
    settings = {k: json.loads(v.lower()) for k, v in (s.split('=') for s in a.set)}
    book, began = json.load(open(CASES)), time.time()
    cases = [c for c in book['cases'] if not a.names or any(n in c['name'] for n in a.names)]
    with multiprocessing.get_context('spawn').Pool(a.workers) as pool:
        order = sorted(cases, key=lambda c: c.get('start', max(c['frames'][0] - 800, 0)) - c['frames'][1])
        found = dict(pool.imap_unordered(run, [(c, settings) for c in order]))
        heard = pool.map(taps, [(t, settings) for t in json.load(open(TAPS))['takes']], chunksize=1) if a.taps else []
    wrong = moved = missing = 0
    got, pooled = {}, {c: [] for c in 'tdlc'}
    for case in cases:
        now = found[case['name']]
        if now is None:
            missing += 1
            continue
        if 'marks' in case:
            for c in pooled:
                pooled[c] += now[c]
            continue
        got[case['name']] = now
        lines = []
        for what, (least, most) in case['expect'].items():
            x, was = now[what], case.get('was', {}).get(what)
            good = (least is None or x >= least) and (most is None or x <= most)
            shift = was is not None and abs(x - was) > max(.02, .03 * abs(was))
            wrong += not good and not case.get('open')
            moved += shift
            state = 'ok' if good else 'OPEN' if case.get('open') else 'WRONG'
            lines.append('    %-5s %-13s %8.2f   should be %s%s' % (state, what, x, limits(least, most),
                                                                    '   was %.2f' % was if shift else ''))
        print('%s  (%s)\n%s' % (case['name'], case['why'], '\n'.join(lines)))
    if any(pooled.values()):
        now = {n: 100 * float(np.mean(pooled[c])) for c, n in zip('tdlc', ('touching', 'landing', 'lifting', 'carrying'))}
        got['marks'] = now
        was = book.get('marks_were', {})
        print("David's contact marks: share of the weight on a foot while the other carries, %")
        for k, x in now.items():
            shift = k in was and abs(x - was[k]) > 1
            moved += shift
            print('          %-13s %8.1f%s' % (k, x, '   was %.1f' % was[k] if shift else ''))
    heard = [h for h in heard if h is not None]
    if heard:
        n = np.sum(heard, 0)
        got['taps'] = [int(x) for x in n]
        print('Taps heard: %d.  New weight within 60 ms %.1f%%, had weight already %.1f%%, missed %.1f%%%s' % (
            n.sum(), *(100 * n / n.sum()), '   (missed before: %.1f%%)' % book['taps_missed_was'] if 'taps_missed_was' in book else ''))
        wrong += int(100 * n[2] / n.sum() > 12)
    print('\n%d cases, %d takes missing, %d numbers wrong, %d moved, %.0f s' % (len(cases), missing, wrong, moved, time.time() - began))
    if a.out:
        json.dump(got, open(a.out, 'w'))
    if a.save and not settings and not a.code:
        for case in book['cases']:
            if case['name'] in got:
                case['was'] = {k: round(x, 4) for k, x in got[case['name']].items()}
        if 'marks' in got and not a.names:
            book['marks_were'] = {k: round(x, 2) for k, x in got['marks'].items()}
        if heard:
            book['taps_missed_was'] = round(100 * got['taps'][2] / sum(got['taps']), 2)
        write(book)
    return wrong


def limits(least, most):
    if least is None and most is None:
        return 'as before'
    return 'over %g' % least if most is None else 'under %g' % most if least is None else '%g to %g' % (least, most)


def write(book):
    with open(CASES, 'w') as f:
        head = {k: v for k, v in book.items() if k != 'cases'}
        f.write(json.dumps(head, indent=1)[:-2] + ',\n "cases": [\n')
        f.write(',\n'.join('  ' + json.dumps(c, ensure_ascii=False) for c in book['cases']) + '\n ]\n}\n')


if __name__ == '__main__':
    sys.exit(int(main() > 0))
