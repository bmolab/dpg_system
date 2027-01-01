"""Where on the floor do both legs twist the same way? Same-way twist = shins and feet turned about vertical against the
thighs, left and right averaged. Anatomy mirrors left and right, so a lasting same-way twist is a heading error shared by
the low sensors: the field near the floor. Upright frames, each take's own mean removed.

    python leg_twist_map.py OUT.png SESSION_FOLDER [SESSION_FOLDER ...]      (sessions recorded in one room)

Prints how much of the twist in each session a map made from the OTHER sessions predicts, against chance (position slid in
time), and draws the pooled map in the back tracker's own floor coordinates (trans_raw x and z, metres)."""
import glob
import os
import sys

import numpy as np
from scipy.signal import lfilter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'smpl_utilities'))
import convert_shadow_takes as C                                                                      # noqa: E402

HZ, CELL, LAG_S = 10.0, .5, 3.0          # the suit follows the field within a few seconds; 3 s predicts best


def read(f):
    try:
        t = C.read_take(f)
        p = t['tracker']
        if p is None or len(p) < 2500 or (np.diff(p, axis=0) == 0).all(1).mean() > .9:
            return None
    except ValueError:
        return None
    local = C.suit_to_smpl(t['quats'])
    up = C.legs_upright(C.world_rotations(local))[::10]
    return (p[::10][:, [0, 2]], up, C.same_way_twist(local)[::10]) if up.sum() >= 300 else None


def columns(p, grid):
    b = np.exp(-((p[:, None] - grid[None]) ** 2).sum(-1) / (2 * CELL ** 2))
    b /= b.sum(1, keepdims=True) + 1e-9
    a = np.exp(-1 / (HZ * LAG_S))
    return lfilter([1 - a], [1, -a], b, axis=0, zi=a * b[:1])[0]


def parts(take, grid, shift=0):
    p, up, y = take
    x, y = columns(np.roll(p, shift, 0), grid)[up], y[up]
    return x - x.mean(0), y - y.mean()


def fit(takes, grid):
    z = [parts(t, grid) for t in takes]
    a, b = np.concatenate([q[0] for q in z]), np.concatenate([q[1] for q in z])
    return np.linalg.solve(a.T @ a + .02 * len(a) / a.shape[1] * np.eye(a.shape[1]), a.T @ b)


def predicted(takes, grid, w, rng=None):
    left = total = 0
    for t in takes:
        x, y = parts(t, grid, 0 if rng is None else int(rng.uniform(.2, .8) * len(t[0])))
        left, total = left + ((y - x @ w) ** 2).sum(), total + (y ** 2).sum()
    return 100 * (1 - left / total)


def main(out, folders):
    from concurrent.futures import ProcessPoolExecutor
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    files = [(os.path.basename(d.rstrip('/')), f) for d in folders for f in sorted(glob.glob(d + '/*.npz'))
             if 'temp_take' not in f]
    with ProcessPoolExecutor(6) as ex:
        got = list(ex.map(read, [f for _, f in files]))
    ses, seen = {}, set()
    for (s, _), t in zip(files, got):
        if t is not None and t[2][:400].round(3).tobytes() not in seen:
            seen.add(t[2][:400].round(3).tobytes())
            ses.setdefault(s, []).append(t)
    every = [t for v in ses.values() for t in v]
    at = np.concatenate([p[u] for p, u, _ in every])
    lo, hi = np.floor(np.percentile(at, 1, axis=0) / CELL) * CELL, np.percentile(at, 99, axis=0) + CELL
    grid = np.stack(np.meshgrid(*[np.arange(a, b, CELL) for a, b in zip(lo, hi)]), -1).reshape(-1, 2)
    if len(ses) > 1:
        for s in ses:
            w = fit([t for k in ses if k != s for t in ses[k]], grid)
            rng = np.random.default_rng(0)
            chance = np.percentile([predicted(ses[s], grid, w, rng) for _ in range(40)], 95)
            print('%-22s %2d takes: a map from the other sessions predicts %5.1f%% of the twist (chance %.1f)' % (
                s, len(ses[s]), predicted(ses[s], grid, w), chance))
    w = fit(every, grid)
    n = 80
    xs, zs = np.linspace(at[:, 0].min(), at[:, 0].max(), n), np.linspace(at[:, 1].min(), at[:, 1].max(), n)
    q = np.stack(np.meshgrid(xs, zs), -1).reshape(-1, 2)
    b = np.exp(-((q[:, None] - grid[None]) ** 2).sum(-1) / (2 * CELL ** 2))
    m = (b / (b.sum(1, keepdims=True) + 1e-9)) @ w
    m -= np.median(columns(at, grid) @ w)
    time = np.array([(np.linalg.norm(at - k, axis=1) < .25).sum() for k in q]) / HZ
    m[time < 5] = np.nan
    top = np.nanmax(np.abs(m))
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    im = ax.imshow(m.reshape(n, n), extent=(xs[0], xs[-1], zs[0], zs[-1]), origin='lower', cmap='RdBu_r', vmin=-top,
                   vmax=top, aspect='equal')
    ax.contour(xs, zs, time.reshape(n, n), levels=[60], colors='k', linewidths=.8)
    ax.set(xlabel='tracker x (m)', ylabel='tracker z (m)',
           title='Same-way twist of shins and feet against the thighs, by floor position\n'
                 'blank: under 5 s of standing there; black line: over 60 s')
    fig.colorbar(im, label='degrees from the usual (+ turns left, seen from above)')
    fig.savefig(out, dpi=110, bbox_inches='tight')


if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
