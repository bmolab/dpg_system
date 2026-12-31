#!/usr/bin/env python3
"""The standard conversion of recorded Shadow suit takes to SMPL takes (AMASS layout, z up).

    python convert_shadow_takes.py SESSION_FOLDER [--betas betas.npy] [--out FOLDER]
    python convert_shadow_takes.py take_a.npz take_b.npz --betas betas.npy --fix "elbow_turn left=auto right=auto"

INPUT  .npz with
    quats       (T,20,4) active joints (or (T,37,4) all Shadow joints), local, w first, y up
    trans       (T,3)    back tracker, metres, y up (already turned towards the suit's world by the live patch
                         when trans_raw is there too)
    trans_raw   (T,3)    back tracker as measured; used in preference to trans
    trans_ori / tracker_ori  (T,4) back tracker orientation, w first, in the tracker's own world
    positions   (T,37,3) older files: Shadow's own root, used as it is
    betas, gender, mocap_framerate, total_mass   used if present and not given on the command line

BASIC STEPS, always done
    1. joints: suit rotations to SMPL joints, with the measured T-pose differences (shadow_to_smpl_aligned.py)
    2. tracker cleaning: repeated samples and spikes are bridged, then a zero-phase low-pass (--lowpass, 8 Hz)
    3. room turn: the tracker's world is turned about vertical into the suit's. The turn is the one that lets
       planted feet stay still, blended with what is usual for the room according to how sure each is
    4. tracker to pelvis: the tracker sits behind and above the pelvis joint; that offset turns with the body
    5. floor: the take's usual lowest sole height becomes z = 0
The joint rotations are never altered by steps 2 to 5.

NOT corrected, but listed in the report and in the file: tracker gaps, lasting tracker jumps, the tracker moving on
the back, knees far off their hinge (the shin twisted against the thigh, or bent sideways: a loose
sensor), both legs twisting the same way (magnetic interference near the floor). Leave those stretches out. Also
whether the tracker turns with the segment it is said to be on, and how far the lowest point of the body is from the
floor when the trunk is upright, level and upside down: a wrong tracker position shows there.

OPTIONAL suit corrections: --fix (repeatable) or a --recipe; see shadow_take_corrections.py. A recipe is JSON:
    {"all":   {"fix": ["elbow_turn left=auto right=auto"]},
     "takes": {"take_name": {"fix": ["segment_offset segment=right_shin bone=12"], "turn": -88, "floor": -1.30}}}
"all" applies to every take; a take's own fixes come after it. Settings: turn, room, floor, lowpass, fps,
"tracker_on": the segment the tracker is strapped to (default lower_spine; names in shadow_take_corrections.py),
"tracker_at": [left, up, forward], where it sits, cm from the pelvis joint in the rest pose, instead of fitting it in
each take (find_tracker_mount.py measures both for a session; needed when the performer goes upside down),
"floor": "body": the floor is where the body usually rests, whichever part that is, not only the feet; and
"shifts": [45.24], times (s) of one-frame shifts of the tracker's reference to close. Only for a clean step between two
frames, usually seen as both feet rising or sinking at once: the shorter side is moved onto the longer one.

OUTPUT  FOLDER/<take>_smpl.npz (default folder: smpl/ beside the takes) with poses (T,156), trans, betas, gender,
mocap_framerate, dmpls, total_mass if known, and '_' fields recording what was done. The originals are only read.
FOLDER/conversion_report.txt has one block per take.
"""
import argparse
import glob
import json
import os
import pickle
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import butter, filtfilt, savgol_filter
from scipy.spatial.transform import Rotation as R

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import shadow_take_corrections as fixes                                              # noqa: E402
from shadow_take_corrections import PARENT, SEGMENTS, unit, world_rotations          # noqa: E402
from shadow_to_smpl_aligned import ACTIVE_TO_SHADOW, SHADOW_TO_SMPL, _BIND_OFFSETS    # noqa: E402
from smplh_models import smplh_gender_tag, smplh_path                                # noqa: E402

Y_UP_TO_Z_UP = R.from_euler('X', 90, degrees=True)
FEET = [7, 8, 10, 11]                   # ankles, balls of the feet. Never the toe tips: the suit has no toe bend
ON_BACK = 'lower_spine'                 # the back tracker moves with the lowest spine segment

# Usual turn from tracker world to suit world, degrees about vertical, and its spread from take to take.
# Medians of the planted-foot fits over the sessions recorded in each room (December 2026).
ROOMS = {'new': (-89.0, 5.0),           # from 2026-07-06: Subjects 9 retakes, 19, 20, 21, 22
         'old': (-63.0, 5.0)}           # before: Subjects 11 to 18

# Where a tracker on the lower back can be at rest, from the pelvis joint: left, up, forward (m).
# Unbounded, the fit finds an offset as long as the leg, which ties the foot to the tracker.
BACK = np.array([[-.08, .08], [0.0, .25], [-.25, -.05]])

GAP_S = 0.05                            # a bridged tracker gap at least this long is listed


# ---- reading ----------------------------------------------------------------------------------------------

def load_betas(path):
    """betas.npy as an array, or as the dict the beta editor and video_to_betas save -> dict"""
    b = np.load(path, allow_pickle=True)
    if b.dtype == object and b.ndim == 0:
        b = b.item()
    if not isinstance(b, dict):
        return {'betas': np.asarray(b, float).ravel()}
    key = next((k for k in ('betas', 'mean', 'robust_mean') if k in b), None)
    if key is None:
        raise ValueError('%s has no betas in it' % path)
    out = {'betas': np.asarray(b[key], float).ravel()}
    if 'gender' in b:
        out['gender'] = _gender(b['gender'])
    if 'total_mass' in b:
        out['total_mass'] = float(b['total_mass'])
    return out


def _gender(g):
    g = np.asarray(g).ravel()[0]
    g = (g.decode() if isinstance(g, bytes) else str(g)).strip().strip("'\"").lower()
    return g if g in ('male', 'female') else 'neutral'


def read_take(path):
    """The one place that knows the recorded layout -> dict with quats (T,37,4), root source, metadata."""
    with np.load(path, allow_pickle=True) as z:
        have = set(z.files)
        if 'quats' not in have:
            raise ValueError('no quats: not a recorded suit take')
        q = z['quats'].astype(float)
        if q.ndim != 3 or q.shape[1] not in (20, 37) or q.shape[2] != 4:
            raise ValueError('quats are %s, expected (T,20,4) or (T,37,4)' % (q.shape,))
        n = len(q)
        if q.shape[1] == 20:
            full = np.zeros((n, 37, 4))
            full[..., 0] = 1
            full[:, ACTIVE_TO_SHADOW] = q
            q = full
        take = dict(quats=q, name=os.path.splitext(os.path.basename(path))[0], tracker=None, ori=None, root=None,
                    positions=None, live=None, layout='%d joints' % z['quats'].shape[1])
        if 'trans_raw' in have:
            take['tracker'] = z['trans_raw'].astype(float)
            take['live'] = z['trans'].astype(float) if 'trans' in have else None
        elif 'positions' in have:
            take['positions'] = z['positions'].astype(float)
            take['root'] = take['positions'][:, 4]                        # pelvis anchor
        elif 'trans' in have:
            take['tracker'] = z['trans'].astype(float)
        else:
            raise ValueError('no trans, trans_raw or positions')
        for k in ('trans_ori', 'tracker_ori'):
            if k in have:
                take['ori'] = z[k].astype(float)
        if 'betas' in have and np.asarray(z['betas']).size:
            b = z['betas']
            b = b.item() if b.dtype == object and b.ndim == 0 else b
            take['betas'] = np.asarray(b['betas'] if isinstance(b, dict) else b, float).ravel()
        if 'gender' in have:
            take['gender'] = _gender(z['gender'])
        if 'total_mass' in have:
            take['total_mass'] = float(z['total_mass'])
        if 'mocap_framerate' in have:
            take['fps'] = float(z['mocap_framerate'])
        known = {'quats', 'trans', 'trans_raw', 'trans_ori', 'tracker_ori', 'positions', 'betas', 'gender',
                 'total_mass', 'mocap_framerate', 'length'}
        take['unused'] = sorted(have - known)
    for k in ('tracker', 'ori', 'root'):
        if take[k] is not None and len(take[k]) != n:
            raise ValueError('%s has %d frames, quats has %d' % (k, len(take[k]), n))
    if not np.isfinite(q).all():
        raise ValueError('quats contain non-numbers')
    return take


def z_up(p):
    return np.stack([p[:, 0], -p[:, 2], p[:, 1]], -1)


# ---- body -------------------------------------------------------------------------------------------------

_models = {}


def rest_body(gender, betas):
    """rest joints (22,3), y up, and the height of each FEET point above the sole"""
    tag = smplh_gender_tag(gender)
    if tag not in _models:
        with open(smplh_path(os.path.dirname(HERE), tag), 'rb') as f:
            _models[tag] = pickle.load(f, encoding='latin1')
    m = _models[tag]
    dirs = np.asarray(m['shapedirs'])
    b = np.asarray(betas, float).ravel()[:dirs.shape[2]]
    v = np.asarray(m['v_template']) + dirs[:, :, :len(b)] @ b
    J = np.asarray(m['J_regressor'] @ v)[:22]
    foot = np.asarray(m['weights'])[:, FEET].sum(1) > .5
    return J, J[FEET, 1] - v[foot, 1].min()


def lowest_point(local, gender, betas):
    """(T,) height of the lowest point of the body mesh above the pelvis joint. Fingers are left out: no sensors."""
    J, _ = rest_body(gender, betas)
    m = _models[smplh_gender_tag(gender)]
    dirs = np.asarray(m['shapedirs'])
    b = np.asarray(betas, float).ravel()[:dirs.shape[2]]
    w = np.asarray(m['weights'])
    keep = np.flatnonzero(w[:, 22:].sum(1) < .5)[::3]
    v = (np.asarray(m['v_template']) + dirs[:, :, :len(b)] @ b)[keep]
    w = np.c_[w[keep, :20], w[keep, 20] + w[keep, 22:37].sum(1), w[keep, 21] + w[keep, 37:].sum(1)]
    G = world_rotations(local)
    P = joints_from_pelvis(G, J)
    h = np.zeros((len(v), len(P)))
    for j in range(22):
        h += w[:, j, None] * ((v - J[j]) @ G[j].as_matrix()[:, 2].T + P[:, j, 2])
    return h.min(0)


def suit_to_smpl(quats37):
    """list of 24 local Rotations in SMPL joint order, root z up"""
    n = len(quats37)
    local = [R.identity(n) for _ in range(24)]
    for s, j in SHADOW_TO_SMPL.items():
        r = R.from_quat(quats37[:, s][:, [1, 2, 3, 0]])
        local[j] = Y_UP_TO_Z_UP * r if j == 0 else _BIND_OFFSETS[j] * r if j in _BIND_OFFSETS else r
    return local


def joints_from_pelvis(G, J):
    P = np.zeros((len(G[0]), 22, 3))
    for j in range(1, 22):
        P[:, j] = P[:, PARENT[j]] + G[PARENT[j]].apply(J[j] - J[PARENT[j]])
    return P


def continuous_rotvec(r):
    """axis-angle without the jump where a turn passes 180 degrees"""
    v = r.as_rotvec()
    a = np.linalg.norm(v, axis=1, keepdims=True)
    other = v * (1 - 2 * np.pi / np.maximum(a, 1e-9))
    flip = np.zeros(len(v), bool)
    for t in np.flatnonzero(np.linalg.norm(np.diff(v, axis=0), axis=1) > np.pi) + 1:
        flip[t:] = ~flip[t:]
    return np.where(flip[:, None] & (a > 1e-6), other, v)


# ---- tracker ----------------------------------------------------------------------------------------------

def _runs(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return np.stack([np.flatnonzero(d == 1), np.flatnonzero(d == -1)], 1)


def _grow(m):
    return m | np.r_[m[1:], False] | np.r_[False, m[:-1]]


def _bridge(p, bad):
    ok = np.flatnonzero(~bad)
    return np.stack([np.interp(np.arange(len(p)), ok, p[ok, c]) for c in range(3)], -1)


def clean_tracker(p, fps, lowpass):
    """(T,3) -> cleaned (T,3), bridged mask, [[start,end]] gaps, [[frame, cm]] lasting jumps.

    A spike comes back; a lasting jump does not, and is left in place and listed."""
    n = len(p)
    bad = ~np.isfinite(p).all(1)
    if bad.all():
        raise ValueError('tracker has no usable samples')
    p = _bridge(p, bad)
    bad[1:] |= (np.diff(p, axis=0) == 0).all(1)
    if bad.mean() > .9:
        raise ValueError('tracker is frozen for %.0f%% of the take' % (100 * bad.mean()))
    speed = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1) * fps]
    w = 11
    near = np.median(np.lib.stride_tricks.sliding_window_view(
        np.pad(p, ((w // 2, w // 2), (0, 0)), mode='edge'), w, axis=0), axis=-1)
    bad |= _grow((speed > 6.0) | (np.linalg.norm(p - near, axis=1) > .10) & (speed > 3.0))
    x = _bridge(p, bad)
    if n > 31:
        for _ in range(3):                                                # what stands 2.5 cm off a smooth path
            bad |= _grow(np.linalg.norm(x - savgol_filter(x, 31, 3, axis=0), axis=1) > .025)
            x = _bridge(p, bad)
    jumps, last = [], -99
    for a in np.flatnonzero(speed > 4.5):                                 # does the path resume where it left off?
        if a - last <= 15:
            last = a
            continue
        last = a
        b = a
        while b + 1 < n and (speed[b + 1:b + 16] > 4.5).any():
            b += 1 + int(np.flatnonzero(speed[b + 1:b + 16] > 4.5)[0])
        if a < 8 or b > n - 8:
            continue
        i, k = np.arange(a - 8, a), np.arange(b, b + 8)
        mid = (a - 1 + b) / 2
        step = np.linalg.norm([np.polyval(np.polyfit(k - mid, p[k, c], 1), 0) -
                               np.polyval(np.polyfit(i - mid, p[i, c], 1), 0) for c in range(3)])
        if step > .05:
            jumps.append((a, 100 * step))
    gaps = np.array([g for g in _runs(bad) if g[1] - g[0] >= GAP_S * fps], int).reshape(-1, 2)
    if lowpass and n > 30:
        b_, a_ = butter(2, lowpass / (fps / 2))
        x = filtfilt(b_, a_, x, axis=0)
    return x, bad, gaps, np.array(jumps, float).reshape(-1, 2)


def close_shifts(p, times, fps):
    """(T,3) -> with each listed one-frame step closed, and what was done. Nothing else in the path changes."""
    p, said = p.copy(), []
    n = len(p)
    for t in sorted(float(t) for t in times):
        near = np.arange(max(1, int((t - .1) * fps)), min(n, int((t + .1) * fps) + 2))
        if len(near) == 0:
            raise ValueError('shift at %g s is outside the take' % t)
        f = near[np.linalg.norm(p[near] - p[near - 1], axis=1).argmax()]      # first frame after the step
        if f < 8 or f > n - 8:
            raise ValueError('shift at %g s is too close to the end of the take' % t)
        i, k = np.arange(-8, 0), np.arange(8)
        step = np.array([np.polyval(np.polyfit(k, p[f:f + 8, c], 1), -.5) -
                         np.polyval(np.polyfit(i, p[f - 8:f, c], 1), -.5) for c in range(3)])
        if f < n - f:
            p[:f] += step
        else:
            p[f:] -= step
        said.append('%.2f s (%.0f cm)' % (f / fps, 100 * np.linalg.norm(step)))
    return p, said


def tracker_orientation(q):
    """Rotations (z up) and which are usable. Samples averaged across a sign change are short, so they are not."""
    size = np.linalg.norm(q, axis=1)
    ok = np.abs(size - 1) < .02
    q = np.where(ok[:, None], q, [1.0, 0, 0, 0])
    return Y_UP_TO_Z_UP * R.from_quat(q[:, [1, 2, 3, 0]]), ok


# ---- room turn and tracker offset ----------------------------------------------------------------------------

class FootFit:
    """tracker = pelvis + spine offset + G_spine o, seen in a room turned by W. W and o are those that let the
    slowest foot point stand still, robustly: feet that slide or fly count for little."""

    def __init__(self, v, G, P, J, bad, fps, carrier, box):
        lag = max(1, int(round(.1 * fps)))
        i = np.arange(0, len(v) - lag, max(1, lag // 2))
        seen = np.r_[0, np.cumsum(bad)]
        i = i[seen[i + lag + 1] - seen[i] == 0]                          # nothing bridged in between
        if len(i) < 40:
            raise ValueError('too little unbroken tracker data to place the body')
        k = fps / lag
        H, C = G[carrier].as_matrix(), P[:, carrier]
        self.dv = (v[i + lag] - v[i]) * k
        self.dH = (H[i + lag] - H[i]) * k
        self.dF = ((P[i + lag][:, FEET] - P[i][:, FEET]) - (C[i + lag] - C[i])[:, None]) * k
        self.block = i // max(1, int(fps * np.clip(len(v) / fps / 8, 2, 10)))   # 10 s, less in a short take
        at = J[carrier] - J[0]
        self.lo, self.hi = box[:, 0] - at, box[:, 1] - at
        self.all = np.arange(len(i))

    def slip(self, turn, o, s):
        c, n = np.cos(turn), np.sin(turn)
        d = self.dv[s]
        d = np.stack([c * d[:, 0] - n * d[:, 1], n * d[:, 0] + c * d[:, 1], d[:, 2]], 1)
        e = (d - self.dH[s] @ o)[:, None] + self.dF[s]
        return e[np.arange(len(e)), np.linalg.norm(e, axis=-1).argmin(1)]

    def speed(self, turn, o, s=None):
        return float(np.median(np.linalg.norm(self.slip(turn, o, self.all if s is None else s), axis=1)))

    def fit(self, s=None, near=None):
        s = self.all if s is None else s
        mid = (self.lo + self.hi) / 2
        if near is None:
            w = np.radians(np.arange(-180, 180, 15))
            near = w[np.argmin([self.speed(a, mid, s) for a in w])]
        x = least_squares(lambda x: self.slip(x[0], x[1:], s).ravel(), np.r_[near, mid], loss='soft_l1', f_scale=.15,
                          bounds=(np.r_[near - 1.2, self.lo], np.r_[near + 1.2, self.hi]), max_nfev=40).x
        return x[0], x[1:]

    def offset(self, turn):
        return least_squares(lambda o: self.slip(turn, o, self.all).ravel(), (self.lo + self.hi) / 2, loss='soft_l1',
                             f_scale=.15, bounds=(self.lo, self.hi), max_nfev=40).x

    def error(self, turn, draws=24):
        """standard error of the turn, radians, by redrawing blocks of the take"""
        ids = np.unique(self.block)
        if len(ids) < 4:
            return np.radians(10.0)
        rng = np.random.default_rng(0)
        members = [np.flatnonzero(self.block == b) for b in ids]
        w = [self.fit(np.concatenate([members[k] for k in rng.integers(0, len(ids), len(ids))]), turn)[0]
             for _ in range(draws)]
        return float(max(np.std(w), np.radians(.5)))


def blend_turn(feet, se, room, spread):
    """Inverse-variance blend, degrees. Feet that disagree wildly with the room were not planted (wheelchair, floor
    work), so then the room's value stands."""
    d = (feet - room + 180) % 360 - 180
    if abs(d) > 4 * np.hypot(se, spread):
        return room, 'room'
    w = spread ** 2 / (spread ** 2 + se ** 2)
    return room + w * d, 'feet %.0f%%, room %.0f%%' % (100 * w, 100 - 100 * w)


def floor_height(h):
    """the most usual lowest-sole height (m)"""
    lo, hi = np.percentile(h, [.5, 90])
    n = np.histogram(h, bins=np.arange(lo, hi + .03, .01))
    at = n[1][np.convolve(n[0], np.ones(3), 'same').argmax()] + .005
    return float(np.median(h[np.abs(h - at) < .025]))


# ---- checks (reported, never acted on) ------------------------------------------------------------------------

def knees_off_hinge(local, fps, block_s=5.0):
    """[(side, start s, end s, degrees)] stretches where a bent knee's hinge axis is far from the knee's own"""
    out = []
    for side, j in (('left', 4), ('right', 5)):
        v = local[j].as_rotvec()
        a = np.degrees(np.linalg.norm(v, axis=1))
        off = np.degrees(np.arccos(np.clip(v[:, 0] / np.maximum(np.radians(a), 1e-6), -1, 1)))
        step, hits = int(block_s * fps), []
        for s in range(0, len(a), step):
            bent = a[s:s + step] > 30
            if bent.sum() > .1 * step and np.median(off[s:s + step][bent]) > 45:
                hits.append((s, min(s + step, len(a)), np.median(off[s:s + step][bent])))
        while hits:
            s, e, w = hits.pop(0)
            while hits and hits[0][0] == e:
                _, e, w2 = hits.pop(0)
                w = max(w, w2)
            out.append((side, s / fps, e / fps, w))
    return out


def _twist(r):
    """degrees about the segment's own long axis; in both legs + is to the left, seen from above"""
    q = r.as_quat()
    return (np.degrees(2 * np.arctan2(q[:, 1], q[:, 3])) + 180) % 360 - 180


def legs_upright(G):
    return np.min([G[j].apply([0, 1.0, 0])[:, 2] for j in (0, 1, 2, 4, 5)], 0) > np.cos(np.radians(40))


def same_way_twist(local):
    """shins and feet turned against the thighs, both legs the same way (degrees). Anatomy mirrors left and right, so
    one that lasts is a heading error shared by the low sensors: magnetic interference near the floor."""
    return sum(_twist(local[j]) for j in (4, 5, 7, 8)) / 2


def tracker_shift(ori, G, turn, fps, part_s=20.0):
    """heading of the tracker on the back (0 = square), degrees, median of each part of the take, upright frames"""
    O, ok = tracker_orientation(ori)
    face, fwd = O.apply([0, 0, 1.0]), G[0].apply([0, 0, 1.0])
    use = ok & (G[0].apply([0, 1.0, 0])[:, 2] > np.cos(np.radians(25))) & (np.hypot(face[:, 0], face[:, 1]) > .5)
    d = np.exp(1j * (np.arctan2(face[:, 1], face[:, 0]) + turn - np.arctan2(fwd[:, 1], fwd[:, 0])))
    step, out = int(part_s * fps), []
    for s in range(0, max(1, len(d) - step // 2), step):
        m = use[s:s + step]
        if m.sum() > fps:
            out.append(np.angle(d[s:s + step][m].sum()))
    return np.degrees(np.unwrap(out)) if out else np.zeros(0)


def follows(ori, G, turn, fps):
    """{segment: degrees} how far the tracker strays from its usual attitude on each segment, median. The segment it
    is strapped to has the least, once the performer bends."""
    O, ok = tracker_orientation(ori)
    use = np.flatnonzero(ok)[::max(1, int(fps / 10))]
    if len(use) < 50:
        return {}
    O = R.from_euler('z', turn) * O[use]
    out = {}
    for name in ('lower_spine', 'chest', 'left_thigh', 'right_thigh', 'left_upper_arm', 'right_upper_arm'):
        rel = G[SEGMENTS[name][0]][use].inv() * O
        mid = rel.mean()
        for _ in range(3):                                                # settle on the usual attitude, not the mean
            d = (mid.inv() * rel).magnitude()
            mid = rel[d <= np.median(d)].mean()
        out[name] = float(np.degrees(np.median((mid.inv() * rel).magnitude())))
    return out


# ---- one take -------------------------------------------------------------------------------------------------

def convert(path, out_path, body=None, fix=(), turn=None, room=None, floor=None, lowpass=8.0, fps=None,
            shifts=(), tracker_on=ON_BACK, tracker_at=None):
    """Convert one take, write it (unless out_path is None), and return (report text, needs attention)."""
    take = read_take(path)
    say, warn = [], []
    given = dict(body or {})
    betas = given.get('betas', take.get('betas'))
    gender = given.get('gender', take.get('gender', 'neutral'))
    mass = given.get('total_mass', take.get('total_mass'))
    if betas is None:
        betas = np.zeros(10)
        warn.append('no betas given or in the file: average body used')
    if fps is None:
        fps = take.get('fps', 100.0)
        if fps == 60 and take['tracker'] is not None:
            warn.append('the file says 60 frames/s; Subject 11 said so too and was really 100. Check, or use --fps 100')
    fps = float(fps)
    n = len(take['quats'])
    say.append('%s: %d frames, %.1f s at %g/s, %s, %s body' % (take['name'], n, n / fps, fps, take['layout'], gender))
    if take['unused']:
        say.append('  not used: ' + ', '.join(take['unused']))
    J, sole = rest_body(gender, betas)

    done = []
    todo = [fixes.parse(f) for f in fix]
    q = take['quats']
    for name, args in todo:
        if name in fixes.ON_SHADOW:
            q, what = fixes.ON_SHADOW[name](q, take['positions'], **args)
            done.append(name + ': ' + what)
    local = suit_to_smpl(q)
    for name, args in todo:
        if name in fixes.ON_SMPL:
            local, what = fixes.ON_SMPL[name](local, J, fps, **args)
            done.append(name + ': ' + what)
    say += ['  corrected ' + d for d in done]

    G = world_rotations(local)
    P = joints_from_pelvis(G, J)
    notes = {}
    if take['tracker'] is None:
        pelvis = z_up(take['root'])
        gaps, jumps = np.zeros((0, 2), int), np.zeros((0, 2))
        say.append("  root: the file's own pelvis position (no back tracker in this layout)")
    else:
        measured = take['tracker']
        if shifts:
            measured, what = close_shifts(measured, shifts, fps)
            done.append('tracker shifts closed at ' + ', '.join(what))
            say.append('  corrected ' + done[-1])
        clean, bad, gaps, jumps = clean_tracker(measured, fps, lowpass)
        if n > 10 * fps and np.ptp(np.percentile(clean, [2, 98], axis=0), axis=0).max() < .02:
            raise ValueError('the tracker stayed in one place for the whole take: there is no body position to convert')
        v = z_up(clean)
        carrier = SEGMENTS[tracker_on][0]
        if tracker_at is not None:
            box = np.asarray(tracker_at, float)[:, None] / 100 + [[-5e-4, 5e-4]]
        elif tracker_on == ON_BACK:
            box = BACK
        else:
            raise ValueError('tracker_on %s needs tracker_at' % tracker_on)
        feet = FootFit(v, G, P, J, bad, fps, carrier, box)
        room = room or ('new' if take['live'] is not None else 'old')
        usual, spread = ROOMS[room]
        if turn is None:
            w, _ = feet.fit()
            se = feet.error(w)
            deg, se = (np.degrees(w) + 180) % 360 - 180, np.degrees(se)
            turn, how = blend_turn(deg, se, usual, spread)
            say.append('  room turn %.1f deg (%s): planted feet %.1f +- %.1f, usual in the %s room %.0f' % (
                turn, how, deg, se, room, usual))
            if how == 'room':
                warn.append("the feet give %.0f deg, far from the room's %.0f, so the room's was used: check travel "
                            'against facing, or set turn' % (deg, usual))
        else:
            turn = float(turn)
            say.append('  room turn %.1f deg (given)' % turn)
        w = np.radians(turn)
        o = feet.offset(w)
        at = 100 * (o + J[carrier] - J[0])
        say.append('  tracker sits %.0f cm behind, %.0f above, %.0f %s of the pelvis joint%s' % (
            -at[2], at[1], abs(at[0]), 'left' if at[0] >= 0 else 'right',
            '' if tracker_at is None else ' (given, on the %s)' % tracker_on.replace('_', ' ')))
        line = '  slowest foot point %.3f m/s' % feet.speed(w, o)
        if take['live'] is not None:
            a, b = (z_up(p - np.median(p, 0)) for p in (take['tracker'], take['live']))
            lw = np.angle(np.vdot(a[:, 0] + 1j * a[:, 1], b[:, 0] + 1j * b[:, 1]))
            zero = -(J[carrier] - J[0])                                   # tracker taken as the pelvis itself
            line += "; %.3f with the file's live turn (%.1f) and no offset" % (feet.speed(lw, zero), np.degrees(lw))
        say.append(line)
        room_v = R.from_euler('z', w).apply(v)
        pelvis = room_v - P[:, carrier] - G[carrier].apply(o)
        say.append('  tracker bridged for %.1f%% of frames' % (100 * bad.mean()))
        if len(gaps):
            warn.append('tracker gaps (s): ' + ', '.join('%.2f-%.2f' % (a / fps, b / fps) for a, b in gaps[:12]) +
                        (' and %d more' % (len(gaps) - 12) if len(gaps) > 12 else ''))
        if len(jumps):
            warn.append('tracker jumps that do not come back: ' +
                        ', '.join('%.1f s (%.0f cm)' % (a / fps, c) for a, c in jumps[:12]) +
                        (' and %d more' % (len(jumps) - 12) if len(jumps) > 12 else ''))
        if take['ori'] is not None:
            near = follows(take['ori'], G, w, fps)
            if near:
                say.append('  tracker strays from its usual attitude on each segment by (deg): ' +
                           ', '.join('%s %.0f' % (k.replace('_', ' '), x) for k, x in near.items()))
                best = min(near, key=near.get)
                if near[tracker_on] > 15 and near[best] < .5 * near[tracker_on]:
                    warn.append('the tracker turns with the %s, not the %s: is that where it was strapped?' % (
                        best.replace('_', ' '), tracker_on.replace('_', ' ')))
            sh = tracker_shift(take['ori'], G, w, fps) if tracker_on == ON_BACK else []
            if len(sh):
                say.append('  tracker heading on the back, each 20 s: ' + ' '.join('%+.0f' % s for s in sh))
                if np.ptp(sh) > 12:
                    warn.append('the tracker and the suit pelvis turn %.0f deg against each other during the take' %
                                np.ptp(sh))
        notes.update(_room_turn_deg=np.float64(turn), _tracker_offset_from_pelvis_m=at / 100,
                     _tracker_bridged=bad, _tracker_lowpass_hz=np.float64(lowpass or 0), _tracker_on=np.array(tracker_on))

    h = (pelvis[:, 2, None] + P[:, FEET, 2] - sole).min(1)
    some = np.arange(0, n, max(1, int(fps / 10)))
    if take['tracker'] is not None:                                       # not where a gap was bridged
        lost = np.zeros(n, bool)
        for a, b in gaps:
            lost[a:b] = True
        some = some[~lost[some]]
    body = pelvis[some, 2] + lowest_point([r[some] for r in local], gender, betas)
    level = floor_height(h) if floor is None else floor_height(body) if floor == 'body' else float(floor)
    pelvis = pelvis - [0, 0, level]
    h = h - level
    step = int(20 * fps)
    parts = [np.median(h[s:s + step]) for s in range(0, max(1, n - step // 2), step)]
    say.append('  floor at tracker height %.3f m%s; lowest sole each 20 s (cm): %s' % (
        level, '' if floor is None else ' (where the body rests)' if floor == 'body' else ' (given)', ' '.join('%+.0f' % (100 * p) for p in parts)))
    tilt = G[0][some].apply([0, 1.0, 0])[:, 2]
    rest = [(k, m.sum() * (some[1] - some[0]) / fps, 100 * (np.median(body[m]) - level)) for k, m in (
        ('upright', tilt > .7), ('level', np.abs(tilt) < .5), ('upside down', tilt < -.7)) if m.sum() >= 10]
    say.append('  lowest point of the body, trunk ' + ', '.join('%s %+.0f cm (%.0f s)' % (k, x, s) for k, s, x in rest))
    off = [k for k, s, x in rest if abs(x) > 6 and s >= 2]
    if off:
        warn.append('the body is off the floor with the trunk %s: the tracker may sit elsewhere than assumed' % ' and '.join(off))
    if np.ptp(parts) > .06:
        warn.append('the feet leave the floor level by %.0f cm in some stretches: jumps, lost legs or a tracker that moved'
                    % (100 * np.ptp(parts)))
    knees = knees_off_hinge(local, fps)
    if knees:
        warn.append('knees off their hinge, shin twisted or bent sideways (loose sensor, or magnetic if both legs turn alike): ' + ', '.join(
            '%s %.0f-%.0f s (%.0f deg)' % k for k in knees))

    up, alike = legs_upright(G), same_way_twist(local)
    alike = [np.median(alike[s:s + step][up[s:s + step]]) if up[s:s + step].sum() > fps else np.nan
             for s in range(0, max(1, n - step // 2), step)]
    say.append('  shins and feet turned the same way against the thighs, each 20 s (deg): ' +
               ' '.join('.' if np.isnan(x) else '%+.0f' % x for x in alike))
    if np.nanmax(np.abs(alike), initial=0) > 20:
        warn.append('both legs twist the same way, up to %.0f deg: magnetic interference near the floor' %
                    np.nanmax(np.abs(alike)))

    poses = np.zeros((n, 52, 3))
    for j in range(24):
        poses[:, j] = continuous_rotvec(local[j])
    b16 = np.zeros(16)
    b16[:min(16, len(betas))] = np.asarray(betas)[:16]
    save = dict(poses=poses.reshape(n, -1), trans=pelvis - J[0], betas=b16, gender=np.array(gender),
                mocap_framerate=np.float64(fps), dmpls=np.zeros((n, 8)),
                _converter=np.array('convert_shadow_takes.py 1'), _source=np.array(os.path.basename(path)),
                _floor_m=np.float64(level), _corrections=np.array(done or ['none']),
                _tracker_gaps_frames=gaps, _tracker_jumps_frame_cm=jumps,
                _same_way_leg_twist_20s=np.array(alike), _knees_off_hinge=np.array(['%s %.1f %.1f %.0f' % k for k in knees] or ['none']),
                _warnings=np.array(warn or ['none']), **notes)
    if mass is not None:
        save['total_mass'] = np.float64(mass)
    if out_path is not None:
        part = out_path + '.part.npz'
        try:
            np.savez_compressed(part, **save)
            os.replace(part, out_path)
        finally:
            if os.path.exists(part):                                      # a write that failed, a full disk say
                os.remove(part)
    say += ['  CHECK ' + x for x in warn]
    return '\n'.join(say), bool(warn)


def _job(a):
    path, out, kw = a
    try:
        return convert(path, out, **kw) + (True,)
    except Exception as e:
        return '%s: NOT CONVERTED: %s: %s' % (os.path.splitext(os.path.basename(path))[0], type(e).__name__, e), True, False


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('inputs', nargs='+', help='session folder(s) and/or take .npz files')
    p.add_argument('--betas', help='betas .npy (default: the only *betas*.npy beside the takes, if there is just one)')
    p.add_argument('--gender', choices=('male', 'female', 'neutral'))
    p.add_argument('--mass', type=float, help='body mass, kg')
    p.add_argument('--out', help="output folder (default: 'smpl' beside the takes)")
    p.add_argument('--fps', type=float, help="frames per second (default: the file's own, else 100)")
    p.add_argument('--room', choices=sorted(ROOMS), help='default: new if the file has trans_raw, else old')
    p.add_argument('--turn', type=float, help='use this room turn (degrees) instead of fitting it')
    p.add_argument('--floor', type=lambda x: x if x == 'body' else float(x), help='use this floor height (m, tracker world) instead of finding it, or "body"')
    p.add_argument('--lowpass', type=float, help='tracker low-pass, Hz (default 8; 0 = none)')
    p.add_argument('--fix', action='append', default=[], metavar='"name key=value ..."', help='optional correction; repeatable')
    p.add_argument('--recipe', help='JSON file with corrections and settings, for all takes and per take')
    p.add_argument('--check', action='store_true', help='print the report only; write nothing')
    p.add_argument('--overwrite', action='store_true', help='replace existing converted takes')
    p.add_argument('--jobs', type=int, default=min(6, os.cpu_count() or 1))
    a = p.parse_args(argv)

    files = []
    for x in a.inputs:
        files += sorted(glob.glob(os.path.join(glob.escape(x), '*.npz'))) if os.path.isdir(x) else [x]
    files = [f for f in dict.fromkeys(map(os.path.abspath, files))]
    if not files:
        p.error('no .npz takes found')
    missing = [f for f in files if not os.path.isfile(f)]
    if missing:
        p.error('not found: ' + ', '.join(missing))
    recipe = {}
    if a.recipe:
        with open(a.recipe) as f:
            recipe = json.load(f)
        names = {os.path.splitext(os.path.basename(f))[0] for f in files}
        lost = sorted(set(recipe.get('takes', {})) - names)
        if lost:
            print('recipe names takes that are not here: ' + ', '.join(lost))
    allowed = {'fix', 'turn', 'room', 'floor', 'lowpass', 'fps', 'shifts', 'tracker_on', 'tracker_at'}
    for d in [recipe.get('all', {}), *recipe.get('takes', {}).values()]:
        if set(d) - allowed:
            p.error('recipe: unknown setting ' + ', '.join(sorted(set(d) - allowed)))
        if d.get('tracker_on', ON_BACK) not in SEGMENTS:
            p.error('recipe: tracker_on must be one of ' + ', '.join(SEGMENTS))
        for f in d.get('fix', []):
            fixes.parse(f)
    for f in a.fix:
        fixes.parse(f)

    jobs, outs = [], {}
    for f in files:
        folder = os.path.dirname(f)
        beta = a.betas
        if beta is None:
            near = glob.glob(os.path.join(glob.escape(folder), '*betas*.npy'))
            beta = near[0] if len(near) == 1 else None
        body = load_betas(beta) if beta else {}
        if a.gender:
            body['gender'] = a.gender
        if a.mass:
            body['total_mass'] = a.mass
        name = os.path.splitext(os.path.basename(f))[0]
        own = recipe.get('takes', {}).get(name, {})
        kw = {k: v for k, v in {**recipe.get('all', {}), **own}.items() if k != 'fix'}
        kw.update({k: getattr(a, k) for k in ('turn', 'room', 'floor', 'lowpass', 'fps') if getattr(a, k) is not None})
        kw.update(body=body, fix=[*recipe.get('all', {}).get('fix', []), *own.get('fix', []), *a.fix])
        if a.check:
            jobs.append((f, None, kw))
            continue
        out_dir = os.path.abspath(a.out or os.path.join(folder, 'smpl'))
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, name + '_smpl.npz')
        if out == f or out in outs:
            p.error('two takes would be written to ' + out)
        if os.path.exists(out) and not a.overwrite:
            print('exists, kept (use --overwrite): ' + out)
            continue
        outs[out] = f
        jobs.append((f, out, kw))

    for k in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ.setdefault(k, '1')                                     # each worker keeps to one core
    if a.jobs > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context
        with ProcessPoolExecutor(min(a.jobs, len(jobs)), mp_context=get_context('spawn')) as ex:
            results = list(ex.map(_job, jobs))
    else:
        results = [_job(j) for j in jobs]
    reports = {}
    for (f, out, _), (text, attention, ok) in zip(jobs, results):
        print(text + '\n')
        if out is not None:
            reports.setdefault(os.path.dirname(out), []).append(text)
    for folder, texts in reports.items():                                 # one block per take, the latest
        path, blocks = os.path.join(folder, 'conversion_report.txt'), {}
        if os.path.exists(path):
            with open(path) as fh:
                blocks = {b.split(':')[0]: b for b in fh.read().strip().split('\n\n') if b}
        blocks.update({t.split(':')[0]: t for t in texts})
        with open(path, 'w') as fh:
            fh.write('\n\n'.join(blocks[k] for k in sorted(blocks)) + '\n')
    bad = sum(not r[2] for r in results)
    print('%d ' % (len(results) - bad) + ('checked' if a.check else 'converted') + ', %d with something to check, %d failed' % (
        sum(r[1] and r[2] for r in results), bad))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
