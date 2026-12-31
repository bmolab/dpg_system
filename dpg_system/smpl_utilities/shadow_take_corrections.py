"""Optional suit corrections for convert_shadow_takes.py. None of them runs unless it is asked for.

Each one describes a fault in a suit SENSOR and undoes that fault over the whole take (or a stated stretch).
A suit sensor measures its own segment's orientation in the world, so a fault in one sensor turns that
segment only: the segments beyond it keep their world orientation. None is triggered by the pose.

shared_arch and planted_arch are the exceptions: they are about the body, and work with the pose, gradually.

They run before the body is placed in the room, so the feet that set the room turn already include them.

    name             arguments
    segment_offset   segment=right_shin  bone=12 | x= y= z= (degrees)  [frame=own|world]  [start= end= ramp=] (s)
    elbow_turn       left=23 right=32   (degrees, or auto to measure it from the take's own elbow bends)
    arm_symmetry     sym=0:1721,3767:4000 relax=10430:11242   (frames)  or  fit=saved.npz
                     [twist= elbow= wrist= wtwist= abduct_l= abduct_r= flex=]
    shared_arch      share=0.4  onset=35    for deep back-bends (see the function)
    planted_arch     strength=0.35          for takes with bridges only (see the function); instead of shared_arch
"""
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PARENT = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]   # SMPL body joints
CHILDREN = {j: [c for c, p in enumerate(PARENT) if p == j] for j in range(22)}

# the joint that turns each segment, and the joint at the segment's far end
SEGMENTS = {
    'pelvis': (0, 3), 'lower_spine': (3, 6), 'middle_spine': (6, 9), 'chest': (9, 12), 'neck': (12, 15),
    'left_thigh': (1, 4), 'left_shin': (4, 7), 'left_foot': (7, 10),
    'right_thigh': (2, 5), 'right_shin': (5, 8), 'right_foot': (8, 11),
    'left_collar': (13, 16), 'left_upper_arm': (16, 18), 'left_forearm': (18, 20),
    'right_collar': (14, 17), 'right_upper_arm': (17, 19), 'right_forearm': (19, 21),
}


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def world_rotations(local):
    """local: list of 22+ Rotations, one per SMPL joint -> world Rotations of the 22 body joints."""
    G = [None] * 22
    for j in range(22):
        G[j] = local[j] if PARENT[j] < 0 else G[PARENT[j]] * local[j]
    return G


def turn_segment(local, joint, new_world):
    """Give one segment a new world orientation; everything beyond it keeps its own."""
    G = world_rotations(local)
    out = list(local)
    out[joint] = new_world if PARENT[joint] < 0 else G[PARENT[joint]].inv() * new_world
    for c in CHILDREN[joint]:
        out[c] = new_world.inv() * G[c]
    return out


def _stretch(n, fps, start, end, ramp):
    """1 inside start..end (seconds), with cosine ramps outside it; 1 everywhere if neither is given."""
    if start is None and end is None:
        return np.ones(n)
    t = np.arange(n) / fps
    a = -np.inf if start is None else float(start)
    b = np.inf if end is None else float(end)
    away = np.maximum(np.maximum(a - t, t - b), 0.0)
    if float(ramp) <= 0:
        return (away == 0).astype(float)
    return 0.5 + 0.5 * np.cos(np.pi * np.clip(away / float(ramp), 0, 1))


def segment_offset(local, rest, fps, segment, bone=0.0, x=0.0, y=0.0, z=0.0, frame='own',
                   start=None, end=None, ramp=1.0):
    """A sensor turned on its segment (frame=own) or in its heading (frame=world, z up).

    bone: degrees about the segment's own long axis. x, y, z: degrees about the axes (own: SMPL rest axes,
    x left, y up, z forward; world: z up)."""
    if segment not in SEGMENTS:
        raise ValueError('unknown segment %r; one of: %s' % (segment, ', '.join(SEGMENTS)))
    if frame not in ('own', 'world'):
        raise ValueError('frame must be own or world')
    j, far = SEGMENTS[segment]
    if frame == 'world' and bone:
        raise ValueError('bone= is about the segment itself, so it needs frame=own')
    rv = np.radians([float(x), float(y), float(z)]) + np.radians(float(bone)) * unit(rest[far] - rest[j])
    n = len(local[0])
    turn = R.from_rotvec(_stretch(n, fps, start, end, ramp)[:, None] * rv)
    G = world_rotations(local)[j]
    return turn_segment(local, j, G * turn if frame == 'own' else turn * G), \
        '%s %.1f deg' % (segment, np.degrees(np.linalg.norm(rv)))


def shared_arch(local, rest, fps, share=0.4, onset=35.0):
    """Hips and spine share a back-bend: the spine takes `share` of the arch between thighs and chest.

    The pelvis sensor sits at the waist, above much of a deep back-bend, so the suit can put 120 of 125 degrees in the
    hips and leave the spine straight; the feet then end up far above the floor. Thighs and chest are measured by their
    own sensors and keep their world orientation; only the pelvis between them turns, about its left-right axis.
    onset: degrees of arch around which it comes in, gradually; upright and folded forward nothing changes. In a split
    or a side kick there is no one arch, and it fades out. The share .40 is from video of Subject 15 (five takes, each predicted from
    the other four), not known for others."""
    share, onset = float(share), float(onset)
    G = world_rotations(local)
    along = lambda g: g.apply([0, 1.0, 0])
    side = G[0].apply([1.0, 0, 0])

    def back(a, b):
        return np.degrees(np.arctan2((np.cross(a, b) * side).sum(1), (a * b).sum(1)))
    thighs = (along(G[1]) + along(G[2])) / 2
    spine = back(along(G[9]), along(G[0]))
    hips = back(along(G[0]), thighs)
    hips = np.where(hips > 155, hips - 360, hips)            # so far round is a high kick forward, not backward
    arch = hips + spine
    # how far the thighs go together, and in the plane the pelvis can arch in: neither in a split nor a side kick
    plane = (thighs ** 2).sum(1) - (thighs * side).sum(1) ** 2
    x = np.radians((share * arch - spine) * plane / (1 + np.exp(-(arch - onset) / 8.0)))
    pelvis = G[0] * R.from_rotvec(np.outer(x, [1.0, 0, 0]))
    out = turn_segment(local, 0, pelvis)
    # the spine joints share the new bend as they shared the old one, by the suit's own pattern
    whole = (pelvis.inv() * G[9]).as_rotvec()
    low, middle = pelvis * R.from_rotvec(whole * .155), pelvis * R.from_rotvec(whole * .5775)
    moved = 1.0 / (1 + np.exp(-(arch - onset) / 8.0))
    old_low, old_middle = G[3], G[6]
    low = old_low * R.from_rotvec((old_low.inv() * low).as_rotvec() * moved[:, None])
    middle = old_middle * R.from_rotvec((old_middle.inv() * middle).as_rotvec() * moved[:, None])
    out[3], out[6], out[9] = pelvis.inv() * low, low.inv() * middle, middle.inv() * G[9]
    deep = arch > onset
    return out, 'spine %.0f%% of the arch; pelvis turned %.0f deg (median of %.0f s arched), at most %.0f' % (
        100 * share, np.degrees(np.median(x[deep])) if deep.any() else 0, deep.sum() / fps, np.degrees(np.abs(x).max()))


# ---- planted arch -----------------------------------------------------------------------------------------

# places the body can bear on, with their height above the floor when they do (m): legs, and arms with head
_LEG_ENDS = ((4, .05), (5, .05), (7, .07), (8, .07), (10, .02), (11, .02))
_ARM_ENDS = ((18, .04), (19, .04), (20, .03), (21, .03), (15, .09), (16, .07), (17, .07))
# share of the body's mass at each joint, and along each limb segment (.57 of the way toward the near end)
_AT_JOINT = {0: .142, 3: .07, 6: .07, 9: .216, 15: .081, 16: .028, 17: .028, 18: .016, 19: .016, 20: .006, 21: .006}
_ALONG = ((1, 4, .10), (2, 5, .10), (4, 7, .0465), (5, 8, .0465), (7, 10, .0145), (8, 11, .0145))


def _positions(G, rest):
    P = np.zeros((len(G[0]), 22, 3))
    for j in range(1, 22):
        P[:, j] = P[:, PARENT[j]] + G[PARENT[j]].apply(rest[j] - rest[PARENT[j]])
    return P


def _lowest(z):
    """softly the lowest of several heights (last axis)"""
    w = np.exp(-(z - z.min(-1, keepdims=True)) / .015)
    return (z * w).sum(-1) / w.sum(-1)


def _both_ends_needed(P):
    """0..1: how surely this pose cannot be held on the feet alone, nor on the arms alone, but can on both.

    The balance point is compared with the ground each group covers; a place counts less the higher it is."""
    mass = sum(_AT_JOINT.values()) + sum(m for _, _, m in _ALONG)
    centre = (sum(m * P[:, j] for j, m in _AT_JOINT.items())
              + sum(m * (.57 * P[:, a] + .43 * P[:, b]) for a, b, m in _ALONG))[:, :2] / mass
    above = {}
    for ends in (_LEG_ENDS, _ARM_ENDS):
        z = np.stack([P[:, j, 2] - r for j, r in ends], 1)
        above.update({j: h for (j, _), h in zip(ends, (z - _lowest(z)[:, None]).clip(0, None).T)})

    def outside(A, B):
        best = np.full(len(P), np.inf)
        for j, _ in A:
            for k, _ in B:
                a, e = P[:, j, :2], P[:, k, :2] - P[:, j, :2]
                u = (((centre - a) * e).sum(1) / np.maximum((e ** 2).sum(1), 1e-6)).clip(0, 1)
                best = np.minimum(best, np.hypot(*(centre - a - u[:, None] * e).T) + 2 * np.maximum(above[j], above[k]))
        return best

    def soft(x):
        return 1 / (1 + np.exp(-np.clip(x / .03, -50, 50)))
    trunk = np.minimum(P[:, 0, 2] - .10, np.minimum(P[:, 3, 2], P[:, 6, 2]) - .09)
    ends = np.min([P[:, j, 2] - r for j, r in _LEG_ENDS + _ARM_ENDS], 0)
    return (soft(outside(_LEG_ENDS, _LEG_ENDS) - .12) * soft(outside(_ARM_ENDS, _ARM_ENDS) - .12)
            * soft(.12 - outside(_LEG_ENDS, _ARM_ENDS)) * soft(trunk - ends - .08))


def planted_arch(local, rest, fps, strength=0.35):
    """Bridges: feet and hands that must both bear weight are on one floor. For takes with bridges only.

    In a deep back-bend the pelvis reading follows the ribs, and the bend is booked to the hips instead of the spine. The
    pelvis turns about its left-right axis and the bend goes in at the base of the ribs; everything from there up, and the
    legs, keep their world orientation. How far it turns is weighed from two things:
    - a guess that grows with the hip bend: strength x bend^2 / 100 degrees, as doubtful as it is large, so with no
      back-bend there is no turn;
    - where the pose needs both the feet and the arms to balance, the turn that brings their lowest points level (2 cm).
    strength is from Subject 15, the only performer with bridges; tested on three takes not used for it. A single leg
    kicked high can pass for a back-bend (Subject 12 take 8: wrong by up to 38 degrees): not for such takes.
    Looks .1 s both ways, so it is for recorded takes."""
    strength, rest, n = float(strength), np.asarray(rest, float), len(local[0])
    G = world_rotations(local)

    def along(g):
        return g.apply([0, 1.0, 0])
    side, up = G[0].apply([1.0, 0, 0]), along(G[0])
    thighs = (along(G[1]) + along(G[2])) / 2
    hips = np.degrees(np.arctan2((np.cross(up, thighs) * side).sum(1), (up * thighs).sum(1)))
    hips = np.where(hips > 155, hips - 360, hips)                        # so far round is a high kick, not a back-bend
    # how long the two thighs together are in the plane the pelvis bends in: 1 side by side, 0 with the knees straight out
    # to the sides (a frog pose), where the hip angle means nothing and gives no ground to doubt the pelvis
    reach = np.sqrt(((thighs ** 2).sum(1) - (thighs * side).sum(1) ** 2).clip(0, 1))
    doubt = strength * np.maximum(hips, 0) ** 2 / 100 * reach
    guess = doubt * reach

    def turned(x):
        g, r = list(G), R.from_rotvec(np.radians(x)[:, None] * side)
        g[0], g[3] = r * G[0], r * G[3]
        return g
    x = guess.copy()
    level = np.zeros(n)
    use = np.flatnonzero(doubt > 1.0)
    if len(use):
        level[use] = _both_ends_needed(_positions([g[use] for g in turned(guess)], rest))
        # the legs hang from the pelvis, the upper body from the end of the lower spine: only those two offsets turn
        P, sd, both = _positions([g[use] for g in G], rest), side[use], level[use]
        arms = _lowest(np.stack([P[:, j, 2] - P[:, 6, 2] - r for j, r in _ARM_ENDS], 1))
        grid = np.arange(-10, 101, 2.5)
        cost = np.zeros((len(grid), len(use)))
        for i, t in enumerate(grid):
            r = R.from_rotvec(np.radians(t) * sd)
            hip = {h: r.apply(P[:, h])[:, 2] for h in (1, 2)}
            legs = _lowest(np.stack([P[:, j, 2] - P[:, h, 2] + hip[h] - q
                                     for (j, q), h in zip(_LEG_ENDS, (1, 2) * 3)], 1))
            gap = legs - arms - r.apply(P[:, 6])[:, 2]
            on_one_floor = np.exp(-gap ** 2 / 2 / .02 ** 2) / np.sqrt(2 * np.pi) / .02
            cost[i] = (t - guess[use]) ** 2 / 2 / doubt[use] ** 2 - np.log(
                both * on_one_floor + (1 - both) + 1e-300)                 # or anywhere within a metre
        w = np.exp(cost.min(0) - cost)
        best = (grid[:, None] * w).sum(0) / w.sum(0)
        x[use] += (best - guess[use]) * ((doubt[use] - 1) / 3).clip(0, 1)
    x = gaussian_filter1d(x, .1 * fps, mode='nearest')
    g = turned(x)
    out = turn_segment(local, 0, g[0])
    out[3], out[6] = g[0].inv() * g[3], g[3].inv() * G[6]
    big = x > 5
    return out, 'pelvis turned over 5 deg for %.0f s (median %.0f, at most %.0f); both ends needed for %.0f s of it' % (
        big.sum() / fps, np.median(x[big]) if big.any() else 0, x.max(), (level[big] > .5).sum() / fps)


# ---- elbow turn -------------------------------------------------------------------------------------------

_ARM = {'left': (16, 18, 20, -1.0), 'right': (17, 19, 21, 1.0)}


def read_elbow_turn(local, rest, side):
    """How far the upper arm would have to roll about its bone for the elbow to hinge forward: (degrees, frames used).

    Read from moderate bends with the upper arm hanging where there are enough, otherwise from any clear bend."""
    s, e, w, _ = _ARM[side]
    a, c = unit(rest[e] - rest[s]), unit(rest[w] - rest[e])
    G = world_rotations(local)
    d = local[e].apply(c)
    bend = np.degrees(np.arccos((d @ a).clip(-1, 1)))
    low = (G[9].inv() * G[s]).apply(a)[:, 1] < -.5
    band = (bend >= 45) & (bend < 80)
    for use in (band & low, band, bend >= 45):
        if use.sum() >= 100:
            break
    if use.sum() < 100:
        return float('nan'), int(use.sum())
    d = d[use]
    ey, ef = np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
    ey, ef = unit(ey - (ey @ a) * a), unit(ef - (ef @ a) * a)
    b = c @ ey
    ref = np.arctan2(np.sqrt(np.clip(1 - (d @ a) ** 2 - b ** 2, 0, None)), b)
    turn = ref - np.arctan2(d @ ef, d @ ey)
    return float(np.degrees(np.angle(np.mean(np.exp(1j * turn))))), int(use.sum())


def elbow_turn(local, rest, fps, left=0.0, right=0.0):
    """A constant roll of each upper-arm sensor about the bone, forearm held, so that the elbow hinges forward."""
    said = []
    for side, value in (('left', left), ('right', right)):
        s, e, w, sign = _ARM[side]
        how = ''
        if value == 'auto':
            value, n = read_elbow_turn(local, rest, side)
            how = ' (measured, %d frames)' % n
            if not np.isfinite(value):
                said.append('%s: too few elbow bends to measure, left alone' % side)
                continue
        value = float(value)
        roll = R.from_rotvec(np.radians(sign * value) * unit(rest[e] - rest[s]))
        local = turn_segment(local, s, world_rotations(local)[s] * roll)
        said.append('%s %.1f deg%s' % (side, value, how))
    return local, '; '.join(said)


# ---- arm symmetry (works on the Shadow quaternions, before they become SMPL) ---------------------------------

def _ranges(text):
    return [tuple(int(v) for v in r.split(':')) for r in str(text).split(',')]


def arm_symmetry(quats37, positions, sym=None, relax=None, fit=None, save_fit=None, **dials):
    """correct_upper_arm_offset.py: per-arm offset fitted on stretches where the performer is symmetrical."""
    import correct_upper_arm_offset as arm
    saved = None
    if fit is not None:
        with np.load(fit) as z:
            saved = {k: np.asarray(z[k]) for k in z.files}
    elif sym is None or relax is None:
        if not dials:
            raise ValueError('arm_symmetry needs sym= and relax= frame ranges, or fit=, or dials')
        saved = dict(cl=np.zeros(3), cr=np.zeros(3))
    ranges = _ranges(sym) if saved is None else None
    rest = _ranges(relax)[0] if saved is None else None
    out, got = arm.correct(quats37, positions, ranges, rest, fit_override=saved,
                           **{k: float(v) for k, v in dials.items()})
    if save_fit:
        np.savez(save_fit, **got)
    size = [np.degrees(np.linalg.norm(got[k])) for k in ('cl', 'cr')]
    return out, 'upper arms L %.1f R %.1f deg%s' % (
        *size, ''.join(' %s=%s' % kv for kv in dials.items()))


ON_SHADOW = {'arm_symmetry': arm_symmetry}
ON_SMPL = {'segment_offset': segment_offset, 'elbow_turn': elbow_turn, 'shared_arch': shared_arch,
           'planted_arch': planted_arch}


def parse(text):
    """'elbow_turn left=23 right=auto' -> ('elbow_turn', {...}); a dict with a 'fix' key passes through."""
    if isinstance(text, dict):
        args = dict(text)
        name = args.pop('fix')
    else:
        words = text.split()
        name, args = words[0], {}
        for w in words[1:]:
            k, eq, v = w.partition('=')
            if not eq:
                raise ValueError('%r: expected name=value, got %r' % (text, w))
            args[k] = v
    if name not in ON_SHADOW and name not in ON_SMPL:
        raise ValueError('unknown correction %r; one of: %s' % (name, ', '.join([*ON_SHADOW, *ON_SMPL])))
    return name, args
