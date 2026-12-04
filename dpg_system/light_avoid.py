"""Geometry for steering light beams around a person.

Pure numpy, no dpg, so it can be simulated on its own (see eos_avoid in
eos_nodes.py for the node that drives the desk with it).

The person is a vertical capsule: the tracker's x/y, from (tracker z - below)
to (tracker z + above), radius r. A light is a fixture position F and a home
focus point H. Its beam is the segment F->T, where T is the focus actually
sent. When the beam F->H passes within r of the body axis, T slides
horizontally away from the person (keeping H's height) until the beam clears.
"""
import math
import re
import numpy as np


def parse_points(text):
    """'x y z, x y z ...' (any separators) -> (N, 3) array; None when empty."""
    if isinstance(text, (list, tuple, np.ndarray)):
        flat = np.asarray(text, dtype=float).ravel()
    else:
        nums = re.findall(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?', str(text))
        flat = np.array([float(n) for n in nums], dtype=float)
    n = len(flat) // 3
    if n == 0:
        return None
    return flat[:n * 3].reshape(n, 3)


def parse_axis_map(text):
    """'-z -x y' -> (index array, sign array). Bad text -> identity."""
    tokens = str(text).lower().replace(',', ' ').split()
    idx, sgn = [], []
    for tok in tokens[:3]:
        sign = -1.0 if tok.startswith('-') else 1.0
        axis = tok.lstrip('+-')
        if axis not in ('x', 'y', 'z'):
            return np.array([0, 1, 2]), np.ones(3)
        idx.append('xyz'.index(axis))
        sgn.append(sign)
    if len(idx) != 3:
        return np.array([0, 1, 2]), np.ones(3)
    return np.array(idx), np.array(sgn)


def segment_distance(p0, p1, q0, q1):
    """Closest distance between segments p0-p1 and q0-q1.

    Returns (distance, s, point_on_p, point_on_q), s the fraction along p.
    """
    d1 = p1 - p0
    d2 = q1 - q0
    r = p0 - q0
    a = float(d1 @ d1)
    e = float(d2 @ d2)
    f = float(d2 @ r)
    eps = 1e-12
    if a <= eps and e <= eps:
        return float(np.linalg.norm(r)), 0.0, p0, q0
    if a <= eps:
        s = 0.0
        t = min(max(f / e, 0.0), 1.0)
    else:
        c = float(d1 @ r)
        if e <= eps:
            t = 0.0
            s = min(max(-c / a, 0.0), 1.0)
        else:
            b = float(d1 @ d2)
            denom = a * e - b * b
            s = min(max((b * f - c * e) / denom, 0.0), 1.0) if denom > eps else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = min(max(-c / a, 0.0), 1.0)
            elif t > 1.0:
                t = 1.0
                s = min(max((b - c) / a, 0.0), 1.0)
    cp = p0 + d1 * s
    cq = q0 + d2 * t
    return float(np.linalg.norm(cp - cq)), s, cp, cq


def _project_to_plane(f, p, z):
    """Where the ray from f through p meets height z (p is held below f)."""
    p = np.array(p, dtype=float)
    if p[2] > f[2] - 0.05:
        p[2] = f[2] - 0.05
    k = (f[2] - z) / (f[2] - p[2])
    return f + (p - f) * k


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class BeamAvoider:
    """Steers each light's focus around the shadow the person casts.

    Seen from a fixture, the body (dilated by the clearance radius) blocks a
    patch of the focus plane -- its shadow. A focus inside the patch puts the
    beam on the person. While a light's home is in the patch, its focus sits on
    the patch's EDGE, at an angle theta around the patch's centre, and theta
    turns toward the edge point nearest home at no more than turn_rate. So when
    someone walks through a beam the focus slides round the edge of their
    shadow -- the short way -- instead of jumping across them, and lands back
    on home as the shadow leaves it. The edge is always clear of the body, so
    whatever theta is doing, the beam is not on the person (unless the edge is
    farther than max_offset).
    """

    def __init__(self):
        # light index -> {'theta': angle round the shadow centre, 'pos': focus}
        self.state = {}

    def reset(self):
        self.state = {}

    def solve(self, fixtures, homes, person, radius, below, above,
              max_offset=4.0, overhead=6.0, dt=None, turn_rate=math.radians(270),
              swing_speed=4.0, return_speed=3.0):
        """Focus points for every light.

        fixtures: (N,3) or None (None: each light hangs `overhead` above its home,
                  so its beam is vertical)
        homes:    (N,3)
        person:   (3,) tracker position, (M,3) for several people, or None
                  (no one to avoid). Every beam has to clear every body.
        dt, turn_rate: seconds since the last solve and radians/second the
                  focus may travel round the shadow; dt None means no limit.
        swing_speed: m/s cap on the focus as it travels round the shadow.
        return_speed: m/s the focus glides back to home once home is clear.
        Returns (targets (N,3), state (N,) int: 0 home, 1 dodging, 2 could not
        clear within max_offset).
        """
        turn_limit = math.pi if dt is None else max(turn_rate * dt, 0.0)
        swing_step = 1e9 if dt is None else max(swing_speed * dt, 0.0)
        max_step = 1e9 if dt is None else max(return_speed * dt, 1e-4)
        homes = np.asarray(homes, dtype=float)
        n = len(homes)
        targets = homes.copy()
        state = np.zeros(n, dtype=int)
        if person is None or radius <= 0:
            self.state = {}
            return targets, state
        people = np.atleast_2d(np.asarray(person, dtype=float))
        if len(people) == 0:
            self.state = {}
            return targets, state
        bodies = [(p - np.array([0.0, 0.0, below]), p + np.array([0.0, 0.0, above])) for p in people]

        for i in range(n):
            h = homes[i]
            f = fixtures[i] if fixtures is not None else h + np.array([0.0, 0.0, overhead])
            z = h[2]

            def blocked(p):
                for lo_, hi_ in bodies:
                    d, _, _, _ = segment_distance(f, p, lo_, hi_)
                    if d < radius:
                        return True
                return False

            home_blocked = blocked(h)
            if not home_blocked and i not in self.state:
                continue

            # With several people, the focus goes round the shadow of one of
            # them -- the one it is already dodging while that one still
            # blocks the home, otherwise the one nearest the home beam. Every
            # candidate focus is still tested against all the bodies, so a
            # dodge round one person never lands it on another.
            dists = [segment_distance(f, h, lo_, hi_)[0] for lo_, hi_ in bodies]
            prev = self.state.get(i)
            who = prev.get('who') if prev is not None else None
            if who is None or who >= len(bodies) or (dists[who] >= radius and min(dists) < radius):
                who = int(np.argmin(dists))
            handover = None
            if prev is not None and prev.get('who') != who:
                # switching to dodge someone else: start round their shadow
                # from where the focus already is, not from scratch
                handover = prev['pos']
                self.state.pop(i, None)
            body_lo, body_hi = bodies[who]

            # Shadow centre (where the middle of the body lands, seen from f)
            # and spine (where the body's axis lands).
            c = _project_to_plane(f, 0.5 * (body_lo + body_hi), z)
            s0 = _project_to_plane(f, body_lo, z)
            s1 = _project_to_plane(f, body_hi, z)
            c[2] = s0[2] = s1[2] = z

            # Goal: the point of the shadow's edge nearest home -- out from
            # the nearest point of the spine, by the clearance as it is
            # magnified on the floor at that depth. (Not "out from the
            # centre": a slanted light's shadow is long, and for a home near
            # its middle that would send the focus to the far end.)
            _, _, _, q = segment_distance(h, h, s0, s1)
            span = float(np.linalg.norm(s1 - s0))
            frac = float(np.linalg.norm(q - s0)) / span if span > 1e-9 else 0.5
            qz = body_lo[2] + frac * (body_hi[2] - body_lo[2])
            rq = radius * (f[2] - z) / max(f[2] - min(qz, f[2] - 0.05), 1e-3)
            out = h - q
            out[2] = 0.0
            on = math.hypot(out[0], out[1])
            out_n = out / on if on > 1e-9 else np.zeros(3)
            # Near the spine the direction out of it is noise (tracker jitter
            # flips it), so there lean toward the spine's side the focus is
            # already on: a stable choice, and still a sideways one when
            # someone walks straight down the beam. For a beam straight down
            # the spine is a point and has no sides: hold (see the turn below).
            st = self.state.get(i)
            spine = s1 - s0
            span = math.hypot(spine[0], spine[1])
            certainty = min(on / (0.5 * rq), 1.0)
            point_shadow = span < 0.05 * rq
            if certainty < 1.0 and not point_shadow:
                perp = np.array([-spine[1], spine[0], 0.0]) / span
                ref = (st['pos'] - q) if st is not None else out
                if float(ref[0] * perp[0] + ref[1] * perp[1]) < 0.0:
                    perp = -perp
                out_n = certainty * out_n + (1.0 - certainty) * perp
                out_n = out_n / max(math.hypot(out_n[0], out_n[1]), 1e-9)
            elif on <= 1e-9:
                beam = h - f
                side = np.array([-beam[1], beam[0], 0.0])
                sn = math.hypot(side[0], side[1])
                out_n = side / sn if sn > 1e-6 else np.array([1.0, 0.0, 0.0])
            goal = q + out_n * rq
            g = goal - c
            theta_goal = math.atan2(g[1], g[0])

            def edge(theta):
                """Distance from c to the shadow's edge along theta (None: beyond max)."""
                u = np.array([math.cos(theta), math.sin(theta), 0.0])
                lo, hi = 0.0, min(radius, max_offset)
                while blocked(c + u * hi):
                    if hi >= max_offset:
                        return None, u
                    lo, hi = hi, min(hi * 2.0, max_offset)
                for _ in range(14):
                    mid = 0.5 * (lo + hi)
                    if blocked(c + u * mid):
                        lo = mid
                    else:
                        hi = mid
                return hi, u

            if st is None and handover is not None:
                hv = handover - c
                theta = math.atan2(hv[1], hv[0]) if math.hypot(hv[0], hv[1]) > 1e-6 else theta_goal
            elif st is None:
                theta = theta_goal
            else:
                theta = st['theta']
                diff = _wrap(theta_goal - theta)
                # Angular limit, and a linear one: round a long shadow's far
                # end a fixed turn rate would whip the focus faster than a
                # head can pan.
                reach = max(math.hypot(st['pos'][0] - c[0], st['pos'][1] - c[1]), 0.25)
                max_turn = min(turn_limit, swing_step / reach)
                if point_shadow:
                    # Beam straight down: standing on the home spot, turn only
                    # as fast as home is clearly to one side of the person, so
                    # jitter does not spin the focus round them.
                    max_turn *= certainty
                if abs(diff) > max_turn:
                    if abs(diff) > math.radians(100):
                        # Far to go: take the way round with the shorter edge,
                        # not just the smaller angle -- the shadow is long.
                        other = diff - math.copysign(2.0 * math.pi, diff)
                        if self._path_cost(edge, theta, other) < self._path_cost(edge, theta, diff):
                            diff = other
                    diff = math.copysign(max_turn, diff)
                theta = _wrap(theta + diff)

            if not home_blocked:
                # Home is clear. Once the focus is round on home's side of
                # the shadow, glide straight back (that line stays outside a
                # convex shadow), then let go.
                if st is not None and abs(_wrap(theta_goal - theta)) < math.radians(30):
                    pos = st['pos']
                    step = h - pos
                    dist = float(np.linalg.norm(step))
                    if dist <= max_step:
                        self.state.pop(i, None)
                        continue
                    pos = pos + step * (max_step / dist)
                    if not blocked(pos):
                        self.state[i] = {'theta': theta, 'pos': pos, 'who': who}
                        targets[i] = pos
                        state[i] = 1
                        continue
                elif st is None:
                    continue

            rho, u = edge(theta)
            if rho is None:
                # Another person's shadow fills this direction (or the shadow
                # is longer than max_offset): look either side, nearest
                # direction first, for an edge that is clear.
                for step in range(1, 13):
                    for sign in (1.0, -1.0):
                        t2 = _wrap(theta + sign * step * math.radians(15))
                        r2, u2 = edge(t2)
                        if r2 is not None:
                            theta, rho, u = t2, r2, u2
                            break
                    if rho is not None:
                        break
            if rho is None:
                pos = c + u * max_offset
                state[i] = 2
            else:
                pos = c + u * rho
                state[i] = 1
            pos[2] = z
            self.state[i] = {'theta': theta, 'pos': pos, 'who': who}
            targets[i] = pos
        return targets, state

    @staticmethod
    def _path_cost(edge, theta, delta, samples=5):
        total = 0.0
        for k in range(1, samples + 1):
            rho, _ = edge(theta + delta * k / samples)
            total += rho if rho is not None else 1e3
        return total * abs(delta)


# --- simple modes ----------------------------------------------------------
# Flat, floor-plane behaviours: no fixture positions, no shadow geometry. Each
# returns (targets (N,3), state (N,) int); targets sit at height z.

def mirror_targets(n, person, centre, z):
    """Every light on the tracker's mirror image through centre (x, y)."""
    p = np.array([2.0 * centre[0] - person[0], 2.0 * centre[1] - person[1], z])
    return np.tile(p, (n, 1)), np.ones(n, dtype=int)


def ring_targets(n, person, radius, z, rotation_deg=0.0):
    """Light k at angle rotation + 360*k/n on a circle round the tracker."""
    a = math.radians(rotation_deg) + 2.0 * math.pi * np.arange(n) / max(n, 1)
    t = np.stack([person[0] + radius * np.cos(a), person[1] + radius * np.sin(a), np.full(n, z)], axis=1)
    return t, np.ones(n, dtype=int)


def offset_targets(n, person, offset_xy, z):
    """Every light on the tracker plus a fixed (dx, dy)."""
    p = np.array([person[0] + offset_xy[0], person[1] + offset_xy[1], z])
    return np.tile(p, (n, 1)), np.ones(n, dtype=int)


class PushAway:
    """Homes on the floor; a home within radius of a tracker (in plan) is
    pushed straight out to the radius. With several trackers the spot is
    pushed out of each one's circle in turn, a few rounds, so it settles clear
    of all of them where it can. Push directions are remembered per light and
    tracker, so someone standing right on a home spot does not make that light
    flicker from side to side with tracker jitter."""

    def __init__(self):
        self.sides = {}             # (light, tracker) -> unit 2D vector
        self.amounts = np.zeros(0)  # per light, 0 not pushed .. 1 tracker on the home

    def reset(self):
        self.sides = {}

    def solve(self, homes, person, radius):
        """person: (3,), (M,3) or None. amounts combine the trackers as
        1 - prod(1 - a_k): one tracker on the home gives 1, and two half-way
        trackers push harder (0.75) than either alone."""
        homes = np.asarray(homes, dtype=float)
        targets = homes.copy()
        state = np.zeros(len(homes), dtype=int)
        self.amounts = np.zeros(len(homes))
        if person is None or radius <= 0:
            self.sides = {}
            return targets, state
        people = np.atleast_2d(np.asarray(person, dtype=float))
        if len(people) == 0:
            self.sides = {}
            return targets, state
        for i, h in enumerate(homes):
            # how hard each tracker pushes this light: from its home
            keep = 1.0
            for k, p in enumerate(people):
                dist = math.hypot(h[0] - p[0], h[1] - p[1])
                if dist < radius:
                    keep *= dist / radius
                else:
                    self.sides.pop((i, k), None)
            self.amounts[i] = 1.0 - keep
            if keep >= 1.0:
                continue
            # where it goes: out of every circle it is in
            t = np.array([h[0], h[1]])
            for _ in range(4):
                moved = False
                for k, p in enumerate(people):
                    d = t - p[:2]
                    dist = math.hypot(d[0], d[1])
                    if dist >= radius - 1e-9:
                        continue
                    side = self.sides.get((i, k))
                    if dist > 0.25 * radius or side is None:
                        side = d / dist if dist > 1e-6 else np.array([1.0, 0.0])
                    self.sides[(i, k)] = side
                    t = p[:2] + side * radius
                    moved = True
                if not moved:
                    break
            targets[i, 0], targets[i, 1] = t
            state[i] = 1
        return targets, state


# blue (not pushed) .. red (fully pushed), evenly spaced, as Eos red/green/blue 0-100
PUSH_COLOURS = np.array([
    [0.0,   0.0,   100.0],   # blue
    [0.0,   100.0, 100.0],   # turquoise
    [0.0,   100.0, 0.0],     # green
    [100.0, 100.0, 0.0],     # yellow
    [100.0, 50.0,  0.0],     # orange
    [100.0, 0.0,   0.0],     # red
])


def push_colour(amount):
    """0..1 -> [red, green, blue] 0-100, linear between the PUSH_COLOURS stops."""
    x = min(max(float(amount), 0.0), 1.0) * (len(PUSH_COLOURS) - 1)
    k = min(int(x), len(PUSH_COLOURS) - 2)
    f = x - k
    return PUSH_COLOURS[k] * (1.0 - f) + PUSH_COLOURS[k + 1] * f
