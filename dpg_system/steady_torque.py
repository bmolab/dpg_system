"""
Steady torque ('steady'): joint torques from sensor data without the shaking.

Selected with torque_method = 'steady'.  The standard method treats all the
weight below a joint as one point, takes its acceleration through a chain of
smoothers, and then averages the result over some 200 ms wherever the effort
is low.  This one asks at every step what a body, its muscles and the floor
could really have done:

  * Every segment has its own weight and its own resistance to turning.
  * The chest sensor sits between the pecs and moves with them, so how the
    ribcage turns is read from the shoulder blades, waist and head; the chest
    sensor only says where it settles.  (_Body)
  * Movement comes from Kalman filters that follow position, speed and
    acceleration together.  A calm and a quick one run side by side: where they
    keep disagreeing in one direction the movement is real and the quick one is
    believed; where they tremble, the calm one.  (_Movement)
  * A planted foot does not shake.  What it seems to do is error, and is taken
    off its leg, and off the body's bobbing.  (_PlantedLeg, _Push)
  * The floor stops a landing foot sideways too, by friction; otherwise the hip
    is charged with that work.  (_foot_friction)
  * How the feet share the weight changes no faster than it can.  (_Share, _Place)
  * What is left is followed as far as it moves more than sensor noise would
    move it.  (_NoiseFollower)

Past frames only.  Made for contact_method = 'shared_body', whose belief about
which foot is down drives the floor parts; with another contact method only the
movement and noise parts work.

How it was found, and what was tried and dropped, is in
logodds_evaluator/PIPELINE_INVESTIGATION_NOTES.md (2026-12-28 to 12-30).
Rates and weights were tuned at 100 frames a second and are converted for others.
"""
import math

import numpy as np

G = 9.81
N = 22
PARENT = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])
SUB = np.zeros((N, N))                  # SUB[j, k] = 1 when segment k hangs from joint j
for _k in range(N):
    _j = _k
    while _j >= 0:
        SUB[_j, _k] = 1.0
        _j = PARENT[_j]
BONES = SUB.T.copy()                    # BONES[j, k] = 1 when the bone to k lies between root and j
BONES[:, 0] = 0.0

FEET = ((28, 10), (29, 11))             # heel, ball
LEGS = np.array([[1, 4, 7, 10], [2, 5, 8, 11]])
TRUNK = [3, 6, 9, 12]
HIPS = [1, 2]
LIMBS = [4, 5, 13, 14, 16, 17, 18, 19, 20, 21]

# Nm: jitter of the unsmoothed torque in quiet standing, per joint, at 75 kg
NOISE = np.array([3.82, 2.16, 2.16, 1.86, 1.14, 1.14, 1.39, 0.22, 0.22, 1.22, 0.05,
                  0.05, 0.19, 0.51, 0.51, 0.09, 0.45, 0.45, 0.11, 0.11, 0.05, 0.05])

# spread of weight around a segment's centre as a share of its length: side to
# side, front to back, round the long axis (de Leva 1996)
SPREAD = {1: (.329, .329, .149), 4: (.255, .249, .103), 7: (.257, .245, .124),
          16: (.285, .269, .158), 18: (.276, .265, .121)}
CHILD = {1: 4, 2: 5, 4: 7, 5: 8, 7: 10, 8: 11, 16: 18, 17: 19, 18: 20, 19: 21}
BOXES = {0: (.32, .20, .16), 3: (.29, .19, .13), 6: (.30, .20, .13),   # m: width, depth, height
         9: (.32, .21, .18), 12: (.11, .11, .09), 15: (.15, .19, .23)}

_NEXT, _LAST = [1, 2, 0], [2, 0, 1]


def _cross(a, b):
    return a[..., _NEXT] * b[..., _LAST] - a[..., _LAST] * b[..., _NEXT]


def _log(R):
    """small turn vectors of (n, 3, 3) rotations"""
    r = R.reshape(-1, 9)
    v = .5 * (r[:, [7, 2, 3]] - r[:, [5, 6, 1]])
    s = np.sqrt(np.einsum('ij,ij->i', v, v))
    c = .5 * (r[:, 0] + r[:, 4] + r[:, 8] - 1.0)
    return v * np.where(s > 1e-7, np.arctan2(s, c) / np.maximum(s, 1e-7), 1.0)[:, None]


def _exp(v):
    a = np.maximum(np.sqrt(np.einsum('ij,ij->i', v, v)), 1e-12)
    c = np.cos(a)
    k = v * (np.sin(a) / a)[:, None]
    out = (v[:, :, None] * (v * ((1.0 - c) / (a * a))[:, None])[:, None, :]).reshape(-1, 9)
    out[:, [0, 4, 8]] += c[:, None]
    out[:, [7, 2, 3]] += k
    out[:, [5, 6, 1]] -= k
    return out.reshape(-1, 3, 3)


def spread_vectors(pos, rot):
    """(22, 3, 3): six small weights per segment, at plus and minus three
    vectors in the segment's own frame, stand for its resistance to turning.
    pos, rot: any pose (a bone is the same in its own frame in every pose)."""
    out = np.zeros((N, 3, 3))
    for k in range(N):
        like = k if k in SPREAD else k - 1
        if like in SPREAD:
            start = pos[28 + (k == 8)] if like == 7 else pos[k]
            bone = rot[k].T @ (pos[CHILD[k]] - start)
            length = np.linalg.norm(bone)
            axis = bone / max(length, 1e-9)
            radius = np.array(SPREAD[like]) * (.26 if like == 7 else length)
        elif k in (20, 21):
            axis = rot[k].T @ (pos[22 + (k == 21)] - pos[k])
            axis = axis / max(np.linalg.norm(axis), 1e-9)
            radius = np.array([.054, .044, .035])
        else:                                # trunk, neck, head, toes: solid boxes
            w, d, h = BOXES.get(k, (.12, .09, .09))
            axis = np.array([0.0, 1.0, 0.0])
            radius = np.sqrt(np.array([h * h + d * d, h * h + w * w, w * w + d * d]) / 12)
        b = np.cross(axis, [0, 0, 1.0] if abs(axis[2]) < .8 else [1.0, 0, 0])
        b /= np.linalg.norm(b)
        c = np.cross(axis, b)
        along = np.maximum((np.sum(radius ** 2) - 2 * radius ** 2) / 2, 0)
        for i, (e, s) in enumerate(zip((b, c, axis), along)):
            out[k, i] = e * np.sqrt(3 * s)
    return out


class _Body:
    """The body as the sensors show it, twice: `free` with only the chest and
    single wild frames corrected, for the Kalman filters, and `held` without
    what muscles could not have done, for pelvis, ankles, feet and head.

    held: a sensor slips on the skin by about `slip` degrees.  Beyond the rate
    where making that turn would take a joint more than a third of its
    strength, a change is more likely slip than movement."""
    BLADES, WAIST = .8, .1
    WITNESS = [13, 14, 0]                    # shoulder blades, waist
    BESIDE = [9, 6, 3, 12]                   # joints the suit fills in around the chest
    HOW_FAR = np.array([1.0, .7, .35, .5])
    LEAD = .4                                # gives back part of the delay
    SETTLE, AGREE = 2.0, .08                 # Hz, s: chest

    def __init__(self, dt, strength, own_inertia, mass, tracker_place):
        self.dt, self.mass, self.own = dt, mass, own_inertia
        self.settle = 1 - math.exp(-2 * math.pi * self.SETTLE * dt)
        self.agree = 1 - math.exp(-dt / self.AGREE)
        self.adapt = 1 - (1 - .35) ** (dt / .01)
        slip = np.radians(np.where(np.isin(np.arange(N), TRUNK), 1.5, .6))
        tau = np.linalg.norm(strength[:N], axis=1) / 3 ** .5 / 3
        tau[0] = tau[1:4].sum()              # the pelvis is turned by both hips and the lower back
        self.stiff = tau / slip
        self.weight_below = SUB @ mass
        # A slip of the thigh sensor moves the whole body sideways by slip x
        # distance to the tracker; the floor cannot push it that fast.
        self.travel = None
        if tracker_place == 'right_thigh':
            self.travel = 1 - math.exp(-math.sqrt(G / 3 / (math.radians(.6) * .16)) * dt)
        self.chest = self.R1 = None
        self.both = self.apart = 0.0

    def _ribcage(self, rot):
        if self.chest is None:
            self.chest = rot[9].copy()
        else:
            w = _log(rot[self.WITNESS] @ self.last)
            m, d = (w[0] + w[1]) / 2, (w[0] - w[1]) / 2
            # what the blades share is the ribcage, what sets them apart each one's own arm
            self.both += self.agree * (m @ m - self.both)
            self.apart += self.agree * (d @ d - self.apart)
            s = max(self.both - self.apart, 0.0) / max(self.both, 1e-12)
            P = _exp((s * self.BLADES * m + self.WAIST * w[2])[None])[0] @ self.chest
            self.chest = _exp(self.settle * _log((rot[9] @ P.T)[None]))[0] @ P
        self.last = rot[self.WITNESS].transpose(0, 2, 1)
        d = _log((self.chest @ rot[9].T)[None])
        out = rot.copy()
        out[self.BESIDE] = _exp(self.HOW_FAR[:, None] * d) @ rot[self.BESIDE]
        return out

    def step(self, pos, rot, seg):
        """-> (free, held), each (joint positions, rotations, segment centres)"""
        target = self._ribcage(rot)
        if self.R1 is None:
            self.R1 = np.concatenate([target, target])     # free, held
            self.R2 = target.copy()
            self.s = np.full(2 * N, .01 ** 2)
            self.a = self.b = pos[0, [0, 2]].copy()
        else:
            weighed = self.mass[:, None] * seg
            inertia = 2 / 3 * np.maximum(
                SUB @ (weighed * seg).sum(1) - 2 * (pos * (SUB @ weighed)).sum(1)
                + self.weight_below * (pos * pos).sum(1), 0) + self.own + 1e-4
            follow = 1 - np.exp(-np.sqrt(self.stiff / inertia) * self.dt)
            r = _log(np.concatenate([target, target]) @ self.R1.transpose(0, 2, 1))
            q = np.einsum('ij,ij->i', r, r)
            k = 4 * self.s / (4 * self.s + q)              # one frame that jumps away counts little
            self.s += self.adapt * (np.minimum(q, .09) + 9e-6 - self.s)
            k[N:] *= follow
            self.R1 = _exp(k[:, None] * r) @ self.R1
            self.R2 = _exp(follow[:, None] * _log(self.R1[N:] @ self.R2.transpose(0, 2, 1))) @ self.R2
        held = _exp(self.LEAD * _log(self.R1[N:] @ self.R2.transpose(0, 2, 1))) @ self.R2

        # the same bones, put together again
        raw_t = rot.transpose(0, 2, 1)
        bone = raw_t[PARENT[1:]] @ (pos[1:] - pos[PARENT[1:]])[:, :, None]
        centre = raw_t @ (seg - pos)[:, :, None]
        root = pos[0]
        if self.travel is not None:
            h = pos[0, [0, 2]]
            self.a = self.a + self.travel * (h - self.a)
            self.b = self.b + self.travel * (self.a - self.b)
            x, z = self.b + self.LEAD * (self.a - self.b)
            root = np.array([x, pos[0, 1], z])
        out = []
        for R, start in ((self.R1[:N], pos[0]), (held, root)):
            step = np.zeros((N, 3))
            step[1:] = (R[PARENT[1:]] @ bone)[:, :, 0]
            p = start + BONES @ step
            out.append((p, R, p + (R @ centre)[:, :, 0]))
        return out


class _Movement:
    """The part of the torques that moves the weights.  Every segment is
    followed as its centre and three spread vectors (N x 4 x 3)."""
    # joints, calm Hz, quick Hz, s of agreement
    GROUPS = ((TRUNK, 4., 10., .06), (HIPS, 6., 12., .06), (LIMBS, 6., 14., .04))
    PLAIN = [0, 7, 8, 10, 11, 15]            # pelvis, ankles, feet, head: parabola through five frames
    JITTER = .0004                           # m, ordinary frame-to-frame sensor jitter

    def __init__(self, dt, mass):
        self.dt, self.mass = dt, mass
        self.W = np.repeat(mass[:, None], 4, 1) * [1, 1 / 3, 1 / 3, 1 / 3]
        gains = [kalman_gain(dt, f) for _, calm, quick, _ in self.GROUPS for f in (calm, quick)]
        self.K = np.array([K for _, K in gains])
        self.A = np.array([F - np.outer(K, F[0]) for F, K in gains])
        self.S = None
        self.joints = np.concatenate([g[0] for g in self.GROUPS])
        self.calm = np.concatenate([np.full(len(g[0]), 2 * i) for i, g in enumerate(self.GROUPS)])
        self.g = np.concatenate([np.full(len(g[0]), 1 - math.exp(-dt / g[3])) for g in self.GROUPS])
        self.mean, self.power = np.zeros((len(self.joints), 3)), np.full(len(self.joints), 1e-9)
        self.share = np.zeros(len(self.joints))
        t = np.arange(-2., 3.)
        self.V = np.stack([np.ones(5), t, t * t / 2], 1)
        self.left = np.eye(5) - self.V @ np.linalg.pinv(self.V)      # what a parabola leaves over
        self.VV = np.einsum('fa,fb->fab', self.V, self.V).reshape(5, 9)
        self.past = None

    def _torque(self, Z, a, pos):
        """torque at every joint from the weights' places Z and accelerations a (..., 22, 4, 3)"""
        f = self.W[:, :, None] * a
        turn = _cross(Z, f).sum(-2)
        return SUB @ turn - _cross(pos, SUB @ f[..., 0, :])

    def _parabola(self, Z):
        """Acceleration over the last five frames.  A frame the other four do
        not support counts less; a real impact bends the path for good."""
        flat = Z.reshape(1, -1)
        if self.past is None:
            self.past = np.repeat(flat, 5, 0)
        else:
            self.past = np.concatenate([self.past[1:], flat])
        e = (self.left @ self.past).reshape(5, N, 4, 3)
        e2 = np.einsum('fkpc,fkpc,p->fk', e, e, [1, 1 / 3, 1 / 3, 1 / 3])
        lever = np.diag(self.left)[:, None]
        rest = np.maximum(e2.sum(0) - e2 / lever, 0) * 4 + 9 * self.JITTER ** 2
        w = rest / (rest + e2 / lever ** 2 * .25)
        w = w / w.max(0)
        row = np.linalg.solve((w.T @ self.VV).reshape(N, 3, 3),
                              np.repeat([[[0.], [0.], [1.]]], N, 0))[:, :, 0]
        c = w * (self.V @ row.T)
        return np.einsum('fk,fkp->kp', c, self.past.reshape(5, N, 12)).reshape(N, 4, 3) / self.dt ** 2

    def step(self, free, held, spread, shift):
        """free, held: from _Body; shift: per leg, how far it only seems to have moved"""
        (pos, R, seg), (hpos, hR, hseg) = free, held
        v = spread @ R.transpose(0, 2, 1)
        Z = np.concatenate([seg[:, None], v], 1)
        if shift is not None:
            pos = pos.copy()
            for J, d in zip(LEGS, shift):
                Z[J, 0] -= d
                pos[J] -= d
        z = Z.reshape(1, 1, -1)
        if self.S is None:
            self.S = np.zeros((len(self.A), 3, z.size))
            self.S[:, 0] = z[0]
        self.S = self.A @ self.S + self.K[:, :, None] * z
        T = self._torque(Z, self.S[:, 2].reshape(-1, N, 4, 3), pos)
        calm = T[self.calm, self.joints]
        d = T[self.calm + 1, self.joints] - calm
        self.mean += self.g[:, None] * (d - self.mean)
        self.power += self.g * ((d * d).sum(1) - self.power)
        self.share = np.minimum(1., (self.mean ** 2).sum(1) / self.power)

        H = np.concatenate([hseg[:, None], spread @ hR.transpose(0, 2, 1)], 1)
        out = self._torque(H, self._parabola(H), hpos)
        out[self.joints] = calm + self.share[:, None] * d
        return out

    def leg(self, side):
        """place and acceleration of one leg's weights as the hip's filter sees them"""
        s = self.share[len(TRUNK) + side]
        c, q = (self.S[i].reshape(3, N, 4, 3)[:, LEGS[side]] for i in (2, 3))
        m = (1 - s) * c + s * q
        return m[0], m[2]


def kalman_gain(dt, hz):
    from scipy.linalg import solve_discrete_are
    F = np.array([[1, dt, dt * dt / 2], [0, 1, dt], [0, 0, 1]])
    u = np.array([dt ** 3 / 6, dt ** 2 / 2, dt])
    H, R = np.array([[1., 0, 0]]), np.array([[1 / dt]])
    P = solve_discrete_are(F.T, H.T, (2 * np.pi * hz) ** 6 * np.outer(u, u) / dt, R)
    return F, (P @ H.T / (H @ P @ H.T + R))[:, 0]


class _PlantedLeg:
    """A standing leg is measured from the floor up.  Only the movement of a
    trusted foot is gathered, and forgotten at LEAK Hz, so nothing jumps when a
    foot leaves.  A foot that is really under way is not shaking."""
    LEAK, SETTLE, STILL = 1.5, .05, .3       # Hz, s, m/s

    def __init__(self, dt):
        self.dt, self.keep = dt, math.exp(-2 * math.pi * self.LEAK * dt)
        self.g, self.gv = 1 - math.exp(-dt / self.SETTLE), 1 - .8 ** (dt / .01)
        self.last = None

    def step(self, pos, down):
        p = pos[[28, 10, 29, 11]].reshape(2, 2, 3)
        if self.last is None:
            self.last, self.w = p, np.zeros(2)
            self.shift, self.v = np.zeros((2, 3)), np.zeros((2, 3))
        self.w = np.minimum(down, self.w + self.g * (down - self.w))
        up = p[:, :, 1]
        low = np.exp(-((up - up.min(1, keepdims=True)) / .02) ** 2)     # heel or ball, whichever stands
        d = ((p - self.last) * low[:, :, None]).sum(1) / low.sum(1)[:, None]
        self.last = p
        self.v += self.gv * (d / self.dt - self.v)
        w = self.w / (1 + (self.v * self.v).sum(1) / self.STILL ** 2)
        self.shift = self.keep * self.shift + w[:, None] * d
        return self.shift


class _Push:
    """How strongly the floor pushes, from the body's up-down acceleration,
    with the standing foot as a witness: it cannot bob.  A quick change is
    believed as far as the tracker and the standing leg both show it.  Which
    foot stands comes from the contact method, never from the push itself:
    that would feed back."""
    CALM, QUICK, AGREE, REST, SETTLE, MOST = 4., 8., .1, 1.5, .05, 3.

    def __init__(self, dt):
        self.dt = dt
        gains = [kalman_gain(dt, f) for f in (self.CALM, self.QUICK)]
        self.K = np.array([K for _, K in gains])
        self.A = np.array([F - np.outer(K, F[0]) for F, K in gains])
        self.g, self.gs = 1 - math.exp(-dt / self.AGREE), 1 - math.exp(-dt / self.SETTLE)
        self.S, self.a, self.e = None, 1e-6, 1e-6
        self.w, self.ref = [0., 0.], None

    def step(self, height, pos, down):
        low = [-.01 * math.log(math.exp(-pos[h, 1] / .01) + math.exp(-pos[b, 1] / .01)) for h, b in FEET]
        if self.S is None:
            self.ref = list(low)
            self.S = np.zeros((2, 3, 3))
            self.S[:, 0] = height
        t = 0.
        for i in (0, 1):
            self.w[i] = min(down[i], self.w[i] + self.gs * (down[i] - self.w[i]))
            self.ref[i] += (1 - math.exp(-(2 * math.pi * self.REST + (1 - self.w[i]) * 60.) * self.dt)) * (low[i] - self.ref[i])
            t += self.w[i] * (low[i] - self.ref[i])
        W = self.w[0] + self.w[1]
        # the height by the tracker, by both, by the leg
        z = np.array([height, height - t / (1 + W), height - t / max(W, 1e-6) * max(self.w)])
        self.S = self.A @ self.S + self.K[:, :, None] * z
        (c0, c1, c2), (q0, q1, q2) = self.S[:, 2].tolist()
        d0, d2 = q0 - c0, q2 - c2
        self.a += self.g * (d0 * d2 - self.a)
        self.e += self.g * ((d0 * d0 + d2 * d2) / 2 - self.e)
        share = min(max(self.a, 0.) / max(self.e, 1e-9), 1.) ** 3
        return min(max(1 + (c1 + share * (q1 - c1)) / G, 0.), self.MOST)


class _Place:
    """Where the push sits under each foot, heel or ball, changes over OVER s:
    the ankle has to change its effort.  Remembered in proportion to the load."""
    OVER = .06

    def __init__(self, dt):
        self.g, self.heel, self.all = 1 - math.exp(-dt / self.OVER), [0., 0.], [0., 0.]

    def step(self, load):
        for f, (h, b) in enumerate(FEET):
            heel, F = float(load[h]), float(load[h] + load[b])
            self.heel[f] += self.g * (heel - self.heel[f])
            self.all[f] += self.g * (F - self.all[f])
            if F > 0 and self.all[f] > 0:
                load[h] = F * self.heel[f] / self.all[f]
                load[b] = F - load[h]
        return load


class _Share:
    """What the weight sharing is told.  The body's sideways acceleration
    throws the balance point far, so it is averaged over SWAY s.  A foot that
    stays in its place keeps its part of the belief for KEEP s; as soon as a
    foot moves or rises, the belief moves with it."""
    SWAY, KEEP = .08, .15

    def __init__(self, dt):
        self.dt, self.g = dt, 1 - math.exp(-dt / self.SWAY)
        self.gv, self.fall, self.rise = (1 - (1 - a) ** (dt / .01) for a in (.4, .2, .01))
        self.acc = self.belief = None

    def step(self, pos, stories, body_acc):
        a, p = np.array(body_acc, float), np.array(stories, float)
        self.acc = a if self.acc is None else self.acc + self.g * (a - self.acc)
        q = pos[[28, 10, 29, 11]].reshape(2, 2, 3)
        foot, low = (q[:, 0] + q[:, 1]) / 2, q[:, :, 1].min(1)
        if self.belief is None:
            self.belief, self.foot, self.v, self.low = p, foot, np.zeros(2), low.copy()
        step = foot - self.foot
        self.v += self.gv * (np.sqrt((step * step).sum(1)) / self.dt - self.v)
        self.foot = foot
        self.low += np.where(low < self.low, self.fall, self.rise) * (low - self.low)
        go = float(((self.v / .35) ** 2 + ((low - self.low) / .03) ** 2).max())
        go /= 1 + go                         # 0: both feet on their place, 1: a foot is under way
        self.belief = self.belief + (1 - math.exp(-self.dt / (self.KEEP * (1 - go) + .005))) * (p - self.belief)
        self.belief /= self.belief.sum()
        return self.belief, self.acc


class _NoiseFollower:
    """Follow the torque as far as it moves more than sensor noise would."""
    FLOOR, TRUST, HOLD, KEEP = .05, 20., .6, .9

    def __init__(self, dt, noise):
        self.n2, self.frames = self.TRUST * noise ** 2, dt / .01
        self.hold, self.keep = 1 - (1 - self.HOLD) ** self.frames, self.KEEP ** self.frames
        self.x, self.E = None, 0.

    def step(self, y):
        if self.x is None:
            self.x, self.e = y.copy(), np.zeros(y.shape)
            return y
        d = y - self.x
        self.e += self.hold * (d - self.e)   # a change that keeps its direction counts, ringing cancels
        self.E = np.maximum((self.e * self.e).sum(-1), self.keep * self.E)
        g = self.FLOOR + (1 - self.FLOOR) * self.E / (self.E + self.n2)
        if self.frames != 1.0:
            g = 1 - (1 - g) ** self.frames
        self.x = self.x + g[:, None] * d
        return self.x


class SteadyTorque:
    """One performer's state.  SMPLProcessor calls, once per frame and in this
    order: share() before the contact step, then load(), movement(), smooth()."""
    GRIP = .8                                # sideways, the floor holds this much of a foot's load

    def __init__(self, dt, mass, centres, strength, total_mass, tracker_place='right_thigh'):
        self.dt, self.mass = dt, np.asarray(mass, float)[:N]
        self.centres = np.asarray(centres, float)[:N]
        self.strength, self.place = np.asarray(strength, float), tracker_place
        self._share, self._push = _Share(dt), _Push(dt)
        self._place, self._leg = _Place(dt), _PlantedLeg(dt)
        self._move = _Movement(dt, self.mass)
        self._follow = _NoiseFollower(dt, NOISE * total_mass / 75.)
        self._body, self._last = None, np.zeros((N, 3))

    def share(self, pos, stories, body_acc):
        """-> the belief used to share the weight, and the body's acceleration"""
        if not np.isfinite(pos).all():
            return stories, body_acc
        return self._share.step(pos, stories, body_acc)

    def load(self, load, pos, stories=None, shares=None, com_height=None, total_mass=None):
        """kg on every contact point (J,).  stories: the shared body's belief
        (nothing, left, right, both, something else), or None without it."""
        if not (np.isfinite(pos).all() and np.isfinite(load).all()):
            return load
        if stories is not None and shares is not None:
            load = shares * self._push.step(float(com_height), pos, _down(stories)) * total_mass
        return self._place.step(load.copy())

    def movement(self, pos, rot, load, stories=None):
        """The movement part of every joint's torque, (22, 3) in room directions,
        without what the floor does by stopping a landing foot sideways."""
        rot = rot[:N]
        if not (np.isfinite(pos).all() and np.isfinite(rot).all()):
            return self._last                # a broken frame must not enter the memories
        seg = pos[:N] + (rot @ self.centres[:, :, None])[:, :, 0]
        if self._body is None:
            self.spread = spread_vectors(pos, rot)
            own = SUB @ (self.mass * (self.spread ** 2).sum((1, 2)) / 3)
            self._body = _Body(self.dt, self.strength, own, self.mass, self.place)
        free, held = self._body.step(pos[:N], rot, seg)
        shift = None if stories is None else self._leg.step(pos, np.array(_down(stories)))
        out = self._move.step(free, held, self.spread, shift)
        if stories is not None:
            self._foot_friction(out, pos, load, _down(stories))
        self._last = out
        return out

    def _foot_friction(self, out, pos, load, down):
        """The floor stops a landing foot: its own sideways acceleration x the
        part of the leg's mass that swings with it (each weight by the square
        of its distance from the hip over the leg's length), as far as the foot
        is believed down and friction can hold.  Fades once the foot is still."""
        for side, (h, b) in enumerate(FEET):
            L = float(load[h] + load[b])
            if L <= 0. or down[side] <= 0.:
                continue
            hip, knee, ankle, _ = LEGS[side]
            place, acc = self._move.leg(side)
            v = (pos[h] + pos[b]) / 2 - pos[hip]
            v = v / (v @ v)
            centre, off = (place[:, 0] - pos[hip]) @ v, place[:, 1:] @ v
            far = np.minimum(np.maximum(np.concatenate([centre[:, None] + off, centre[:, None] - off], 1), 0), 1)
            swings = float((self.mass[LEGS[side]] / 6 * (far * far).sum(1)).sum()) * down[side]
            fx, fz = swings * float(acc[2, 0, 0]), swings * float(acc[2, 0, 2])
            most = self.GRIP * G * L
            most /= max(math.sqrt(fx * fx + fz * fz + most * most), 1e-6)
            f = np.array([fx * most, 0., fz * most])
            at = ((load[h] + .5) * pos[h] + (load[b] + .5) * pos[b]) / (L + 1)
            J = [hip, knee, ankle]
            out[J] -= _cross(at - pos[J], f)

    def smooth(self, torques):
        """torques (n >= 22 joints, 3) -> the same, followed as far as they are not noise"""
        out = torques.copy()
        if np.isfinite(torques[:N]).all():
            out[:N] = self._follow.step(torques[:N])
        elif self._follow.x is not None:
            out[:N] = self._follow.x
        return out


def _down(stories):
    """how far each foot is believed to stand"""
    return float(stories[1] + stories[3]), float(stories[2] + stories[3])
