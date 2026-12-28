"""
Shared-body floor contact ('shared_body').

Capture errors and floor contact are worked out together, one frame at a time,
from the past only:

  1. SlowErrors.  Errors that hardly change: heading (the body turned against
     the tracker's room), pelvis tilt, where the tracker really sits on the
     right thigh, and height.  A planted foot should not travel and should be
     at the floor; what disagrees with that in the same way step after step is
     capture error, and is taken out of the pose and position BEFORE anything
     else, so that it reaches the torques.  Sliding is treated as noise, never
     as something to correct, so real sliding survives.
  2. Stories.  Five explanations of what holds the body up: nothing, left
     foot, right foot, both feet, something else.  Each predicts, through
     Newton, how one hidden body moves; fast tracker error and leg error are
     part of the prediction.  A story is believed as far as its body explains
     what was measured.  Other witnesses: how each leg gives and pushes back,
     stops of a descending foot, and ankle kicks at landing and leaving.

It runs at 100 per second inside; other rates are interpolated between the
last two frames.  The numbers were learned from marked takes and optical
walks (logodds_evaluator/contact_labels; PIPELINE_INVESTIGATION_NOTES.md,
2026-12-23 to 12-27) and are in contact_shared_body.json.
"""

import json
import os
from math import erfc, exp, log, log1p, pi, sqrt

import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation as R

DEG = np.pi / 180.0
G = 9.81
DT = 0.01
STORIES = ('none', 'left', 'right', 'both', 'other')

# --- body -----------------------------------------------------------------
PARENT = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14,
                   16, 17, 18, 19, 20, 21])
SEGMENTS = np.array([(0, 3), (3, 6), (6, 9), (9, 12), (12, 15), (16, 18),
                     (17, 19), (18, 20), (19, 21), (1, 4), (2, 5), (4, 7),
                     (5, 8), (7, 10), (8, 11)])
# --- slow errors: heading, tilt forward, tilt sideways, thigh x y z, height ---
START_MEAN = np.array([0, 3 * DEG, 0, 0, 0, 0, 0])
START_SD = np.array([6 * DEG, 2.5 * DEG, 1.5 * DEG, .03, .015, .045, .5])
WANDER = np.array([.25 * DEG, .12 * DEG, .12 * DEG, .002, .002, .002, .012])  # per root second
FOOT_SD = .02           # m, how far a planted foot is expected to stray
REPEAT_H, REPEAT_V = 25., 60.  # successive frames say nearly the same thing
LAG = 15                # frames between the two looks at a planted foot
GLIDE = .6              # s; corrections glide in and never shake the torques
IMPOSSIBLE_SPEED = 20.  # m/s; faster is a cut in the stream, not a movement
LONGEST_GAP = .25       # s of dropped frames bridged by a straight line

N = 14                  # state per axis, see filter_step
CARRY = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0, 0]])
FIXED = dict(trk=.10, trk_t=.03, jit=.0005, leg=.16, leg_t=.10, turn=.07,
             meas=.0005, back=1., kick=.45, free_t=.25, ay=3., ay_t=.08,
             ah=1.2, ah_t=.10, fall=1., land=.02, high=.12, floor=.005,
             foot=.05, root=.10, root_t=.03, rback=1., slip=0., lam=0.,
             legv=-1., turnv=-1., jolt=0., eback=1., stay=0., lamh=0.,
             uneven=.035, tilt=.05, freeif=0.)
KEYS = list(FIXED)


@njit(cache=True)
def _landing_height(h, S, sc):
    """Density of this height if landing, over that of a free foot's height."""
    n = exp(-.5 * min(h * h / S, 60.)) / sqrt(2 * pi * S)
    l = 1 / sc
    a = (l * S - h) / sqrt(2 * S)
    if a > 5:
        g = n * l * sqrt(pi * S / 2) / (a * sqrt(pi))
    else:
        g = l / 2 * exp(l / 2 * (l * S - 2 * h)) * erfc(a)
    return n / max(g, 1e-9)


@njit(cache=True)
def _above(d):
    """Density of a free foot's height over the foot that holds the body."""
    return exp(-d / .11) / .14 if d > 0 else exp(d / .03) / .14


@njit(cache=True)
def filter_start(z, sf, q, X, V, p):
    trk, leg = q[0], q[3]
    p[:] = np.array([.02, .3, .3, .36, .02])
    d = np.array([1e-4, .25, 1., 1e-4, 1e-3, .25, 4e-4, 1e-3, .25, 4e-4, .01,
                  trk ** 2, leg ** 2, leg ** 2])
    X[:] = 0
    V[:] = 0
    for m in range(5):
        for x in range(3):
            X[m, x, 0] = z[x]
            for s in range(2):
                X[m, x, 4 + 3 * s] = sf[s, x] + z[x]
            X[m, x, 10] = min(X[m, x, 4], X[m, x, 7]) if x == 1 else 0.
            for k in range(N):
                V[m, x, k, k] = d[k]


@njit(cache=True)
def filter_step(X, V, p, age, up, z, sf, dc, gap, hh, w, lr, ja, fh, mu_, T_, q, acc):
    """One frame.  State per axis: centre of mass c v a, tracker error, then per
    foot (true place, true speed, leg error), floor height (vertical axis only),
    then the speeds of the tracker error and of each leg error.  X, V, p and age
    are updated in place; returns the support level for the next frame."""
    M = 5
    dt = DT
    (trk, trk_t, jit, leg, leg_t, turn, meas, back, kick, free_t, ay, ay_t, ah,
     ah_t, fall, land, high, floor, foot, root, root_t, rback, slip, lam, legv,
     turnv, jolt, eback, stay, lamh, uneven, tilt, freeif) = q
    fb = exp(-dt / trk_t)
    fe = exp(-dt / leg_t)
    ft = exp(-dt / free_t)
    fk_ = exp(-dt / back)
    Xn = np.zeros_like(X)
    Vn = np.zeros_like(V)
    W = np.zeros((M, M))
    xx = np.zeros((M, M, N))
    vv = np.zeros((M, M, N, N))
    lk = np.zeros(M)
    F = np.zeros((N, N))
    Qd = np.zeros(N)
    pl = np.zeros(2)
    hz = np.ones(2)
    for s in range(2):  # is this foot already down, and for how long?
        a = 0.
        for m in range(M):
            a += p[m] * CARRY[m, s]
        pl[s] = a
    for s in range(2):
        a = pl[s]
        b = a * a / (a * a + (1 - a) * (1 - a))
        age[s] = (age[s] + dt) * b
        hz[s] = exp(-min((stay / max(age[s], 1e-3)) ** 4, 700.)) if stay > 0 else 1.
        if freeif > 0:
            hz[s] = max(hz[s], pl[1 - s] ** freeif)
    TT = T_.copy()  # an ankle kick makes landing or leaving likelier just now
    for i in range(M):
        g_ = 0.
        for j in range(M):
            if j != i:
                for s in range(2):
                    if CARRY[j, s] and not CARRY[i, s]:
                        TT[i, j] *= mu_[s, 0]
                    if CARRY[i, s] and not CARRY[j, s]:
                        TT[i, j] *= mu_[s, 1]
                g_ += TT[i, j]
        if g_ > .8:
            for j in range(M):
                if j != i:
                    TT[i, j] *= .8 / g_
            g_ = .8
        TT[i, i] = 1 - g_
    for j in range(M):  # who could have become whom, landing judged by height
        for i in range(M):
            W[i, j] = p[i] * TT[i, j]
            if i != j:  # a foot that has only just landed cannot leave yet
                for s in range(2):
                    if CARRY[i, s] and not CARRY[j, s]:
                        W[i, j] *= hz[s]
            else:
                for k in range(M):
                    if k != i:
                        g_ = 1.
                        for s in range(2):
                            if CARRY[i, s] and not CARRY[k, s]:
                                g_ *= hz[s]
                        W[i, j] += p[i] * TT[i, k] * (1 - g_)
            xx[i, j] = X[i, 1]
            vv[i, j] = V[i, 1]
            for s in range(2):
                if CARRY[j, s] and not CARRY[i, s]:
                    k = 4 + 3 * s
                    x_ = xx[i, j]
                    P = vv[i, j]
                    e = x_[k] - x_[10]
                    S = P[k, k] + P[10, 10] - 2 * P[k, 10] + land ** 2
                    W[i, j] *= _landing_height(e, S, high)
                    K = (P[:, k] - P[:, 10]) / S
                    g = P[k].copy() - P[10]
                    x_ -= K * e
                    for a_ in range(N):
                        for b_ in range(N):
                            P[a_, b_] -= K[a_] * g[b_]
    for j in range(M):
        c = W[:, j].sum() + 1e-300
        for x in range(3):
            mu = np.zeros(N)
            for i in range(M):
                mu += W[i, j] / c * (xx[i, j] if x == 1 else X[i, x])
            P = np.zeros((N, N))
            for i in range(M):
                d = (xx[i, j] if x == 1 else X[i, x]) - mu
                Vi = vv[i, j] if x == 1 else V[i, x]
                wt = W[i, j] / c
                if wt < 1e-12:
                    continue
                for a_ in range(N):
                    for b_ in range(N):
                        P[a_, b_] += wt * (Vi[a_, b_] + d[a_] * d[b_])
            # Newton for this story
            om = G * max(up, .3) / hh
            F[:] = 0
            Qd[:] = 0
            if x == 1:
                m_ = -G if j == 0 else 0.
                sd = fall if j == 0 else ay
                ta = ay_t
            else:
                r = 0 if x == 0 else 1
                ta = ah_t
                if j == 0:
                    m_ = 0.
                    sd = fall
                elif j == 1 or j == 2:
                    m_ = om * dc[j - 1, r]
                    sd = sqrt(ah ** 2 + (om * foot) ** 2)
                elif j == 3:
                    m_ = om * dc[2, r]
                    sd = sqrt(ah ** 2 + (om * foot) ** 2 + (om * gap[r] * .25) ** 2)
                else:
                    m_ = 0.
                    sd = 2 * ah
            if j == 0:
                ta = .02
            fa = exp(-dt / ta)
            F[0, 0] = 1
            F[0, 1] = dt
            F[0, 2] = dt * dt / 2
            F[1, 1] = 1
            F[1, 2] = dt
            F[2, 2] = fa
            Qd[2] = sd ** 2 * (1 - fa * fa)
            F[3, 3] = fk_ if x != 1 else exp(-dt / rback)
            F[3, 11] = dt
            fz = fb if x != 1 else exp(-dt / root_t)
            F[11, 11] = fz
            Qd[11] = (trk if x != 1 else root) ** 2 * (1 - fz * fz)
            F[10, 10] = 1
            Qd[10] = floor ** 2 * dt if x == 1 else 0.
            for s in range(2):
                k = 4 + 3 * s
                F[k, k] = 1
                sl = ((leg if x != 1 or legv < 0 else legv) ** 2
                      + ((turn if x != 1 or turnv < 0 else turnv) * min(w[s], 12.)) ** 2
                      + (jolt * min(ja[s], 150.)) ** 2)
                F[k + 2, k + 2] = exp(-dt / eback)
                F[k + 2, 12 + s] = dt
                F[12 + s, 12 + s] = fe
                Qd[12 + s] = sl * (1 - fe * fe)
                if CARRY[j, s]:
                    Qd[k] = 1e-8 + (slip ** 2 * dt if x != 1 else 0.)
                    Qd[k + 1] = 1e-6
                else:
                    F[k, k + 1] = dt
                    F[k + 1, k + 1] = ft
                    Qd[k + 1] = kick ** 2
                    Qd[k] = 1e-8
            mu = F @ mu
            mu[2] += (1 - fa) * m_
            P = F @ P @ F.T
            for a_ in range(N):
                P[a_, a_] += Qd[a_]
            L = 0.
            for o in range(3):  # tracker sees c + its error; the pose sees each foot from c
                h = np.zeros(N)
                if o == 0:
                    h[0] = 1
                    h[3] = 1
                    y = z[x]
                    R_ = jit ** 2
                else:
                    h[4 + 3 * (o - 1)] = 1
                    h[6 + 3 * (o - 1)] = 1
                    h[0] = -1
                    y = sf[o - 1, x]
                    R_ = meas ** 2
                Ph = P @ h
                S = h @ Ph + R_
                e = y - h @ mu
                r2 = e * e / S
                if r2 > 16.:
                    S = S * r2 / 16.  # a wild reading counts, but not without limit
                L += -.5 * (min(e * e / S, 16.) + log(2 * pi * S))
                K = Ph / S
                mu += K * e
                for a_ in range(N):
                    for b_ in range(N):
                        P[a_, b_] -= K[a_] * Ph[b_]
            Xn[j, x] = mu
            Vn[j, x] = P
            if x == 0:
                lk[j] = L + lam * (CARRY[j, 0] * lr[0] + CARRY[j, 1] * lr[1])
            else:
                lk[j] += L
    if lamh > 0:  # foot against foot, never against the floor
        d_ = fh[0]
        v = uneven ** 2 + (tilt * fh[1]) ** 2
        lk[3] += lamh * log(.3675 / sqrt(v) / (1 + d_ * d_ / v / 3) ** 2)
        lk[1] += lamh * log(_above(-d_))
        lk[2] += lamh * log(_above(d_))
        g_ = lamh * (-abs(d_) / .15 - log(.3))
        lk[0] += g_
        lk[4] += g_
    mx = lk.max()
    tot = 0.
    for j in range(M):
        p[j] = (W[:, j].sum() + 1e-300) * exp(lk[j] - mx)
        tot += p[j]
    p /= tot
    X[:] = Xn
    V[:] = Vn
    for x in range(3):
        acc[x] = 0.
        for j in range(M):
            acc[x] += p[j] * X[j, x, 2]
    return min(max(1 + acc[1] / G, 0.), 3.)


@njit(cache=True)
def _arm(a, r):
    return np.array([a[1] * r[2] - a[2] * r[1], a[2] * r[0] - a[0] * r[2],
                     a[0] * r[1] - a[1] * r[0]])


@njit(cache=True)
def slow_step(x, V, Fh, A1h, A3h, G2h, wh, floor_h, walk):
    """Learn from any foot that stayed planted between the two looks.  The
    histories run oldest first; the last entry is this frame."""
    K = len(x)
    for k in range(K):
        V[k, k] += walk[k] ** 2 * DT
    H = np.zeros((3, K))
    ends = ((LAG, 1.), (0, -1.))
    for s in range(2):
        c = 1.
        for q in range(LAG + 1):
            c = min(c, wh[q, s])
        if c < .5:
            continue
        y = np.zeros(3)
        H[:] = 0
        for tt, sg in ends:
            r, f, r_ = Fh[tt, s, :3], Fh[tt, s, 3:6], Fh[tt, s, 6:]
            a = (np.array([0., 1., 0.]), A1h[tt], A3h[tt])
            for k in range(3):
                if sg > 0:
                    H[1, k] = _arm(a[k], r)[1]
                v = _arm(a[k], r_)
                for d in (0, 2):
                    H[d, k] += sg * v[d]
                    H[d, 3 + k] += sg * G2h[tt, d, k]
                if sg > 0:
                    H[1, 3 + k] = G2h[tt, 1, k]
            for d in (0, 2):
                y[d] += sg * f[d]
            if sg > 0:
                y[1] = f[1] - floor_h
        H[1, 6] = 1.
        for d in range(3):
            h = H[d].copy()
            Rm = FOOT_SD ** 2 * (REPEAT_V if d == 1 else REPEAT_H) / c
            Vh = V @ h
            S0 = h @ Vh
            e = y[d] - h @ x
            s2 = FOOT_SD ** 2 + S0
            Rm *= max((1 + e * e / s2 / 3) / (1 + 1 / 3.), 1.)  # long tails: sliding is noise
            k_ = Vh / (S0 + Rm)
            x += k_ * e
            V -= np.outer(k_, Vh)


@njit(cache=True)
def _pose(rot, trans, offsets, parent, gl, p):
    """Joint positions: 24 joints, toe tips (24, 25) and heels (28, 29)."""
    for j in range(24):
        q = parent[j]
        if q < 0:
            gl[j] = rot[j]
            p[j] = trans
        else:
            gl[j] = gl[q] @ rot[j]
            p[j] = p[q] + gl[q] @ offsets[j]
    p[24] = p[10] + gl[10] @ offsets[24]
    p[25] = p[11] + gl[11] @ offsets[25]
    p[28] = p[7] + gl[7] @ offsets[28]
    p[29] = p[8] + gl[8] @ offsets[29]


@njit(cache=True)
def _norm(v):
    return sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


@njit(cache=True)
def _angle(a, b):
    c = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / max(_norm(a) * _norm(b), 1e-12)
    return np.arccos(min(max(c, -1.), 1.))


@njit(cache=True)
def _turned(A, B):
    """Angle between two rotation matrices."""
    M = A @ B.T
    v = np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
    s = _norm(v) / 2
    t = (M[0, 0] + M[1, 1] + M[2, 2] - 1) / 2
    return np.arctan2(s, t)


@njit(cache=True)
def measure(H, GS, mem, first, com, sf, dc, gap, w, X_, sh, fh, kick_, seg, mass, contact):
    """Everything the model is shown about one body, from its last frames.
    H (12, 30, 3) positions and GS (4, 2, 3, 3) shank rotations, newest last;
    mem holds what is remembered from frame to frame.  Returns com height."""
    p = H[-1]
    com[:] = 0
    for k in range(len(seg)):
        com += mass[k] * (p[seg[k, 0]] + p[seg[k, 1]]) / 2
    slope4 = np.array([-15., -5., 5., 15.]) / .5     # per s, line through 4 frames
    slope5 = np.array([-20., -10., 0., 10., 20.])
    path, led, bend, mean_, abs_, stop_, jolt_, ankle, ang_h = (
        mem[0:6].reshape(2, 3), mem[6:8], mem[8:40].reshape(4, 8), mem[40:42],
        mem[42:50].reshape(2, 4), mem[50:56].reshape(2, 3), mem[56:58],
        mem[58:64].reshape(2, 3), mem[64:84].reshape(10, 2))
    low = np.zeros(2)
    pt = np.zeros((2, 3))
    vel = np.zeros((2, 2, 3))
    for s in range(2):
        pair = (28 + s, 10 + s)
        for i in range(2):
            for k in range(4):
                vel[s, i] += slope4[k] * H[8 + k, pair[i]]
        i = 0 if _norm(vel[s, 0]) <= _norm(vel[s, 1]) else 1
        j = pair[i]
        if first:
            path[s] = (p[pair[0]] + p[pair[1]]) / 2
        else:
            path[s] += p[j] - H[-2, j]
        low[s] = min(p[pair[0], 1], p[pair[1], 1])
        path[s, 1] = low[s]
        contact[s, :3] = p[j] - p[0]
        contact[s, 3:6] = path[s]
        contact[s, 6:] = path[s] - p[0]
        contact[s, 7] = low[s] - p[0, 1]
        sf[s] = path[s] - com
        w[s] = _turned(GS[-1, s], GS[0, s]) * 100 / 3
        pt[s] = (p[pair[0]] + p[pair[1]]) / 2
    for a, x in ((0, 0), (1, 2)):
        dc[0, a] = com[x] - pt[0, x]
        dc[1, a] = com[x] - pt[1, x]
    ax = dc[1] - dc[0]
    u = min(max(-(dc[0] * ax).sum() / max((ax ** 2).sum(), 1e-4), 0.), 1.)
    dc[2] = dc[0] + u * ax
    gap[:] = np.abs(ax)
    fh[0] = low[0] - low[1]
    fh[1] = sqrt((pt[0, 0] - pt[1, 0]) ** 2 + (pt[0, 2] - pt[1, 2]) ** 2)

    # how each leg bends, how fast, and how that is changing
    L = np.zeros((2, 20))
    for s in range(2):
        r = np.zeros(4)
        now = np.zeros(4)
        for i in range(5):
            h, k, a, b, he = (H[7 + i, 1 + s], H[7 + i, 4 + s], H[7 + i, 7 + s],
                              H[7 + i, 10 + s], H[7 + i, 28 + s])
            now[0] = pi - _angle(h - k, a - k)
            now[1] = _angle(k - a, b - he)
            now[2] = _angle(H[7 + i, 12] - H[7 + i, 0], k - h)
            now[3] = _norm(h - a) / (_norm(h - k) + _norm(k - a))
            r += slope5[i] * now
        if first:
            for i in range(4):
                bend[i, 4 * s:4 * s + 4] = r
            mean_[s] = now[3]
            abs_[s] = np.abs(r)
        else:
            for i in range(3):
                bend[i, 4 * s:4 * s + 4] = bend[i + 1, 4 * s:4 * s + 4]
            bend[3, 4 * s:4 * s + 4] = r
            mean_[s] += (1 - exp(-DT / .3)) * (now[3] - mean_[s])
            abs_[s] += (1 - exp(-DT / .05)) * (np.abs(r) - abs_[s])
        d = np.zeros(4)
        for i in range(4):
            d += slope4[i] * bend[i, 4 * s:4 * s + 4]
        L[s, :3] = now[:3]
        L[s, 3:7] = r
        L[s, 7:11] = d
        L[s, 11] = now[3] - mean_[s]
        L[s, 12:16] = abs_[s]
        L[s, 16] = r[0] * r[1]
        L[s, 17] = r[0] * r[2]
        L[s, 18] = d[0] * np.sign(r[0])
        L[s, 19] = d[1] * np.sign(r[1])

    k8, k5 = exp(-DT / .08), exp(-DT / .05)
    for s in range(2):
        q = min(sqrt(vel[s, 0, 0] ** 2 + vel[s, 0, 2] ** 2),
                sqrt(vel[s, 1, 0] ** 2 + vel[s, 1, 2] ** 2))
        X_[s, 0] = log(q + .05)
        X_[s, 1:21] = L[s]
        X_[s, 21:41] = L[1 - s]
        for i in range(41):
            X_[s, i] = min(max(X_[s, i], -60.), 60.)
        h_ = min(max(low[s] - low[1 - s], -.3), .3)
        X_[s, 41] = max(h_, 0.)
        X_[s, 42] = max(-h_, 0.)
        X_[s, 43] = sqrt(max(h_ - .02, 0.))
        # sharp stops of the foot, dying away over 80 ms
        x0 = (H[11, 10 + s] + H[11, 28 + s]) / 2 - H[11, 0]
        x2 = (H[9, 10 + s] + H[9, 28 + s]) / 2 - H[9, 0]
        x4 = (H[7, 10 + s] + H[7, 28 + s]) / 2 - H[7, 0]
        x6 = (H[5, 10 + s] + H[5, 28 + s]) / 2 - H[5, 0]
        a = (x0 - 2 * x2 + x4) / .0004
        v = (x2 - x6) / .04
        rise = max(a[1], 0.) * min(max(-v[1] / .5, 0.), 1.)
        sp = _norm(v)
        other = max(-(a * v).sum() / max(sp, .2), 0.) * min(max(sp / .5, 0.), 1.) - rise
        near = exp(-max(low[s] - low[1 - s], 0.) / .05)
        stop_[s, 0] = max(stop_[s, 0] * k8, rise)
        stop_[s, 1] = max(stop_[s, 1] * k8, rise * near)
        stop_[s, 2] = max(stop_[s, 2] * k8, other)
        for i in range(3):
            X_[s, 44 + i] = log1p(stop_[s, i] / 10)
        jolt_[s] = max(_norm(a), jolt_[s] * k5)
        sh[s, 0] = jolt_[s]
    for s in range(2):  # shaking from a limb that stops, own or other foot
        sh[s, 1] = max(stop_[s, 0] + stop_[s, 2], .5 * (stop_[1 - s, 0] + stop_[1 - s, 2]))

    # ankle kicks: the ankle's speed changing in the direction the floor pushes
    for i in range(9):
        ang_h[i] = ang_h[i + 1]
    for s in range(2):
        ang_h[9, s] = _angle(p[4 + s] - p[7 + s], p[10 + s] - p[28 + s])
        if first:
            ang_h[:, s] = ang_h[9, s]
        w0 = (ang_h[9, s] - ang_h[7, s]) / .02
        wb = (ang_h[6, s] - ang_h[4, s]) / .02
        j_ = w0 - wb
        side = np.tanh((p[28 + s, 1] - p[10 + s, 1]) / .03)
        hit = max(-j_ * side, 0.)
        rel = max(-j_, 0.) * min(max(wb / 2, 0.), 1.)
        oth = abs(j_)
        now3 = (hit, rel, oth)
        for i in range(3):
            ankle[s, i] = max(ankle[s, i] * k5, now3[i])
            kick_[s, i] = log1p(now3[i])
            kick_[s, 3 + i] = log1p(ankle[s, i])
    return max(com[1] - min(low[0], low[1]), .3)


class _Body:
    """The recent past of one body (as captured, or corrected)."""

    def __init__(self):
        self.H = np.zeros((12, 30, 3))
        self.GS = np.zeros((4, 2, 3, 3))
        self.gl = np.zeros((24, 3, 3))
        self.mem = np.zeros(84)
        self.first = True
        self.com, self.sf = np.zeros(3), np.zeros((2, 3))
        self.dc, self.gap, self.w = np.zeros((3, 2)), np.zeros(2), np.zeros(2)
        self.X = np.zeros((2, 47))
        self.shake, self.feet = np.zeros((2, 2)), np.zeros(2)
        self.kick = np.zeros((2, 6))
        self.contact = np.zeros((2, 9))
        self.height = 1.0

    def see(self, rot, trans, offsets, mass):
        self.H[:-1] = self.H[1:]
        self.GS[:-1] = self.GS[1:]
        _pose(rot, trans, offsets, PARENT, self.gl, self.H[-1])
        self.GS[-1] = self.gl[4:6]
        if self.first:
            self.H[:] = self.H[-1]
            self.GS[:] = self.GS[-1]
        self.height = measure(
            self.H, self.GS, self.mem, self.first, self.com, self.sf, self.dc,
            self.gap, self.w, self.X, self.shake, self.feet, self.kick,
            SEGMENTS, mass, self.contact)
        self.first = False


class _Stories:
    def __init__(self, switch, par):
        self.T = switch
        self.q = tuple(float(v) for v in {**FIXED, **par}.values())
        self.X, self.V = np.zeros((5, 3, N)), np.zeros((5, 3, N, N))
        self.p, self.age = np.zeros(5), np.ones(2)
        self.acc, self.up, self.started = np.zeros(3), 1.0, False

    def see(self, b, evidence, shaking, kicks):
        if not self.started:
            filter_start(b.com, b.sf, self.q, self.X, self.V, self.p)
            self.started = True
            return
        self.up = filter_step(
            self.X, self.V, self.p, self.age, self.up, b.com, b.sf, b.dc, b.gap,
            b.height, b.w, np.clip(evidence, -6., 6.), shaking, b.feet, kicks,
            self.T, self.q, self.acc)

    @property
    def feet(self):
        return np.array([self.p[1] + self.p[3], self.p[2] + self.p[3]])


_LEARNED = None


def _learned():
    global _LEARNED
    if _LEARNED is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'contact_shared_body.json')
        with open(path) as f:
            _LEARNED = {k: np.array(v) for k, v in json.load(f).items()}
    return _LEARNED


class SharedBodyModel:
    """Feed it every frame, y up; it returns the correction and the stories.

    tracker: 'right_thigh' (archive takes) or 'belt'.  Only a tracker on the
    thigh rides up and down with that leg, so on a belt that error is left out.
    """

    def __init__(self, offsets, framerate=100.0, tracker='right_thigh', start=None, glide_in=True):
        self.offsets = np.array(offsets, dtype=float)
        self.framerate = float(framerate)
        L = self.L = _learned()
        par = lambda k: dict(zip([str(v) for v in L[k + '_names']], L[k + '_values']))
        self._par = par('first'), par('second')
        mean, sd = (START_MEAN, START_SD) if start is None else start
        self.x, sd = np.array(mean, float), np.array(sd, float)
        self.walk = WANDER.copy()
        if tracker == 'belt':
            self.x[3:6], sd[3:6], self.walk[3:6] = 0.0, 1e-9, 0.0
        self.V = np.diag(sd ** 2)
        self.slow = np.zeros(7) if glide_in else self.x.copy()  # what is applied, gliding after x
        self._slow_v = np.zeros(7)
        self.restart()

    def restart(self):
        """A cut in the stream: forget the movement, keep the slow errors."""
        self.raw, self.fixed = _Body(), _Body()
        L = self.L
        self.first = _Stories(L['switch'], self._par[0])
        self.second = _Stories(L['switch'], self._par[1])
        n = LAG + 1
        self._F, self._A1, self._A3 = np.zeros((n, 2, 9)), np.zeros((n, 3)), np.zeros((n, 3))
        self._G2, self._w = np.zeros((n, 3, 3)), np.zeros((n, 2))
        self._seen = 0
        self._last = None
        self._phase = 0.0
        self._missed = 0

    def _evidence_first(self, X):
        L = self.L
        return ((X - L['first_mean']) / L['first_scale']) @ L['first_coef'] + L['first_bias']

    def _evidence_second(self, X):
        L = self.L
        Z = np.clip((X - L['net_mean']) / L['net_scale'], -5, 5)
        o = np.zeros(len(X))
        for a, b, c, d in zip(L['net_w1'], L['net_b1'], L['net_w2'], L['net_b2']):
            y = np.maximum(Z @ a + b, 0) @ c + d
            o += np.clip(y, -np.log(9999.0), np.log(9999.0))
        return o / len(L['net_w1'])

    def _kicks(self, K):
        L = self.L
        s = ((K[:, None] - L['kick_mean']) / L['kick_scale'] * L['kick_coef']).sum(2) + L['kick_bias']
        return np.clip(np.exp(L['kick_strength'] * s), .2, 40)

    def _correct(self, G0, G2, trans):
        """Root rotation and position with the slow errors taken out."""
        x = self.slow
        e = R.from_rotvec([x[1], 0, x[2]]).as_matrix().T
        d = G2 @ x[3:6]
        d[1] += x[6]
        return R.from_rotvec([0, -x[0], 0]).as_matrix() @ G0 @ e, trans - d

    def _tick(self, rot, trans, floor_h):
        L = self.L
        b = self.raw
        b.see(rot, trans, self.offsets, L['mass'])
        self.first.see(b, self._evidence_first(b.X), b.shake[:, 0].copy(), np.ones((2, 2)))
        # the correction in use was learned before this frame
        w = 1.0 / GLIDE
        if self._seen:
            self._slow_v += (w * w * (self.x - self.slow) - 2 * w * self._slow_v) * DT
            self.slow = self.slow + self._slow_v * DT
        for h, v in ((self._F, b.contact), (self._A1, b.gl[0][:, 0]), (self._A3, b.gl[0][:, 2]),
                     (self._G2, b.gl[2]), (self._w, self.first.feet)):
            h[:-1] = h[1:]
            h[-1] = v
        self._seen += 1
        G0, t = self._correct(b.gl[0], b.gl[2], trans)
        if self._seen > LAG:
            slow_step(self.x, self.V, self._F, self._A1, self._A3, self._G2, self._w,
                      float(floor_h), self.walk)
        rot = rot.copy()
        rot[0] = G0
        b = self.fixed
        b.see(rot, t, self.offsets, L['mass'])
        self.second.see(b, self._evidence_second(b.X), L['stop'] * b.shake[:, 1], self._kicks(b.kick))

    def process(self, quats, trans, floor_h=0.0):
        """quats (24, 4) xyzw, trans (3,).  Returns (left, right) by which the
        root rotation is to be multiplied, and the corrected position."""
        quats, trans = np.array(quats, float), np.array(trans, float)
        if np.isfinite(quats).all() and np.isfinite(trans).all():
            n = 1 + self._missed                     # frames since the last good one
            if self._last is not None and (
                    np.linalg.norm(trans - self._last[1]) * self.framerate / n > IMPOSSIBLE_SPEED
                    or self._missed > LONGEST_GAP * self.framerate):
                self.restart()
            self._missed = 0
            if self._last is None:
                self._tick(R.from_quat(quats).as_matrix(), trans, floor_h)
            else:
                q0, t0 = self._last
                q1 = np.where((quats * q0).sum(1, keepdims=True) < 0, -quats, quats)
                step = self.framerate * DT           # input frames per tick
                self._phase += n
                while self._phase >= step - 1e-6:    # ticks since the last frame
                    self._phase -= step
                    u = min(max(1.0 - self._phase / n, 0.0), 1.0)
                    q = q1 if u > 1 - 1e-6 else (1 - u) * q0 + u * q1
                    self._tick(R.from_quat(q).as_matrix(), trans if u > 1 - 1e-6 else (1 - u) * t0 + u * trans, floor_h)
                self._phase = max(self._phase, 0.0)
                quats = q1
            self._last = quats, trans
        else:                                        # a dropped frame: hold the last correction
            self._missed += 1
            quats = R.from_quat(np.where(np.isfinite(quats).all(1, keepdims=True), quats, [0, 0, 0, 1.0])).as_quat()
        r = R.from_quat(quats[[0, 2]]).as_matrix()
        x = self.slow
        left = R.from_rotvec([0, -x[0], 0]).as_matrix()
        right = R.from_rotvec([x[1], 0, x[2]]).as_matrix().T
        return left, right, self._correct(r[0], r[0] @ r[1], trans)[1]

    @property
    def stories(self):
        return self.second.p

    @property
    def body_acc(self):
        """The body's own acceleration, tracker error already taken out."""
        return self.second.acc
