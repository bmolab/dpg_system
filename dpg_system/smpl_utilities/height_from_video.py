#!/usr/bin/env python3
"""How tall is the performer? From the session video and the back tracker. Changes no takes; writes a report.

    python height_from_video.py SESSION_FOLDER --video FOLDER_OF_CLIPS [--skip NAME_PART ...]
    python height_from_video.py SESSION_FOLDER --pairs pairs.json

A camera alone sees proportions, not size. The tracker's path is in true metres, so where the camera stands still it is
a ruler for the picture: camera, time offsets and one body size are solved together, so that the suit's body, carried
along the tracker's path, lands on the joints seen in the video. Planted feet cannot do this: see the README.

NEEDS
    the takes as convert_shadow_takes.py reads them, with a tracker, and the *betas*.npy beside them (proportions)
    video of the takes from a camera that stands still during a take. It may move between takes
    the ViTPose joint finder of a GVHMR checkout (--gvhmr, default ~/Projects/GVHMR)

PAIRING  Clips are paired with takes by the number after 'take' in both names. For anything else give --pairs:
    {"take_name": {"video": "/path/clip.mov", "start": 0}}
"start": seconds into the video at which the take begins, roughly; it is searched --search seconds either way (10).
Several takes may share one long video.

A session's smpl/recipe.json is read for tracker_on and tracker_at, if it is there.

OUTPUT  SESSION_FOLDER/height_from_video/ (or --out): report.txt, and the joints found (joints.npz), which are used again
unless --fresh. Leave out takes on stilts, or where a costume hides the legs: --skip.
"""
import argparse
import glob
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))]
import convert_shadow_takes as C                                                      # noqa: E402

GVHMR = os.path.expanduser('~/Projects/GVHMR')
NAMES = ['nose', 'eye', 'eye', 'ear', 'ear', 'shoulder', 'shoulder', 'elbow', 'elbow', 'wrist', 'wrist', 'hip', 'hip',
         'knee', 'knee', 'ankle', 'ankle']
USED = np.array([0] + list(range(3, 17)))      # COCO joints used; the eyes add nothing to nose and ears
UPPER = [k for k in range(len(USED)) if USED[k] in (5, 6, 7, 8, 9, 10)]
LEGS = [k for k in range(len(USED)) if USED[k] >= 11]
TALL = [k for k in range(len(USED)) if USED[k] in (0, 3, 4, 15, 16)]       # head and ankles
PIECE_S = 90.0                                 # a longer take gets a time offset for each piece this long
ALIKE = .06                                    # pose mismatch over this: not lined up, or another person
STILL_PX = 1.5                                 # background movement (1920 wide) over this: the camera moved
F_PX = 12.0                                    # misses beyond about this many pixels count for less and less


# ---- the suit's body, as the joints a video joint finder reports -------------------------------------------------

def seen_joints(quats, betas, gender, carrier, gvhmr=GVHMR):
    """(T,15,3) COCO joints from the carrier joint, suit world z up, and (T,3,3) the carrier's turn"""
    import torch
    r = torch.load(os.path.join(gvhmr, 'hmr4d/utils/body_model/smpl_coco17_J_regressor.pt'), map_location='cpu',
                   weights_only=False)
    r = np.asarray(r.to_dense() if r.is_sparse else r, float)[USED]
    J, _ = C.rest_body(gender, betas)
    m = C._models[C.smplh_gender_tag(gender)]
    dirs = np.asarray(m['shapedirs'])
    b = np.asarray(betas, float).ravel()[:dirs.shape[2]]
    v = np.asarray(m['v_template']) + dirs[:, :, :len(b)] @ b
    w = np.asarray(m['weights'])
    w = np.c_[w[:, :20], w[:, 20] + w[:, 22:37].sum(1), w[:, 21] + w[:, 37:].sum(1)]
    share = r @ w                                                          # (15,22) how much each joint carries
    arm = np.einsum('kv,vj,vc->kjc', r, w, v) - share[..., None] * J       # (15,22,3) from that joint, at rest
    G = C.world_rotations(C.suit_to_smpl(quats))
    P = C.joints_from_pelvis(G, J)
    K = np.einsum('kj,tjc->tkc', share, P)
    for j in range(22):
        if np.abs(arm[:, j]).max() > 1e-9:
            K += np.einsum('tab,kb->tka', G[j].as_matrix(), arm[:, j])
    return K - P[:, None, carrier], G[carrier].as_matrix()


def standing_height(betas, gender):
    C.rest_body(gender, betas)
    m = C._models[C.smplh_gender_tag(gender)]
    dirs = np.asarray(m['shapedirs'])
    b = np.asarray(betas, float).ravel()[:dirs.shape[2]]
    return float(np.ptp(np.asarray(m['v_template'])[:, 1] + dirs[:, 1, :len(b)] @ b))


def load_take(path, body, setup, gvhmr=GVHMR):
    """-> dict: T tracker path, K joints from the carrier, H carrier turn, bad, fps"""
    take = C.read_take(path)
    if take['tracker'] is None:
        raise ValueError('no tracker in this file')
    fps = float(take.get('fps') or 100.0)
    clean, bad, _, _ = C.clean_tracker(take['tracker'], fps, 8.0)
    if np.ptp(np.percentile(clean, [2, 98], axis=0), axis=0).max() < .02:
        raise ValueError('the tracker stayed in one place for the whole take')
    carrier = C.SEGMENTS[setup['on']][0]
    K, H = seen_joints(take['quats'], body['betas'], body['gender'], carrier, gvhmr)
    return dict(T=C.z_up(clean), K=K, H=H, bad=bad, fps=fps, name=take['name'],
                room='new' if take['live'] is not None else 'old')


# ---- the video ---------------------------------------------------------------------------------------------------

def _moved(a, b):
    """median movement (px at 1920 wide) of background detail from grey picture a to b; inf if they do not match"""
    p = cv2.goodFeaturesToTrack(a, 400, .01, 12)
    if p is None or len(p) < 20:
        return np.inf
    q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(21, 21), maxLevel=3)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, winSize=(21, 21), maxLevel=3)
    good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm(back - p, axis=-1).ravel() < .7)
    if good.sum() < max(15, .3 * len(p)):
        return np.inf
    return float(np.median(np.linalg.norm((q - p)[good], axis=-1))) * 1920 / a.shape[1]


def look(job):
    """frames of one take: a crop of each person in them, whether the camera had moved, the empty background"""
    name, video, times = job
    import torch
    torch.set_num_threads(1)
    from dpg_system import betas_from_video as bfv
    cap = cv2.VideoCapture(video)
    rate, total = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or rate <= 0:
        raise ValueError('cannot read ' + video)
    out, grey, size = [], [], None
    for t in times:
        f = int(round(t * rate))
        if not 0 <= f < total:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        if not ok:
            continue
        size = im.shape[1], im.shape[0]
        g = cv2.cvtColor(cv2.resize(im, (960, 960 * im.shape[0] // im.shape[1]), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)
        boxes = bfv.find_people(im)
        tall = boxes[:, 3] - boxes[:, 1]
        for b in boxes[np.argsort(-tall)][:4]:
            if b[3] - b[1] < .15 * im.shape[0]:
                continue
            c = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            side = max(b[3] - b[1], (b[2] - b[0]) * 4 / 3) * 1.2
            k = 256 / side
            crop = cv2.warpAffine(im, np.float32([[k, 0, 96 - k * c[0]], [0, k, 128 - k * c[1]]]), (192, 256),
                                  flags=cv2.INTER_AREA)
            out.append((len(grey), f / rate, c[0], c[1], side, crop[..., ::-1].copy()))
        grey.append(g)
    cap.release()
    if not grey:
        return name, None
    empty = np.median(grey, axis=0).astype(np.uint8)
    moved = [_moved(empty, g) for g in grey]
    return name, dict(people=out, moved=moved, empty=empty, size=size)


def find_joints(crops, places, gvhmr=GVHMR):
    """(N,256,192,3) RGB crops, (N,3) centre x, y and side -> (N,17,3) x, y in the picture and confidence"""
    import torch
    sys.path[:0] = [gvhmr, os.path.join(gvhmr, 'hmr4d/utils/preproc')]
    from vitpose_pytorch import build_model
    from hmr4d.utils.kpts.kp2d_utils import keypoints_from_heatmaps
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    net = build_model('ViTPose_huge_coco_256x192', os.path.join(gvhmr, 'inputs/checkpoints/vitpose/vitpose-h-multi-coco.pth'))
    net = net.to(device).eval()
    swap = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
    out = []
    with torch.no_grad():
        for i in range(0, len(crops), 8):
            x = (np.float32(crops[i:i + 8]) / 255 - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
            x = torch.from_numpy(x.transpose(0, 3, 1, 2).copy()).to(device)
            a, b = net(torch.cat([x, x.flip(3)])).chunk(2)
            heat = ((a + b[:, swap].flip(3)) / 2).cpu().numpy()
            p = np.asarray(places[i:i + 8], float)
            xy, conf = keypoints_from_heatmaps(heatmaps=heat, center=p[:, :2], use_udp=True,
                                               scale=np.stack([p[:, 2] * .75, p[:, 2]], 1) / 200)
            out.append(np.concatenate([xy, conf], -1))
    return np.concatenate(out)


def read_video(pairs, lengths, frames, jobs, gvhmr):
    """{take: dict(vt, frame, kp, moved, empty, size)}; vt = seconds since the take's rough start"""
    each = {n: int(np.clip(round(frames * s / sum(lengths.values())), 12, 90)) for n, s in lengths.items()}
    todo = [(n, pairs[n]['video'], pairs[n].get('start', 0) + np.linspace(1.0, max(1.5, lengths[n] - 1.0), each[n]))
            for n in lengths]
    t0 = time.time()
    with ProcessPoolExecutor(jobs) as pool:
        seen = {n: s for n, s in pool.map(look, todo) if s is not None and s['people']}
    if not seen:
        raise ValueError('nobody found in the video')
    people = [(n, p) for n, s in seen.items() for p in s['people']]
    t1 = time.time()
    kp = find_joints(np.stack([p[5] for _, p in people]), [p[2:5] for _, p in people], gvhmr)
    print('  (%d pictures of people: %.0f s to read the video, %.0f s to find the joints)' % (
        len(people), t1 - t0, time.time() - t1), file=sys.stderr)
    out = {}
    for n, s in seen.items():
        i = [k for k, (m, _) in enumerate(people) if m == n]
        f = np.array([people[k][1][0] for k in i])
        out[n] = dict(vt=np.array([people[k][1][1] for k in i]) - pairs[n].get('start', 0), frame=f, kp=kp[i],
                      moved=np.array(s['moved'])[f], empty=s['empty'], size=np.array(s['size']))
    return out


def cameras(seen):
    """{take: group}: takes whose empty backgrounds coincide were filmed from the same place"""
    names, group = list(seen), {}
    for i, n in enumerate(names):
        a = seen[n]['empty']
        same = {group[m] for m in names[:i] if seen[m]['empty'].shape == a.shape and
                min(_moved(seen[m]['empty'], a), _moved(a, seen[m]['empty'])) < 1.0}
        g = min(same) if same else len(set(group.values()))
        group.update({m: g for m in group if group[m] in same})
        group[n] = g
    order = {g: k for k, g in enumerate(dict.fromkeys(group[n] for n in names))}
    return {n: order[g] for n, g in group.items()}


# ---- lining up in time, without a camera --------------------------------------------------------------------------

def at(take, t, *keys):
    """values of the take at times t (s), and which are usable"""
    x = np.asarray(t) * take['fps']
    n = len(take['T'])
    ok = (x >= 0) & (x < n - 1)
    x = np.clip(x, 0, n - 1.001)
    a = x.astype(int)
    f = x - a
    out = []
    for k in keys:
        q = take[k]
        g = f.reshape((-1,) + (1,) * (q.ndim - 1))
        out.append(q[a] * (1 - g) + q[a + 1] * g)
    return out + [ok & ~take['bad'][a]]


def line_up(take, s, search, step=.04, views=None):
    """Slide the take along the video until its pose looks like the joints seen, from one direction.
    -> dict(lag, view (rad), miss, second, pick): pick = index of the performer's entry in each usable frame"""
    kp = s['kp'][:, USED]
    w = np.where(kp[..., 2] > .4, kp[..., 2], 0)
    enough = (w > 0).sum(1) >= 8
    W = w[..., None]
    total = np.maximum(W.sum(1, keepdims=True), 1e-6)

    def centred(a):
        return (a - (a * W).sum(1, keepdims=True) / total) * np.sqrt(W)
    y = centred(kp[..., :2] * [1, -1])
    ny = np.maximum((y ** 2).sum((1, 2)), 1e-9)
    frames = np.unique(s['frame'])
    views = np.radians(np.arange(0, 360, 15)) if views is None else np.asarray(views)
    found = []
    for lag in np.arange(-search, search + step / 2, step):
        K, ok = at(take, s['vt'] + lag, 'K')
        ok &= enough & (s['moved'] < STILL_PX)
        if len(np.unique(s['frame'][ok])) < max(5, .4 * len(frames)):
            continue
        for v in views:
            x = centred(np.stack([K @ [np.sin(v), -np.cos(v), 0], K[..., 2]], -1))
            c = 1 - (x * y).sum((1, 2)) / np.sqrt(np.maximum((x ** 2).sum((1, 2)), 1e-9) * ny)
            c[~ok] = np.inf
            best = np.full(frames.max() + 1, np.inf)
            np.minimum.at(best, s['frame'], c)                             # the person who fits best in each frame
            best = best[np.isfinite(best)]
            found.append((np.median(best), lag, v, c))
    if not found:
        return None
    miss, lag, view, c = min(found, key=lambda f: f[0])
    apart = [f[0] for f in found if abs(f[1] - lag) > 1.0]
    pick = []
    for f in frames:
        i = np.flatnonzero(s['frame'] == f)
        k = i[np.argmin(c[i])]
        if c[k] < 2 * ALIKE:
            pick.append(k)
    return dict(lag=lag, view=view, miss=miss, second=min(apart) if apart else np.inf, pick=np.array(pick, int))


# ---- camera, times and size together ------------------------------------------------------------------------------

def project(X, cam, centre):
    Y = (X - cam[3:6]) @ R.from_rotvec(cam[:3]).as_matrix().T
    return Y[..., :2] / np.maximum(Y[..., 2:], .1) * (1000 * cam[6]) + centre


class Scene:
    """All takes of a session: a camera for each camera place, a turn for each take, a time offset for each piece, and
    one body size and one tracker place for them all."""

    def __init__(self, takes, seen, lined, group, mount, keep=None, joints=None):
        self.names = [n for n in lined if keep is None or n in keep]
        self.takes = takes
        self.groups = sorted({group[n] for n in self.names})
        self.mount = np.asarray(mount, float)
        self.pieces = []
        for ti, n in enumerate(self.names):
            s, p = seen[n], lined[n]['pick']
            for k in np.unique((s['vt'][p] // PIECE_S).astype(int)):
                i = p[(s['vt'][p] // PIECE_S).astype(int) == k]
                kp = s['kp'][i][:, USED].astype(float)
                w = np.where(kp[..., 2] > .4, np.clip(kp[..., 2], 0, 1), 0)
                if joints is not None:
                    off = np.ones(len(USED), bool)
                    off[list(joints)] = False
                    w[:, off] = 0
                self.pieces.append(dict(name=n, take=ti, cam=self.groups.index(group[n]), vt=s['vt'][i], xy=kp[..., :2],
                                        w=w, scale=1920 / s['size'][0], centre=s['size'] / 2.0))
        self.nc, self.np, self.nt = 7 * len(self.groups), len(self.pieces), len(self.names)

    def start(self, lined, dist, size=1.0, aside=0.0):
        """a first guess: each camera looks along the direction found by line_up (or aside of it, radians), dist metres
        from the performer"""
        x = np.zeros(self.nc + 4 + self.np + self.nt)
        x[self.nc:self.nc + 3], x[self.nc + 3] = self.mount, size
        for i, p in enumerate(self.pieces):
            x[self.nc + 4 + i] = lined[p['name']]['lag']
        for i, n in enumerate(self.names):
            x[self.nc + 4 + self.np + i] = np.radians(C.ROOMS[self.takes[n]['room']][0])
        for g in range(len(self.groups)):
            ps = [p for p in self.pieces if p['cam'] == g]
            n = ps[0]['name']
            v = lined[n]['view'] + aside - x[self.nc + 4 + self.np + ps[0]['take']]     # into the tracker's world
            f, up = np.array([np.cos(v), np.sin(v), 0]), np.array([0, 0, 1.0])
            Q = np.stack([np.cross(f, up), -up, f])
            where = np.median(np.concatenate([at(self.takes[p['name']], p['vt'] + lined[p['name']]['lag'], 'T')[0]
                                              for p in ps]), 0)
            tall = np.median(np.concatenate([np.ptp(p['xy'][..., 1], axis=1) for p in ps]))
            x[7 * g:7 * g + 7] = np.r_[R.from_matrix(Q).as_rotvec(), where - Q[2] * dist, tall * dist / 1.4 / 1000]
        return x

    def miss(self, x, pieces=None):
        """list of (n,15,2) misses in pixels at 1920 wide, weighted by confidence"""
        m, size, out = x[self.nc:self.nc + 3], x[self.nc + 3], []
        for i, p in enumerate(self.pieces):
            if pieces is not None and not any(p is q for q in pieces):
                continue
            T, K, H, ok = at(self.takes[p['name']], p['vt'] + x[self.nc + 4 + i], 'T', 'K', 'H')
            turn = -x[self.nc + 4 + self.np + p['take']]
            c, s = np.cos(turn), np.sin(turn)
            X = T[:, None] + (size * K - (H @ m)[:, None]) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
            e = (project(X, x[7 * p['cam']:7 * p['cam'] + 7], p['centre']) - p['xy']) * p['scale']
            out.append(e * (p['w'] * ok[:, None])[..., None])
        return out

    def place_cameras(self, lined, size=1.0):
        """Each camera on its own, the body and the times held: from several distances and directions, first with a
        measure that forgives large misses, so that a poor first guess is not a dead end."""
        out = self.start(lined, 5.0, size)
        for g in range(len(self.groups)):
            best = np.inf
            mine = [p for p in self.pieces if p['cam'] == g]
            for dist in (2.5, 4.0, 6.0, 9.0):
                for aside in np.radians((-20, 0, 20)):
                    x = self.start(lined, dist, size, aside)
                    cam = np.arange(7 * g, 7 * g + 7)
                    for scale in (150.0, 40.0):
                        x, cost = self.solve(x, 40, cam, scale, mine)
                    if cost < best:
                        best, out[cam] = cost, x[cam]
        return out

    def solve(self, x, rounds=80, free=None, forgive=F_PX, pieces=None):
        free = np.arange(len(x)) if free is None else free
        lags = slice(self.nc + 4, self.nc + 4 + self.np)
        lag0 = x[lags].copy()

        def f(y):
            z = x.copy()
            z[free] = y
            return np.r_[np.concatenate([e.ravel() for e in self.miss(z, pieces)]), 70 * (z[self.nc:self.nc + 3] - self.mount),
                         2 * (z[lags] - lag0)]
        lo, hi = np.full(len(x), -np.inf), np.full(len(x), np.inf)
        lo[self.nc + 3], hi[self.nc + 3] = .6, 1.6
        for g in range(len(self.groups)):
            lo[7 * g + 6], hi[7 * g + 6] = .4, 12
        y0 = np.clip(x[free], lo[free] + 1e-6, hi[free] - 1e-6)
        q = least_squares(f, y0, loss='soft_l1', f_scale=forgive, bounds=(lo[free], hi[free]), x_scale='jac',
                          max_nfev=rounds)
        z = x.copy()
        z[free] = q.x
        return z, q.cost

    def size(self, x):
        return float(x[self.nc + 3])

    def typical(self, x):
        e = np.concatenate([np.linalg.norm(e, axis=-1)[p['w'] > 0] for e, p in zip(self.miss(x), self.pieces)])
        return float(np.median(e))

    def redrawn(self, rng):
        """the same scene from frames drawn again with replacement"""
        import copy
        s = copy.copy(self)
        s.pieces = []
        for p in self.pieces:
            i = rng.integers(0, len(p['vt']), len(p['vt']))
            s.pieces.append(dict(p, vt=p['vt'][i], xy=p['xy'][i], w=p['w'][i]))
        return s


def pick_by_place(takes, seen, lined, group, mount, x):
    """Choose the performer again in each frame, now by where they stand. The skeleton projected on the wall copies the
    suit's pose exactly, so line_up cannot tell it from the performer. -> (lined, frames dropped, picks changed)"""
    s = Scene(takes, seen, lined, group, mount)
    typical, new, dropped, changed = s.typical(x), {}, 0, 0
    everyone = {n: dict(q, pick=np.flatnonzero((seen[n]['moved'] < STILL_PX) &
                                               ((seen[n]['kp'][:, USED, 2] > .4).sum(1) >= 8))) for n, q in lined.items()}
    for n, q in lined.items():
        v = seen[n]
        a = Scene(takes, seen, everyone, group, mount, [n])
        i = s.names.index(n)
        old = [(k, p) for k, p in enumerate(s.pieces) if p['name'] == n]
        y = np.zeros(a.nc + 4 + a.np + a.nt)                               # this take's part of the answer
        g = s.groups.index(group[n])
        y[:7], y[a.nc:a.nc + 4] = x[7 * g:7 * g + 7], x[s.nc:s.nc + 4]
        lag = np.median([x[s.nc + 4 + k] for k, _ in old])
        y[a.nc + 4:a.nc + 4 + a.np], y[-1] = lag, x[s.nc + 4 + s.np + i]
        off = np.full(len(v['vt']), np.inf)
        order = np.concatenate([everyone[n]['pick'][(v['vt'][everyone[n]['pick']] // PIECE_S).astype(int) == k]
                                for k in np.unique((v['vt'][everyone[n]['pick']] // PIECE_S).astype(int))])
        e = np.concatenate([np.linalg.norm(m, axis=-1) for m in a.miss(y)])
        seen_ = np.concatenate([p['w'] > 0 for p in a.pieces])
        _, _, ok = at(takes[n], v['vt'][order] + lag, 'T', 'K')
        for r, k in enumerate(order):
            if ok[r]:
                off[k] = np.median(e[r][seen_[r]])
        pick = []
        for f in np.unique(v['frame']):
            who = np.flatnonzero(v['frame'] == f)
            k = who[np.argmin(off[who])]
            if off[k] < max(50.0, 4 * typical):
                pick.append(k)
        dropped += len(set(v['frame'][q['pick']]) - set(v['frame'][pick]))
        changed += len(set(pick) - set(q['pick']))
        if len(pick) >= 6:
            new[n] = dict(q, pick=np.array(pick, int))
    return new, dropped, changed


_shared = {}


def _share(*a):
    _shared['a'] = a


def _run(job):
    """one solve: (label, takes kept, a finished answer to start from or None, first size, redraw seed, joints)"""
    label, keep, first, size, seed, joints = job
    takes, seen, lined, group, mount = _shared['a']
    s = Scene(takes, seen, lined, group, mount, keep, joints)
    if joints is not None:                                                # everything else as already solved
        x, cost = s.solve(first, free=np.arange(s.nc, s.nc + 4))
    else:
        x = s.place_cameras(lined, size) if first is None else first.copy()
        if seed is not None:
            s = s.redrawn(np.random.default_rng(seed))
        for scale in ((60.0, 25.0, F_PX) if first is None else (F_PX,)):
            x, cost = s.solve(x, forgive=scale)
    return label, s.size(x), s.typical(x), cost, x


def _first(*args):
    _share(*args)
    return _run(('first', None, None, 1.0, None, None))[4]


def solve_session(takes, seen, lined, group, mount, jobs=6, redraws=10):
    """-> dict with the size (true / assumed) and everything that says how far to trust it"""
    dropped = changed = 0
    for _ in range(3):
        x = _first(takes, seen, lined, group, mount)
        again, a, b = pick_by_place(takes, seen, lined, group, mount, x)
        if not again or (a == 0 and b == 0):
            break
        lined, dropped, changed = again, dropped + a, changed + b
    names = list(lined)
    args = takes, seen, lined, group, mount
    with ProcessPoolExecutor(jobs, initializer=_share, initargs=args) as pool:
        starts = list(pool.map(_run, [('start', None, None, z, None, None) for z in (.8, .9, 1.0, 1.1, 1.25)]))
        best = min(starts, key=lambda r: r[3])
        x = best[4]
        same = [r[1] for r in starts if r[3] < 1.02 * best[3]]
        alone = {r[0]: r[1:3] for r in pool.map(_run, [(n, [n], None, 1.0, None, None) for n in names])}
        again = [r[1] for r in pool.map(_run, [('again', None, x, 1.0, k, None) for k in range(redraws)])]
        parts = {r[0]: r[1] for r in pool.map(_run, [(k, None, x, 1.0, None, j) for k, j in (
            ('head and ankles', TALL), ('legs', LEGS), ('arms and shoulders', UPPER))])}
    s = Scene(*args)
    return dict(lined=lined, dropped=dropped, changed=changed, size=best[1], typical=best[2], x=x, same=same, starts=[r[1] for r in starts], alone=alone,
                redrawn=float(np.std(again)), parts=parts, scene=s,
                turns={n: float((np.degrees(x[s.nc + 4 + s.np + i]) + 180) % 360 - 180) for i, n in enumerate(s.names)})


# ---- a session -----------------------------------------------------------------------------------------------------

def pair_clips(folder, takes):
    """by the number after 'take' in both names"""
    def number(p):
        m = re.search(r'take[_ ]?(\d+)', os.path.basename(p), re.I)
        return int(m.group(1)) if m else None
    clips = {}
    for f in sorted(glob.glob(os.path.join(glob.escape(folder), '*'))):
        if os.path.splitext(f)[1].lower() in ('.mov', '.mp4', '.m4v') and number(f) is not None:
            clips.setdefault(number(f), []).append(f)
    return {n: {'video': clips[number(p)][0]} for n, p in takes.items() if len(clips.get(number(p), [])) == 1}


def session(folder, video=None, pairs=None, skip=(), out=None, frames=220, search=10.0, fresh=False, jobs=6, gvhmr=GVHMR,
            say=print):
    paths = {os.path.splitext(os.path.basename(f))[0]: f for f in sorted(glob.glob(os.path.join(glob.escape(folder), '*.npz')))}
    paths = {n: f for n, f in paths.items() if not any(s in n for s in skip)}
    pairs = pairs if pairs is not None else pair_clips(video, paths)
    unknown = [n for n in pairs if n not in paths and not any(s in n for s in skip)]
    if unknown:
        raise ValueError('no such take: ' + ', '.join(unknown))
    paths = {n: f for n, f in paths.items() if n in pairs}
    if not paths:
        raise ValueError('no take has a video')
    betas = glob.glob(os.path.join(glob.escape(folder), '*betas*.npy'))
    if len(betas) != 1:
        raise ValueError('expected one *betas*.npy beside the takes, found %d' % len(betas))
    body = C.load_betas(betas[0])
    body.setdefault('gender', 'neutral')
    assumed = 100 * standing_height(body['betas'], body['gender'])

    recipe = os.path.join(folder, 'smpl', 'recipe.json')
    given = json.load(open(recipe)).get('all', {}) if os.path.exists(recipe) else {}
    setup = dict(on=given.get('tracker_on', C.ON_BACK))
    J, _ = C.rest_body(body['gender'], body['betas'])
    place = np.array(given['tracker_at'], float) / 100 if 'tracker_at' in given else np.array([0, .08, -.10])
    mount = place + J[0] - J[C.SEGMENTS[setup['on']][0]]

    takes = {}
    for n, f in paths.items():
        try:
            takes[n] = load_take(f, body, setup, gvhmr)
        except ValueError as e:
            say('%s: left out, %s' % (n, e))
    out = out or os.path.join(folder, 'height_from_video')
    os.makedirs(out, exist_ok=True)
    cache = os.path.join(out, 'joints.npz')
    seen = None
    want = json.dumps([[n, pairs[n]] for n in takes] + [frames], sort_keys=True)
    if os.path.exists(cache) and not fresh:
        with np.load(cache, allow_pickle=True) as z:
            if str(z['want']) == want:
                seen = z['seen'].item()
    t0 = time.time()
    if seen is None:
        seen = read_video({n: pairs[n] for n in takes}, {n: len(t['T']) / t['fps'] for n, t in takes.items()}, frames,
                          jobs, gvhmr)
        np.savez_compressed(cache, want=np.array(want), seen=np.array(seen, dtype=object))
    group = cameras(seen)
    t1 = time.time()

    say('%s: assumed %.1f cm, %s body, tracker on the %s' % (os.path.basename(folder.rstrip('/')), assumed,
                                                             body['gender'], setup['on'].replace('_', ' ')))
    lined = {}
    with ProcessPoolExecutor(jobs) as pool:
        todo = {n: pool.submit(line_up, takes[n], seen[n], search) for n in seen}
        for n, f in todo.items():
            q = f.result()
            still = np.mean(seen[n]['moved'] < STILL_PX)
            if q is None:
                say('  %-44s left out: too few usable frames%s' % (n[:44], '' if still > .5 else ', the camera moves'))
            elif q['miss'] > ALIKE or len(q['pick']) < 6:
                say('  %-44s left out: the pose does not match the video (%.3f, %d frames)' % (n[:44], q['miss'], len(q['pick'])))
            else:
                lined[n] = q
    if not lined:
        raise ValueError('no take could be lined up with its video')
    t2 = time.time()
    r = solve_session(takes, seen, lined, group, mount, jobs)
    print('  (video %.0f s, lining up %.0f s, solving %.0f s)' % (t1 - t0, t2 - t1, time.time() - t2), file=sys.stderr)
    for n in lined.keys() - r['lined'].keys():
        say('  %-44s left out: nobody stands where the tracker says' % n[:44])
    lined = r['lined']
    if r['dropped'] or r['changed']:
        say('  %d frames dropped and %d given to another person after checking where they stand' % (r['dropped'], r['changed']))
    for n in lined:
        T = at(takes[n], seen[n]['vt'][lined[n]['pick']] + lined[n]['lag'], 'T')[0]
        r.setdefault('spread', {})[n] = float(np.linalg.norm(np.ptp(T[:, :2], axis=0)))
        say('  %-44s %3d frames, camera %d, %+.2f s, pose %.3f (next best %.3f), moved over %.1f m, turn %.0f: alone %.0f cm'
            % (n[:44], len(lined[n]['pick']), group[n] + 1, lined[n]['lag'], lined[n]['miss'], lined[n]['second'],
               r['spread'][n], r['turns'][n], assumed * r['alone'][n][0]))
    alone = np.array([assumed * r['alone'][n][0] for n in lined if r['spread'][n] > 1.0])
    parts = {k: assumed * v for k, v in r['parts'].items()}
    height = assumed * r['size']
    # reasons to doubt: the frames drawn, takes that disagree, head and ankles against the whole, and 2 cm for the rest.
    # Not the legs: they read 4 to 12% high in five of six subjects (December 2026), the joint finder's hips are not SMPL's
    wide = np.sqrt((assumed * r['redrawn']) ** 2 + (np.std(alone, ddof=1) ** 2 / len(alone) if len(alone) > 1 else 25.0)
                   + (parts['head and ankles'] - height) ** 2 + 2.0 ** 2)
    say('  HEIGHT %.1f cm +- %.0f   (assumed %.1f: size %.3f; typical miss %.0f px)' % (height, wide, assumed, r['size'],
                                                                                       r['typical']))
    if len(alone):
        say('    single takes that travel over 1 m: %d, middle %.0f, from %.0f to %.0f cm' % (len(alone), np.median(alone),
                                                                                          alone.min(), alone.max()))
    say('    by part of the body: ' + ', '.join('%s %.0f' % kv for kv in parts.items()))
    say('    frames drawn again: +- %.1f cm; %d of %d first guesses end in the same place' % (
        assumed * r['redrawn'], len(r['same']), len(r['starts'])))
    r.update(height=height, error=wide, assumed=assumed, lined=lined, group=group, seen=seen, takes=takes)
    return r


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('folder', help='session folder: takes and their *betas*.npy')
    p.add_argument('--video', help='folder of clips, one for each take, with the take number in the name')
    p.add_argument('--pairs', help='JSON file saying which video goes with which take')
    p.add_argument('--skip', nargs='*', default=[], help='leave out takes whose name contains this')
    p.add_argument('--out', help='folder for the report and the joints found (default: height_from_video in the session)')
    p.add_argument('--frames', type=int, default=220, help='pictures to look at, shared among the takes')
    p.add_argument('--search', type=float, default=10.0, help='seconds either way to look for the start of a take')
    p.add_argument('--fresh', action='store_true', help='find the joints again')
    p.add_argument('--gvhmr', default=GVHMR, help='GVHMR checkout with the ViTPose checkpoint')
    p.add_argument('--jobs', type=int, default=min(6, os.cpu_count() or 1))
    a = p.parse_args(argv)
    if bool(a.video) == bool(a.pairs):
        p.error('give either --video or --pairs')
    lines = []

    def say(s):
        print(s, flush=True)
        lines.append(s)
    out = a.out or os.path.join(a.folder, 'height_from_video')
    session(a.folder, a.video, json.load(open(a.pairs)) if a.pairs else None, a.skip, out, a.frames, a.search, a.fresh,
            a.jobs, a.gvhmr, say)
    with open(os.path.join(out, 'report.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    main()
