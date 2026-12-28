"""SMPL-H body surface for a clip: real soles, each performer's own betas."""
import os

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get('SMPLH_DIR') or os.path.normpath(
    os.path.join(HERE, '..', '..', '..', 'assets', 'smplh'))
TO_Y_UP = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])
_models = {}


def model(gender):
    if gender not in _models:
        d = np.load(os.path.join(MODELS, f'SMPLH_{gender.upper()}.npz'), allow_pickle=True)
        parents = d['kintree_table'][0].astype(int)
        parents[0] = -1
        _models[gender] = dict(
            v=d['v_template'].astype(float), shape=d['shapedirs'].astype(float),
            pose=d['posedirs'].astype(np.float32), J=np.asarray(d['J_regressor']),
            w=d['weights'].astype(np.float32), f=d['f'].astype(np.uint16), parents=parents)
    return _models[gender]


def build(poses, trans, betas, gender):
    """poses (n, 156) and trans (n, 3), z up -> vertices (n, 6890, 3) and joints (n, 52, 3), y up.
    The pelvis joint is put at trans, as the pipeline does."""
    m = model(gender)
    n, k = len(poses), min(len(betas), m['shape'].shape[2])
    v = m['v'] + m['shape'][:, :, :k] @ np.asarray(betas[:k], float)
    J = m['J'] @ v
    local = R.from_rotvec(np.asarray(poses, float).reshape(-1, 3)).as_matrix().reshape(n, 52, 3, 3)
    G, p = np.zeros((n, 52, 3, 3)), np.zeros((n, 52, 3))
    G[:, 0], p[:, 0] = TO_Y_UP @ local[:, 0], np.asarray(trans, float) @ TO_Y_UP.T
    for j in range(1, 52):
        q = m['parents'][j]
        G[:, j] = G[:, q] @ local[:, j]
        p[:, j] = p[:, q] + G[:, q] @ (J[j] - J[q])
    bend = (local[:, 1:] - np.eye(3)).reshape(n, -1).astype(np.float32)
    rest = v.astype(np.float32) + (bend @ m['pose'].reshape(-1, bend.shape[1]).T).reshape(n, -1, 3)
    shift = (p - np.einsum('njab,jb->nja', G, J)).astype(np.float32)
    turn = np.einsum('vj,njab->nvab', m['w'], G.astype(np.float32), optimize=True)
    out = np.einsum('nvab,nvb->nva', turn, rest, optimize=True)
    out += np.einsum('vj,nja->nva', m['w'], shift, optimize=True)
    return out, p


def parts(gender):
    """Per vertex: 0 body, 1 left leg, 2 right leg, 3 left arm, 4 right arm."""
    j = model(gender)['w'].argmax(1)
    group = np.zeros(52, np.uint8)
    group[[1, 4, 7, 10]], group[[2, 5, 8, 11]] = 1, 2
    group[[16, 18, 20] + list(range(22, 37))] = 3
    group[[17, 19, 21] + list(range(37, 52))] = 4
    return group[j]


def soles(gender, foot):
    """Vertices on the underside of one foot (0 left, 1 right), and which are heel / ball / toe."""
    m = model(gender)
    own = np.isin(m['w'].argmax(1), [[7, 10], [8, 11]][foot])
    y = m['v'][:, 1]
    under = np.flatnonzero(own & (y < y[own].min() + .02))
    z = m['v'][under, 2]
    u = (z - z.min()) / np.ptp(z)
    return under, np.where(u < .33, 0, np.where(u < .78, 1, 2))
