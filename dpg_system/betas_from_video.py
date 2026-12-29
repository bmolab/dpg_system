"""SMPL body shape (betas) from a video, without the rest of a pose pipeline.

A performer's shape does not change during a video, so there is no need to
track them through it. This looks at a few dozen frames scattered over the
video, takes a shape estimate from each and keeps the median.

Two separate jobs:

estimate_betas()  video -> betas of the NEUTRAL SMPL body. A small person
                  detector, then SPIN (the single-image network VIBE is built
                  on; its weights ship with VIBE). SPIN rather than VIBE because
                  VIBE's recurrent stage expects consecutive frames.

fit_smplh()       neutral betas -> betas of the male, female or neutral SMPL-H
                  body, optionally meeting a measured height and weight. For
                  male and female this step is not optional: betas only mean
                  something for the model they were made with. Neutral betas
                  put straight into the male model gave a body 4 to 16 cm too
                  tall for some performers, and beta_0 even has the opposite
                  sign.

Everything runs on the CPU. torchvision's detector on Apple's GPU stalls it
badly enough that macOS cancels other GPU work, and a patch may be drawing.
"""
import os
import threading

import cv2
import numpy as np
import torch
import torch.nn as nn

SPIN_FILE = 'spin_model_checkpoint.pth.tar'
MEAN_FILE = 'smpl_mean_params.npz'
NEUTRAL_FILE = 'SMPL_NEUTRAL.pkl'
_HERE = os.path.dirname(os.path.abspath(__file__))

# Where VIBE's data files are looked for when no folder is given.
MODEL_FOLDERS = [os.path.join(_HERE, 'models', 'vibe_data'),
                 os.path.expanduser('~/Dev/VIBE/data/vibe_data')]

BODY_DENSITY = 985.0      # kg per cubic metre, whole body with some air in the lungs
MIN_PERSON_HEIGHT = 0.2   # of the frame height; smaller is too few pixels to judge
TRIES_PER_SAMPLE = 6      # give up after looking at this many frames per sample wanted

_cache = {}
_cache_lock = threading.Lock()


class Cancelled(Exception):
    pass


def _cached(key, make):
    with _cache_lock:
        if key not in _cache:
            _cache[key] = make()
        return _cache[key]


def find_model_folder(folder=''):
    """The folder holding VIBE's data files; raises with what is missing."""
    needed = (SPIN_FILE, MEAN_FILE, NEUTRAL_FILE)
    candidates = [os.path.expanduser(folder)] if folder else MODEL_FOLDERS
    for c in candidates:
        if all(os.path.isfile(os.path.join(c, f)) for f in needed):
            return c
    raise FileNotFoundError('VIBE data files (%s) not found in %s' % (', '.join(needed), ' or '.join(candidates)))


# ---------------------------------------------------------------- the networks

class SpinShape(nn.Module):
    """SPIN, down to its shape output. Pose and camera are still iterated,
    because each round of the shape estimate depends on them."""

    def __init__(self, folder):
        super().__init__()
        import torchvision
        self.cnn = torchvision.models.resnet50(weights=None)
        self.cnn.fc = nn.Identity()
        self.fc1 = nn.Linear(2048 + 144 + 10 + 3, 1024)
        self.fc2 = nn.Linear(1024, 1024)
        self.decpose = nn.Linear(1024, 144)
        self.decshape = nn.Linear(1024, 10)
        self.deccam = nn.Linear(1024, 3)
        mean = np.load(os.path.join(folder, MEAN_FILE))
        for name in ('pose', 'shape', 'cam'):
            self.register_buffer('mean_' + name, torch.tensor(mean[name]).float().reshape(1, -1), persistent=False)
        state = torch.load(os.path.join(folder, SPIN_FILE), map_location='cpu', weights_only=False)['model']
        self.cnn.load_state_dict({k: v for k, v in state.items() if k.startswith(('conv1', 'bn1', 'layer'))})
        head = {k: v for k, v in state.items() if k.startswith(('fc1', 'fc2', 'dec'))}
        missing = self.load_state_dict(head, strict=False).missing_keys
        if any(not k.startswith('cnn.') for k in missing):
            raise RuntimeError('SPIN checkpoint lacks ' + ', '.join(missing))
        self.eval()

    def forward(self, crops):
        x = self.cnn(crops)
        pose, shape, cam = (m.expand(len(x), -1) for m in (self.mean_pose, self.mean_shape, self.mean_cam))
        for _ in range(3):
            h = self.fc2(self.fc1(torch.cat([x, pose, shape, cam], 1)))
            pose, shape, cam = pose + self.decpose(h), shape + self.decshape(h), cam + self.deccam(h)
        return shape


def _make_detector():
    from torchvision.models import detection
    return detection.fasterrcnn_mobilenet_v3_large_fpn(weights='DEFAULT').eval()


def find_people(frame_bgr, min_score=0.7):
    """Boxes (N, 4: left, top, right, bottom) of the people in a frame."""
    detector = _cached('detector', _make_detector)
    x = torch.from_numpy(frame_bgr[..., ::-1].copy()).permute(2, 0, 1).float().div(255)
    with torch.no_grad():
        out = detector([x])[0]
    return out['boxes'][(out['labels'] == 1) & (out['scores'] > min_score)].numpy()


PERSON_CHOICES = ['tallest', 'leftmost', 'rightmost']


def pick_person(boxes, width, height, which='tallest'):
    """The wanted person's box, or None unless they are whole and clear: large
    enough, inside the frame, and not overlapping anyone else."""
    if len(boxes) == 0:
        return None
    big = boxes[(boxes[:, 3] - boxes[:, 1]) >= MIN_PERSON_HEIGHT * height]
    if len(big) == 0:
        return None
    if which == 'leftmost':
        box = big[np.argmin(big[:, 0] + big[:, 2])]
    elif which == 'rightmost':
        box = big[np.argmax(big[:, 0] + big[:, 2])]
    else:
        box = big[np.argmax(big[:, 3] - big[:, 1])]
    if box[0] < 4 or box[1] < 4 or box[2] > width - 4 or box[3] > height - 4:
        return None
    for other in boxes:
        if other is box or np.array_equal(other, box):
            continue
        if min(box[2], other[2]) > max(box[0], other[0]) and min(box[3], other[3]) > max(box[1], other[1]):
            return None
    return box


def crop_person(frame_bgr, box, size=224):
    """Square RGB crop, framed the way VIBE's demo frames it."""
    side = max(box[2] - box[0], box[3] - box[1]) * 1.1
    k = size / side
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    m = np.float32([[k, 0, size / 2 - k * cx], [0, k, size / 2 - k * cy]])
    return cv2.warpAffine(frame_bgr, m, (size, size))[..., ::-1].copy()


def crops_to_betas(crops, folder=''):
    """(N, 224, 224, 3) uint8 RGB -> (N, 10) neutral SMPL betas."""
    folder = find_model_folder(folder)
    net = _cached(('spin', folder), lambda: SpinShape(folder))
    x = np.asarray(crops, dtype=np.float32) / 255.0
    x = (x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
    x = torch.from_numpy(x.transpose(0, 3, 1, 2).copy())
    with torch.no_grad():
        return torch.cat([net(x[i:i + 16]) for i in range(0, len(x), 16)]).numpy()


# ------------------------------------------------------------------- the video

def scattered(n):
    """n numbers in 0..1 that are evenly spread however early you stop
    (the van der Corput sequence: 1/2, 1/4, 3/4, 1/8 ...)."""
    out = []
    for i in range(1, n + 1):
        x, base = 0.0, 0.5
        while i:
            x += base * (i & 1)
            i >>= 1
            base /= 2
        out.append(x)
    return out


def estimate_betas(path, samples=40, start=0.0, end=0.0, person='tallest', folder='',
                   progress=None, cancelled=None):
    """Neutral betas for each usable frame.

    start, end: seconds; end 0 means the end of the video.
    progress(found, looked): called after each frame looked at.
    cancelled(): return True to stop; raises Cancelled.

    Returns {'betas': (N, 10), 'crops': (N, 224, 224, 3), 'times': (N,), 'looked': int},
    in time order.
    """
    folder = find_model_folder(folder)      # fail before the slow part, not after
    path = os.path.expanduser(path)
    if not os.path.isfile(path):
        raise FileNotFoundError('no such video: ' + path)
    cap = cv2.VideoCapture(path)
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or total < 1 or fps <= 0:
            raise ValueError('cannot read video: ' + path)
        first = min(max(int(start * fps), 0), total - 1)
        last = min(int(end * fps), total) if end > 0 else total
        if last <= first:
            raise ValueError('end is not after start')
        samples = max(int(samples), 1)
        frames = dict.fromkeys(first + int(s * (last - first)) for s in scattered(samples * TRIES_PER_SAMPLE))
        found, looked = [], 0
        for f in frames:
            if cancelled is not None and cancelled():
                raise Cancelled()
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, frame = cap.read()
            looked += 1
            if ok:
                h, w = frame.shape[:2]
                box = pick_person(find_people(frame), w, h, person)
                if box is not None:
                    found.append((f / fps, crop_person(frame, box)))
            if progress is not None:
                progress(len(found), looked)
            if len(found) >= samples:
                break
    finally:
        cap.release()
    if not found:
        raise ValueError('nobody whole and unobstructed in %d frames' % looked)
    found.sort(key=lambda s: s[0])
    crops = np.stack([c for _, c in found])
    return {'betas': crops_to_betas(crops, folder), 'crops': crops,
            'times': np.array([t for t, _ in found]), 'looked': looked}


def contact_sheet(crops, times, kept, tile=112, columns=8):
    """One RGB picture of the numbered crops, dropped ones darkened."""
    tiles = []
    for i, (crop, t) in enumerate(zip(crops, times)):
        im = cv2.resize(crop, (tile, tile), interpolation=cv2.INTER_AREA)
        if not kept[i]:
            im = im // 4
        colour = (255, 255, 0) if kept[i] else (255, 80, 80)
        for text, y in ((str(i), 14), ('%d:%02d' % divmod(int(t), 60), tile - 5)):
            cv2.putText(im, text, (3, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(im, text, (3, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, colour, 1, cv2.LINE_AA)
        tiles.append(im)
    while len(tiles) % columns:
        tiles.append(np.zeros((tile, tile, 3), np.uint8))
    return np.vstack([np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)])


# ------------------------------------------------------- neutral SMPL -> SMPL-H

class ShapeSpace:
    """Rest-pose surface of a body model as a function of betas."""

    def __init__(self, template, directions, faces, joint_regressor=None):
        self.template = np.asarray(template, dtype=np.float64)
        self.directions = np.asarray(directions, dtype=np.float64)[..., :10]
        self.faces = np.asarray(faces, dtype=np.int64)
        if joint_regressor is not None:
            regressor = np.asarray(joint_regressor, dtype=np.float64)
            self.joint_template = regressor @ self.template
            self.joint_directions = np.einsum('jv,vkc->jkc', regressor, self.directions)

    def surface(self, betas):
        return self.template + self.directions @ np.asarray(betas, dtype=np.float64)[:10]


def neutral_space(folder=''):
    path = os.path.join(find_model_folder(folder), NEUTRAL_FILE)

    def load():
        import smplx
        m = smplx.SMPL(path, gender='neutral', num_betas=10)
        return ShapeSpace(m.v_template.numpy(), m.shapedirs.numpy(), m.faces)
    return _cached(('neutral', path), load)


def smplh_space(gender):
    from dpg_system.smpl_processor import _get_cached_smplx_model
    from dpg_system.smplh_models import smplh_gender_tag
    tag = smplh_gender_tag(gender, _HERE)
    if tag != gender.upper():       # falling back here would undo the whole point
        raise FileNotFoundError('the %s SMPL-H model is not installed' % gender)

    def load():
        m = _get_cached_smplx_model(_HERE, tag)
        return ShapeSpace(m.v_template.numpy(), m.shapedirs.numpy(), m.faces, m.J_regressor.numpy())
    return _cached(('smplh', tag), load)


def body_height(surface):
    """Standing height in metres, barefoot."""
    return float(np.ptp(surface[:, 1]))


def body_volume(surface, faces):
    a, b, c = (surface[faces[:, i]] for i in range(3))
    return float(np.einsum('ij,ij->', a, np.cross(b, c)) / 6.0)


def body_weight(surface, faces):
    """Weight in kg implied by the volume."""
    return body_volume(surface, faces) * BODY_DENSITY


def refit_bones(space, reference, beta1, height=None, reg=1e-4):
    """The betas with beta_1 = beta1 whose major bones are as long as those of
    reference: what solve() in smpl_utilities/solve_betas_for_weight.py finds,
    with the option of holding the standing height (metres) as well."""
    from dpg_system.smpl_utilities.solve_betas_for_weight import MAJOR_BONES
    parent, child = np.array(MAJOR_BONES).T
    offset = space.joint_template[child] - space.joint_template[parent]
    change = space.joint_directions[child] - space.joint_directions[parent]
    reference = np.asarray(reference, dtype=np.float64)[:10]
    free = np.arange(10) != 1
    target = np.linalg.norm(offset + change @ reference, axis=1)
    x = reference.copy()
    x[1] = beta1
    for _ in range(50):
        bones = offset + change @ x
        lengths = np.linalg.norm(bones, axis=1)
        J = np.einsum('bk,bkc->bc', bones / lengths[:, None], change)[:, free]
        K = J.T @ J + reg * np.eye(9)
        rhs = J.T @ (target - lengths) + reg * (reference - x)[free]
        if height is not None:
            y = space.template[:, 1] + space.directions[:, 1] @ x
            top, bottom = np.argmax(y), np.argmin(y)
            row = (space.directions[top, 1] - space.directions[bottom, 1])[free]
            K = np.block([[K, row[:, None]], [row[None], np.zeros((1, 1))]])
            rhs = np.append(rhs, height - (y[top] - y[bottom]))
        step = np.linalg.solve(K, rhs)[:9]
        x[free] += step
        if np.abs(step).max() < 1e-7:
            break
    return x


def solve_for_weight(space, reference, weight, height=None, reg=1e-4):
    """Betas of the body that weighs weight kg, with the bone lengths of
    reference and its height (or the one given, metres). Weight goes on through
    beta_1, the main way girth varies between people, so it lands where it
    usually does. Heavier is a NEGATIVE beta_1, in all three models."""
    from scipy.optimize import brentq
    if height is None:
        height = body_height(space.surface(reference))

    def excess(beta1):
        return body_weight(space.surface(refit_bones(space, reference, beta1, height, reg)), space.faces) - weight
    limit = 10.0
    if excess(limit) > 0 or excess(-limit) < 0:
        raise ValueError('no body of %.0f cm weighs %g kg' % (height * 100, weight))
    return refit_bones(space, reference, brentq(excess, -limit, limit, xtol=1e-6), height, reg)


def fit_smplh(neutral_betas, gender='male', height=0.0, weight=0.0, folder=''):
    """Betas of the SMPL-H body closest to the neutral body, vertex for vertex
    (the two models share a mesh layout).

    height (metres), weight (kg): measured values the result must meet; 0 for
    unknown. A measured height scales the whole estimated body first, because
    what a single camera gives is proportions - size is close to a guess.
    A measured weight then changes the girth, keeping bones and height.

    Returns {'betas', 'height', 'weight', 'video_height', 'video_weight', 'error'}:
    height and weight of the result, the same for the unfitted neutral body, and
    the mean distance in metres between the two surfaces.
    """
    source, target = neutral_space(folder), smplh_space(gender)
    goal = source.surface(neutral_betas)
    video_height, video_weight = body_height(goal), body_weight(goal, source.faces)
    if height > 0:
        goal = goal * (height / video_height)

    n = len(goal)
    D = target.directions - target.directions.mean(0)
    y = (goal - goal.mean(0)) - (target.template - target.template.mean(0))
    # A slight pull holds betas the surface barely depends on. Neutral SMPL and
    # neutral SMPL-H share their shape directions, so there it pulls towards the
    # estimate itself, which then comes through unchanged.
    pull = 1e-6
    towards = np.asarray(neutral_betas, dtype=np.float64)[:10] if gender == 'neutral' else np.zeros(10)
    A = np.einsum('vkc,vkd->cd', D, D) / n + pull * np.eye(10)
    b = np.einsum('vkc,vk->c', D, y) / n + pull * towards
    x = np.linalg.solve(A, b)

    # Least squares with the height as an equality constraint, straightened out
    # about the current answer and solved again until it holds.
    if height > 0:
        for _ in range(30):
            s = target.surface(x)
            top, bottom = np.argmax(s[:, 1]), np.argmin(s[:, 1])
            C = (target.directions[top, 1] - target.directions[bottom, 1])[None]
            K = np.block([[A, C.T], [C, np.zeros((1, 1))]])
            new = np.linalg.solve(K, np.append(b, C @ x + height - body_height(s)))[:10]
            step = np.abs(new - x).max()
            x = new
            if step < 1e-6:
                break
    if weight > 0:
        x = solve_for_weight(target, x, weight, height if height > 0 else None)

    s = target.surface(x)
    error = np.linalg.norm((s - s.mean(0)) - (goal - goal.mean(0)), axis=1).mean()
    return {'betas': x.astype(np.float32), 'height': body_height(s), 'weight': body_weight(s, target.faces),
            'video_height': video_height, 'video_weight': video_weight, 'error': float(error)}
