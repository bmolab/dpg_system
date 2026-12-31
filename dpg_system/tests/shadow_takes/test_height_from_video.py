"""height_from_video.py against known truth: optical AMASS takes rewritten as suit files, seen by an invented camera, with
suit-like angle errors, joint-finder noise, a wrong person in some frames, and a body assumed 8% too tall or short.
Needs the AMASS folder and the GVHMR checkout; no video is read. Run directly:

    python dpg_system/tests/shadow_takes/test_height_from_video.py
"""
import os
import sys

import numpy as np
from scipy.signal import lfilter
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_convert_shadow_takes as V                                                 # noqa: E402
import height_from_video as H                                                         # noqa: E402
import convert_shadow_takes as C                                                      # noqa: E402


def drifting(rng, n, degrees, fps, seconds=8.0):
    a = np.exp(-1 / (seconds * fps))
    return R.from_rotvec(np.radians(degrees) * lfilter([np.sqrt(1 - a * a)], [1, -a], rng.normal(size=(n + 3000, 3)),
                                                       axis=0)[3000:])


def scene(f, wrong, seed, dist=5.0, error_deg=4.0, noise_px=6.0, lag=1.3):
    """-> take as the tool loads it (body wrong by the factor given), what the camera saw"""
    rng = np.random.default_rng(seed)
    suit, true = V.fake_suit(f, turn=-89.0, seed=seed)
    n, fps = len(suit['quats']), true['fps']
    full = np.zeros((n, 37, 4))
    full[..., 0] = 1
    full[:, C.ACTIVE_TO_SHADOW] = suit['quats']
    j = C.SEGMENTS[C.ON_BACK][0]
    K, G = H.seen_joints(full, true['betas'], true['gender'], j)
    clean, bad, _, _ = C.clean_tracker(suit['trans_raw'], fps, 8.0)
    P = C.joints_from_pelvis(C.world_rotations(true['local']), true['J'])
    X = (true['pelvis'] + P[:, j])[:, None] + K                               # the true body in the suit's world
    look, mid = rng.uniform(0, 2 * np.pi), np.median(X.reshape(-1, 3), 0)
    fwd = np.array([np.cos(look), np.sin(look), 0])
    cam = np.r_[R.from_matrix(np.stack([np.cross(fwd, [0, 0, 1]), [0, 0, -1.0], fwd])).as_rotvec(),
                mid - dist * fwd + [0, 0, .4], .33 * dist]
    t = np.linspace(2, n / fps - 2, 40)
    i = (t * fps).astype(int)
    xy = H.project(X[i], cam, np.array([960, 540.0])) + rng.normal(0, noise_px, (len(i), K.shape[1], 2))
    kp = np.zeros((len(i), 17, 3))
    kp[:, H.USED, :2], kp[:, H.USED, 2] = xy, .9
    other = kp[rng.permutation(len(i))][:20].copy()                           # somebody else, in half the frames
    other[..., 0] += 300
    seen = dict(vt=np.r_[t, t[:20]] - lag, frame=np.r_[np.arange(len(i)), np.arange(20)], kp=np.r_[kp, other],
                moved=np.zeros(len(i) + 20), empty=np.zeros((540, 960), np.uint8), size=np.array([1920, 1080]))
    q = full.copy()                                                           # now the suit gets its errors
    for s in range(37):
        q[:, s] = (R.from_quat(q[:, s][:, [1, 2, 3, 0]]) * drifting(rng, n, error_deg / 1.5, fps)).as_quat()[:, [3, 0, 1, 2]]
    K, G = H.seen_joints(q, true['betas'], true['gender'], j)
    return dict(T=C.z_up(clean), K=K * wrong, H=G, bad=bad, fps=fps, name='a', room='new'), seen


def main():
    files, errors = V.takes(per_set=2), []
    for k, f in enumerate(files):
        wrong = (1.08, .92)[k % 2]
        take, seen = scene(f, wrong, k)
        lined = H.line_up(take, seen, 4.0)
        name = os.path.basename(f)[:40]
        if lined is None or lined['miss'] > H.ALIKE:
            print('%-42s not lined up' % name)
            continue
        travel = np.linalg.norm(np.ptp(take['T'][:, :2], axis=0))
        r = H.solve_session({'a': take}, {'a': seen}, {'a': lined}, {'a': 0}, [0, .08, -.10], redraws=4)
        e = 100 * (r['size'] * wrong - 1)
        print('%-42s lag %+.2f (true +1.30), travels %4.1f m, size wrong by %+5.1f%%, redrawn +-%.1f%%' % (
            name, lined['lag'], travel, e, 100 * r['redrawn']))
        errors.append((travel, e))
    errors = np.array(errors)
    far = errors[errors[:, 0] > 1.0, 1]
    print('takes that travel over 1 m: %d, middle %+.1f%%, typical size of error %.1f%%, worst %.1f%%' % (
        len(far), np.median(far), np.median(np.abs(far)), np.abs(far).max()))
    assert len(far) >= 5 and abs(np.median(far)) < 2 and np.median(np.abs(far)) < 3


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    main()
