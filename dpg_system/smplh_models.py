"""Which SMPL-H model file a gender means, and installing one from the
distributed .npz.

The files are licensed and not in the repository, so a machine may lack the
neutral one. Neutral then falls back to male, as it always did before the
neutral model was installed, but says so: betas made for one model give a
different body in another.

    python dpg_system/smplh_models.py NEUTRAL path/to/neutral/model.npz [folder ...]
"""
import os
import pickle
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_warned = set()


def smplh_path(model_path, tag):
    return os.path.join(model_path, 'smplh', 'SMPLH_%s.pkl' % tag)


def smplh_gender_tag(gender, model_path=_HERE):
    """'MALE', 'FEMALE' or 'NEUTRAL' for smplx.create(gender=...). Anything
    that is not male or female is neutral."""
    gender = str(gender).strip().lower()
    if gender in ('male', 'female'):
        return gender.upper()
    path = os.path.abspath(smplh_path(model_path, 'NEUTRAL'))
    if os.path.isfile(path):
        return 'NEUTRAL'
    if path not in _warned:
        _warned.add(path)
        print('SMPL-H: no neutral model at %s, using the male body instead' % path)
    return 'MALE'


def install(tag, npz_path, folders):
    """Write SMPLH_<tag>.pkl into <folder>/smplh for each folder.

    The AMASS SMPL-H .npz lacks MANO's hand pose tables, which smplx insists
    on. They do not depend on the body, so they come from the male file.
    Never overwrites."""
    import numpy as np
    for folder in folders:
        out = smplh_path(folder, tag)
        if os.path.exists(out):
            print('already there:', out)
            continue
        with open(smplh_path(folder, 'MALE'), 'rb') as f:
            male = pickle.load(f, encoding='latin1')
        with np.load(npz_path, allow_pickle=False) as z:
            model = {k: z[k] for k in z.files}
        model.update({k: v for k, v in male.items() if k.startswith('hands_')})
        missing = set(male) - set(model)
        if missing:
            raise ValueError('%s lacks %s' % (npz_path, ', '.join(sorted(missing))))
        with open(out, 'wb') as f:
            pickle.dump(model, f, protocol=2)
        print('wrote', out)


if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    install(sys.argv[1].upper(), sys.argv[2], sys.argv[3:] or [_HERE])
