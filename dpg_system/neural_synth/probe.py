"""Which features of an Inception5h layer does a picture set off?

The picture is run through the network up to one layer and every channel of
that layer is scored by how strongly it responds, over the whole picture
(mean) or at its strongest spot (peak). The synth grows pictures on the
network's own pixel scale (0..255 less the training mean of 117, so they sit
around 0); a photograph is brought to that scale here. The network's final
answer, its ImageNet class guesses, is available too (classify).

    python -m dpg_system.neural_synth.probe picture.jpg [layer]
"""
import numpy as np
import torch
import torch.nn.functional as F

from .models import Inception5h
from .atlas import Direction, N_CLASSES

PIXEL_MEAN = 117.0
LRN = (11, 1e-4, 0.5, 2.0)     # the synth's default


class Probe:
    def __init__(self, device='cpu'):
        # its own copy of the network: the synth's shared one carries the
        # synth's LRN setting and is in use on the synth's thread
        self.device = torch.device(device)
        self.model = Inception5h().to(self.device).eval()
        self.model.set_lrn(*LRN)

    def prepare(self, image, size=224):
        """(H, W, 3) or (H, W) array, 0..255 or 0..1 -> network input with
        its shorter side at `size` pixels (0: as it comes)."""
        t = image.detach().float().cpu() if isinstance(image, torch.Tensor) else \
            torch.from_numpy(np.asarray(image, dtype=np.float32).copy())
        if t.dim() == 2:
            t = t[..., None]
        if t.dim() != 3:
            raise ValueError('expected a picture, got shape %s' % (tuple(t.shape),))
        if t.shape[2] not in (1, 3, 4) and t.shape[0] in (1, 3, 4):
            t = t.permute(1, 2, 0)
        t = t[..., :3]
        if t.shape[2] == 1:
            t = t.expand(-1, -1, 3)
        if float(t.max()) <= 1.0 and float(t.min()) >= 0.0:
            t = t * 255.0
        t = t.permute(2, 0, 1)[None].contiguous()
        h, w = t.shape[2:]
        if size and min(h, w) != size:
            k = size / min(h, w)
            t = F.interpolate(t, size=(max(1, round(h * k)), max(1, round(w * k))), mode='bilinear',
                              align_corners=False, antialias=k < 1)
        return (t - PIXEL_MEAN).to(self.device)

    @torch.no_grad()
    def activations(self, image, layer, size=224):
        """(C, h, w) activations of `layer` for the picture."""
        return self.model(self.prepare(image, size), layer, None)[0]

    @torch.no_grad()
    def classify(self, image, count=5, size=224, acts=None, layer=None):
        """The network's own answer: the `count` likeliest ImageNet classes
        for the picture, [(name, probability)], likeliest first. `acts` and
        `layer` (a mixed block) continue from activations already computed
        instead of running the picture from the start."""
        from .models import _MIXED
        if acts is None or layer not in [m for m, _, _ in _MIXED]:
            layer = 'mixed5b'
            acts = self.model(self.prepare(image, size), layer, None)
        logits = self.model.classify_from(acts[None] if acts.dim() == 3 else acts, layer)[0, :N_CLASSES]
        logits[0] = -float('inf')                   # 'dummy'
        probs = logits.softmax(0)
        vals, idx = torch.topk(probs, max(1, min(int(count), N_CLASSES - 1)))
        labels = _labels()
        return [(labels[int(i)].split(',')[0].strip(), float(v), int(i)) for v, i in zip(vals.cpu(), idx.cpu())]

    @torch.no_grad()
    def top(self, image, layer, count=8, measure='mean', size=224, classes=0):
        """The `count` most strongly responding channels of `layer`.

        Returns dict(features, strengths, map, direction, classes): channel
        numbers strongest first; their scores; the strongest channel's
        response across the picture, (h, w) 0..1; the layer's whole response
        as a Direction for the synth (the positive part of every channel's
        score, unit length); and, when `classes` > 0, that many of the
        network's final class guesses (see classify) as (name, probability,
        Inception class index)."""
        a = self.activations(image, layer, size)
        guesses = self.classify(image, classes, size, a, layer) if classes > 0 else []
        score = a.amax(dim=(1, 2)) if measure == 'peak' else a.mean(dim=(1, 2))
        count = max(1, min(int(count), score.shape[0]))
        vals, idx = torch.topk(score, count)
        m = a[int(idx[0])].clamp_min(0.0)
        m = (m / m.max().clamp_min(1e-12)).cpu().numpy()
        v = score.clamp_min(0.0).cpu().numpy().astype(np.float32)
        n = float(np.linalg.norm(v))
        direction = Direction(layer, v / n, 'probe ' + layer) if n > 0 else None
        return dict(features=[int(i) for i in idx.cpu()], strengths=[float(x) for x in vals.cpu()],
                    map=m, direction=direction, classes=guesses)


_label_list = None
_imagenet_map = None

# Inception's label list is not in the standard ImageNet order (BigGAN's,
# torchvision's), and names two pairs of classes alike. Each Inception index
# below was placed by the classes whose classifier weights its own are
# closest to: 429 among herons and storks, 545 among drilling platforms and
# tow trucks; 977 nearer swimming trunks (the swimsuit), 782 nearer
# miniskirts (the leotard). Two more differ only in spelling.
_INCEPTION_TO_IMAGENET_NAME = {429: 'crane bird', 545: 'crane', 977: 'maillot tank suit', 782: 'maillot'}
_RENAMED = {'cannon [ground]': 'cannon', 'teddy bear': 'teddy'}


def imagenet_index(inception_index):
    """The standard ImageNet class number (0..999, the order BigGAN and
    torchvision use) of an Inception5h class index (1..1000), or None."""
    global _imagenet_map
    if _imagenet_map is None:
        from dpg_system.biggan.model import class_names
        standard = {n: i for i, n in enumerate(class_names())}
        labels = _labels()
        m = {}
        for i in range(1, N_CLASSES):
            name = _INCEPTION_TO_IMAGENET_NAME.get(i) or _RENAMED.get(labels[i], labels[i])
            if name in standard:
                m[i] = standard[name]
        _imagenet_map = m
    return _imagenet_map.get(int(inception_index))


def imagenet_mix(classes, flatten=0.0):
    """Class guesses from classify as BigGAN's weighted-mix form:
    [index, weight, index, weight, ...] in standard ImageNet numbers, the
    probabilities rescaled to add up to 1. 'flatten' (0..1) evens the
    weights out: each is raised to the power 1 - flatten before rescaling,
    so 0 keeps the probabilities and 1 weights every guess equally."""
    exponent = 1.0 - min(1.0, max(0.0, float(flatten)))
    pairs = [(imagenet_index(c[2]), max(float(c[1]), 0.0) ** exponent) for c in classes]
    pairs = [(i, p) for i, p in pairs if i is not None]
    total = sum(p for _, p in pairs)
    out = []
    for i, p in pairs:
        out += [int(i), float(p / total) if total > 0 else 1.0 / len(pairs)]
    return out


def _labels():
    """The InceptionV1 class names (line i = logit i), from any built atlas
    (they all carry them), else downloaded once."""
    global _label_list
    if _label_list is None:
        from .atlas import available_layers, load_atlas, fetch_labels
        built = available_layers()
        _label_list = load_atlas(built[0]).labels if built else fetch_labels()
    return _label_list


if __name__ == '__main__':
    import sys
    from PIL import Image
    layer = sys.argv[2] if len(sys.argv) > 2 else 'mixed4d'
    r = Probe().top(np.asarray(Image.open(sys.argv[1]).convert('RGB')), layer, 10, classes=5)
    for f, s in zip(r['features'], r['strengths']):
        print('%s #%d  %.2f' % (layer, f, s))
    for name, p, i in r['classes']:
        print('%-24s %.3f   imagenet %s' % (name, p, imagenet_index(i)))
    print('biggan mix:', imagenet_mix(r['classes']))
