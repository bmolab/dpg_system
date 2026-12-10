"""BigGAN-deep generator (Brock, Donahue, Simonyan 2018), inference only.

Loads the pretrained ImageNet weights of the Hugging Face PyTorch release
(pytorch-pretrained-biggan) without that package. The spectral normalisation
those weights were trained with is folded into plain weights at load.

    g = load_generator('biggan-deep-256', 'mps')
    image = g(latent, class_vector, truncation)      # (N, 3, H, W) in -1..1

latent is (N, 128), class_vector is (N, 1000) (a one-hot row for a single
class, any other weights for a mix), truncation is 0..1 and picks which of
the stored batch statistics the network runs with. The caller scales the
latent by the truncation if it wants the usual 'truncation trick'.
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_NAMES = ['biggan-deep-128', 'biggan-deep-256', 'biggan-deep-512']
DEFAULT_MODEL = 'biggan-deep-256'
LATENT_SIZE = 128
CLASS_COUNT = 1000
_URL = 'https://s3.amazonaws.com/models.huggingface.co/biggan/'


def class_names():
    """The 1000 ImageNet class names, by index ([] if torchvision lacks them)."""
    try:
        from torchvision.models._meta import _IMAGENET_CATEGORIES
        return list(_IMAGENET_CATEGORIES)
    except Exception:
        return []


def cache_dir():
    return os.path.join(torch.hub.get_dir(), 'checkpoints')


def model_files(name):
    d = cache_dir()
    return os.path.join(d, name + '-config.json'), os.path.join(d, name + '-pytorch_model.bin')


def is_downloaded(name):
    return all(os.path.exists(p) for p in model_files(name))


def download(name):
    """Fetch the config and weights of a model into the torch cache (about 230 MB)."""
    os.makedirs(cache_dir(), exist_ok=True)
    for path in model_files(name):
        if not os.path.exists(path):
            torch.hub.download_url_to_file(_URL + os.path.basename(path), path, progress=False)


class _Norm(nn.Module):
    """Batch norm whose statistics are stored for 51 truncation values, and
    whose gain and offset (in the blocks) come from the condition vector."""

    def __init__(self, features, condition_size, n_stats, eps, conditional=True):
        super().__init__()
        self.eps = eps
        self.conditional = conditional
        self.register_buffer('running_means', torch.zeros(n_stats, features))
        self.register_buffer('running_vars', torch.ones(n_stats, features))
        if conditional:
            self.scale = nn.Linear(condition_size, features, bias=False)
            self.offset = nn.Linear(condition_size, features, bias=False)
        else:
            self.weight = nn.Parameter(torch.ones(features))
            self.bias = nn.Parameter(torch.zeros(features))

    def forward(self, x, truncation, condition=None):
        last = self.running_means.shape[0] - 1
        pos = min(max(float(truncation), 0.0), 1.0) * last
        i = min(int(pos), last)
        frac = pos - i
        mean, var = self.running_means[i], self.running_vars[i]
        if frac > 1e-6 and i < last:
            mean = torch.lerp(mean, self.running_means[i + 1], frac)
            var = torch.lerp(var, self.running_vars[i + 1], frac)
        x = (x - mean.view(1, -1, 1, 1)) * torch.rsqrt(var.view(1, -1, 1, 1) + self.eps)
        if self.conditional:
            gain = 1.0 + self.scale(condition)
            return x * gain[:, :, None, None] + self.offset(condition)[:, :, None, None]
        return x * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class _Block(nn.Module):
    def __init__(self, in_size, out_size, condition_size, up_sample, n_stats, eps):
        super().__init__()
        self.up_sample = up_sample
        self.drop_channels = in_size != out_size
        middle = in_size // 4
        self.bn_0 = _Norm(in_size, condition_size, n_stats, eps)
        self.conv_0 = nn.Conv2d(in_size, middle, 1)
        self.bn_1 = _Norm(middle, condition_size, n_stats, eps)
        self.conv_1 = nn.Conv2d(middle, middle, 3, padding=1)
        self.bn_2 = _Norm(middle, condition_size, n_stats, eps)
        self.conv_2 = nn.Conv2d(middle, middle, 3, padding=1)
        self.bn_3 = _Norm(middle, condition_size, n_stats, eps)
        self.conv_3 = nn.Conv2d(middle, out_size, 1)

    def forward(self, x, condition, truncation):
        x0 = x
        x = self.conv_0(F.relu(self.bn_0(x, truncation, condition)))
        x = F.relu(self.bn_1(x, truncation, condition))
        if self.up_sample:
            x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = self.conv_1(x)
        x = self.conv_2(F.relu(self.bn_2(x, truncation, condition)))
        x = self.conv_3(F.relu(self.bn_3(x, truncation, condition)))
        if self.drop_channels:
            x0 = x0[:, :x0.shape[1] // 2]
        if self.up_sample:
            x0 = F.interpolate(x0, scale_factor=2, mode='nearest')
        return x + x0


class _Attention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.snconv1x1_theta = nn.Conv2d(channels, channels // 8, 1, bias=False)
        self.snconv1x1_phi = nn.Conv2d(channels, channels // 8, 1, bias=False)
        self.snconv1x1_g = nn.Conv2d(channels, channels // 2, 1, bias=False)
        self.snconv1x1_o_conv = nn.Conv2d(channels // 2, channels, 1, bias=False)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        n, ch, h, w = x.shape
        theta = self.snconv1x1_theta(x).view(n, ch // 8, h * w)
        phi = F.max_pool2d(self.snconv1x1_phi(x), 2).view(n, ch // 8, h * w // 4)
        attn = torch.softmax(torch.bmm(theta.transpose(1, 2), phi), dim=-1)
        g = F.max_pool2d(self.snconv1x1_g(x), 2).view(n, ch // 2, h * w // 4)
        out = torch.bmm(g, attn.transpose(1, 2)).view(n, ch // 2, h, w)
        return x + self.gamma * self.snconv1x1_o_conv(out)


class _Generator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        ch = cfg['channel_width']
        condition_size = cfg['z_dim'] * 2
        n_stats, eps = cfg['n_stats'], cfg['eps']
        self.first_channels = 16 * ch
        self.gen_z = nn.Linear(condition_size, 4 * 4 * 16 * ch)
        layers = []
        for i, (up, in_mult, out_mult) in enumerate(cfg['layers']):
            if i == cfg['attention_layer_position']:
                layers.append(_Attention(ch * in_mult))
            layers.append(_Block(ch * in_mult, ch * out_mult, condition_size, up, n_stats, eps))
        self.layers = nn.ModuleList(layers)
        self.bn = _Norm(ch, condition_size, n_stats, eps, conditional=False)
        self.conv_to_rgb = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, condition, truncation):
        x = self.gen_z(condition)
        x = x.view(-1, 4, 4, self.first_channels).permute(0, 3, 1, 2).contiguous()
        for layer in self.layers:
            x = layer(x, condition, truncation) if isinstance(layer, _Block) else layer(x)
        x = self.conv_to_rgb(F.relu(self.bn(x, truncation)))
        return torch.tanh(x[:, :3])


class BigGAN(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.output_size = cfg['output_dim']
        self.embeddings = nn.Linear(cfg['num_classes'], cfg['z_dim'], bias=False)
        self.generator = _Generator(cfg)

    def forward(self, latent, class_vector, truncation):
        condition = torch.cat((latent, self.embeddings(class_vector)), dim=1)
        return self.generator(condition, truncation)


def _fold_spectral_norm(state):
    """weight_orig / weight_u / weight_v  ->  weight, as the trained network
    used it in evaluation: weight_orig divided by u . (W v)."""
    out = {}
    for key, value in state.items():
        if key.endswith('.weight_orig'):
            base = key[:-len('_orig')]
            u, v = state[base + '_u'], state[base + '_v']
            sigma = torch.dot(u, torch.mv(value.reshape(value.shape[0], -1), v))
            out[base] = value / sigma
        elif key.endswith(('.weight_u', '.weight_v')):
            continue
        else:
            out[key] = value
    return out


def load_generator(name=DEFAULT_MODEL, device='cpu'):
    """The pretrained generator, downloading it first if it is not cached."""
    if name not in MODEL_NAMES:
        raise ValueError('unknown BigGAN model ' + str(name))
    download(name)
    config_path, weights_path = model_files(name)
    with open(config_path) as f:
        cfg = json.load(f)
    model = BigGAN(cfg)
    state = torch.load(weights_path, map_location='cpu', weights_only=True)
    model.load_state_dict(_fold_spectral_norm(state), strict=True)
    model.eval().requires_grad_(False)
    return model.to(device)


def seeded_latent(seed):
    """A latent drawn from the normal distribution cut off at +-2, the
    distribution the truncation trick assumes (scale it by the truncation)."""
    from scipy.stats import truncnorm
    rng = np.random.RandomState(int(seed) % (2 ** 32))
    return truncnorm.rvs(-2, 2, size=LATENT_SIZE, random_state=rng).astype(np.float32)
