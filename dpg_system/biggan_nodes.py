"""biggan: pictures from the BigGAN-deep ImageNet generator, as a live stream.

'category' takes a position along the class list, 0 to 999, as a stream:
207.3 is 0.7 of class 207 and 0.3 of class 208, so a moving number slides
continuously from each class into the next.

With 'brush' ticked, 'category' paints instead of selecting: each class the
moving number passes over is set to full strength and then fades steadily to
nothing over 'fade' seconds, so a stroke leaves a trail whose oldest end dies
first. The class under the newest 'category' value does not fade: the picture
is the mix of that class and everything still fading (scaled to total 1), and
when the trail is gone it is exactly the picture 'category' gives without the
brush.

A picture is fixed by two things: a latent (128 numbers) and a class (one of
the 1000 ImageNet classes, or a weighted mix of several). Whenever either
changes, or the truncation, the node makes a new picture.

The generator runs on a worker thread and always renders the newest request,
so a stream of latents faster than the generator can follow drops the ones in
between instead of stalling the patch. Pictures are sent from frame_task on the
main thread.

'glide' (seconds, 0 = at once) eases the picture's class mix toward each
new class instead of jumping: every frame it moves the fraction
1 - exp(-dt / glide) of the way, so a stream of class mixes (neural_probe's
'class mix', say) is followed slowly and changes of mind blend through.

'truncation' scales the latent and selects the matching statistics inside the
network: low is typical and clean, high is varied and stranger.

The pretrained weights (about 230 MB per size) are fetched into the torch
cache the first time a size is used.
"""
import random
import threading
import time
import traceback

import numpy as np
import torch

from dpg_system.node import Node
from dpg_system.conversion_utils import *
from dpg_system.biggan.model import (MODEL_NAMES, DEFAULT_MODEL, LATENT_SIZE, CLASS_COUNT,
                                     class_names, is_downloaded, load_generator, seeded_latent)


def register_biggan_nodes():
    Node.app.register_node('biggan', BigGANNode.factory)
    Node.app.register_node('class_inject', ClassInjectNode.factory)


def _device_list():
    devices = ['cpu']
    try:
        if torch.backends.mps.is_available():
            devices.append('mps')
    except Exception:
        pass
    try:
        if torch.cuda.is_available():
            devices.append('cuda')
    except Exception:
        pass
    return devices


def _best_device():
    devices = _device_list()
    for d in ('cuda', 'mps'):
        if d in devices:
            return d
    return 'cpu'


class ClassParser:
    """Turns what arrives at 'class' into a 1000-weight vector and a readable text.

    207                          one class by index
    golden retriever             one class by name (or the start / part of a name)
    207 281   or  tabby, husky   an equal mix
    207 0.3 281 0.7              a weighted mix: a number with a decimal point
    tabby 0.3, husky 0.7         is the weight of the class before it
    1000 numbers                 the weights themselves
    207.3                        one number with a fraction: between two neighbours
    """

    def __init__(self):
        self.names = [n.lower() for n in class_names()]
        self.index = {n: i for i, n in reversed(list(enumerate(self.names)))}

    def lookup(self, name):
        """Class index of a name: exact, else the first class starting with it,
        else the first class containing it. None if there is none."""
        name = name.strip().lower()
        if not name:
            return None
        if name in self.index:
            return self.index[name]
        for i, n in enumerate(self.names):
            if n.startswith(name):
                return i
        for i, n in enumerate(self.names):
            if name in n:
                return i
        return None

    def _tokens(self, data):
        """Flatten to ('index', i) / ('weight', w) / ('word', s) / ('break',)."""
        if isinstance(data, torch.Tensor):
            data = data.detach().cpu().numpy()
        if isinstance(data, np.ndarray):
            data = data.reshape(-1).tolist()
        if not isinstance(data, (list, tuple)):
            data = [data]
        out = []
        for item in data:
            if isinstance(item, (bool, np.bool_)):
                continue
            if isinstance(item, (int, np.integer)):
                out.append(('index', int(item)))
            elif isinstance(item, (float, np.floating)):
                out.append(('weight', float(item)))
            else:
                for part in any_to_string(item).replace(',', ' , ').split():
                    if part == ',':
                        out.append(('break',))
                        continue
                    try:
                        out.append(('index', int(part)))
                        continue
                    except ValueError:
                        pass
                    try:
                        out.append(('weight', float(part)))
                    except ValueError:
                        out.append(('word', part))
        return out

    def _words_to_classes(self, words):
        """Greedy: the longest run of words that names a class, then the rest."""
        found = []
        while words:
            for k in range(len(words), 0, -1):
                i = self.lookup(' '.join(words[:k]))
                if i is not None:
                    found.append(i)
                    words = words[k:]
                    break
            else:
                words = words[1:]
        return found

    def between(self, position):
        """(weights, text) for a position along the class list: a whole number
        is that class, 207.3 is 0.7 of class 207 and 0.3 of class 208."""
        position = min(max(float(position), 0.0), CLASS_COUNT - 1.0)
        i = min(int(position), CLASS_COUNT - 1)
        f = position - i
        weights = np.zeros(CLASS_COUNT, dtype=np.float32)
        name = (lambda k: self.names[k]) if self.names else str
        if f < 1e-6 or i == CLASS_COUNT - 1:
            weights[i] = 1.0
            return weights, name(i)
        weights[i] = 1.0 - f
        weights[i + 1] = f
        return weights, '%s %.3f, %s %.3f' % (name(i), 1.0 - f, name(i + 1), f)

    def parse(self, data):
        """(weights, text), or None if nothing in data names a class."""
        if isinstance(data, (torch.Tensor, np.ndarray, list, tuple)):
            try:
                arr = np.asarray(data.detach().cpu() if isinstance(data, torch.Tensor) else data, dtype=np.float32)
            except (ValueError, TypeError):
                arr = None
            if arr is not None and arr.size == CLASS_COUNT:
                arr = arr.reshape(-1).copy()
                return arr, 'weights (%d classes)' % int(np.count_nonzero(arr))

        items = []                 # [index, weight or None]
        words = []

        def flush():
            for i in self._words_to_classes(words):
                items.append([i, None])
            words.clear()

        tokens = self._tokens(data)
        if len(tokens) == 1 and tokens[0][0] == 'weight':
            if 0.0 <= tokens[0][1] <= CLASS_COUNT:
                return self.between(tokens[0][1])       # a lone number: a position
            return None
        for tok in tokens:
            kind = tok[0]
            if kind == 'word':
                words.append(tok[1])
                continue
            flush()
            if kind == 'index':
                if 0 <= tok[1] < CLASS_COUNT:
                    items.append([tok[1], None])
            elif kind == 'weight':
                if items and items[-1][1] is None:
                    items[-1][1] = tok[1]
                elif tok[1] == int(tok[1]) and 0 <= tok[1] < CLASS_COUNT:
                    items.append([int(tok[1]), None])      # a whole number sent as a float
        flush()
        if not items:
            return None

        weighted = any(w is not None for _, w in items)
        default = 1.0 if weighted else 1.0 / len(items)
        weights = np.zeros(CLASS_COUNT, dtype=np.float32)
        parts = []
        for i, w in items:
            weights[i] += default if w is None else w
            name = self.names[i] if self.names else str(i)
            parts.append(name if w is None else '%s %s' % (name, self._weight_text(w)))
        return weights, ', '.join(parts)

    @staticmethod
    def _weight_text(w):
        text = '%g' % w
        return text if ('.' in text or 'e' in text) else text + '.0'


class BigGANNode(Node):
    @staticmethod
    def factory(name, data, args=None):
        return BigGANNode(name, data, args)

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)
        model = DEFAULT_MODEL
        class_words = []
        for a in (args or []):
            a = any_to_string(a)
            if a in MODEL_NAMES:
                model = a
            elif 'biggan-deep-' + a in MODEL_NAMES:
                model = 'biggan-deep-' + a
            else:
                class_words.append(a)

        self.parser = ClassParser()
        parsed = self.parser.parse(class_words) if class_words else None
        if parsed is None:
            parsed = self.parser.parse('golden retriever') or self.parser.parse(207)
        self.class_vector, self._class_text = parsed
        class_text = self._class_text

        # what the next picture is made from (main thread writes, worker copies)
        self.latent = seeded_latent(0)
        self._truncation = 0.5
        self._model_name = model
        self._device = _best_device()

        self._brush = np.zeros(CLASS_COUNT, dtype=np.float32)    # painted weights, fading
        self._brush_active = False
        self._brush_last = None           # (position, time) of the last stroke point
        self._brush_rest = None           # (weights, text) of the newest position: does not fade
        self._brush_time = None           # when the fade was last applied

        self._cond = threading.Condition()
        self._alive = True
        self._dirty = False
        self._result = None               # (frame, latent) waiting to be sent
        self._status_text = None
        self._thread = None
        self._shown_vector = self.class_vector.copy()   # what is drawn: glides toward class_vector
        self._glide = 0.0
        self._glide_time = None

        self.latent_input = self.add_input('latent', callback=self.latent_received)
        self.class_input = self.add_input('class', widget_type='text_input', widget_width=220,
                                          default_value=class_text, callback=self.class_received)
        self.category_input = self.add_input('category', widget_type='drag_float', default_value=0.0,
                                             min=0.0, max=CLASS_COUNT - 1.0, callback=self.category_changed)
        self.category_input.widget.speed = 0.02
        self.brush_input = self.add_input('brush', widget_type='checkbox', default_value=False,
                                          callback=self.brush_changed)
        self.fade_input = self.add_input('fade', widget_type='drag_float', default_value=0.2, min=0.01)
        self.fade_input.widget.speed = 0.01
        self.glide_input = self.add_input('glide', widget_type='drag_float', default_value=0.0, min=0.0,
                                          callback=self.glide_changed)
        self.glide_input.widget.speed = 0.05
        self.truncation_input = self.add_input('truncation', widget_type='drag_float', default_value=0.5,
                                               min=0.02, max=1.0, callback=self.truncation_changed)
        self.seed_input = self.add_input('seed', widget_type='drag_int', default_value=0,
                                         callback=self.seed_changed)
        self.randomize_input = self.add_input('randomize', widget_type='button', callback=self.randomize_pressed)
        self.status_label = self.add_label('')

        self.frame_output = self.add_output('frame')
        self.latent_output = self.add_output('latent out')

        # 'size' rather than 'model': a message starting with an option's label
        # goes to that option, and 'model t' is an ImageNet class
        self.model_option = self.add_option('size', widget_type='combo', width=130, default_value=model,
                                            callback=self.model_changed)
        self.model_option.widget.combo_items = list(MODEL_NAMES)
        self.device_option = self.add_option('device', widget_type='combo', width=80, default_value=self._device,
                                             callback=self.model_changed)
        self.device_option.widget.combo_items = _device_list()

    # ---- lifecycle ------------------------------------------------------
    def custom_create(self, from_file):
        self.add_frame_task()
        self._thread = threading.Thread(target=self._worker, name='biggan', daemon=True)
        self._thread.start()
        if not from_file:
            self.request()

    def post_load_callback(self):
        # a restore that leaves a widget at its default fires no callback,
        # so read every widget here, then make the first picture
        self._read_widgets()
        self.request()

    def custom_cleanup(self):
        with self._cond:
            self._alive = False
            self._cond.notify_all()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)

    def _read_widgets(self):
        self.truncation_changed(request=False)
        self.model_changed(request=False)
        seed = self.seed_input()
        if seed is not None:
            self.latent = seeded_latent(any_to_int(seed))
        text = any_to_string(self.class_input())
        # 'brush (12 classes)' / 'weights (3 classes)' describe a state that was
        # not saved; they are not class names ('brush' would find 'paintbrush')
        described = text.startswith(('brush (', 'weights ('))
        parsed = None if described else self.parser.parse(text)
        if parsed is None:
            # saved in mid-stroke: settle where the brush would
            parsed = self.parser.between(any_to_float(self.category_input()))
            self.class_input.widget.set(parsed[1])
        self.class_vector, self._class_text = parsed
        self._shown_vector = self.class_vector.copy()      # a loaded patch starts where it was saved
        self.glide_changed()
        self._show_category()

    def request(self):
        """Ask the worker for a picture of the current latent and class."""
        if self.in_loading_process:
            return                        # post_load_callback asks once everything is restored
        with self._cond:
            self._dirty = True
            self._cond.notify_all()

    # ---- inputs (main thread) -------------------------------------------
    def latent_received(self):
        data = self.latent_input()
        try:
            if isinstance(data, torch.Tensor):
                data = data.detach().cpu().numpy()
            values = np.asarray(data, dtype=np.float32).reshape(-1)
        except (ValueError, TypeError):
            return
        if values.size == 0 or not np.all(np.isfinite(values)):
            return
        latent = np.zeros(LATENT_SIZE, dtype=np.float32)
        n = min(LATENT_SIZE, values.size)
        latent[:n] = values[:n]
        self.latent = latent
        self.request()

    def class_received(self):
        parsed = self.parser.parse(self.class_input())
        if parsed is None:
            self.class_input.widget.set(self._class_text)     # not a class: keep the current one
            return
        self._stop_brush()                # a class sent here replaces the painted trail
        self.class_vector, self._class_text = parsed
        self.class_input.widget.set(self._class_text)
        self._show_category()
        self.request()

    def category_changed(self):
        # a position along the class list; fractions blend the two neighbours
        if self.in_loading_process:
            return                        # the saved 'class' text is what is restored
        v = self.category_input()
        if v is None:
            return
        if any_to_bool(self.brush_input()):
            self._paint(any_to_float(v))
            return
        self.class_vector, self._class_text = self.parser.between(any_to_float(v))
        self.class_input.widget.set(self._class_text)
        self.request()

    # ---- brush ----------------------------------------------------------
    def brush_changed(self):
        self._stop_brush()

    def _stop_brush(self):
        """Forget the painted trail (the class in use stays as it is)."""
        self._brush = np.zeros(CLASS_COUNT, dtype=np.float32)
        self._brush_active = False
        self._brush_last = None
        self._brush_rest = None

    def _paint(self, position):
        """Set the classes under the stroke to full strength: the two around
        the position in proportion, and every class passed over since the
        last point if that was a moment ago."""
        position = min(max(position, 0.0), CLASS_COUNT - 1.0)
        now = time.time()
        brush = self._brush.copy()
        if not self._brush_active:
            self._brush_time = now
        last = self._brush_last
        if last is not None and now - last[1] < 0.25:
            lo, hi = sorted((last[0], position))
            first, end = int(np.ceil(lo)), int(np.floor(hi))
            if end >= first:
                brush[first:end + 1] = 1.0
        i = min(int(position), CLASS_COUNT - 1)
        f = position - i
        brush[i] = max(brush[i], 1.0 - f)
        if i + 1 < CLASS_COUNT:
            brush[i + 1] = max(brush[i + 1], f)
        self._brush = brush
        self._brush_last = (position, now)
        self._brush_rest = self.parser.between(position)
        self._brush_active = True
        self._use_brush()

    def _use_brush(self):
        """The class in use: the newest position at full strength, with the
        fading trail on top, scaled to total 1."""
        rest, rest_text = self._brush_rest
        mix = np.maximum(self._brush, rest)
        total = float(mix.sum())
        self.class_vector = mix / total if total > 1.0 else mix
        if self._brush_active:
            text = 'brush (%d classes)' % int(np.count_nonzero(mix))
        else:
            text = rest_text              # the trail is gone: the plain class
        if text != self._class_text:
            self._class_text = text
            self.class_input.widget.set(text)
        self.request()

    def _fade_brush(self):
        """Once per frame while a trail is fading."""
        now = time.time()
        dt = now - self._brush_time
        self._brush_time = now
        # a steady fall, not a halving: with halving every class shrinks in
        # the same proportion, so a mix scaled to total 1 would not change
        fade = max(any_to_float(self.fade_input()), 0.01)
        brush = np.maximum(self._brush - dt / fade, 0.0).astype(np.float32)
        self._brush = brush
        # the trail is gone once nothing is left of it outside the resting class
        if not (brush > self._brush_rest[0]).any():
            # (the last point is kept: the next one, if it comes at once, is
            # still joined to it)
            self._brush = np.zeros(CLASS_COUNT, dtype=np.float32)
            self._brush_active = False
        self._use_brush()

    def _show_category(self):
        """Keep the 'category' box in step when 'class' names a single class."""
        found = np.nonzero(self.class_vector)[0]
        if found.size == 1:
            self.category_input.widget.set(float(found[0]))

    def glide_changed(self):
        v = self.glide_input()
        self._glide = max(any_to_float(v), 0.0) if v is not None else 0.0

    def _step_glide(self):
        """Once per frame: ease the drawn class mix toward 'class' with a time
        constant of 'glide' seconds, asking for a picture while it moves."""
        target = self.class_vector
        shown = self._shown_vector
        now = time.time()
        dt = 0.0 if self._glide_time is None else min(now - self._glide_time, 0.25)
        self._glide_time = now
        if shown is target or np.array_equal(shown, target):
            return
        if self._glide <= 0.0:
            new = target.copy()
        else:
            k = 1.0 - np.exp(-dt / self._glide)
            new = (shown + (target - shown) * k).astype(np.float32)
            if float(np.abs(target - new).max()) < 1e-3:
                new = target.copy()     # close enough: land exactly on it
        with self._cond:
            self._shown_vector = new
        self.request()

    def truncation_changed(self, request=True):
        v = self.truncation_input()
        if v is not None:
            self._truncation = min(max(any_to_float(v), 0.02), 1.0)
        if request:
            self.request()

    def seed_changed(self):
        seed = self.seed_input()
        if seed is None:
            return
        self.latent = seeded_latent(any_to_int(seed))
        self.request()

    def randomize_pressed(self):
        self.seed_input.set(random.randrange(1000000))
        self.seed_changed()

    def model_changed(self, request=True):
        model = any_to_string(self.model_option())
        if model in MODEL_NAMES:
            self._model_name = model
        device = any_to_string(self.device_option())
        if device in _device_list():
            self._device = device
        if request:
            self.request()

    # ---- worker thread --------------------------------------------------
    def _worker(self):
        model = None
        loaded = None                     # (name, device) of the loaded model
        while True:
            with self._cond:
                while self._alive and not self._dirty:
                    self._cond.wait(0.25)
                if not self._alive:
                    return
                self._dirty = False
                latent = self.latent.copy()
                class_vector = (self.class_vector if self._glide <= 0.0 else self._shown_vector).copy()
                truncation = self._truncation
                wanted = (self._model_name, self._device)
            try:
                if loaded != wanted:
                    model = None          # free the old one first
                    loaded = None
                    name, device = wanted
                    if is_downloaded(name):
                        self._status_text = 'loading %s on %s' % (name, device)
                    else:
                        self._status_text = 'downloading %s (about 230 MB)' % name
                    model = load_generator(name, device)
                    loaded = wanted
                t0 = time.time()
                device = loaded[1]
                with torch.no_grad():
                    z = torch.from_numpy(latent * truncation)[None].to(device)
                    c = torch.from_numpy(class_vector)[None].to(device)
                    image = model(z, c, truncation)[0]
                    frame = ((image.permute(1, 2, 0) + 1.0) * 127.5).clamp(0, 255).to(torch.uint8).cpu().numpy()
                ms = (time.time() - t0) * 1000.0
                with self._cond:
                    self._result = (frame, latent)
                    self._status_text = '%s  %s  %d ms' % (loaded[0], device, round(ms))
            except Exception as e:
                traceback.print_exc()
                model = None
                loaded = None
                self._status_text = 'error: ' + str(e)

    # ---- main thread ----------------------------------------------------
    def frame_task(self):
        if self._brush_active:
            self._fade_brush()
        self._step_glide()
        with self._cond:
            result = self._result
            self._result = None
            text = self._status_text
            self._status_text = None
        if text is not None:
            self.status_label.set(text)
        if result is not None:
            frame, latent = result
            self.latent_output.send(latent)
            self.frame_output.send(frame)

    def execute(self):
        pass


class ClassInjectNode(Node):
    """class_inject: push extra classes into a class mix on its way to biggan.

    Sits between neural_probe's 'class mix' and biggan's 'class' to disturb a
    feedback loop that has settled. 'inject' takes classes in any form biggan's
    'class' takes (names, numbers, 'tabby 0.3, husky 0.7', imagenet_match's
    labels). Each injected class starts at full strength and fades linearly to
    nothing over 'fade' seconds (0 = held until 'clear'); injecting a class
    again restarts it. 'amount' is the weight of a fresh injection against the
    incoming mix, which totals 1: at 1 a single fresh class is half the result.
    The result is rescaled to total 1 and sent as [class, weight, ...] on each
    incoming mix, and at once on each injection.
    """

    @staticmethod
    def factory(name, data, args=None):
        return ClassInjectNode(name, data, args)

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)
        self.parser = ClassParser()
        self.mix = None                                           # last incoming mix (weights)
        self.strength = np.zeros(CLASS_COUNT, dtype=np.float32)   # strength at injection
        self.inject_time = np.zeros(CLASS_COUNT, dtype=np.float64)

        self.mix_input = self.add_input('class mix', triggers_execution=True)
        self.inject_input = self.add_input('inject', callback=self.inject_received)
        self.amount_input = self.add_input('amount', widget_type='drag_float', default_value=1.0, min=0.0)
        self.amount_input.widget.speed = 0.01
        self.fade_input = self.add_input('fade', widget_type='drag_float', default_value=5.0, min=0.0)
        self.fade_input.widget.speed = 0.05
        self.clear_input = self.add_input('clear', widget_type='button', widget_width=0, callback=self.clear)
        self.status_label = self.add_label('')
        self.output = self.add_output('class mix')

    def inject_received(self):
        parsed = self.parser.parse(self.inject_input())
        if parsed is None:
            return
        weights = parsed[0]
        found = np.nonzero(weights > 0)[0]
        if found.size == 0:
            return
        self.strength[found] = weights[found]
        self.inject_time[found] = time.time()
        self._send()

    def clear(self, value=None):
        self.strength[:] = 0.0
        self._send()

    def execute(self):
        parsed = self.parser.parse(self.mix_input())
        if parsed is None:
            return
        self.mix = parsed[0]
        self._send()

    def _current_injection(self):
        fade = max(any_to_float(self.fade_input()), 0.0) if self.fade_input() is not None else 0.0
        if fade <= 0.0:
            return self.strength.copy()
        envelope = np.clip(1.0 - (time.time() - self.inject_time) / fade, 0.0, 1.0)
        current = (self.strength * envelope).astype(np.float32)
        self.strength[envelope <= 0.0] = 0.0                    # spent: forget it
        return current

    def _send(self):
        amount = self.amount_input()
        amount = max(any_to_float(amount), 0.0) if amount is not None else 1.0
        injection = self._current_injection() * amount
        mix = self.mix.copy() if self.mix is not None else np.zeros(CLASS_COUNT, dtype=np.float32)
        total_mix = float(mix.sum())
        if total_mix > 0:
            mix /= total_mix
        result = mix + injection
        total = float(result.sum())
        if total <= 0:
            self.status_label.set('')
            return
        result /= total
        order = [i for i in np.argsort(-result) if result[i] > 1e-4]
        out = []
        for i in order:
            out += [int(i), float(result[i])]
        active = [i for i in np.argsort(-injection) if injection[i] > 0][:3]
        names = self.parser.names
        self.status_label.set(', '.join('%s %.2f' % (names[i] if names else str(i), result[i]) for i in active))
        self.output.send(out)


# ---- latent_walker ----------------------------------------------------------
_SHELL = float(np.sqrt(LATENT_SIZE))     # the length nearly every normal latent has
