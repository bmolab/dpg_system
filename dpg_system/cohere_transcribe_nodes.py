"""
cohere_transcribe_nodes.py
Real-time speech-to-text node built on Cohere Transcribe 2.0 nano (450M,
Apache 2.0) running on MLX via mlx-audio (model type cohere_asr_v2, mlx-audio
git main from 2026-12-07 on).

The model is not a streaming model: it transcribes a whole clip at once. The
node keeps the audio of the open sentence in a buffer and re-transcribes all of
it a few times a second (about 70 ms for 5 s of audio on an M1 Max). Because
the model hears the whole sentence each time, it revises earlier words and
punctuation as more context arrives, e.g. "sentence. To think" becomes
"sentence to think" about a second after speech resumes.

Behaviour measured on the test clip that shaped the design:
  - the model treats every clip as complete, so the LAST word of a pass is
    often misheard ("brown fall." for "brown fox") and the clip almost always
    ends with a full stop, even mid-word. That final full stop means nothing:
    in_progress strips it.
  - punctuation INSIDE the clip, with speech after it, is reliable once about
    a second of speech has followed it.
  - it returns nothing at all for silence or noise, so the model itself is the
    voice-activity detector: silent audio is trimmed to a short pre-roll.

Outputs (same four as the nemotron node, so the two are interchangeable in
front of context_tracker)
    in_progress          the current phrase as last heard, trailing full stop
                         removed; changes as the model revises
    phrase               a phrase, closed by a pause (or by a sentence closing)
    sentence_in_progress the open sentence as currently heard, sent when a
                         phrase closes
    sentence             a sentence, closed when a sentence-ending mark has
                         been followed by confirm_seconds of speech and stayed
                         the same for two passes, or by a long pause, or by the
                         buffer length cap

Created by David Rokeby, 2026.
"""

import queue
import re
import threading
import time
import traceback
from typing import Callable, List, Optional, Tuple

import numpy as np

from dpg_system.node import Node
from dpg_system.signal_tap import SignalTap
from dpg_system.nemotron_nodes import NemotronCapture
from dpg_system.conversion_utils import *

SAMPLE_RATE = 16000

MODELS = {
    'transcribe-2.0-nano': 'cguldogan/cohere-transcribe-2.0-nano-MLX-bf16',
}
LANGUAGES = ['auto', 'en', 'fr', 'de', 'es', 'it', 'pt', 'nl', 'pl', 'el',
             'ar', 'ja', 'ko', 'zh', 'vi']
MODES = ['verbatim', 'clean']

SENTENCE_END = ('.', '?', '!')
CLAUSE_END = (',', ';', ':')

Word = Tuple[str, float, float]   # (text with punctuation, start s, end s) in buffer time

# Audio kept from before a cut, so the model hears the next words as a
# continuation (a mid-sentence cut otherwise capitalises the next word).
# Words heard inside it were already sent and are discarded.
CONTEXT_SECONDS = 2.0


def register_cohere_transcribe_nodes():
    Node.app.register_node('cohere_transcribe~', CohereTranscribeNode.factory)
    Node.app.register_node('cohere_transcribe', CohereTranscribeNode.factory)


def _strip_end(text: str) -> str:
    """Drop sentence-final punctuation the model adds to whatever clip it is given."""
    return text.rstrip().rstrip(''.join(SENTENCE_END)).rstrip()


def _join(words: List[Word]) -> str:
    return ' '.join(w[0] for w in words).strip()


def _sentences(words: List[Word]) -> List[str]:
    """Split a word list into sentences at sentence-ending marks."""
    out, cur = [], []
    for w in words:
        cur.append(w)
        if w[0].endswith(SENTENCE_END):
            out.append(_join(cur))
            cur = []
    if cur:
        out.append(_join(cur))
    return [s for s in out if s]


# ─────────────────────────────────────────────────────────────────────────────
# Re-transcription stream: audio in, phrase / sentence events out (no GUI)
# ─────────────────────────────────────────────────────────────────────────────

class TranscribeStream:
    """Holds the audio of the open sentence and re-transcribes it on a schedule.

    transcribe(audio) must return the words heard in a 16 kHz mono float32
    clip as (text, start, end) in seconds from the clip start."""

    def __init__(self, transcribe: Callable[[np.ndarray], List[Word]]):
        self.transcribe = transcribe
        self.update_interval = 0.3     # s of new audio between passes
        self.phrase_silence = 0.8      # s after the last word -> phrase closes
        self.sentence_silence = 2.5    # s after the last word -> sentence closes
        self.confirm_seconds = 1.5     # s of speech after a sentence end before it is trusted
        self.max_buffer = 20.0         # s of new audio; with the context this stays under the model's 35 s
        self.preroll = 0.5             # s of audio kept while nothing is heard
        self.debug = False
        self.last_pass_ms = 0.0
        self.events: List[Tuple[str, str]] = []
        self.reset()

    def reset(self):
        self.audio = np.zeros(0, np.float32)
        self._since_pass = 0
        self.words: List[Word] = []
        self._prev: Optional[List[str]] = None   # previous pass, lower-cased words
        self.phrase_until = 0.0                  # buffer time already sent as phrases
        self.context_until = 0.0                 # buffer time that is context only
        self._last_in_progress = None
        self._last_sentence_in_progress = None

    # ── input ──

    def feed(self, samples: np.ndarray):
        if len(samples):
            self.audio = np.concatenate([self.audio, np.asarray(samples, np.float32)])
            self._since_pass += len(samples)

    def step(self) -> bool:
        """Run a pass if enough new audio has arrived. Returns True if it ran."""
        if self._since_pass < self.update_interval * SAMPLE_RATE:
            return False
        self._since_pass = 0
        self._pass()
        return True

    def finish(self):
        """Close everything still open (stop, or a settings change)."""
        if len(self.audio) and self._since_pass:
            self._since_pass = 0
            self._pass()
        self._close_all()

    def take_events(self) -> List[Tuple[str, str]]:
        ev, self.events = self.events, []
        return ev

    # ── one pass ──

    def _emit(self, kind, text):
        if text:
            self.events.append((kind, text))

    def _pass(self):
        t0 = time.perf_counter()
        words = self.transcribe(self.audio) if len(self.audio) >= 0.1 * SAMPLE_RATE else []
        if self.context_until > 0.0:
            words = [w for w in words if (w[1] + w[2]) / 2 > self.context_until]
        self.last_pass_ms = (time.perf_counter() - t0) * 1000
        dur = len(self.audio) / SAMPLE_RATE
        if self.debug:
            print(f"cohere_transcribe: {dur:5.1f} s buffer, {self.last_pass_ms:4.0f} ms: {_join(words)!r}")

        if not words:
            if self.words:
                # the hypothesis vanished (a flicker): keep the last one, so the
                # silence timing below still runs off real words
                words = self.words
            else:
                keep = int(self.preroll * SAMPLE_RATE)
                if len(self.audio) > keep:
                    dropped = (len(self.audio) - keep) / SAMPLE_RATE
                    self.audio = self.audio[-keep:]
                    self.context_until = max(0.0, self.context_until - dropped)
                self._prev = None
                self.phrase_until = 0.0
                return
        prev, self._prev = self._prev, [w[0].lower() for w in words]
        self.words = words
        gap = dur - words[-1][2]

        # 1. a sentence end with enough speech after it, unchanged since last pass
        k = self._confirmed_sentence_end(words, prev, dur)
        if k is not None:
            self._close_through(k)
            words = self.words
            if not words:
                return
            gap = len(self.audio) / SAMPLE_RATE - words[-1][2]

        # 2. long pause: everything is finished
        if gap >= self.sentence_silence:
            self._close_all()
            return

        # 3. buffer cap: close at the best boundary available
        if dur - self.context_until >= self.max_buffer and len(words) > 1:
            self._close_through(self._forced_break(words))
            words = self.words
            if not words:
                return

        # 4. pause: close the phrase
        pending = self._pending(words)
        if pending and gap >= self.phrase_silence:
            self._emit('phrase', _join(pending))
            self.phrase_until = words[-1][2]
            self._last_in_progress = None
            sip = _join(words)
            if sip != self._last_sentence_in_progress:
                self._last_sentence_in_progress = sip
                self._emit('sentence_in_progress', sip)
            return

        # 5. still speaking
        if pending:
            text = _strip_end(_join(pending))
            if text != self._last_in_progress:
                self._last_in_progress = text
                self._emit('in_progress', text)

    def _pending(self, words: List[Word]) -> List[Word]:
        """Words not yet sent as part of a phrase."""
        return [w for w in words if w[2] > self.phrase_until + 0.02]

    def _confirmed_sentence_end(self, words, prev, dur) -> Optional[int]:
        if prev is None:
            return None
        best = None
        for k in range(len(words) - 1):
            if not words[k][0].endswith(SENTENCE_END):
                continue
            if dur - words[k + 1][1] < self.confirm_seconds:
                break   # later marks have even less speech after them
            # everything through the mark must read the same as last pass
            if len(prev) > k and all(words[i][0].lower() == prev[i] for i in range(k + 1)):
                best = k
        return best

    def _forced_break(self, words) -> int:
        """Where to cut when the buffer is full and no sentence end is confirmed:
        the latest sentence end, else the latest clause mark, else the longest
        pause between words. The newest few words are never cut after, being
        the least reliable."""
        guard = max(1, len(words) - 4)
        for marks in (SENTENCE_END, CLAUSE_END):
            for k in range(guard - 1, -1, -1):
                if words[k][0].endswith(marks):
                    return k
        return max(range(guard), key=lambda k: (words[k + 1][1] - words[k][2], k))

    def _close_through(self, k: int):
        """Send words[0..k] as finished sentence(s) and drop their audio."""
        done, rest = self.words[:k + 1], self.words[k + 1:]
        pending = self._pending(done)
        if pending:
            self._emit('phrase', _join(pending))
        for s in _sentences(done):
            self._emit('sentence', s)
        # cut in the gap between the last closed word and the next one
        cut = done[-1][2] if not rest else (done[-1][2] + rest[0][1]) / 2
        cut = max(0.0, min(cut, len(self.audio) / SAMPLE_RATE))
        drop = max(0.0, cut - CONTEXT_SECONDS)
        self.audio = self.audio[int(drop * SAMPLE_RATE):]
        self.context_until = cut - drop
        self.words = [(w, s - drop, e - drop) for w, s, e in rest]
        self._prev = [w[0].lower() for w in self.words]
        self.phrase_until = max(0.0, self.phrase_until - drop)
        self._last_in_progress = None
        self._last_sentence_in_progress = None
        if self.words:
            pending = self._pending(self.words)
            if pending:
                self._last_in_progress = _strip_end(_join(pending))
                self._emit('in_progress', self._last_in_progress)

    def _close_all(self):
        if self.words:
            pending = self._pending(self.words)
            if pending:
                self._emit('phrase', _join(pending))
            for s in _sentences(self.words):
                self._emit('sentence', s)
        keep = int(self.preroll * SAMPLE_RATE)
        audio = self.audio[-keep:] if len(self.audio) > keep else self.audio
        self.reset()
        self.audio = audio


# ─────────────────────────────────────────────────────────────────────────────
# Model wrapper
# ─────────────────────────────────────────────────────────────────────────────

class CohereEngine:
    def __init__(self, model_id: str):
        self.model_id = model_id
        self.model = None
        self.language = 'auto'
        self.mode = 'verbatim'

    def load(self):
        from mlx_audio.stt import load
        t = time.time()
        self.model = load(self.model_id)
        if not hasattr(self.model, 'word_boundary_head'):
            raise RuntimeError(f"{self.model_id} did not load as a Cohere Transcribe 2 model "
                               "(needs mlx-audio with cohere_asr_v2)")
        print(f"cohere_transcribe: loaded {self.model_id} in {time.time() - t:.1f}s")
        self.transcribe(np.zeros(SAMPLE_RATE, np.float32))   # compile kernels now

    def transcribe(self, audio: np.ndarray) -> List[Word]:
        import mlx.core as mx
        out = self.model.generate(mx.array(audio), language=self.language,
                                  transcript_mode=self.mode, word_timestamps=True)
        words = []
        for seg in out.segments:
            for w in seg.get('words', []):
                text = str(w['word']).strip()
                if text:
                    words.append((text, float(w['start']), float(w['end'])))
        return words


# ─────────────────────────────────────────────────────────────────────────────
# Node
# ─────────────────────────────────────────────────────────────────────────────

class CohereTranscribeNode(SignalTap, Node):
    # presets: see Node.preset_widgets
    preset_widgets = True
    preset_exclude = ('audio device', 'model')

    @staticmethod
    def factory(name, data, args=None):
        return CohereTranscribeNode(name, data, args)

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)

        model_name = 'transcribe-2.0-nano'
        language = 'auto'
        mode = 'verbatim'
        if args:
            for arg in args:
                if arg in MODELS:
                    model_name = arg
                elif arg in MODES:
                    mode = arg
                elif arg in LANGUAGES:
                    language = arg

        # internal state first: widget callbacks can fire during patch load
        self.capture = NemotronCapture()
        self.engine: Optional[CohereEngine] = None
        self.stream = TranscribeStream(self._transcribe)
        self.thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()
        self.restart_stream = threading.Event()
        self.events: 'queue.Queue[Tuple[str, str]]' = queue.Queue()
        self.using_external_audio = False

        # ── Inputs ──
        self.on_off_input = self.add_input('on/off', widget_type='checkbox',
                                           default_value=False, triggers_execution=True)
        # A ~ signal (adc~, a voice, stream~ for audio held as an array),
        # delivered at 16 kHz. Patched, it replaces the built-in device.
        self.audio_input = self.add_signal_tap('in', rate=SAMPLE_RATE)
        self.model_property = self.add_input('model', widget_type='combo',
                                             default_value=model_name, widget_width=220,
                                             callback=self.model_changed)
        self.model_property.widget.combo_items = list(MODELS.keys())

        try:
            device_names = self.capture.get_device_list()
        except Exception as e:
            print(f"cohere_transcribe: no audio hardware available ({e}), patch a signal to 'in' instead")
            device_names = []
        self.device_property = self.add_input('audio device', widget_type='combo',
                                              default_value=device_names[0] if device_names else 'none',
                                              widget_width=300, callback=self.device_changed)
        self.device_property.widget.combo_items = device_names if device_names else ['none']

        self.language_property = self.add_input('language', widget_type='combo',
                                                default_value=language, widget_width=100,
                                                callback=self.stream_settings_changed)
        self.language_property.widget.combo_items = LANGUAGES
        self.mode_property = self.add_input('mode', widget_type='combo',
                                            default_value=mode, widget_width=100,
                                            callback=self.stream_settings_changed)
        self.mode_property.widget.combo_items = MODES

        # ── Outputs ──
        self.in_progress_output = self.add_output('in_progress')
        self.phrase_output = self.add_output('phrase')
        self.sentence_in_progress_output = self.add_output('sentence_in_progress')
        self.sentence_output = self.add_output('sentence')

        # ── Options ──
        self.gain_option = self.add_option('gain', widget_type='drag_float',
                                           default_value=1.0, min=0.0, max=10.0,
                                           callback=self.options_changed)
        self.interval_option = self.add_option('update_interval', widget_type='drag_float',
                                               default_value=0.3, min=0.1, max=2.0,
                                               callback=self.options_changed)
        self.phrase_silence_option = self.add_option('phrase_silence', widget_type='drag_float',
                                                     default_value=0.8, min=0.1, max=5.0,
                                                     callback=self.options_changed)
        self.sentence_silence_option = self.add_option('sentence_silence', widget_type='drag_float',
                                                       default_value=2.5, min=0.1, max=10.0,
                                                       callback=self.options_changed)
        self.confirm_option = self.add_option('confirm_seconds', widget_type='drag_float',
                                              default_value=1.5, min=0.0, max=5.0,
                                              callback=self.options_changed)
        self.max_buffer_option = self.add_option('max_buffer', widget_type='drag_float',
                                                 default_value=20.0, min=3.0, max=32.0,
                                                 callback=self.options_changed)
        self.debug_option = self.add_option('debug', widget_type='checkbox',
                                            default_value=False, callback=self.options_changed)

    # ── settings ──

    def _apply_options(self):
        def val(opt, default):
            v = opt()
            return default if v is None else v
        s = self.stream
        self.capture.gain = float(val(self.gain_option, 1.0))
        s.update_interval = float(val(self.interval_option, 0.3))
        s.phrase_silence = float(val(self.phrase_silence_option, 0.8))
        s.sentence_silence = float(val(self.sentence_silence_option, 2.5))
        s.confirm_seconds = float(val(self.confirm_option, 1.5))
        s.max_buffer = float(val(self.max_buffer_option, 20.0))
        s.debug = bool(val(self.debug_option, False))

    def options_changed(self):
        self._apply_options()

    def model_changed(self):
        if self.thread is not None and self.thread.is_alive():
            self._stop_processing()
            self._start_processing()

    def device_changed(self):
        device_name = self.device_property()
        for i, d in enumerate(self.capture.devices):
            if d['name'] == device_name:
                self.capture.change_device(i)
                break

    def stream_settings_changed(self):
        # language / mode: close what is open, then carry on with the new settings
        if self.engine is not None:
            self.restart_stream.set()

    def _current_settings(self):
        model_id = MODELS.get(self.model_property(), MODELS['transcribe-2.0-nano'])
        language = self.language_property() or 'auto'
        mode = self.mode_property() or 'verbatim'
        return model_id, (language if language in LANGUAGES else 'auto'), \
            (mode if mode in MODES else 'verbatim')

    def _transcribe(self, audio):
        return self.engine.transcribe(audio)

    # ── lifecycle ──

    def _start_processing(self):
        if self.thread is not None and self.thread.is_alive():
            return
        self.using_external_audio = (self.audio_input is not None
                                     and len(self.audio_input._parents) > 0)
        if not self.using_external_audio and not self.capture.devices:
            self.using_external_audio = True
            print("cohere_transcribe: no audio devices found, using the 'in' signal")
        if not self.using_external_audio:
            device_name = self.device_property()
            device_idx = 0
            for i, d in enumerate(self.capture.devices):
                if d['name'] == device_name:
                    device_idx = i
                    break
            if self.capture.current_device != device_idx or self.capture.source is None:
                if not self.capture.init(device_idx):
                    print("cohere_transcribe: mic init failed, falling back to the 'in' signal")
                    self.using_external_audio = True
        self.capture.drain()
        self.stream.reset()
        self.stop_event.clear()
        self.restart_stream.clear()
        self.thread = threading.Thread(target=self._processing_thread, daemon=True)
        self.thread.start()
        self.add_frame_task()

    def _stop_processing(self):
        self.stop_event.set()
        self.capture.pause()
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=5.0)
            if self.thread.is_alive():
                print("cohere_transcribe: processing thread did not exit within 5s")
        self.thread = None

    def _processing_thread(self):
        model_id, language, mode = self._current_settings()
        try:
            if self.engine is None or self.engine.model_id != model_id:
                engine = CohereEngine(model_id)
                engine.language, engine.mode = language, mode
                engine.load()
                self.engine = engine
        except Exception as e:
            print(f"cohere_transcribe: model load failed: {e}")
            traceback.print_exception(e)
            self.engine = None
            return
        self.engine.language, self.engine.mode = language, mode
        self._apply_options()
        if not self.using_external_audio:
            self.capture.resume()
        print("cohere_transcribe: listening")

        while not self.stop_event.is_set():
            if self.restart_stream.is_set():
                self.restart_stream.clear()
                self.stream.finish()
                self._post(self.stream.take_events())
                _, self.engine.language, self.engine.mode = self._current_settings()
            try:
                block = self.capture.blocks.get(timeout=0.1)
            except queue.Empty:
                continue
            # take everything that queued up while the last pass ran
            blocks = [block]
            while True:
                try:
                    blocks.append(self.capture.blocks.get_nowait())
                except queue.Empty:
                    break
            try:
                self.stream.feed(np.concatenate(blocks))
                if self.stream.step():
                    self._post(self.stream.take_events())
            except Exception as e:
                print(f"cohere_transcribe: processing error: {e}")
                traceback.print_exception(e)
                time.sleep(0.5)

        try:
            self.stream.finish()
        except Exception:
            pass
        self._post(self.stream.take_events())

    def _post(self, events):
        for ev in events:
            self.events.put(ev)

    # ── node callbacks ──

    def execute(self):
        if self.on_off_input():
            if self.thread is None or not self.thread.is_alive():
                self._start_processing()
        else:
            self._stop_processing()

    def frame_task(self):
        """Main thread: feed the tapped signal in, hand the worker's events
        to the outputs."""
        # Always drained, so audio patched while stopped is not delivered
        # as a stale backlog when processing starts.
        audio = self.read_signal_tap()
        if audio is not None and self.thread is not None and self.using_external_audio:
            self.capture.feed_external(audio, SAMPLE_RATE)
        while True:
            try:
                kind, text = self.events.get_nowait()
            except queue.Empty:
                return
            if kind == 'in_progress':
                self.in_progress_output.send(text)
            elif kind == 'phrase':
                self.phrase_output.send(text)
            elif kind == 'sentence_in_progress':
                self.sentence_in_progress_output.send(text)
            elif kind == 'sentence':
                self.sentence_output.send(text)

    def custom_cleanup(self):
        self._stop_processing()
        self.capture.close()
        self.release_signal_tap()
