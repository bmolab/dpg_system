"""
dpg_system node for the MindRove EMG armband (8 EMG channels at 500 Hz plus
accelerometer and gyroscope), through MindRove's own SDK:

    pip install --no-deps mindrove

    mindrove [synthetic]

THE ARMBAND IS ITS OWN WI-FI NETWORK. Switch it on, join the network it
creates from this computer, then tick 'stream'. The SDK
only listens for the armband's UDP stream, so starting always "succeeds"; the
status line says 'waiting for armband' until samples actually arrive.

'synthetic' (argument, or the 'source' option) uses the SDK's built-in signal
generator instead, to build a patch with no armband on the network.

Starting and stopping run on a worker thread (stopping takes the SDK about two
seconds). Samples are drained once per frame on the main thread, so each frame
delivers every sample that arrived since the last one.

The envelope is the rectified, smoothed EMG. 'whiten' differences successive
samples before rectifying (steadier for the same smoothing; changes the
envelope's scale). 'adaptive' smooths at 'smoothing (ms)' while the level holds
and follows at 'fast smoothing (ms)' when it moves by more than 'adapt
threshold' times its ordinary jitter, which is learned per channel.

Messages to the 'in' inlet (armband only):
    beep / boop                    sound the armband's buzzer
    mode emg | impedance | test    switch the armband's measuring mode
"""

import queue
import threading
import time

import numpy as np
import dearpygui.dearpygui as dpg

from dpg_system.node import Node
from dpg_system.conversion_utils import *

try:
    from mindrove.board_shim import (BoardShim, MindRoveInputParams, BoardIds,
                                     MindroveConfigMode)
    mindrove_available = True
except Exception as e:                               # noqa: BLE001 - optional dependency
    print('mindrove_nodes: mindrove SDK not available (pip install --no-deps mindrove):', e)
    mindrove_available = False

EMG_CHANNEL_COUNT = 8
RING_BUFFER_SAMPLES = 45000
STALL_SECONDS = 1.0


def register_mindrove_nodes():
    Node.app.register_node('mindrove', MindRoveNode.factory)


class OnePole:
    """First-order filter over blocks shaped [samples, channels], carrying its
    state from block to block."""

    def __init__(self):
        self.b = np.array([1.0, 0.0])
        self.a = np.array([1.0, 0.0])
        self.state = None

    def set_highpass(self, cutoff_hz, rate):
        if cutoff_hz <= 0:
            self.b, self.a = np.array([1.0, 0.0]), np.array([1.0, 0.0])
        else:
            alpha = 1.0 / (1.0 + 2.0 * np.pi * cutoff_hz / rate)
            self.b, self.a = np.array([alpha, -alpha]), np.array([1.0, -alpha])
        self.state = None

    def set_smoothing(self, time_constant_ms, rate):
        if time_constant_ms <= 0:
            keep = 0.0
        else:
            keep = float(np.exp(-1000.0 / (time_constant_ms * rate)))
        self.b, self.a = np.array([1.0 - keep, 0.0]), np.array([1.0, -keep])
        # the smoothed value carries over a change of time constant
        if self.state is not None:
            self.state = None

    def set_difference(self, on):
        """Sample-to-sample difference: a crude whitening filter for EMG, whose
        energy is mostly at the low end of the band. Off is a pass-through."""
        self.b = np.array([1.0, -1.0]) if on else np.array([1.0, 0.0])
        self.a = np.array([1.0, 0.0])
        self.state = None

    def reset(self):
        self.state = None

    def __call__(self, block):
        from scipy.signal import lfilter, lfilter_zi
        if self.state is None or self.state.shape[1] != block.shape[1]:
            # start settled on the first sample, so a large DC offset does not
            # ring through the filter at switch-on
            self.state = lfilter_zi(self.b, self.a)[:, None] * block[0][None, :]
        out, self.state = lfilter(self.b, self.a, block, axis=0, zi=self.state)
        return out


# standard deviation / mean of the absolute value of Gaussian noise
RECTIFIED_NOISE_SPREAD = 0.756


class AdaptiveSmoother:
    """Smoother for a rectified noise-like signal (blocks shaped [samples,
    channels]) that is heavy while the level holds and opens up when it moves.

    A fast estimate runs beside the output. Rectified EMG wobbles in proportion
    to its own level, so the gap between the two is taken as a fraction of the
    level, and its usual size on a steady contraction is learned per channel
    (it depends on how correlated neighbouring samples are, which is not known
    in advance). The gap counted in those usual sizes drives a soft valve: well
    under 'threshold' the slow time constant rules, well over it the output
    follows at the fast one, with a continuous blend between.

    After the valve has opened, the averaging does not drop straight back to
    the slow time constant: it lengthens sample by sample, as a running average
    begun at the change would, so the level before the change is forgotten
    quickly and the output still settles to the slow steadiness."""

    LEARN_SECONDS = 2.0

    def __init__(self):
        self.slow_step = 1.0
        self.fast_step = 1.0
        self.learn_step = 0.001
        self.first_guess = 1.0
        self.threshold = 4.0
        self.fast = None
        self.out = None
        self.usual = None           # mean square of the steady gap, as a fraction of the level
        self.step = None            # how far the output moves towards each new sample

    def set(self, slow_ms, fast_ms, threshold, rate):
        fast_ms = min(fast_ms, slow_ms)
        slow_keep = float(np.exp(-1000.0 / (slow_ms * rate))) if slow_ms > 0 else 0.0
        fast_keep = float(np.exp(-1000.0 / (fast_ms * rate))) if fast_ms > 0 else 0.0
        self.slow_step = 1.0 - slow_keep
        self.fast_step = 1.0 - fast_keep
        self.learn_step = 1.0 - float(np.exp(-1.0 / (self.LEARN_SECONDS * rate)))
        # starting point until it has been learned: independent samples, doubled
        # because real samples are not independent
        wobble = 2.0 * RECTIFIED_NOISE_SPREAD * np.sqrt((1.0 - fast_keep) / (1.0 + fast_keep))
        self.first_guess = max(wobble * wobble, 1e-6)
        self.threshold = max(float(threshold), 1e-3)
        self.usual = None
        self.step = None

    def reset(self):
        self.fast = None
        self.out = None
        self.usual = None
        self.step = None

    def __call__(self, block):
        if self.out is None or self.out.shape[0] != block.shape[1]:
            self.fast = block[0].astype(np.float64)
            self.out = self.fast.copy()
            self.usual = None
        if self.usual is None:
            self.usual = np.full(block.shape[1], self.first_guess)
            self.step = np.full(block.shape[1], self.slow_step)
        fast, out, usual, step = self.fast, self.out, self.usual, self.step
        slow_step, fast_step, learn_step = self.slow_step, self.fast_step, self.learn_step
        span = fast_step - slow_step
        threshold_sq = self.threshold * self.threshold
        result = np.empty(block.shape, dtype=np.float64)
        for i in range(block.shape[0]):
            x = block[i]
            fast = fast + fast_step * (x - fast)
            # the smaller of the two levels is the reference, so a release
            # opens the valve as readily as an onset
            gap = (fast - out) / (np.minimum(fast, out) + 1e-12)
            gap_sq = gap * gap
            ratio = gap_sq / (usual * threshold_sq)
            ratio = ratio * ratio
            valve = ratio / (ratio + 1.0)
            # the step shrinks as a running average's would (1/n), down to the
            # slow step; the valve pushes it back up
            step = np.maximum(np.maximum(step / (1.0 + step), slow_step), slow_step + span * valve)
            out = out + step * (x - out)
            # learn the usual gap only while the valve is shut, so real changes
            # of level do not teach it to expect big gaps
            usual = usual + learn_step * (1.0 - valve) * (gap_sq - usual)
            result[i] = out
        self.fast, self.out, self.usual, self.step = fast, out, usual, step
        return result


class MindRoveNode(Node):
    # one SDK session per source: a second node on the same armband would
    # steal the first one's samples
    # presets: see Node.preset_widgets
    preset_widgets = True

    sources_in_use = {}

    @staticmethod
    def factory(name, data, args=None):
        node = MindRoveNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)

        default_source = 'armband'
        if args is not None:
            for arg in args:
                if any_to_string(arg).lower() in ('synthetic', 'synth', 'test'):
                    default_source = 'synthetic'

        self.commands = queue.Queue()
        self.events = queue.Queue()
        self.running = False
        self.worker = None
        self.board = None
        self.board_lock = threading.Lock()     # held while the worker starts / stops the board
        self.streaming = False
        self.source = default_source

        self.rate = 500.0
        self.emg_rows = list(range(EMG_CHANNEL_COUNT))
        self.acc_rows = []
        self.gyro_rows = []
        self.battery_row = -1

        self.highpass = OnePole()
        self.smoother = OnePole()
        self.whitener = OnePole()
        self.adaptive_smoother = AdaptiveSmoother()
        self.adaptive = False
        self.receiving = False
        self.last_data_time = 0.0
        self.sample_count = 0
        self.rate_window_start = 0.0
        self.measured_rate = 0.0
        self.battery = None
        self.shown_status = None

        self.stream_input = self.add_input('stream', widget_type='checkbox', default_value=False,
                                           callback=self.stream_changed)
        self.message_input = self.add_input('in', triggers_execution=True)
        self.status_label = self.add_label('')

        self.envelope_output = self.add_output('envelope')
        self.emg_output = self.add_output('emg')
        self.acc_output = self.add_output('acc')
        self.gyro_output = self.add_output('gyro')
        self.battery_output = self.add_output('battery')
        self.raw_output = self.add_output('raw')

        self.source_option = self.add_option('source', widget_type='combo', default_value=default_source,
                                             callback=self.source_changed)
        self.source_option.widget.combo_items = ['armband', 'synthetic']
        self.highpass_option = self.add_option('highpass (Hz)', widget_type='drag_float', default_value=20.0,
                                               min=0.0, max=200.0, callback=self.filters_changed)
        self.smoothing_option = self.add_option('smoothing (ms)', widget_type='drag_float', default_value=100.0,
                                                min=0.0, max=5000.0, callback=self.filters_changed)
        self.whiten_option = self.add_option('whiten', widget_type='checkbox', default_value=False,
                                             callback=self.filters_changed)
        self.adaptive_option = self.add_option('adaptive', widget_type='checkbox', default_value=False,
                                               callback=self.filters_changed)
        self.fast_smoothing_option = self.add_option('fast smoothing (ms)', widget_type='drag_float',
                                                     default_value=20.0, min=0.0, max=5000.0,
                                                     callback=self.filters_changed)
        self.adapt_threshold_option = self.add_option('adapt threshold', widget_type='drag_float',
                                                      default_value=4.0, min=0.1, max=20.0,
                                                      callback=self.filters_changed)
        self.print_debug_option = self.add_option('print debug', widget_type='checkbox', default_value=False,
                                                  callback=self.debug_changed)

    # -- lifecycle ------------------------------------------------------

    def custom_create(self, from_file):
        if not mindrove_available:
            self.set_status('mindrove SDK not installed')
            return
        BoardShim.disable_board_logger()
        self.set_filters()
        self.set_status('off')
        self.running = True
        self.worker = threading.Thread(target=self.worker_loop, daemon=True)
        self.worker.start()
        self.add_frame_task()

    def cleanup(self):
        self.running = False
        self.commands.put(('quit',))
        super().cleanup()

    # -- widget callbacks -------------------------------------------------

    def stream_changed(self):
        # A patch saved with 'stream' ticked starts itself on load.
        self.commands.put(('start',) if self.stream_input() else ('stop',))

    def source_changed(self):
        source = any_to_string(self.source_option())
        if source not in ('armband', 'synthetic') or source == self.source:
            return
        self.source = source
        if self.stream_input():
            self.commands.put(('stop',))
            self.commands.put(('start',))

    def filters_changed(self):
        self.set_filters()

    def set_filters(self):
        highpass = self.highpass_option()
        smoothing = self.smoothing_option()
        fast = self.fast_smoothing_option()
        threshold = self.adapt_threshold_option()
        smoothing = 100.0 if smoothing is None else any_to_float(smoothing)
        self.highpass.set_highpass(20.0 if highpass is None else any_to_float(highpass), self.rate)
        self.smoother.set_smoothing(smoothing, self.rate)
        self.whitener.set_difference(bool(self.whiten_option()))
        self.adaptive_smoother.set(smoothing, 20.0 if fast is None else any_to_float(fast),
                                   4.0 if threshold is None else any_to_float(threshold), self.rate)
        adaptive = bool(self.adaptive_option())
        if adaptive != self.adaptive:
            # start the newly chosen smoother from the incoming level
            self.smoother.reset()
            self.adaptive_smoother.reset()
            self.adaptive = adaptive

    def debug_changed(self):
        if not mindrove_available:
            return
        if self.print_debug_option():
            BoardShim.enable_board_logger()
        else:
            BoardShim.disable_board_logger()

    def execute(self):
        data = self.message_input()
        if data is None:
            return
        if not isinstance(data, (list, tuple)):
            data = [data]
        words = [any_to_string(word).strip().lower() for word in data]
        if len(words) == 0:
            return
        if words[0] in ('beep', 'boop'):
            self.commands.put(('config', words[0]))
        elif words[0] == 'mode' and len(words) > 1 and words[1] in ('emg', 'impedance', 'test'):
            self.commands.put(('config', words[1]))
        else:
            self.set_status(f'unknown message: {" ".join(words)}')

    # -- worker thread --------------------------------------------------

    def worker_loop(self):
        while True:
            command = self.commands.get()
            kind = command[0]
            try:
                if kind == 'quit':
                    self.stop_board()
                    break
                elif kind == 'start':
                    self.start_board()
                elif kind == 'stop':
                    self.stop_board()
                    self.events.put(('status', 'off'))
                elif kind == 'config':
                    self.config_board(command[1])
            except Exception as e:                   # noqa: BLE001 - surfaced in the node
                self.events.put(('status', f'{kind} failed: {e}'))

    def start_board(self):
        if self.board is not None:
            return
        source = self.source
        owner = MindRoveNode.sources_in_use.get(source)
        if owner is not None and owner is not self:
            self.events.put(('status', f'{source} is in use by another mindrove node'))
            return
        board_id = BoardIds.SYNTHETIC_BOARD if source == 'synthetic' else BoardIds.MINDROVE_WIFI_BOARD
        description = BoardShim.get_board_descr(board_id)
        board = BoardShim(board_id, MindRoveInputParams())
        with self.board_lock:
            board.prepare_session()
            try:
                board.start_stream(RING_BUFFER_SAMPLES)
            except Exception:
                board.release_session()
                raise
            self.rate = float(description.get('sampling_rate', 500))
            self.emg_rows = list(description.get('emg_channels', []))[:EMG_CHANNEL_COUNT]
            self.acc_rows = list(description.get('accel_channels', []))
            self.gyro_rows = list(description.get('gyro_channels', []))
            self.battery_row = description.get('battery_channel', -1)
            self.set_filters()
            self.receiving = False
            self.battery = None
            self.board = board
            self.streaming = True
        MindRoveNode.sources_in_use[source] = self
        self.events.put(('status', self.waiting_text()))

    def stop_board(self):
        with self.board_lock:
            board = self.board
            self.board = None
            self.streaming = False
        if board is None:
            return
        for source, owner in list(MindRoveNode.sources_in_use.items()):
            if owner is self:
                del MindRoveNode.sources_in_use[source]
        try:
            board.stop_stream()
        finally:
            board.release_session()

    def config_board(self, what):
        if self.board is None or self.source != 'armband':
            self.events.put(('status', f'{what}: armband is not streaming'))
            return
        codes = {'beep': MindroveConfigMode.BEEP, 'boop': MindroveConfigMode.BOOP,
                 'emg': MindroveConfigMode.EEG_MODE, 'impedance': MindroveConfigMode.IMP_MODE,
                 'test': MindroveConfigMode.TEST_MODE}
        with self.board_lock:
            if self.board is not None:
                self.board.config_board(codes[what])

    # -- main thread ----------------------------------------------------

    def waiting_text(self):
        if self.source == 'synthetic':
            return 'starting synthetic source'
        return 'waiting for armband (join its Wi-Fi network)'

    def set_status(self, text):
        if text != self.shown_status:
            self.shown_status = text
            dpg.set_value(self.status_label.widget.uuid, text)

    def frame_task(self):
        while True:
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == 'status':
                self.set_status(payload)

        if not self.streaming:
            return
        # never wait for the worker: it holds the lock for the two seconds a stop takes
        if not self.board_lock.acquire(blocking=False):
            return
        try:
            if self.board is None:
                return
            data = self.board.get_board_data()
        except Exception as e:                       # noqa: BLE001
            self.set_status(f'read failed: {e}')
            return
        finally:
            self.board_lock.release()

        now = time.monotonic()
        if data is None or data.shape[1] == 0:
            if self.receiving and now - self.last_data_time > STALL_SECONDS:
                self.receiving = False
                self.highpass.reset()
                self.smoother.reset()
                self.whitener.reset()
                self.adaptive_smoother.reset()
                self.set_status('no data - ' + self.waiting_text())
            return

        if not self.receiving:
            self.receiving = True
            self.sample_count = 0
            self.rate_window_start = now
            self.measured_rate = 0.0
        self.last_data_time = now
        self.sample_count += data.shape[1]
        if now - self.rate_window_start >= 1.0:
            self.measured_rate = self.sample_count / (now - self.rate_window_start)
            self.sample_count = 0
            self.rate_window_start = now
        self.show_streaming_status()
        self.send_block(data)

    def show_streaming_status(self):
        parts = ['streaming']
        if self.measured_rate > 0:
            parts.append(f'{self.measured_rate:.0f} Hz')
        if self.battery is not None:
            parts.append(f'battery {self.battery:.0f}%')
        self.set_status('  '.join(parts))

    def send_block(self, data):
        """data is [rows, samples] as the SDK delivers it."""
        self.raw_output.send(np.ascontiguousarray(data.T, dtype=np.float32))

        if 0 <= self.battery_row < data.shape[0]:
            battery = float(data[self.battery_row, -1])
            if battery != self.battery:
                self.battery = battery
                self.battery_output.send(battery)

        if len(self.gyro_rows) == 3:
            self.gyro_output.send(data[self.gyro_rows, -1].astype(np.float32))
        if len(self.acc_rows) == 3:
            self.acc_output.send(data[self.acc_rows, -1].astype(np.float32))

        if len(self.emg_rows) > 0:
            emg = self.highpass(data[self.emg_rows].T)
            rectified = np.abs(self.whitener(emg))
            envelope = self.adaptive_smoother(rectified) if self.adaptive else self.smoother(rectified)
            self.emg_output.send(emg.astype(np.float32))
            self.envelope_output.send(envelope[-1].astype(np.float32))
