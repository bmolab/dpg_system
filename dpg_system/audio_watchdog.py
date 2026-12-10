"""Diagnose audio dropouts: who held the interpreter when a block was late.

The audio callback is Python, so it cannot run while another thread holds
the GIL. When a block arrives late, the thread at fault has already let go
by the time the callback could look. faulthandler's timer is a C thread that
needs no GIL, so re-arming it every block makes it dump every thread's stack
at the moment a block is overdue, which shows the offender in the act.

Shorter stalls click without tripping that timer. With a 1 ms switch
interval no thread holds the GIL long in one go; a busy thread instead
shares it in 1 ms slices with the callback, stretching the callback by its
own length. So wrap() times each callback, and while one is running a
sampler thread records every other thread's stack each ~1.5 ms; when the
callback turns out slow, those samples are logged. The thread that keeps
showing up mid-Python is the culprit.

Enable with DPG_AUDIO_WATCHDOG=1. Output goes to audio_watchdog.log in the
working directory.
"""
import faulthandler
import gc
import os
import sys
import threading
import time
import traceback

ENABLED = os.environ.get('DPG_AUDIO_WATCHDOG', '') not in ('', '0')

_log = None
_last = None
_late_factor = 2.5
_gc_start = 0.0
_callback_slow_ms = 5.0
_audio_thread_id = None


def _write(text):
    _log.write(text + '\n')
    _log.flush()


def _gc_timer(phase, info):
    global _gc_start
    if phase == 'start':
        _gc_start = time.perf_counter()
    else:
        took = (time.perf_counter() - _gc_start) * 1000
        if took > 2.0:
            _write(f'{time.strftime("%H:%M:%S")} gc gen {info["generation"]} '
                   f'took {took:.1f} ms (collected {info["collected"]})')


def start():
    global _log
    if not ENABLED or _log is not None:
        return
    _log = open('audio_watchdog.log', 'a')
    _write(f'--- audio watchdog started {time.ctime()}, '
           f'switch interval {1000 * __import__("sys").getswitchinterval():.1f} ms')
    gc.callbacks.append(_gc_timer)


def _describe_threads(skip):
    names = {t.ident: t.name for t in threading.enumerate()}
    lines = []
    for ident, frame in sys._current_frames().items():
        if ident in skip:
            continue
        stack = traceback.extract_stack(frame)[-6:]
        where = ' <- '.join(f'{os.path.basename(f.filename)}:{f.lineno} {f.name}'
                            for f in reversed(stack))
        tag = 'audio' if ident == _audio_thread_id else names.get(ident, ident)
        lines.append(f'    [{tag}] {where}')
    return '\n'.join(lines)


_in_callback = threading.Event()
_samples = []


def _sampler():
    me = threading.get_ident()
    while True:
        _in_callback.wait()
        t0 = time.perf_counter()
        time.sleep(0.0015)
        if _in_callback.is_set():
            _samples.append(f'  +{(time.perf_counter() - t0) * 1000:4.1f} ms sample\n'
                            + _describe_threads({me, _audio_thread_id}))


def wrap(callback):
    """Wrap a sounddevice callback: tick() before, duration check after."""
    threading.Thread(target=_sampler, name='watchdog_sampler', daemon=True).start()

    def watched(outdata, frames, time_info, status):
        global _audio_thread_id, _samples
        _audio_thread_id = threading.get_ident()
        tick(frames, getattr(watched, 'sample_rate', 48000), status)
        if _log is None:
            callback(outdata, frames, time_info, status)
            return
        _samples = []
        _in_callback.set()
        t0 = time.perf_counter()
        try:
            callback(outdata, frames, time_info, status)
        finally:
            _in_callback.clear()
        took = (time.perf_counter() - t0) * 1000
        if took > _callback_slow_ms:
            _write(f'{time.strftime("%H:%M:%S")} callback ran {took:.1f} ms; '
                   f'other threads while it ran:\n' + '\n'.join(_samples))
    return watched


def tick(frames, sample_rate, status):
    """Call first thing in the audio callback."""
    global _last
    if _log is None:
        return
    now = time.perf_counter()
    period = frames / sample_rate
    if status.output_underflow:
        _write(f'{time.strftime("%H:%M:%S")} output underflow')
    if _last is not None and now - _last > period * _late_factor:
        _write(f'{time.strftime("%H:%M:%S")} callback late: '
               f'{1000 * (now - _last):.1f} ms gap for a {1000 * period:.1f} ms block')
    _last = now
    # Fires (once) only if the next block is overdue.
    faulthandler.dump_traceback_later(period * _late_factor, repeat=False,
                                      file=_log)
