import numpy as np
from collections import deque
from dpg_system.node import Node
from dpg_system.conversion_utils import *
from dpg_system.synth_nodes import SynthNode, synth_graph
from dpg_system.synth_core import StreamUnit
from elevenlabs.types import VoiceSettings
from elevenlabs.client import ElevenLabs
from queue import Queue, Empty, Full
import base64
import json
import threading
import traceback
import time
import websockets
from websockets.sync.client import connect
from typing import Iterator

# create a file called elevenlabs_key.py and put in
# api_key = 'xxxxxxxx....'
# (your api key)

from dpg_system.elevenlabs_key import api_key

def register_elevenlabs_nodes():
    Node.app.register_node("eleven_labs", ElevenLabsNode.factory)
    Node.app.register_node("eleven_labs~", ElevenLabsNode.factory)


def service_eleven_labs():
    while not ElevenLabsNode._stop_event.is_set():
        # Snapshot to avoid mutation-during-iteration if a node is destroyed mid-loop
        for instance in list(ElevenLabsNode.instances):
            try:
                instance.service_queue()
            except Exception as e:
                print('service_eleven_labs:', e)
                traceback.print_exception(e)
        # New text wakes the sweep rather than waiting out the tick: a
        # hundred milliseconds is a lot of the delay before a voice starts.
        ElevenLabsNode._work_event.wait(0.1)
        ElevenLabsNode._work_event.clear()


STREAM_END = object()       # marks the end of a phrase in a TextStream


class TextStream:
    """A phrase that is still being written.

    A whole phrase goes into the queue as a string. A phrase arriving a
    token at a time goes in as one of these instead, so it holds its place
    in the queue while the rest of it is still being typed, and the session
    that speaks it empties this queue into the socket.
    """

    def __init__(self):
        self.queue = Queue()
        self.ended = False      # its STREAM_END has gone up to the service
        self.dead = False       # nothing reads it any more; new text needs a new one
        self.dropped_at = None  # when newer text replaced it: the rest of it is ignored
        self.carry = None       # a piece taken out while reconnecting, sent first


class ElevenLabsNode(SynthNode):
    """Text in, speech out -- as a signal, like any other source.

    The API is asked for raw 24 kHz PCM rather than MP3, so there is nothing
    to decode and no external player: each chunk becomes float samples and
    goes into a StreamUnit, the same ring stream~ uses, and the speech comes
    out of 'left out' / 'right out' for fader_out~, audio_out~, vocoder~,
    vst~ or anything else that takes a signal. Nothing sounds until one of
    those is patched, which is how every other ~ object behaves too.

    A phrase arrives from the service in a fraction of its own length, so
    the unit is set to keep everything rather than skip a backlog, and holds
    a tenth of a second before a phrase starts sounding so a slow first
    chunk does not stutter.

    'text to speak' says a phrase that is already written. 'stream text'
    says one that is still being written: hand it a language model's output
    as each piece of it appears, bang 'end of response' when the model is
    done, and the words go up to the service as they are made rather than
    waiting for the sentence to finish. The service is asked over a socket
    it can answer on continuously, so the voice starts after the first
    'characters before speaking' worth of text instead of after a whole
    phrase and a round trip, and the delivery carries across the whole
    answer rather than restarting at every sentence. A phrase held back for
    a word still being typed is never split mid-word, and a '<backspace>'
    from a model that is re-choosing takes back a character that has not
    been sent yet. Whole phrases and streamed ones share one queue, so they
    are spoken in the order they were given.

    The service thread only ever pushes samples into the ring, which is
    single-producer / single-consumer and needs no lock. Everything the
    node says to the patch -- 'speaking', 'sounding' and 'backlog' -- is
    sent from the frame task, on the main
    thread, so a node patched to an outlet runs where nodes are meant to run.

    'speaking' means busy, from the moment a phrase is handed to the service
    until the last of it has played, and is what to gate new text on.
    'sounding' means audio is leaving the outlets right now, and is what to
    hand a listener (whisper) that should not hear the node talk, or a face
    that should move with it. To keep what it says, patch the signal into
    record~; to analyse it, into a speech node or capture~.
    """

    instances = []
    _stop_event = threading.Event()
    _work_event = threading.Event()
    _service_thread = None
    _service_thread_lock = threading.Lock()

    RATE = 24000
    LATENCY = 0.1        # seconds held before a phrase starts sounding
    STREAM_URL = 'wss://api.elevenlabs.io/v1/text-to-speech/%s/stream-input'
    POLL = 0.01          # seconds spent listening for audio between sends
    IDLE_FLUSH = 0.3     # seconds of no new streamed text before what is held is spoken
    SENTENCE_ENDS = ('.', '?', '!')  # a streamed piece ending in one of these is spoken at once
    CLOSERS = ' \t\n"\')]}\u201d\u2019'   # may follow a sentence end: '."' still ends it
    # What new text does to text that came before it:
    #   queue      waits its turn, everything is spoken in order
    #   latest     waits for the voice to finish, but replaces whatever else is waiting
    #   interrupt  cuts the voice off and is spoken at once
    BUSY_MODES = ('queue', 'latest', 'interrupt')
    STREAM_PATIENCE = 60.0  # seconds a streamed phrase waits for more text before it is given up
    # Where a held-back piece of text may be cut. A chunk ends on a word or
    # a mark, never in the middle of a word.
    SPLITTERS = (' ', '\n', '.', ',', '?', '!', ';', ':', '-', '\u2014', ')', ']', '}')

    @classmethod
    def _ensure_service_thread(cls):
        with cls._service_thread_lock:
            if cls._service_thread is None or not cls._service_thread.is_alive():
                cls._stop_event.clear()
                cls._service_thread = threading.Thread(
                    target=service_eleven_labs, daemon=True
                )
                cls._service_thread.start()

    @staticmethod
    def factory(name, data, args=None):
        node = ElevenLabsNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)
        self.unit = StreamUnit(synth_graph.sample_rate)
        self.unit.source_rate = float(ElevenLabsNode.RATE)
        self.unit.latency = ElevenLabsNode.LATENCY
        self.unit.max_backlog = None     # speech must all be heard, in order

        self.text_input = self.add_input('text to speak', triggers_execution=True)
        # A phrase as it is written: pieces in here, then a bang on
        # 'end of response' to say that is all of it.
        self.stream_text_input = self.add_input('stream text', triggers_execution=True)
        self.end_stream_input = self.add_input('end of response', widget_type='button', widget_width=0, triggers_execution=True)

        try:
            self.client = ElevenLabs(api_key=api_key)

            self.voices = self.client.voices.get_all()
            self.models = self.client.models.list()
            self.voice_name = 'David'
            self.active = False
            self.audio_stream = None
            if len(args) > 0:
                voice_name = any_to_string(args[0])
            else:
                voice_name = self.voice_name
            self.voice_id = None
            for voice in self.voices.voices:
                if voice.name == voice_name:
                    self.voice_name = voice_name
                    self.voice_id = voice.voice_id
                    break

            self.voice_dict = {}
            for voice in self.voices.voices:
                name = voice.name
                id = voice.voice_id
                self.voice_dict[name] = id
            self.model_dict = {}
            for model in self.models:
                name = model.name
                self.model_dict[name] = model.model_id

            voice_names = list(self.voice_dict.keys())
        except Exception as e:
            self.client = None
            self.voices = None
            self.models = None
            voice_names = []
            self.voice_name = ''
            self.active = False
            self.audio_stream = None
            self.voice_dict = {}
            self.model_dict = {}
            self.voice_id = None

        self.voice_name_input = self.add_input('voice', widget_type='combo', default_value=self.voice_name, callback=self.voice_changed)
        self.voice_name_input.widget.combo_items = voice_names
        self.model_choice = self.add_input('model', widget_type='combo', widget_width=250, default_value="Eleven Turbo v2.5")
        if self.client is not None:
            self.model_choice.widget.combo_items = list(self.model_dict.keys())
        self.speed = self.add_input('speed', widget_type='drag_float', max=1.2, min=0.7, default_value=1.0)
        self.stability = self.add_input('stability', widget_type='drag_float', default_value=.02, callback=self.voice_changed)
        self.similarity_boost = self.add_input('similarity_boost', widget_type='drag_float', default_value=1.0, callback=self.voice_changed)
        self.style = self.add_input('style exaggeration', widget_type='drag_float', default_value=0.5, callback=self.voice_changed)
        self.latency = self.add_input('latency', widget_type='combo', default_value='0')
        self.latency.widget.combo_items = ['0', '1', '2', '3', '4', '5']
        # Streamed text only: how much of it the service gathers before it
        # starts speaking. Less is sooner; more gives it more to read ahead
        # into, which it delivers better. Fifty is the least it accepts. A
        # sentence end, or a pause in the text, has it speak what it has.
        self.stream_chunk = self.add_input('characters before speaking', widget_type='drag_int',
                                           default_value=50, min=50, max=500)
        self.stop_streaming_input = self.add_input('stop', widget_type='button', callback=self.stop_streaming)
        self.hard_stop_input = self.add_input('hard stop', widget_type='button', callback=self.hard_stop_streaming)
        self.accept_input = self.add_input('accept input', widget_type='checkbox', default_value=True)
        self.add_modulation_input('level', self.unit.level_in, default_value=1.0,
                                  minimum=0.0, maximum=2.0, speed=0.01,
                                  attenuverter=False)

        self.left_output = self.add_signal_output('left out', self.unit.out)
        self.right_output = self.add_signal_output('right out', self.unit.right)
        self.active_output = self.add_output('speaking')
        # 'speaking' is busy: a phrase has been sent off, or is still queued
        # in the ring. 'sounding' is narrower -- audio is leaving the outlets
        # this instant -- which is what a listener such as whisper wants to
        # be told to ignore, and what an animated mouth wants.
        self.sounding_out = self.add_output('sounding')
        self.backlog_out = self.add_output('backlog')

        self.busy_option = self.add_option('when busy', widget_type='combo',
                                           default_value=ElevenLabsNode.BUSY_MODES[0])
        self.busy_option.widget.combo_items = list(ElevenLabsNode.BUSY_MODES)
        self.busy_option.widget.set_tooltip(
            'queue: speak everything in order. latest: finish the current phrase, '
            'then speak only the newest. interrupt: cut off and speak the newest at once')

        self.voice_record = None
        self.previously_active = False
        self.previously_sounding = False
        self._underruns_seen = 0
        self.backlog = False
        self.voice_settings = None
        self.phrase_queue = Queue(16)
        # Held while a phrase is taken up, added or thrown away, so a stop or
        # an interruption always lands on the phrase it was meant for.
        self._line_lock = threading.RLock()
        # (outlet, value) pairs queued by the service thread, sent from the
        # frame task. deque.append / popleft are atomic under the GIL.
        self._pending_sends = deque()
        self.force_stop = False
        self._pending = b''
        # The phrase being typed right now, and the piece of it held back
        # because it may be half a word. Main thread only.
        self.open_stream = None
        self.stream_buffer = ''
        # Where each token of the open stream starts, counted in characters
        # of that stream, and how many of them have gone to the service: a
        # '<backspace>' takes back a whole token, not one character.
        self.token_starts = []
        self.stream_sent = 0
        # Speech arrives faster than it plays, and a long answer outgrows the
        # ring (about 44 s at 24 kHz). What does not fit waits here and the
        # frame task feeds it in as the ring empties. The lock keeps the two
        # writers -- the speaking thread and the frame task -- off each other.
        self._overflow = deque()
        self._overflow_lock = threading.Lock()
        ElevenLabsNode.instances.append(self)
        ElevenLabsNode._ensure_service_thread()

        self.add_switch()
        self.finish_synth_node()

    def custom_cleanup(self):
        super().custom_cleanup()
        self.force_stop = True
        self.clear_audio()
        self.open_stream = None
        self.stream_buffer = ''
        self.token_starts = []
        while not self.phrase_queue.empty():
            try:
                self.phrase_queue.get_nowait()
            except Empty:
                break
        if self in ElevenLabsNode.instances:
            ElevenLabsNode.instances.remove(self)

    @staticmethod
    def _clean(value, low, high):
        # The widgets hold 32-bit floats: 0.7 comes back as 0.69999998 and
        # 1.2 as 1.20000005, and the service checks its limits exactly, so
        # both ends of the speed range were refused. Three decimals is finer
        # than anything the settings respond to.
        return min(high, max(low, round(any_to_float(value), 3)))

    def _voice_settings_dict(self, with_speed=False):
        settings = dict(stability=self._clean(self.stability(), 0.0, 1.0),
                        similarity_boost=self._clean(self.similarity_boost(), 0.0, 1.0),
                        style=self._clean(self.style(), 0.0, 1.0))
        if with_speed:
            settings['speed'] = self._clean(self.speed(), 0.7, 1.2)
        return settings

    def _voice_settings(self, with_speed=False):
        # The socket is sent the plain dict: VoiceSettings.dict() would put
        # every setting the node does not touch in as a null.
        return VoiceSettings(**self._voice_settings_dict(with_speed))

    def voice_changed(self):
        current_voice_name = self.voice_name_input()
        if current_voice_name in self.voice_dict:
            if self.client is not None:
                self.voice_id = self.voice_dict[current_voice_name]
                self.voice_settings = self._voice_settings()

    def post_creation_callback(self):
        if self.client is not None and self.voice_id is not None:
            self.voice_settings = self._voice_settings()

    def execute(self):
        if self.active_input == self.end_stream_input:
            # Let through whatever 'accept input' says: it does not bring in
            # new text, it finishes a phrase that is already on its way.
            self.end_stream_text()
            return
        if not self.accept_input():
            return
        if self.active_input == self.stream_text_input:
            self.receive_stream_text(any_to_string(self.stream_text_input()))
        else:
            self.text_to_speak = any_to_string(self.text_input())
            if len(self.text_to_speak) > 0:
                self.enqueue(self.text_to_speak)

    def enqueue(self, item):
        """A phrase, written or still being written, takes its place in line."""
        with self._line_lock:
            mode = self.busy_option()
            if mode in ('latest', 'interrupt'):
                self.drop_waiting()
            if mode == 'interrupt':
                self.cut_off()
            try:
                self.phrase_queue.put_nowait(item)
            except Full:
                print('ElevenLabs: phrase queue full, dropping text')
                return False
        self.backlog = self.phrase_queue.qsize() > 1
        # Queued rather than sent: a language model hands its text over from
        # its own generation thread, and this node says what it has to say
        # from the frame task, on the main thread, like everything else here.
        self._pending_sends.append((self.backlog_out, self.backlog))
        ElevenLabsNode._work_event.set()
        return True

    def drop_waiting(self):
        """Throw away every phrase not yet begun. Call with the line lock held."""
        while True:
            try:
                item = self.phrase_queue.get_nowait()
            except Empty:
                return
            self.phrase_queue.task_done()
            if isinstance(item, TextStream):
                self.drop_stream(item)

    def cut_off(self):
        """Silence the phrase being spoken. Call with the line lock held."""
        self.force_stop = True
        self.clear_audio()
        if self.open_stream is not None and not self.open_stream.dead:
            self.drop_stream(self.open_stream)

    def drop_stream(self, stream):
        # It stays the open stream, so that the rest of it is ignored as it
        # arrives rather than starting a new phrase in mid-sentence.
        stream.dead = True
        stream.dropped_at = time.time()
        if stream is self.open_stream:
            self.stream_buffer = ''
            self.token_starts = []

    def receive_stream_text(self, text):
        """A piece of a phrase that is still being written."""
        if len(text) == 0:
            return
        if self.open_stream is not None and self.open_stream.dropped_at is not None:
            # The rest of a phrase that newer text has replaced, up to its
            # 'end of response' -- or a long silence, if that never comes.
            now = time.time()
            if now - self.open_stream.dropped_at < ElevenLabsNode.STREAM_PATIENCE:
                self.open_stream.dropped_at = now
                return
            self.open_stream = None
            self.stream_buffer = ''
            self.token_starts = []
        if text == '<backspace>':
            # A model re-choosing a token takes it back whole. Only what has
            # not gone up to the service can go: what it has already been
            # given cannot be unsaid. The last, unfinished word is always
            # still held, so stepping back one token always works.
            if self.token_starts:
                start = self.token_starts.pop()
                self.stream_buffer = self.stream_buffer[:max(0, start - self.stream_sent)]
            return
        if not self._ensure_open_stream():
            return
        self.token_starts.append(self.stream_sent + len(self.stream_buffer))
        if len(self.token_starts) > 256:
            del self.token_starts[:128]
        self.stream_buffer += text
        # Send as far as the last word or mark and hold the rest, so a word
        # is never cut in half across two messages.
        cut = max(self.stream_buffer.rfind(splitter) for splitter in ElevenLabsNode.SPLITTERS)
        if cut >= 0:
            self.open_stream.queue.put(self.stream_buffer[:cut + 1])
            self.stream_buffer = self.stream_buffer[cut + 1:]
            self.stream_sent += cut + 1

    def _ensure_open_stream(self):
        """A live stream to put text into, opening one if there is none.

        A stream nobody reads any more -- its session gave up waiting for
        text -- counts as none: text put into it would never be spoken.
        """
        if self.open_stream is not None and not self.open_stream.dead:
            return True
        # Only take the text once it has somewhere to go: a phrase that
        # never reached the queue would collect words nobody speaks.
        held = self.stream_buffer if self.open_stream is not None else ''
        opening = TextStream()
        if not self.enqueue(opening):
            return False
        self.open_stream = opening
        self.stream_buffer = held
        self.token_starts = []
        self.stream_sent = 0
        return True

    def end_stream_text(self):
        """That is the whole phrase: say the rest of it and close."""
        if self.open_stream is None:
            return
        if self.open_stream.dead:
            if len(self.stream_buffer) == 0:
                self.open_stream = None
                return
            if not self._ensure_open_stream():
                return
        if len(self.stream_buffer) > 0:
            self.open_stream.queue.put(self.stream_buffer)
            self.stream_buffer = ''
        self.open_stream.queue.put(STREAM_END)
        self.open_stream = None
        self.token_starts = []

    def speaking(self):
        """True while queued speech is still sounding after the API is done."""
        return self.unit.backlog > 0 or len(self._overflow) > 0

    def hard_stop_streaming(self):
        # Kept so saved patches keep their links: 'stop' already cuts the
        # voice at once and empties the line, so there is nothing harder.
        self.stop_streaming()

    def stop_streaming(self):
        with self._line_lock:
            self.force_stop = True
            self.clear_audio()
            self.drop_waiting()
            self.open_stream = None
            self.stream_buffer = ''
            self.token_starts = []

    # -- service thread ---------------------------------------------------

    def service_queue(self):
        if self.active or self.phrase_queue.empty():
            return
        if self.client is None or self.voice_id is None:
            return
        with self._line_lock:
            # Speech is made much faster than it plays. In 'latest' the next
            # phrase is not asked for until this one has been heard, since
            # whatever is already in the ring can no longer be replaced.
            if self.busy_option() == 'latest' and self.speaking():
                return
            try:
                item = self.phrase_queue.get_nowait()
            except Empty:
                return
            # The one place a stop is forgotten: it was for an earlier phrase.
            self.force_stop = False
            self.active = True
        if self.phrase_queue.qsize() == 0:
            self.backlog = False
            self._pending_sends.append((self.backlog_out, False))
        if isinstance(item, TextStream):
            # A phrase still being typed is waited on, and this thread serves
            # every eleven_labs node in the patch, so it gets a thread of its
            # own. That thread is what clears 'active' when it is done.
            threading.Thread(target=self.speak_stream, args=(item,), daemon=True).start()
            return
        try:
            self.speak_phrase(item)
        finally:
            self.finish_phrase()

    def finish_phrase(self):
        """Ready for the next one, with nothing left of this one if it was stopped."""
        with self._line_lock:
            if self.force_stop:
                self.clear_audio()
            self.active = False
        ElevenLabsNode._work_event.set()

    def model_for_request(self):
        return self.model_dict.get(self.model_choice(), 'eleven_turbo_v2_5')

    def latency_for_request(self, model):
        latency = int(self.latency())
        if latency > 0 and model.startswith('eleven_v3'):
            # The v3 models refuse the request outright if this is present,
            # at any value -- and 0 is the default anyway, so it is only ever
            # sent when it says something.
            print("ElevenLabs: 'latency' ignored -- " + model + ' does not take optimize_streaming_latency')
            return 0
        return latency

    def speak_phrase(self, text):
        """A phrase that is already written, asked for in one request."""
        model = self.model_for_request()
        extra = {}
        latency = self.latency_for_request(model)
        if latency > 0:
            extra['optimize_streaming_latency'] = latency

        try:
            self.audio_stream = self.client.text_to_speech.stream(
                voice_id=self.voice_id,
                text=text,
                model_id=model,
                voice_settings=self._voice_settings(with_speed=True),
                output_format='pcm_%d' % ElevenLabsNode.RATE,
                **extra,
            )
        except Exception as e:
            print('ElevenLabs API error:', self._api_error_text(e))
            return

        try:
            self.stream(self.audio_stream)
        except Exception as e:
            print('ElevenLabs stream error:', self._api_error_text(e))

    # -- a phrase while it is being written -------------------------------

    def speak_stream(self, stream):
        """Its own thread, for the length of one streamed phrase."""
        try:
            model = self.model_for_request()
            if model.startswith('eleven_v3'):
                # There is no socket to type into for these, so the only
                # thing to do is wait for the phrase and send it whole.
                print('ElevenLabs: ' + model + ' cannot be given text as it is written -- '
                      'the phrase will be spoken once it ends')
                text = self.collect_stream(stream)
                if len(text) > 0 and not self.force_stop:
                    self.speak_phrase(text)
                return
            # The service closes a socket that has had no text for 20 s,
            # whether or not the phrase has ended. Text that comes after that
            # must not go into a queue nobody reads, so the session waits for
            # it here and opens a new socket to say it.
            while not self.stream_socket(stream, model) and not stream.ended:
                piece = self.wait_for_piece(stream, ElevenLabsNode.STREAM_PATIENCE)
                if piece is None or piece is STREAM_END:
                    break
                stream.carry = piece
        except Exception as e:
            print('ElevenLabs stream error:', self._api_error_text(e))
        finally:
            # From here on new text needs a new stream.
            stream.dead = True
            self.finish_phrase()

    def wait_for_piece(self, stream, patience):
        """The next piece of a stream, or None if a stop or the patience runs out."""
        last = time.time()
        while not self.force_stop and time.time() - last < patience:
            try:
                return stream.queue.get(timeout=0.1)
            except Empty:
                continue
        return None

    def collect_stream(self, stream, patience=60.0):
        """Wait out a phrase that cannot be typed into, so it can be sent whole.

        A minute of nothing written counts as the end of it: without that, a
        response whose 'end of response' never arrives would leave the node
        saying it was speaking and refusing every phrase after it.
        """
        text = ''
        last = time.time()
        while not self.force_stop and time.time() - last < patience:
            try:
                piece = stream.queue.get(timeout=0.1)
            except Empty:
                continue
            last = time.time()
            if piece is STREAM_END:
                break
            text += piece
        return text

    def stream_socket(self, stream, model):
        """Text up as it is written, audio down as it is made, one socket.

        Sending and receiving take turns on this one thread rather than
        running as a pair: audio that is ready is read every hundredth of a
        second whether or not more text has arrived, so a model that stops
        to think does not leave finished speech sitting in the socket.

        True if it was stopped, False if the socket closed on its own -- at
        the end of the phrase, or early.
        """
        url = ElevenLabsNode.STREAM_URL % self.voice_id
        url += '?model_id=%s&output_format=pcm_%d' % (model, ElevenLabsNode.RATE)
        latency = self.latency_for_request(model)
        if latency > 0:
            url += '&optimize_streaming_latency=%d' % latency
        self._pending = b''
        chunk = max(50, any_to_int(self.stream_chunk()))
        with connect(url, additional_headers={'xi-api-key': api_key}) as socket:
            socket.send(json.dumps(dict(
                text=' ',
                voice_settings=self._voice_settings_dict(with_speed=True),
                generation_config=dict(chunk_length_schedule=[chunk]),
            )))
            ended = False
            # The service holds text until it has 'characters before speaking'
            # of it, so a short reply would wait for 'end of response'. A
            # flush makes it speak what it holds: at the end of each sentence
            # (in send_stream_text), and here once the text has paused.
            self._unflushed = False
            self._last_text_time = time.time()
            while not self.force_stop:
                if not ended:
                    ended = self.send_stream_text(socket, stream)
                    if (not ended and self._unflushed
                            and time.time() - self._last_text_time > ElevenLabsNode.IDLE_FLUSH):
                        socket.send(json.dumps(dict(text=' ', flush=True)))
                        self._unflushed = False
                try:
                    # Nothing more to send once the end has gone up, so the
                    # wait can be a long one; force_stop is still answered.
                    message = socket.recv(timeout=0.25 if ended else ElevenLabsNode.POLL)
                except TimeoutError:
                    continue
                except websockets.exceptions.ConnectionClosed as closed:
                    # 1008 is the service's 20 s idle timeout, which the
                    # caller answers by reconnecting when more text comes.
                    if closed.code not in (1000, 1005, 1008):
                        print('ElevenLabs stream closed:', closed.reason or closed.code)
                    break
                if not self.receive_stream_audio(message):
                    break
        return self.force_stop

    def send_stream_text(self, socket, stream):
        """Everything written since the last look. True once that is all."""
        while True:
            if stream.carry is not None:
                piece, stream.carry = stream.carry, None
            else:
                try:
                    piece = stream.queue.get_nowait()
                except Empty:
                    return False
            if piece is STREAM_END:
                stream.ended = True
                socket.send(json.dumps(dict(text='')))
                return True
            message = dict(text=piece, try_trigger_generation=True)
            if piece.rstrip(ElevenLabsNode.CLOSERS)[-1:] in ElevenLabsNode.SENTENCE_ENDS:
                message['flush'] = True
                self._unflushed = False
            else:
                self._unflushed = True
            self._last_text_time = time.time()
            socket.send(json.dumps(message))

    def receive_stream_audio(self, message):
        """False when the phrase is finished, or the service objected."""
        data = json.loads(message)
        if data.get('audio'):
            self.consume(base64.b64decode(data['audio']))
        elif data.get('error') or data.get('message'):
            # The idle timeout is expected and answered by reconnecting.
            if data.get('error') != 'input_timeout_exceeded':
                print('ElevenLabs stream error:', data.get('message') or data.get('error'))
            return False
        return not data.get('isFinal')

    @staticmethod
    def _api_error_text(error):
        """The service's own sentence, when there is one, rather than the
        SDK's dump of every response header around it."""
        body = getattr(error, 'body', None)
        if isinstance(body, dict):
            detail = body.get('detail', body)
            if isinstance(detail, dict) and detail.get('message'):
                return str(detail['message'])
            return str(detail)
        return str(error)

    def consume(self, chunk):
        """PCM bytes as they arrive: into the ring."""
        data = self._pending + chunk
        usable = len(data) - (len(data) % 2)      # whole 16-bit samples only
        self._pending = data[usable:]
        if usable == 0:
            return
        samples = np.frombuffer(data[:usable], dtype='<i2').astype(np.float32) / 32768.0
        with self._overflow_lock:
            if self.force_stop:
                return          # the rest of a phrase that has been cut off
            self._overflow.append(samples)
            self._feed_ring()

    def _feed_ring(self):
        """Move waiting speech into the ring, as much as it has room for.
        Call with the overflow lock held."""
        unit = self.unit
        while self._overflow:
            room = unit.capacity - int(unit.backlog)
            if room <= 0:
                return
            block = self._overflow[0]
            if len(block) <= room:
                unit.push(block)
                self._overflow.popleft()
            else:
                unit.push(block[:room])
                self._overflow[0] = block[room:]
                return

    def clear_audio(self):
        """Drop everything not yet played: the ring and what waits for it."""
        with self._overflow_lock:
            self._overflow.clear()
            self.unit.cut()

    def stream(self, audio_stream: Iterator[bytes]):
        self._pending = b''
        for chunk in audio_stream:
            if self.force_stop:
                break
            if not chunk:
                continue
            self.consume(chunk)

    # -- main thread ------------------------------------------------------

    def synth_frame_task(self):
        if self._overflow:
            with self._overflow_lock:
                self._feed_ring()
        while self._pending_sends:
            outlet, value = self._pending_sends.popleft()
            outlet.send(value)
        # 'speaking' covers the audible tail: the API can finish sending
        # while the engine still has the end of the phrase to play.
        if self.unit.underruns != self._underruns_seen:
            # Running dry at the end of a phrase is normal; while the service
            # is still sending it is a gap in the voice.
            self._underruns_seen = self.unit.underruns
            if self.active and not self.force_stop:
                print('ElevenLabs: speech ran out mid-phrase (audio arriving too slowly)')
        # A phrase accepted but not begun counts too, so 'speaking' does not dip
        # between two phrases. Under the lock, which is held as one is taken up.
        with self._line_lock:
            waiting = (self.client is not None and self.voice_id is not None
                       and not self.phrase_queue.empty())
            speaking = self.active or waiting or self.speaking()
        if speaking != self.previously_active:
            self.active_output.send(speaking)
            self.previously_active = speaking
        sounding = bool(self.unit.enabled and self.unit.playing)
        if sounding != self.previously_sounding:
            self.sounding_out.send(sounding)
            self.previously_sounding = sounding
