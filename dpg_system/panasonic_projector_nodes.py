"""
dpg_system node for Panasonic projector corner correction (geometry), built
from Panasonic's control-command list for the PT-VMZ60 / VMW60 / VMZ50 /
VMW50 / BMX50 / VMZ40 (Rev. 3, 2019-06).

    panasonic_corner <host> [password]

PJLink has no geometry commands, so this node speaks Panasonic's own protocol
on TCP port 1024 (the same one Panasonic's own control software uses):

    projector -> 'NTCONTROL 0\\r'              (no password set)
                 'NTCONTROL 1 <random>\\r'     (password set)
    us        -> [md5(user:password:random)] '00' <command> '\\r'
    projector -> '00' <reply> '\\r'   (or 'ERR1'..'ERR5' / 'ERRA' / 'ER401')

then the projector closes the connection, so every command uses a fresh one.

Corner correction is eight values, VXX:GMFIn=+00000 (set) / QVX:GMFIn (query):

    code   range (VMZ, WUXGA)   widget
    GMFI1  0 .. +300            upper left  V
    GMFI2  0 .. +300            upper right V
    GMFI3  -300 .. 0            lower left  V
    GMFI4  -300 .. 0            lower right V
    GMFI6  0 .. +480            upper left  H
    GMFI7  -480 .. 0            upper right H
    GMFI8  0 .. +480            lower left  H
    GMFI9  -480 .. 0            lower right H

Each corner is one row: its inlet carries the H widget, and the V widget sits
beside it (an option drawn inline, so it has no pin of its own). A pair 'h v'
into a corner's inlet sets both; a single number sets H. Each value can only
move its corner inward, so the widgets are 'inward amounts' (0 .. max) and the
node supplies the sign. The corner for each code
was checked on a ceiling-mounted PT-VMZ (2026-12-10); corners are as seen on
the screen with the projector's PROJECTION METHOD set to match its mounting.
VMW (WXGA) models range 320/200, BMX (XGA) 256/192: set the 'model' option.

Corner values only show on the image while the projector's GEOMETRY mode is
CORNER CORRECTION; the command list gives no command for the mode itself.

Messages to the 'in' inlet:
    read / bang         query all eight values and the power state
    send                push all eight inlet values to the projector
    reset               set all eight to 0
    cmd <command>       any raw command (e.g. cmd QPW, cmd VXX:KSHI1=+00010);
                        the reply goes out the 'reply' outlet
    host <host>         retarget the node

Presets: link a presets node's outlet to any inlet. Shift-click a preset
button to store the eight corners, click to recall them (changed corners are
sent to the projector). Host, password and the other options are not stored.
"""

import hashlib
import queue
import re
import socket
import threading

import numpy as np

import dearpygui.dearpygui as dpg

from dpg_system.node import Node
from dpg_system.conversion_utils import *


def register_panasonic_projector_nodes():
    Node.app.register_node('panasonic_corner', PanasonicCornerNode.factory)


PORT = 1024

# Rows of the node: one inlet per corner, its H widget on the inlet and its V
# widget beside it on the same line, (corner, H code, V code).
CORNER_ROWS = [
    ('upper left', 'GMFI6', 'GMFI1'),
    ('upper right', 'GMFI7', 'GMFI2'),
    ('lower left', 'GMFI8', 'GMFI3'),
    ('lower right', 'GMFI9', 'GMFI4'),
]

# (label, command code, sign of 'inward', is vertical), in the order of the
# 'corners' outlet: the four H values, then the four V values.
CORNERS = [
    ('upper left H', 'GMFI6', +1, False),
    ('upper right H', 'GMFI7', -1, False),
    ('lower left H', 'GMFI8', +1, False),
    ('lower right H', 'GMFI9', -1, False),
    ('upper left V', 'GMFI1', +1, True),
    ('upper right V', 'GMFI2', +1, True),
    ('lower left V', 'GMFI3', -1, True),
    ('lower right V', 'GMFI4', -1, True),
]

# model family -> (horizontal max, vertical max)
CORNER_WIDTH = 60

MODEL_RANGES = {
    'VMZ (WUXGA)': (480, 300),
    'VMW (WXGA)': (320, 200),
    'BMX (XGA)': (256, 192),
}

VALUE_REPLY = re.compile(r'^(GMFI\d)=([+-]\d+)$')


class PanasonicError(Exception):
    pass


ERROR_TEXT = {
    'ERR1': 'undefined command',
    'ERR2': 'value out of range',
    'ERR3': 'busy',
    'ERR4': 'timeout',
    'ERR5': 'wrong data length',
    'ERRA': 'password wrong',
    'ER401': 'cannot execute now',
}


def read_line(sock):
    """One reply line: the projector ends lines with '\\r' alone."""
    data = bytearray()
    while True:
        chunk = sock.recv(1)
        if not chunk or chunk in (b'\r', b'\n'):
            if chunk == b'\n' and not data:
                continue
            return data.decode('ascii', 'replace').strip()
        data += chunk


def panasonic_command(host, command, password='', user='dispadmin', timeout=3.0, digest='md5'):
    """Send one command, return the reply text without the '00' prefix.
    Raises PanasonicError for projector errors, OSError for network ones."""
    with socket.create_connection((host, PORT), timeout=timeout) as sock:
        sock.settimeout(timeout)
        greeting = read_line(sock)
        parts = greeting.split()
        if len(parts) < 2 or parts[0] != 'NTCONTROL':
            raise PanasonicError(f'unexpected greeting: {greeting!r}')
        prefix = ''
        if parts[1] == '1':
            if len(parts) < 3:
                raise PanasonicError('protected, but no random number in greeting')
            if not password:
                raise PanasonicError('projector needs a password')
            prefix = hashlib.new(digest, f'{user}:{password}:{parts[2]}'.encode()).hexdigest()
        sock.sendall(f'{prefix}00{command}\r'.encode('ascii'))
        reply = read_line(sock)
    if reply.startswith('ER'):
        raise PanasonicError(ERROR_TEXT.get(reply, reply))
    if reply.startswith('00'):
        reply = reply[2:]
    return reply


def format_value(value):
    return f'{"-" if value < 0 else "+"}{abs(int(value)):05d}'


class PanasonicCornerNode(Node):
    # A presets node linked to any inlet stores and recalls the eight corners;
    # recalling sends the changed ones to the projector.
    preset_widgets = True

    @staticmethod
    def factory(name, data, args=None):
        return PanasonicCornerNode(name, data, args)

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)

        default_host = ''
        default_password = ''
        if args is not None and len(args) > 0:
            default_host = any_to_string(args[0])
        if args is not None and len(args) > 1:
            default_password = any_to_string(args[1])

        # Plain attributes the worker reads; widget callbacks keep them current.
        self.host = default_host.strip()
        self.password = default_password
        self.user = 'dispadmin'
        # Login hash: older firmware uses MD5; try SHA-256 if MD5 is refused,
        # and keep whichever the projector accepted.
        self.digest = 'md5'
        self.h_max, self.v_max = MODEL_RANGES['VMZ (WUXGA)']

        self.commands = queue.Queue()
        self.events = queue.Queue()
        self.running = False
        self.worker = None
        self.shown_status = None
        # Latest wanted value per code; the worker sends only what changed,
        # so a fast drag never builds a backlog of commands.
        self.pending = {}
        self.pending_lock = threading.Lock()

        # code -> the widget holding it: an inlet for H, an inline option for V.
        self.corner_inputs = {}
        self.corner_ports = []
        for name, h_code, v_code in CORNER_ROWS:
            port = self.add_input(
                name, widget_type='drag_int', default_value=0, min=0,
                max=self.h_max, widget_width=CORNER_WIDTH,
                callback=lambda n=name: self.corner_received(n))
            # Patches saved when H and V were separate inlets kept their cords
            # on '<corner> H'; those reconnect here.
            port.name_archive.append(name + ' H')
            self.corner_inputs[h_code] = port
            self.corner_ports.append(port)
        self.message_input = self.add_input('in', triggers_execution=True)

        self.status_label = self.add_status('')

        self.corners_output = self.add_output('corners')
        self.reply_output = self.add_output('reply')

        self.host_option = self.add_option('host', widget_type='text_input',
                                           default_value=default_host, callback=self.host_changed)
        self.password_option = self.add_option('password', widget_type='text_input',
                                               default_value=default_password,
                                               callback=self.password_changed)
        self.user_option = self.add_option('user', widget_type='text_input',
                                           default_value='dispadmin', callback=self.user_changed)
        self.model_option = self.add_option('model', widget_type='combo',
                                            default_value='VMZ (WUXGA)', callback=self.model_changed)
        self.model_option.widget.combo_items = list(MODEL_RANGES.keys())
        self.print_debug_option = self.add_option('print debug', widget_type='checkbox',
                                                  default_value=False)

        # The V of each corner, drawn on its inlet's row. The names move to
        # the left of the row; '##' keeps dpg from drawing them again.
        for (name, h_code, v_code), port in zip(CORNER_ROWS, self.corner_ports):
            option = self.add_option(name + ' V', widget_type='drag_int',
                                     default_value=0, min=0, max=self.v_max,
                                     width=CORNER_WIDTH,
                                     callback=lambda c=v_code: self.corner_changed(c))
            self.corner_inputs[v_code] = option
            if port.widget is not None and option.widget is not None:
                port.widget.prefix_label = name
                port.widget._label = '##' + name
                option.widget._label = '##' + name + ' V'
                port.widget.set_tooltip(name + ': horizontal, how far the corner is pulled in')
                option.widget.set_tooltip(name + ': vertical, how far the corner is pulled in')
                option.inline_with = port.widget
        if self.corner_ports[0].widget is not None:
            self.corner_ports[0].widget.header_labels = ('H', 'V')
        self.rows_aligned = False

    # -- lifecycle ------------------------------------------------------

    def custom_create(self, from_file):
        self.set_status('no host' if not self.host else 'reading...')
        self.running = True
        self.worker = threading.Thread(target=self.worker_loop, daemon=True)
        self.worker.start()
        self.add_frame_task()
        self.commands.put(('read',))

    def cleanup(self):
        self.running = False
        self.commands.put(('quit',))
        super().cleanup()

    # -- options --------------------------------------------------------

    def host_changed(self):
        self.host = any_to_string(self.host_option()).strip()
        self.commands.put(('read',))

    def password_changed(self):
        self.password = any_to_string(self.password_option())

    def user_changed(self):
        self.user = any_to_string(self.user_option()).strip() or 'dispadmin'

    def model_changed(self):
        model = any_to_string(self.model_option())
        if model not in MODEL_RANGES:
            return
        self.h_max, self.v_max = MODEL_RANGES[model]
        for name, code, sign, vertical in CORNERS:
            top = self.v_max if vertical else self.h_max
            self.corner_inputs[code].widget.set_limits(0, top)

    # -- control --------------------------------------------------------

    def limit(self, code):
        for name, c, sign, vertical in CORNERS:
            if c == code:
                return sign, (self.v_max if vertical else self.h_max)
        raise KeyError(code)

    def corner_received(self, name):
        """A corner's inlet: a pair 'h v' sets both, one number sets H."""
        for corner, h_code, v_code in CORNER_ROWS:
            if corner == name:
                break
        else:
            return
        data = self.corner_inputs[h_code]()
        if isinstance(data, np.ndarray):
            data = data.tolist()
        if isinstance(data, (list, tuple)):
            if len(data) == 0:
                return
            if len(data) >= 2:
                v = any_to_int(data[1])
                self.corner_inputs[v_code].set(v, propagate=False)
                self.corner_changed(v_code)
            h = any_to_int(data[0])
            self.corner_inputs[h_code].set(h, propagate=False)
        self.corner_changed(h_code)

    def corner_changed(self, code):
        # Opening a patch must not move a projector's image; the node reads
        # the projector's own values at create instead ('send' pushes them).
        if self.in_loading_process:
            return
        self.queue_corner(code, any_to_int(self.corner_inputs[code]()))

    def queue_corner(self, code, inward):
        sign, top = self.limit(code)
        inward = max(0, min(top, int(inward)))
        with self.pending_lock:
            self.pending[code] = sign * inward
        self.commands.put(('flush',))

    def execute(self):
        data = self.message_input()
        if data is None:
            return
        if not isinstance(data, (list, tuple)):
            data = [data]
        data = list(data)
        if not data:
            return
        head = any_to_string(data[0]).strip().lower()
        rest = data[1:]
        if head in ('read', 'bang', 'refresh'):
            self.commands.put(('read',))
        elif head == 'send':
            for name, code, sign, vertical in CORNERS:
                self.queue_corner(code, any_to_int(self.corner_inputs[code]()))
        elif head == 'reset':
            for name, code, sign, vertical in CORNERS:
                self.corner_inputs[code].set(0, propagate=False)
                self.queue_corner(code, 0)
        elif head == 'cmd' and rest:
            self.commands.put(('cmd', ''.join(any_to_string(t) for t in rest).strip()))
        elif head == 'host' and rest:
            self.host_option.set(any_to_string(rest[0]))
            self.host_changed()
        else:
            self.set_status(f'unknown message: {head}')

    # -- worker thread --------------------------------------------------

    def send(self, command):
        if not self.host:
            raise PanasonicError('no host')
        try:
            reply = panasonic_command(self.host, command, self.password, self.user,
                                      digest=self.digest)
        except PanasonicError as e:
            if str(e) != ERROR_TEXT['ERRA'] or not self.password:
                raise
            other = 'sha256' if self.digest == 'md5' else 'md5'
            reply = panasonic_command(self.host, command, self.password, self.user,
                                      digest=other)
            self.digest = other
            if self.print_debug_option():
                print('panasonic', self.host, 'login hash is', other)
        if self.print_debug_option():
            print('panasonic', self.host, command, '->', reply)
        return reply

    def worker_loop(self):
        while self.running:
            command = self.commands.get()
            kind = command[0]
            if kind == 'quit':
                break
            try:
                if kind == 'flush':
                    while True:
                        with self.pending_lock:
                            if not self.pending:
                                break
                            code, value = self.pending.popitem()
                        self.send(f'VXX:{code}={format_value(value)}')
                    self.events.put(('status', 'sent'))
                elif kind == 'read':
                    if not self.host:
                        continue
                    values = {}
                    for name, code, sign, vertical in CORNERS:
                        match = VALUE_REPLY.match(self.send(f'QVX:{code}'))
                        if match:
                            values[match.group(1)] = int(match.group(2))
                    power = self.send('QPW')
                    self.events.put(('values', values))
                    self.events.put(('status', 'ON' if power == '001' else 'standby'))
                elif kind == 'cmd':
                    self.events.put(('reply', self.send(command[1])))
            except PanasonicError as e:
                self.events.put(('status', str(e)))
            except OSError as e:
                self.events.put(('status', type(e).__name__))

    # -- main thread ----------------------------------------------------

    def set_status(self, text):
        if text != self.shown_status:
            self.shown_status = text
            self.status_label.set(text)

    def align_rows(self):
        """Line the H and V widgets up under their captions.

        The corner names are proportional text, and nothing can be measured
        until a frame has been drawn, so this runs from the frame task until it
        succeeds. Returns True once settled.
        """
        widths = []
        for port in self.corner_ports:
            if port.widget is None:
                return True
            measured = port.widget.measure_prefix()
            if measured is None:
                return False
            widths.append(measured)
        column = max(widths) + 8
        for port in self.corner_ports:
            port.widget.set_prefix_column(column)
        header = self.corner_ports[0].widget
        targets = []
        for item in (header, self.corner_inputs[CORNER_ROWS[0][2]].widget):
            if item is None or not dpg.does_item_exist(item.uuid):
                return False
            try:
                targets.append(dpg.get_item_rect_min(item.uuid)[0])
            except Exception:
                return False
        # Everything reads 0 until the node has really been drawn.
        if any(not target for target in targets):
            return False
        return header.align_header(targets)

    def frame_task(self):
        if not self.rows_aligned:
            self.rows_aligned = self.align_rows()
        while True:
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == 'values':
                inward = []
                for name, code, sign, vertical in CORNERS:
                    if code in payload:
                        amount = abs(payload[code])
                        self.corner_inputs[code].set(amount, propagate=False)
                        inward.append(amount)
                self.corners_output.send(inward)
            elif kind == 'reply':
                self.reply_output.send(payload)
            elif kind == 'status':
                self.set_status(payload)
