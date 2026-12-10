import subprocess
import ctypes
import platform

from dpg_system.node import Node
from dpg_system.conversion_utils import *


def register_monitor_nodes():
    Node.app.register_node('display_info', DisplayInfoNode.factory)
    Node.app.register_node('menu_bar', MenuBarNode.factory)


class DisplayData:
    def __init__(self):
        self.id = -1
        self.connection = ''
        self.offsets = [0, 0]
        self.resolution = [-1, -1]
        self.primary = False


_PLATFORM = platform.system()
_Quartz = None
if _PLATFORM == 'Darwin':
    try:
        import Quartz.CoreGraphics as _Quartz
    except Exception:
        # pyobjc's Quartz is optional: _CoreGraphics below reads the same
        # three functions straight from the framework through ctypes.
        _Quartz = None


class _CoreGraphics:
    """CGGetActiveDisplayList / CGMainDisplayID / CGDisplayBounds by ctypes,
    for when pyobjc's Quartz is not installed."""
    lib = None

    class CGRect(ctypes.Structure):
        _fields_ = [('x', ctypes.c_double), ('y', ctypes.c_double),
                    ('width', ctypes.c_double), ('height', ctypes.c_double)]

    @classmethod
    def load(cls):
        if cls.lib is None:
            lib = ctypes.CDLL('/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics')
            lib.CGGetActiveDisplayList.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32),
                                                   ctypes.POINTER(ctypes.c_uint32)]
            lib.CGGetActiveDisplayList.restype = ctypes.c_int32
            lib.CGMainDisplayID.argtypes = []
            lib.CGMainDisplayID.restype = ctypes.c_uint32
            lib.CGDisplayBounds.argtypes = [ctypes.c_uint32]
            lib.CGDisplayBounds.restype = cls.CGRect
            cls.lib = lib
        return cls.lib

    @classmethod
    def displays(cls):
        lib = cls.load()
        ids = (ctypes.c_uint32 * 16)()
        count = ctypes.c_uint32(0)
        err = lib.CGGetActiveDisplayList(16, ids, ctypes.byref(count))
        if err != 0:
            print('display_info: CGGetActiveDisplayList error', err)
            return []
        main_id = lib.CGMainDisplayID()
        displays = []
        for display_id in list(ids)[:count.value]:
            bounds = lib.CGDisplayBounds(display_id)
            d = DisplayData()
            d.id = int(display_id)
            d.offsets = [int(bounds.x), int(bounds.y)]
            d.resolution = [int(bounds.width), int(bounds.height)]
            d.primary = (display_id == main_id)
            displays.append(d)
        return displays


def _parse_xrandr_monitor_line(line):
    parts = [p for p in line.split(' ') if p != '']
    if len(parts) < 3:
        return None
    d = DisplayData()
    try:
        d.id = int(parts[0].split(':')[0])
    except ValueError:
        d.id = -1

    connection = parts[1]
    if '+' in connection:
        connection = connection.split('+')[-1]
    if '*' in connection:
        d.primary = True
        connection = connection.split('*')[-1]
    d.connection = connection

    # parts[2] looks like "1920/509x1080/286+0+0" (or without the "/N" physical
    # size sections). Splitting on '+' yields [res, x_offset, y_offset].
    geom_sections = parts[2].split('+')
    if len(geom_sections) >= 3:
        d.offsets = [any_to_int(geom_sections[1]), any_to_int(geom_sections[2])]
    res_split = geom_sections[0].split('x')
    if len(res_split) >= 2:
        d.resolution = [
            any_to_int(res_split[0].split('/')[0]),
            any_to_int(res_split[1].split('/')[0]),
        ]
    return d


def _get_displays_linux():
    try:
        result = subprocess.run(
            ['xrandr', '--listactivemonitors'],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
    except FileNotFoundError:
        print('display_info: xrandr not found on PATH')
        return []
    except Exception as e:
        print('display_info: xrandr invocation failed:', e)
        return []

    if result.returncode != 0:
        print('display_info: xrandr exited with status', result.returncode)
        return []

    displays = []
    # First line is "Monitors: N"; subsequent lines describe each monitor.
    for line in result.stdout.split('\n')[1:]:
        if not line.strip():
            continue
        try:
            d = _parse_xrandr_monitor_line(line)
        except Exception as e:
            print('display_info: failed to parse xrandr line', repr(line), ':', e)
            continue
        if d is not None:
            displays.append(d)
    return displays


def _get_displays_darwin():
    if _Quartz is None:
        try:
            return _CoreGraphics.displays()
        except Exception as e:
            print('display_info: CoreGraphics enumeration failed:', e)
            return []
    try:
        err, ids, count = _Quartz.CGGetActiveDisplayList(16, None, None)
        if err != 0:
            print('display_info: CGGetActiveDisplayList error', err)
            return []
        main_id = _Quartz.CGMainDisplayID()
        displays = []
        for display_id in list(ids)[:count]:
            d = DisplayData()
            try:
                d.id = int(display_id)
                bounds = _Quartz.CGDisplayBounds(display_id)
                d.offsets = [int(bounds.origin.x), int(bounds.origin.y)]
                d.resolution = [int(bounds.size.width), int(bounds.size.height)]
                d.primary = (display_id == main_id)
            except Exception as e:
                print('display_info: failed to read display', display_id, ':', e)
                continue
            displays.append(d)
        return displays
    except Exception as e:
        print('display_info: Quartz enumeration failed:', e)
        return []


def get_displays():
    if _PLATFORM == 'Linux':
        return _get_displays_linux()
    if _PLATFORM == 'Darwin':
        return _get_displays_darwin()
    return []


class DisplayInfoNode(Node):
    @staticmethod
    def factory(name, data, args=None):
        node = DisplayInfoNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)

        self.input = self.add_input('in', widget_type='input_int', default_value=0, min=0, triggers_execution=True)
        self.width_property = self.add_property('width', widget_type='drag_int', default_value=0)
        self.height_property = self.add_property('height', widget_type='drag_int', default_value=0)
        self.x_offset_property = self.add_property('x offset', widget_type='drag_int', default_value=0)
        self.y_offset_property = self.add_property('y offset', widget_type='drag_int', default_value=0)
        self.connection_property = self.add_property('connection', widget_type='text_input', default_value='')
        self.primary_property = self.add_property('primary display', widget_type='checkbox', default_value=False)

        self.output = self.add_output('data out')

    def _set_empty(self):
        self.primary_property.set(False)
        self.connection_property.set('')
        self.width_property.set(0)
        self.height_property.set(0)
        self.x_offset_property.set(0)
        self.y_offset_property.set(0)

    def execute(self):
        try:
            which = any_to_int(self.input())
        except Exception:
            which = 0

        try:
            displays = get_displays()
        except Exception as e:
            print('display_info: get_displays failed:', e)
            displays = []

        if 0 <= which < len(displays):
            d = displays[which]
            self.primary_property.set(d.primary)
            self.connection_property.set(d.connection)
            self.width_property.set(d.resolution[0])
            self.height_property.set(d.resolution[1])
            self.x_offset_property.set(d.offsets[0])
            self.y_offset_property.set(d.offsets[1])
            out_data = [d.resolution[0], d.resolution[1], d.offsets[0], d.offsets[1], d.connection, d.primary]
        else:
            self._set_empty()
            out_data = [0, 0, 0, 0, '', False]
        self.output.send(out_data)

    def custom_create(self, from_file):
        self.execute()


# ---------------------------------------------------------------------------
# menu_bar: show, auto-hide or hide the macOS menu bar (and the Dock)
# ---------------------------------------------------------------------------

# NSApplicationPresentationOptions
_AUTO_HIDE_DOCK = 1 << 0
_HIDE_DOCK = 1 << 1
_AUTO_HIDE_MENU_BAR = 1 << 2
_HIDE_MENU_BAR = 1 << 3

_BAR_STATES = ['visible', 'auto_hide', 'hidden']
_BAR_ALIASES = {'1': 'visible', '1.0': 'visible', 'true': 'visible', 'on': 'visible', 'show': 'visible',
                '0': 'hidden', '0.0': 'hidden', 'false': 'hidden', 'off': 'hidden', 'hide': 'hidden',
                'auto': 'auto_hide', 'auto hide': 'auto_hide', 'autohide': 'auto_hide'}


def _bar_state(value, fallback='visible'):
    """A combo value, number, bool or word -> one of _BAR_STATES."""
    if isinstance(value, (list, tuple)):
        value = ' '.join(str(v) for v in value)
    word = str(value).strip().lower()
    word = _BAR_ALIASES.get(word, word)
    return word if word in _BAR_STATES else fallback


class _Presentation:
    """[NSApp setPresentationOptions:] through the Objective-C runtime by
    ctypes, as mac_gestures does - no pyobjc needed. Must run on the main
    thread. AppKit raises (and the process aborts) on an illegal combination,
    so callers only pass what _legal_options builds."""
    objc = None
    app = None

    @classmethod
    def load(cls):
        if cls.app is not None:
            return True
        if _PLATFORM != 'Darwin':
            return False
        try:
            ctypes.CDLL('/System/Library/Frameworks/AppKit.framework/AppKit')
            objc = ctypes.CDLL('/usr/lib/libobjc.A.dylib')
            objc.objc_getClass.restype = ctypes.c_void_p
            objc.objc_getClass.argtypes = [ctypes.c_char_p]
            objc.sel_registerName.restype = ctypes.c_void_p
            objc.sel_registerName.argtypes = [ctypes.c_char_p]
            cls.objc = objc
            ns_application = objc.objc_getClass(b'NSApplication')
            send = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
                ('objc_msgSend', objc))
            cls.app = send(ns_application, objc.sel_registerName(b'sharedApplication'))
        except Exception as e:
            print('menu_bar: could not reach NSApplication:', e)
            cls.app = None
        return cls.app is not None

    @classmethod
    def set(cls, options):
        if not cls.load():
            return False
        send = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong)(
            ('objc_msgSend', cls.objc))
        send(cls.app, cls.objc.sel_registerName(b'setPresentationOptions:'), options)
        return True

    @classmethod
    def get(cls):
        if not cls.load():
            return 0
        send = ctypes.CFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p)(
            ('objc_msgSend', cls.objc))
        return int(send(cls.app, cls.objc.sel_registerName(b'currentSystemPresentationOptions')))


def _legal_options(menu_state, dock_state):
    """AppKit's rules: a hidden menu bar needs a hidden Dock, and an
    auto-hiding menu bar needs the Dock auto-hidden or hidden. The Dock is
    raised to the least it must be; returns (options, dock_state used)."""
    if menu_state == 'hidden':
        dock_state = 'hidden'
    elif menu_state == 'auto_hide' and dock_state == 'visible':
        dock_state = 'auto_hide'
    options = 0
    if menu_state == 'hidden':
        options |= _HIDE_MENU_BAR
    elif menu_state == 'auto_hide':
        options |= _AUTO_HIDE_MENU_BAR
    if dock_state == 'hidden':
        options |= _HIDE_DOCK
    elif dock_state == 'auto_hide':
        options |= _AUTO_HIDE_DOCK
    return options, dock_state


class MenuBarNode(Node):
    """Shows, auto-hides or hides the system menu bar while dpg_system is the
    frontmost app (macOS keeps the menu bar of whichever app is in front).
    Send 1 / 0 (or show / hide / auto_hide) to the menu bar inlet.
    The Dock follows as AppKit demands: hiding the menu bar hides the Dock,
    auto-hiding it auto-hides the Dock at least. Deleting the node or closing
    the patch brings both back."""
    @staticmethod
    def factory(name, data, args=None):
        node = MenuBarNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)
        initial = _bar_state(args) if args else 'visible'
        self.menu_input = self.add_input('menu bar', widget_type='combo', default_value=initial,
                                         callback=self._changed)
        self.menu_input.widget.combo_items = _BAR_STATES
        self.dock_input = self.add_input('dock', widget_type='combo', default_value='visible',
                                         callback=self._changed)
        self.dock_input.widget.combo_items = _BAR_STATES
        self.state_output = self.add_output('state out')
        if _PLATFORM != 'Darwin':
            print('menu_bar: only macOS has a presentation-options menu bar; this node does nothing here')

    def custom_create(self, from_file):
        self._changed()

    def _changed(self, *args):
        # Called from widget callbacks, message input and patch restore,
        # some of which are off the main thread: AppKit must be called on it.
        Node.app.queue_main_thread_call(self._apply)

    def _apply(self):
        # Numbers and words (1 / 0, show / hide, ...) arrive in the combo as
        # typed; put the state they stand for back in it.
        menu_state = _bar_state(self.menu_input())
        dock_state = _bar_state(self.dock_input())
        if menu_state != self.menu_input():
            self.menu_input.set(menu_state)
        options, legal_dock = _legal_options(menu_state, dock_state)
        if legal_dock != dock_state:
            self.dock_input.set(legal_dock)
        if _Presentation.set(options):
            self.state_output.send([menu_state, legal_dock])

    def custom_cleanup(self):
        if _PLATFORM == 'Darwin' and _Presentation.app is not None:
            Node.app.queue_main_thread_call(_Presentation.set, 0)
