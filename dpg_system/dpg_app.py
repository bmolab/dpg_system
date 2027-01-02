# Suppress HuggingFace tokenizers fork warning (triggered by cv2.VideoCapture on macOS)
import os
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

# import dearpygui.dearpygui as dpg
import math
import time
import numpy as np
from importlib import import_module
import dpg_system.dpg_app
from dpg_system import portable_paths
from dpg_system.node import Node, NodeInput, NodeOutput, Variable, PlaceholderNameNode
from dpg_system.node_editor import *
from dpg_system.node import *
from os.path import exists
import json
import os
import platform as platform_
import traceback
import threading
import _thread
import sys
from pathlib import Path

import dpg_system.mac_gestures as mac_gestures
import dpg_system.basic_nodes as basic_nodes
import dpg_system.math_nodes as math_nodes
import dpg_system.signal_nodes as signal_nodes
import dpg_system.interface_nodes as interface_nodes
import dpg_system.quaternion_nodes as quaternion_nodes
import dpg_system.numpy_nodes as numpy_nodes
import dpg_system.matrix_nodes as matrix_nodes
import dpg_system.osc_nodes as osc_nodes
# import dpg_system.sampler_nodes as sampler_nodes


to_import = [
    'basic_nodes',
    'math_nodes',
    'signal_nodes',
    'interface_nodes',
    'plot_nodes',
    'quaternion_nodes',
    'numpy_nodes',
    'scipy_nodes',
    'matrix_nodes',
    'osc_nodes',
    'text_nodes'
]

optional_import = [
    'gl_nodes',
    'ndi_nodes',
    'opencv_nodes',
    'elevenlabs_nodes',
    'movesense_nodes',
    'motion_cap_nodes',
    'spacy_nodes',
    'clip_nodes',
    'torch_nodes',
    'pybullet_nodes',
    'smpl_nodes',
    'smpl_torque_landing_nodes',
    'prompt_nodes',
    'socket_nodes',
    'ultracwt_nodes',
    'midi_nodes',
    'depthanything_nodes',
    'vae_nodes',
    'vive_tracker_nodes',
    'google_translate_nodes',
    'layout_nodes',
    'digico_nodes',
    'monitor_nodes',
    'eos_nodes',
    'orbbec_nodes',
    'point_cloud_nodes',
    'sampler_nodes',
    'synth_nodes',
    'gang_nodes',
    'visca_nodes',
    'pjlink_nodes',
    'moderngl_nodes',
    'vision_describe_nodes',
    'movie_nodes',
    'whisper_nodes',
    'nemotron_nodes',
    'cohere_transcribe_nodes',
    'context_tracker_nodes',
    'context_novelty_nodes',
    'noise_review_node',
    'gemma_4_node',
    'nvx_nodes',
    'erae_nodes',
    'atem_nodes',
    'bonsai_2_node',
    'inkling_2_node',
    'qwen_moe_node',
    'neuronpedia_node',
    'neural_synth_nodes',
    'shelly_nodes',
    'panasonic_projector_nodes',
    'mindrove_nodes',
    'biggan_nodes',
]

imported = []
to_be_imported = []

def import_core(file_name):
    try:
        name = 'dpg_system.' + file_name
        to_be_imported.append(file_name)
        imported.append(file_name)
    except ModuleNotFoundError:
        print('No module named ' + file_name)

def import_test(file_name):
    if file_name in config:
        if config[file_name]:
            import_core(file_name)

with open('dpg_system_config.json', 'r') as f:
    config = json.load(f)

    for basic_import in to_import:
        import_core(basic_import)
    for try_import in optional_import:
        import_test(try_import)
if 'gl_nodes' in to_be_imported:
    opengl_active = True
    import glfw
else:
    opengl_active = False

# Stream successful imports onto a growing line, separated by ' | ' as each
# loads, wrapping to a new indented line past _wrap_at chars. Errors are
# collected and printed once the loop finishes so they don't interleave with
# the wrapping list.
_line_started = False
_line_width = 0
_indent = len('Imported: ')
_wrap_at = 100
_skipped = []
_import_output = []   # (module, text) printed by modules while importing


def _captured_import(module_name, label):
    # Run import_module with stdout/stderr redirected at the file-descriptor
    # level, so prints, warnings, and native-library chatter (which bypass
    # sys.stdout) all land in a temp file instead of breaking the import line.
    # Whatever was captured is queued for the report after the loop, even if
    # the import raises.
    import tempfile
    sys.stdout.flush()
    sys.stderr.flush()
    saved_out, saved_err = os.dup(1), os.dup(2)
    with tempfile.TemporaryFile(mode='w+b') as tmp:
        os.dup2(tmp.fileno(), 1)
        os.dup2(tmp.fileno(), 2)
        try:
            return import_module(module_name)
        finally:
            try:
                sys.stdout.flush()
                sys.stderr.flush()
            except Exception:
                pass
            os.dup2(saved_out, 1)
            os.dup2(saved_err, 2)
            os.close(saved_out)
            os.close(saved_err)
            tmp.seek(0)
            text = tmp.read().decode('utf-8', errors='replace').strip()
            if text:
                _import_output.append((label, text))


def _format_report_entry(module, text, indent='  '):
    # 'module: text', dropping the module name from the text when the module
    # already led its own message with it; extra lines indent under the first.
    lines = text.splitlines() or ['']
    if module is not None:
        first = lines[0]
        for prefix in (module + ':', 'dpg_system.' + module + ':'):
            if first.startswith(prefix):
                first = first[len(prefix):].lstrip()
                break
        lines[0] = f'{module}: {first}'
    return '\n'.join([indent + lines[0]] + [indent + '    ' + l for l in lines[1:]])


for import_name in to_be_imported:
    try:
        globals()[import_name] = _captured_import('dpg_system.' + import_name, import_name)
        if import_name.endswith('_nodes'):
            bare_import_name = import_name[:-len('_nodes')]
        elif import_name.endswith('_node'):
            bare_import_name = import_name[:-len('_node')]
        else:
            bare_import_name = import_name
        if not _line_started:
            sys.stdout.write('Imported: ' + bare_import_name)
            _line_width = _indent + len(bare_import_name)
            _line_started = True
        else:
            sep = ' | '
            if _line_width + len(sep) + len(bare_import_name) > _wrap_at:
                sys.stdout.write('\n' + ' ' * _indent + bare_import_name)
                _line_width = _indent + len(bare_import_name)
            else:
                sys.stdout.write(sep + bare_import_name)
                _line_width += len(sep) + len(bare_import_name)
        sys.stdout.flush()
        imported.append(import_name)
    except ModuleNotFoundError as e:
        # If the missing module IS the one we tried to load, say so plainly.
        # Otherwise the failure is a transitive dependency — name it explicitly
        # so the user knows what to install/fix instead of chasing a phantom.
        if e.name in (import_name, 'dpg_system.' + import_name):
            _skipped.append((import_name, 'no such module'))
        else:
            _skipped.append((import_name, f'missing dependency {e.name!r}'))
    except Exception as e:
        # An optional module whose dependency is installed but can't work on
        # this platform (a native library that won't load, say) is skipped
        # like a missing one rather than stopping the app. Core modules still
        # fail loudly.
        if import_name not in optional_import:
            if _line_started:
                sys.stdout.write('\n')
            for _mod, _text in _import_output:
                print(_format_report_entry(_mod, _text))
            raise
        _skipped.append((import_name, f'{type(e).__name__}: {e}'))
if _line_started:
    sys.stdout.write('\n')
    sys.stdout.flush()

# Report: modules that loaded but printed something (a fallback notice, a
# warning) are listed apart from modules that failed and were left out, so a
# caveat isn't mistaken for a missing module. Output printed by a module that
# then failed belongs with its skip entry.
_skipped_names = {name for name, _ in _skipped}
_loaded_notes = [(m, t) for m, t in _import_output if m not in _skipped_names]
if _loaded_notes:
    print('\nLoaded with errors or warnings:')
    for _mod, _text in _loaded_notes:
        print(_format_report_entry(_mod, _text))
if _skipped:
    print('\nSkipped (not loaded):')
    for _mod, _reason in _skipped:
        print(_format_report_entry(_mod, _reason))
        for _m, _t in _import_output:
            if _m == _mod:
                print(_format_report_entry(None, _t, indent='      '))

def widget_activated(source, data, user_data):
    if dpg.does_item_exist(data):
        item_type = dpg.get_item_type(data)
        # Speculative undo snapshot for property edits. Buttons can't change a value,
        # so skip them. Combos commit on selection but still belong on the undo stack.
        if item_type != 'mvAppItemType::mvButton':
            Node.app.snapshot_for_widget_edit(data)
        if item_type not in ['mvAppItemType::mvCombo', 'mvAppItemType::mvButton']:
            Node.app.active_widget = data
        else:
            Node.app.active_widget = -1
    else:
        Node.app.active_widget = -1

def widget_deactive(source, data, user_data):
    Node.app.commit_widget_edit_snapshot()
    if dpg.does_item_exist(data):
        node = None
        if Node.app.return_pressed:
            Node.app.return_pressed = False
            item = dpg.get_item_user_data(data)
            if item is not None:
                if isinstance(item, Node):
                    node = item
                else:
                    node = item.node
                if node is not None and node.label == 'New Node':
                    node.execute()
        elif dpg.is_item_ok(data):
            item = dpg.get_item_user_data(data)
            if item is not None:
                if isinstance(item, Node):
                    node = item
                else:
                    node = item.node
                if node is not None:
                    node.on_deactivate(item)
    Node.app.active_widget = -1
    Node.app.focussed_widget = -1

def widget_edited(source, data, user_data):
    node = None
    if user_data is not None:
        if isinstance(user_data, Node):
            user_data.on_edit()
        # print("edited+", user_data, data)
    else:
        if dpg.does_item_exist(data):
            item = dpg.get_item_user_data(data)
            if item is not None:
                if isinstance(item, Node):
                    node = item
                else:
                    node = item.node
                if node is not None:
                    node.on_edit(item)

def widget_deactive_after_edit(source, data, user_data):
    if user_data is not None:
        user_data.execute()
        # print("after edit+", user_data, data)
    else:
        if dpg.does_item_exist(data):
            item = dpg.get_item_user_data(data)
            if item is not None:
                trigger = getattr(item, 'trigger_widget', None)
                if (trigger is not None and dpg.does_item_exist(trigger)
                        and dpg.is_item_hovered(trigger)):
                    # the click that deactivated this widget landed on its own
                    # trigger button: take the edited value but let the button's
                    # callback do the send, otherwise the node executes twice
                    if hasattr(item, '_update_value_from_dpg'):
                        item._update_value_from_dpg()
                else:
                    item.value_changed(data, force=True)
    Node.app.active_widget = -1
    Node.app.focussed_widget = -1

def widget_focus(source, data, user_data):
    Node.app.focussed_widget = data

def widget_clicked(source, data, user_data):
    # print('widget clicked', data)
    pass

load_path = None
save_path = None

def load_patches_callback(sender, app_data):
    global load_path

    if app_data is not None and 'file_path_name' in app_data:
        load_path = app_data['file_path_name']
        if load_path != '':
            Node.app.load_from_file(load_path)
    else:
        print('no file chosen')
    if sender is not None:
        dpg.delete_item(sender)
    Node.app.active_widget = -1


def save_file_callback(sender, app_data):
    global save_path
    if app_data is not None and 'file_path_name' in app_data:
        save_path = app_data['file_path_name']
        if save_path != '':
            Node.app.save_internal(save_path)
    else:
        print('no file chosen')
    if sender is not None:
        dpg.delete_item(sender)
    Node.app.active_widget = -1


def save_patches_callback(sender, app_data):
    global save_path
    if app_data is not None and 'file_path_name' in app_data:
        save_path = app_data['file_path_name']
        if save_path != '':
            Node.app.save_setup(save_path)
    else:
        print('no file chosen')
    if sender is not None:
        dpg.delete_item(sender)
    Node.app.active_widget = -1

class DebugState:
    def __init__(self):
        self.current_node = None
        self.current_output = None
        self.current_child = None
        self.current_data = None

    def set(self, node, output, child, data):
        self.current_node = node
        self.current_output = output
        self.current_child = child
        self.current_data = data

    def step(self):
        if self.current_node is not None:
            pass




def _distance_to_segment(x, y, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = dx * dx + dy * dy
    t = 0.0 if length == 0 else max(0.0, min(1.0, ((x - a[0]) * dx + (y - a[1]) * dy) / length))
    return math.hypot(x - (a[0] + t * dx), y - (a[1] + t * dy))

class _WidgetEdit:
    """An undo step for one widget edit: the widget and the value to put
    back. Taking a whole-patch snapshot on every click held the GIL long
    enough to stretch the Python audio callback (audible clicks); this
    costs nothing to record."""

    def __init__(self, widget, value):
        self.widget = widget
        self.value = value

    def read(self):
        w = self.widget
        if len(w.uuids) > 1:
            return [dpg.get_value(u) for u in w.uuids]
        return dpg.get_value(w.uuid)

    def alive(self):
        return bool(self.widget.uuids) and dpg.does_item_exist(self.widget.uuid)

    def apply(self):
        # as restore_properties applies a changed widget
        self.widget.set(self.value)
        self.widget.value_changed(force=True)


class App:
    def __init__(self):
        self.config = None
        self.easy_mode = False
        with open('dpg_system_config.json', 'r') as f:
            self.config = json.load(f)
            portable_paths.configure(self.config.get('path_roots', {}))
            if 'easy' in config:
                self.easy_mode = config['easy']
        self.torch_available = False
        self.viewport = None
        self.main_window_id = -1
        self.loading = False
        self.font_48 = None
        self.font_36 = None
        self.font_30 = None
        self.font_24 = None
        self.font_registry = None
        self.font_file = 'Inconsolata-g.otf'
        self._font_sizes = {}  # font -> (file, size), for zoomed versions
        self._zoom_fonts = {}  # (file, size) -> font
        self._zoom_target = None  # log zoom the current scroll gesture is heading for
        self._zoom_target_editor = None
        self._zoom_last_wheel = 0.0
        self._zoom_pending = 0.0  # log zoom scrolled or pinched, not yet shown
        self._zoom_gesture_new = False
        self._pan_pending = [0.0, 0.0]  # two-finger pan not yet applied
        self._pan_carry = [0.0, 0.0]  # the part of a pixel left over
        self._pan_last = 0.0
        self._pan_gesture_new = False
        self._pan_latched = None  # the editor this gesture pans, or None
        self._pan_queued = False
        self._zoom_respects_scroll_items = False  # set by the plain wheel off the Mac
        self._zoom_gesture_blocked = False
        self._space_pan = None  # (editor, last pointer, carry) while Space pans
        self._zoom_queued = False
        self._zoom_lock = threading.Lock()
        self._pan_lock = threading.Lock()
        self.setup_dpg()
        self.verbose = False
        self.verbose_menu_item = -1
        self.trace_menu_item = -1
        self.minimap_menu_item = -1
        self.colour_code_pins_menu_item = -1
        self.show_active_pins_menu_item = -1
        self.window_padding = [4, 3]
        self.frame_padding = [4, 0]
        self.cell_padding = [4, 2]
        self.item_spacing = [5, 2]
        self.item_inner_spacing = [4, 4]   # dpg's own default, stated so it can scale
        self._node_core_styles = []        # (style item, value at 100%)
        self.setup_themes()
        self.node_factory_container = NodeFactoryContainer("Modifiers", 150, -1)
        self.side_panel = dpg.generate_uuid()
        self.center_panel = dpg.generate_uuid()
        self.tab_bar = None
        self.node_list = []
        self.tabs = []
        Node.app = self
        NodeEditor.app = self
        self.main_thread_id = threading.get_ident()
        self.register_nodes()
        self.new_patcher_index = 1
        self.patchers = []
        self.do_exit = False

        self.trace = False
        self.trace_indent = ''
        self.global_trace = False

        self.node_editors = []
        self.current_node_editor = 0
        self.frame_tasks = []
        # Cross-thread callable dispatch: off-thread code (file dialogs,
        # network handlers) appends (fn, args) under the lock; the main
        # loop drains and invokes on the main thread once per frame.
        self._main_thread_calls = []
        self._main_thread_calls_lock = threading.Lock()
        self.variables = {}
        self.conduits = {}
        self.actions = {}
        self.loaded_patcher_nodes = []
        self.recent_files = {}
        self.recent_menus = []
        self.osc_manager = osc_nodes.OSCManager(label='osc_manager', data=0, args=None)

        self.recent_menu = None
        self.presentation_edit_menu_item = -1
        self.setup_menus()
        self.patches_path = ''
        self.patches_name = ''
        self.links_containers = {}
        self.created_nodes = {}
        self.drag_starts = {}

        self.color_code_pins = True
        self.show_active_pins = True
        # self.global_theme = None
        # self.borderless_child_theme = None
        self.active_widget = -1
        self.focussed_widget = -1
        self.return_pressed = False
        self.frame_time_variable = self.add_variable(variable_name='frame_time')
        self.frame_number = 0
        self.render_count = 0  # never reset, unlike frame_number
        self.frame_variable = self.add_variable(variable_name='frame')
        self.frame_clock_conduit = self.add_conduit('frame_clock')
        self.font_scale_variable = self.add_variable(variable_name='font_scale', setter=self.update_font_scale, default_value=0.5)
        self.gui_scale_variable = self.add_variable(variable_name='gui_scale', setter=self.update_gui_scale, default_value=1.0)
        self.link_thickness_variable = self.add_variable(variable_name='link_thickness', setter=self.update_link_thickness, default_value=1.0)
        self.dragging_created_nodes = False
        self.dragging_ref = [0, 0]
        self.resize_drag = None
        self.resize_start_mouse = (0, 0)
        self.resize_start_size = (0, 0)
        self.clipboard = None
        self.undo_stack = []  # app-wide stack of (editor, snapshot_dict)
        self.redo_stack = []
        self.undo_stack_max = 50
        self._pending_drag_snapshot = None  # (editor, positions_fingerprint) recorded on mouse-down; snapshot taken on mouse-up only if nodes moved
        self._pending_widget_edit = None    # (editor, widget_uuid, before_value, widget-or-None) recorded on widget-activated
        self._pending_help_target = None    # (node, mouse_down_pos) captured on alt-mouse-down, fired on mouse-up
        self._zoom_drag = None  # (editor, press position, zoom at press) during a Cmd-Shift-drag zoom
        self._zoom_drag_level = None
        self._zoom_drag_queued = False
        self.saving_to_lib = False
        self.project_name = os.path.basename(__file__).split('.')[0]
        self.currently_loading_patch_name = ''
        self.currently_loading_node_name = ''

        self.register_patchers()
        # No hover or active handler here, deliberately: those two fire every
        # frame, and a DearPyGui 2.1.0 item handler queues its callback with a
        # raw pointer into the item that it dereferences later on the callback
        # thread. A widget deleted with such a callback still queued -- the
        # node under the mouse when a patch is replaced -- segfaulted in
        # mvHoverHandler. The hovered item is found on demand instead (see
        # the hovered_item property). The remaining handlers fire once per
        # event, so the same race needs a deletion inside the same frame.
        self.handler = dpg.item_handler_registry(tag="widget handler")
        with self.handler:
            dpg.add_item_activated_handler(callback=widget_activated)
            dpg.add_item_deactivated_handler(callback=widget_deactive)
            dpg.add_item_deactivated_after_edit_handler(callback=widget_deactive_after_edit)
            dpg.add_item_edited_handler(callback=widget_edited)
            dpg.add_item_focus_handler(callback=widget_focus)
            dpg.add_item_clicked_handler(callback=widget_clicked)
        self.action = self.add_action('do_it', self.reset_frame_count)
        self.window_context = None
        self.fresh_patcher = True
        self.pausing = False
        self.editor_history = []
        self.load_recent_patchers_list()
        self.gl_on_separate_thread = False

    def increment_trace_indent(self):
        self.trace_indent += '  '

    def decrement_trace_indent(self):
        self.trace_indent = self.trace_indent[:-2]

    def get_local_project_name(self):
        self.project_name = os.path.basename(__file__).split('.')[0]

    def load_recent_patchers_list(self):
        self.get_local_project_name()
        if os.path.exists(self.project_name + '_recent_patchers.json'):
            with open(self.project_name + '_recent_patchers.json', 'r') as f:
                self.recent_files = json.load(f)
            self.update_recent_menu()

    def clear_remembered_ids(self):
        self.active_widget = -1
        self.focussed_widget = -1
        self.return_pressed = False

    def reset_frame_count(self):
        self.frame_number = 0

    def pause(self):
        self.pausing = True

    def resume(self):
        self.pausing = False

    def setup_dpg(self):
        dpg.create_context()
        dpg.configure_app(manual_callback_management=True)
        if 'macOS' in platform_.platform():
            with dpg.font_registry() as self.font_registry:
                if os.path.exists('Inconsolata-g.otf'):
                    self.font_24 = dpg.add_font("Inconsolata-g.otf", 24)
                    dpg.bind_font(self.font_24)
                    dpg.set_global_font_scale(0.5)
                    self.font_30 = dpg.add_font("Inconsolata-g.otf", 30)
                    self.font_48 = dpg.add_font("Inconsolata-g.otf", 48)
                    self.font_36 = dpg.add_font("Inconsolata-g.otf", 36)
        else:
            with dpg.font_registry() as self.font_registry:
                if os.path.exists('Inconsolata-g.otf'):
                    # self.font_24 = dpg.add_font("Inconsolata-g.otf", 12)
                    # dpg.bind_font(self.font_24)
                    dpg.set_global_font_scale(1.00)
                    self.font_30 = dpg.add_font("Inconsolata-g.otf", 15)
                    self.font_48 = dpg.add_font("Inconsolata-g.otf", 24)
                    self.font_36 = dpg.add_font("Inconsolata-g.otf", 18)
        # handle other platforms...
        for font in (self.font_24, self.font_30, self.font_36, self.font_48):
            self._font_face(font)
        # Built now, with the rest, so that zooming never rebuilds the atlas.
        if self.font_registry is not None and os.path.exists(self.font_file):
            for size in NodeEditor.ZOOM_FONT_SIZES:
                key = (self.font_file, size)
                if key not in self._zoom_fonts:
                    font = dpg.add_font(self.font_file, size, parent=self.font_registry)
                    self._zoom_fonts[key] = font
                    self._font_sizes[font] = key
        self.viewport = dpg.create_viewport()
        dpg.setup_dearpygui()
        # Exact trackpad scroll, and pinch, which dpg does not pass on.
        if mac_gestures.install():
            mac_gestures.add_scroll_listener(self.zoom_scroll_listener)
            mac_gestures.add_magnify_listener(self.zoom_magnify_listener)

    # ------------------------------------------------------------ zoom

    def default_font(self):
        """The font patchers are drawn in at 100%. None off macOS, where
        nothing is bound and dpg's built-in font is used."""
        return self.font_24

    def _font_face(self, font):
        """(file, size) of a loaded font, remembered so a zoom that lands on
        a size already loaded reuses that font."""
        if not font:
            return None
        known = self._font_sizes.get(font)
        if known is None:
            try:
                config = dpg.get_item_configuration(font)
                known = (config['file'], int(round(config['size'])))
            except Exception:
                return None
            self._font_sizes[font] = known
            self._zoom_fonts.setdefault(known, font)
        return known

    def zoomed_font(self, font, zoom):
        """`font` as it should be drawn at `zoom`: the same face at the scaled
        size, built on first use. `font` None means the default font. Main
        thread only when it has to build one."""
        if zoom == 1.0:
            return font
        if font:
            known = self._font_face(font)
            if known is None:
                return font
            file, size = known
        else:
            # dpg's built-in font is 13 px; Inconsolata stands in for it
            file, size = self.font_file, 13
        if self.font_registry is None or not os.path.exists(file):
            return font
        # the nearest size already built, if this face has them. Between the
        # zoom levels (a fit to the window lands anywhere) the widgets scale
        # exactly and no font does, so the text takes the size below rather
        # than risk being too big for its widget.
        wanted = size * zoom
        sizes = [s for (f, s) in self._zoom_fonts if f == file] or [max(4, int(round(wanted)))]
        if any(abs(zoom - level) < 1e-6 for level in NodeEditor.ZOOM_LEVELS):
            size = min(sizes, key=lambda s: abs(math.log(s / wanted)))
        else:
            below = [s for s in sizes if s <= wanted * 1.001]
            size = max(below) if below else min(sizes)
        key = (file, size)
        if key not in self._zoom_fonts:
            self._zoom_fonts[key] = dpg.add_font(file, size, parent=self.font_registry)
            self._font_sizes[self._zoom_fonts[key]] = key
        return self._zoom_fonts[key]

    # Zoom per click of a scroll wheel, as a factor. Off the Mac this is all
    # there is to go on: dpg's wheel handler reports whole units only, once
    # a frame, so a touchpad there zooms in these steps too.
    zoom_wheel_rate = 1.1
    # With the exact scroll from mac_gestures: trackpad points of Cmd-scroll
    # for a doubling (or halving) of the zoom, however slowly they come.
    zoom_scroll_doubling = 120.0
    # Pixels of pan per line of a scroll wheel (a trackpad reports pixels).
    pan_wheel_line = 30.0
    # A pause this long ends a gesture, and what was left over from it.
    zoom_gesture_gap = 0.25

    def zoom_wheel_handler(self, sender, app_data):
        """The scroll wheel, from dpg's wheel handler, used only where
        mac_gestures could not hook the window - Windows and Linux. There
        the wheel zooms, with or without Ctrl, as in most canvas and node
        editors (and a Windows touchpad pinch arrives as Ctrl-wheel); panning
        is Space-and-move or a middle-button drag. A plot or scrolling text
        under the pointer keeps the wheel for itself."""
        if mac_gestures.installed():
            return
        try:
            amount = float(app_data)
        except (TypeError, ValueError):
            return
        self._nudge_zoom(amount * math.log(self.zoom_wheel_rate), respect_scroll_items=True)

    def zoom_scroll_listener(self, dx, dy, precise, flags, momentum):
        """Scroll, exactly, from mac_gestures: Cmd-scroll zooms, a plain
        two-finger drag pans. Runs inside dpg's event polling: no dpg calls
        here. The zoom leaves out the coasting after the fingers lift - it
        stops when the fingers do - but the pan coasts, as scrolling does."""
        if flags & mac_gestures.COMMAND:
            if momentum or dy == 0:
                return
            if precise:
                self._nudge_zoom(dy * math.log(2.0) / self.zoom_scroll_doubling)
            else:
                self._nudge_zoom(dy * math.log(self.zoom_wheel_rate))
        elif not flags & (mac_gestures.OPTION | mac_gestures.CONTROL):
            if not precise:
                dx, dy = dx * self.pan_wheel_line, dy * self.pan_wheel_line
            self._nudge_pan(dx, dy, momentum)

    def _nudge_pan(self, dx, dy, momentum):
        """Pan the patcher by (dx, dy) pixels. Any thread, no dpg; summed and
        applied at most once a frame, like the zoom."""
        now = time.perf_counter()
        with self._pan_lock:
            # The coasting belongs to the gesture before it, however it goes.
            if now - self._pan_last > self.zoom_gesture_gap and not momentum:
                self._pan_gesture_new = True
                self._pan_pending = [0.0, 0.0]
            self._pan_last = now
            self._pan_pending[0] += dx
            self._pan_pending[1] += dy
            if self._pan_queued:
                return
            self._pan_queued = True
        self.queue_main_thread_call(self._apply_pan)

    def _apply_pan(self):
        with self._pan_lock:
            dx, dy = self._pan_pending
            new_gesture = self._pan_gesture_new
            self._pan_pending = [0.0, 0.0]
            self._pan_gesture_new = False
            self._pan_queued = False
        if self._mouse_button_held():
            # A second finger on the trackpad during a drag (a node, a link
            # being retargeted with Shift-Cmd) is not a pan.
            return
        if new_gesture:
            # Whose the gesture is, is settled where it starts: nodes slide
            # under a still pointer as the patch pans, and a plot arriving
            # there must not take over halfway.
            editor = self.get_current_editor()
            self._pan_latched = None
            self._pan_carry = [0.0, 0.0]
            if editor is not None and self._pointer_in(editor) is not None \
                    and not self._scroll_taken_at_pointer():
                self._pan_latched = editor
        editor = self._pan_latched
        if editor is None or editor not in self.node_editors:
            return
        self._pan_carry[0] += dx
        self._pan_carry[1] += dy
        step_x, step_y = int(self._pan_carry[0]), int(self._pan_carry[1])
        if step_x or step_y:
            self._pan_carry[0] -= step_x
            self._pan_carry[1] -= step_y
            editor.pan_nodes(step_x, step_y)

    def follow_space_pan(self):
        """Once a frame: while Space is held, moving the pointer pans the
        patcher in both directions, the patch following the pointer. No
        click is involved, so nothing imnodes does with a press - moving a
        node, a box selection - can start. Starts only over the patcher and
        not while a text field or other widget has the keys."""
        try:
            held = (dpg.is_key_down(dpg.mvKey_Spacebar) and not self.typing_in_widget()
                    and not any(dpg.is_mouse_button_down(b) for b in (0, 1, 2)))
        except Exception:
            held = False
        if not held:
            self._space_pan = None
            return
        editor = self.get_current_editor()
        pointer = dpg.get_mouse_pos(local=False)
        if self._space_pan is None or self._space_pan[0] is not editor:
            if editor is not None and self._pointer_in(editor) is not None:
                self._space_pan = (editor, pointer, [0.0, 0.0])
            else:
                self._space_pan = None
            return
        _, last, carry = self._space_pan
        carry[0] += pointer[0] - last[0]
        carry[1] += pointer[1] - last[1]
        step_x, step_y = int(carry[0]), int(carry[1])
        if step_x or step_y:
            carry[0] -= step_x
            carry[1] -= step_y
            editor.pan_nodes(step_x, step_y)
        self._space_pan = (editor, pointer, carry)

    # dpg item types that take the scroll wheel for themselves.
    SCROLL_TAKING_TYPES = ('mvAppItemType::mvPlot', 'mvAppItemType::mvChildWindow',
                           'mvAppItemType::mvListbox')

    # Of those, the ones that only scroll: a pinch over them is the patcher's.
    SCROLL_ONLY_TYPES = ('mvAppItemType::mvChildWindow', 'mvAppItemType::mvListbox',
                         'mvAppItemType::mvInputText')

    def _scroll_taken_at_pointer(self, pinch=False):
        """Whether the pointer is over something that scrolls itself: a plot,
        a scrolling text display, a multi-line text field, a listbox,
        whatever the node names in scroll_items(), or anything open in front
        of the patcher, such as a combo's list. For a pinch, the items that
        only scroll do not count."""
        editor = self.get_current_editor()
        if editor is not None and self._pointer_in(editor) is not None:
            # The editor is hovered over its nodes and the scrolling windows
            # inside them as well as bare canvas, but not while a popup is
            # open or with another window in front.
            try:
                if not dpg.get_item_state(editor.uuid).get('hovered', True):
                    return True
            except Exception:
                pass
        node = self.node_under_mouse()
        if node is None:
            return False
        x, y = dpg.get_mouse_pos(local=False)
        for uuid in self._scroll_items_of(node):
            try:
                if not dpg.does_item_exist(uuid) or not dpg.is_item_shown(uuid):
                    continue
                if pinch and dpg.get_item_type(uuid) in self.SCROLL_ONLY_TYPES:
                    continue
                state = dpg.get_item_state(uuid)
                if state.get('rect_min') is None:
                    # A child window has no rectangle, but does know whether
                    # it is hovered.
                    if state.get('hovered'):
                        return True
                    continue
                left, top = dpg.get_item_rect_min(uuid)
                right, bottom = dpg.get_item_rect_max(uuid)
            except Exception:
                continue
            if left <= x <= right and top <= y <= bottom:
                return True
        return False

    def _scroll_items_of(self, node):
        """Found by walking the node's items once and kept on the node:
        dpg's item type and child lookups take longer the more items there
        are in the whole app."""
        found = getattr(node, '_scroll_items_found', None)
        if found is None or not all(dpg.does_item_exist(uuid) for uuid in found):
            found = []
            pending = [node.uuid]
            while pending:
                item = pending.pop()
                try:
                    info = dpg.get_item_info(item)
                except Exception:
                    continue
                kind = info.get('type')
                if kind in self.SCROLL_TAKING_TYPES:
                    found.append(item)
                    continue
                if kind == 'mvAppItemType::mvInputText':
                    if dpg.get_item_configuration(item).get('multiline'):
                        found.append(item)
                    continue
                for children in info.get('children', {}).values():
                    pending.extend(children)
            node._scroll_items_found = found
        try:
            return list(found) + list(node.scroll_items())
        except Exception:
            return list(found)

    @staticmethod
    def _mouse_button_held():
        try:
            return any(dpg.is_mouse_button_down(b) for b in (0, 1, 2))
        except Exception:
            return False

    def zoom_magnify_listener(self, amount, flags):
        """Pinch, from mac_gestures. No dpg calls here either."""
        if amount > -1.0:
            # Over a picture or plot that takes gestures for itself (an
            # mgl_context's picture pinch-zooms its camera), not the patcher.
            self._nudge_zoom(math.log1p(amount), respect_scroll_items='items')

    def _nudge_zoom(self, amount, respect_scroll_items=False):
        """Move the zoom by `amount` (log zoom), about the pointer.

        The scroll or pinch moves a continuous target zoom and the patcher
        shows the level nearest it, so small movements accumulate evenly
        rather than waiting to add up to a whole step. The target is clamped
        to the levels, so scrolling on past the end stores nothing up that
        has to be scrolled off again, and a fresh gesture starts from the
        zoom as shown. Callable from any thread and without dpg: events come
        faster than a zoom can be redrawn, so they are summed here and the
        zoom applied at most once a frame."""
        now = time.perf_counter()
        with self._zoom_lock:
            if now - self._zoom_last_wheel > self.zoom_gesture_gap:
                self._zoom_gesture_new = True
                self._zoom_pending = 0.0
                self._zoom_respects_scroll_items = respect_scroll_items
            self._zoom_last_wheel = now
            self._zoom_pending += amount
            if self._zoom_queued:
                return
            self._zoom_queued = True
        self.queue_main_thread_call(self._apply_wheel_zoom)

    def _apply_wheel_zoom(self):
        with self._zoom_lock:
            pending = self._zoom_pending
            new_gesture = self._zoom_gesture_new
            self._zoom_pending = 0.0
            self._zoom_gesture_new = False
            self._zoom_queued = False
        if self._mouse_button_held():
            # A drag is under way: a finger brushing the trackpad sends scroll
            # (Cmd-scroll, while Shift-Cmd retargets a link) or pinch events
            # that are not a zoom.
            return
        editor = self.get_current_editor()
        if editor is None:
            return
        if new_gesture:
            # The plain wheel zooms only over the patcher, and not over what
            # scrolls itself - settled once, where the gesture starts.
            # 'items' (a pinch) yields only to what scrolls itself, and still
            # zooms with the pointer off the patcher.
            respects = self._zoom_respects_scroll_items
            self._zoom_gesture_blocked = bool(respects) and (
                (respects is True and self._pointer_in(editor) is None)
                or self._scroll_taken_at_pointer(pinch=respects == 'items'))
        if self._zoom_gesture_blocked:
            return
        levels = NodeEditor.ZOOM_LEVELS
        if new_gesture or self._zoom_target is None or self._zoom_target_editor is not editor:
            self._zoom_target = math.log(editor.zoom)
            self._zoom_target_editor = editor
        self._zoom_target += pending
        self._zoom_target = min(max(self._zoom_target, math.log(levels[0])), math.log(levels[-1]))
        target = math.exp(self._zoom_target)
        level = min(levels, key=lambda z: abs(math.log(z / target)))
        if level != editor.zoom:
            editor.set_zoom(level, self._pointer_in(editor))

    # The menu items zoom about the middle of the patcher: the pointer is up on
    # the menu when one is chosen. The keys zoom about the pointer.
    def zoom_in(self, at_pointer=False):
        self._zoom_current(1, at_pointer)

    def zoom_out(self, at_pointer=False):
        self._zoom_current(-1, at_pointer)

    def zoom_reset(self, at_pointer=False):
        self._zoom_current(None, at_pointer)

    def _zoom_current(self, steps, at_pointer):
        editor = self.get_current_editor()
        if editor is None:
            return

        def zoom():
            anchor = self._pointer_in(editor) if at_pointer else None
            if steps is None:
                editor.set_zoom(1.0, anchor)
            else:
                editor.zoom_step(steps, anchor)

        self.queue_main_thread_call(zoom)

    def _pointer_in(self, editor):
        """The pointer, if it is over the patcher; else None (the middle)."""
        try:
            x, y = dpg.get_mouse_pos(local=False)
            left, top, width, height = editor.screen_rect()
        except Exception:
            return None
        if left <= x <= left + width and top <= y <= top + height:
            return [x, y]
        return None

    # Drag distance for a doubling (or halving) of the zoom.
    zoom_drag_doubling = 200.0

    def start_zoom_drag(self):
        """Cmd-Shift-press on empty canvas: the zoom now follows how far the
        pointer is above or below where it was pressed - not how fast it
        moves - about the point pressed. Back at that point is back at the
        zoom it started from."""
        editor = self.get_current_editor()
        if editor is None or self.node_under_mouse() is not None or self.patching_under_mouse():
            return False
        pressed = list(dpg.get_mouse_pos(local=False))
        if self._pointer_in(editor) is None:
            return False
        self._zoom_drag = (editor, pressed, editor.zoom)
        editor.hide_box_selector(True)
        return True

    def follow_zoom_drag(self):
        if self._zoom_drag is None:
            return
        if not dpg.is_mouse_button_down(0):
            self.end_zoom_drag()
            return
        editor, pressed, start_zoom = self._zoom_drag
        rise = pressed[1] - dpg.get_mouse_pos(local=False)[1]
        wanted = start_zoom * 2.0 ** (rise / self.zoom_drag_doubling)
        self._zoom_drag_level = min(NodeEditor.ZOOM_LEVELS, key=lambda z: abs(math.log(z / wanted)))
        if not self._zoom_drag_queued:
            self._zoom_drag_queued = True
            self.queue_main_thread_call(self._apply_zoom_drag)

    def _apply_zoom_drag(self):
        self._zoom_drag_queued = False
        drag = self._zoom_drag
        if drag is None or self._zoom_drag_level is None:
            return
        editor, pressed, _ = drag
        if editor in self.node_editors and self._zoom_drag_level != editor.zoom:
            editor.set_zoom(self._zoom_drag_level, list(pressed))

    def end_zoom_drag(self):
        if self._zoom_drag is None:
            return
        editor = self._zoom_drag[0]
        self._zoom_drag = None
        self._zoom_drag_level = None
        # The press on empty canvas also started a box selection, drawn in
        # nothing while the zoom ran; whatever it swept up is dropped here.
        if editor in self.node_editors:
            def finish():
                dpg.clear_selected_nodes(editor.uuid)
                editor.hide_box_selector(False)
            self.queue_main_thread_call(finish)

    def zero_handler(self):
        if self.control_or_command_down():
            self.zoom_reset(at_pointer=True)

    def register_patcher(self, name):
        self.patchers.append(name)

    def register_patchers(self):
        patch_library_path = Path('dpg_system') / 'patch_library'
        if os.path.exists(patch_library_path):
            for entry in os.scandir(patch_library_path):
                if entry.is_file():
                    if entry.name[-5:] == '.json':
                        self.register_patcher(entry.name[:-5])

    def position_viewport(self, x, y):
        dpg.configure_viewport(self.viewport, x_pos=x, y_pos=y)

    def resize_viewport(self, width, height):
        dpg.configure_viewport(self.viewport, width=width, height=height)

    def register_scalable_style(self, item, values):
        """A spacing or padding inside a node, to follow the patcher's zoom."""
        self._node_core_styles.append((item, list(values)))
        return item

    highlight_background = (72, 60, 22, 255)
    highlight_outline = (255, 190, 0, 255)
    highlight_border = 3

    def highlight_colors(self):
        background = self.highlight_background
        lifted = tuple(min(255, c + 18) for c in background[:3]) + (255,)
        dpg.add_theme_color(dpg.mvNodeCol_NodeBackground, background, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_color(dpg.mvNodeCol_NodeBackgroundHovered, lifted, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_color(dpg.mvNodeCol_NodeBackgroundSelected, lifted, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_color(dpg.mvNodeCol_NodeOutline, self.highlight_outline, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_style(dpg.mvNodeStyleVar_NodeBorderThickness, self.highlight_border, category=dpg.mvThemeCat_Nodes)

    def core_styles(self, scaling=True):
        """The spacing and padding a node is laid out with.

        Fixed pixels between and inside widgets are what made nodes crowd
        each other when zoomed out: the gaps between nodes shrank while the
        space inside them did not. `scaling` False is the same set for the
        app's own furniture - menus, dialogs - which stays put.
        """
        for style, values in ((dpg.mvStyleVar_WindowPadding, self.window_padding),
                              (dpg.mvStyleVar_FramePadding, self.frame_padding),
                              (dpg.mvStyleVar_CellPadding, self.cell_padding),
                              (dpg.mvStyleVar_ItemSpacing, self.item_spacing),
                              (dpg.mvStyleVar_ItemInnerSpacing, self.item_inner_spacing)):
            item = dpg.add_theme_style(style, values[0], values[1], category=dpg.mvThemeCat_Core)
            if scaling:
                self.register_scalable_style(item, values)

    def current_zoom(self):
        editor = self.get_current_editor()
        return getattr(editor, 'zoom', 1.0) if editor is not None else 1.0

    def scale_node_styles(self, zoom):
        """Set every such spacing to what it should be at `zoom`. They live in
        themes shared by all the patchers, and only one patcher is shown at a
        time, so this follows the tab in view."""
        for item, values in self._node_core_styles:
            dpg.set_value(item, [values[0] * zoom, values[1] * zoom])

    def setup_themes(self):
        # What the main window is dressed in: the same look, but its spacing
        # does not follow a patcher's zoom.
        with dpg.theme() as self.chrome_theme:
            with dpg.theme_component(dpg.mvAll):
                self.core_styles(scaling=False)
                dpg.add_theme_style(dpg.mvStyleVar_GrabMinSize, 4, 4, category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_SliderGrab, (255, 255, 0, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_SliderGrabActive, (255, 255, 0, 128), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_CheckMark, (255, 255, 0, 255), category=dpg.mvThemeCat_Core)

        with dpg.theme() as self.global_theme:
            with dpg.theme_component(dpg.mvAll):
                self.core_styles()
                dpg.add_theme_style(dpg.mvStyleVar_GrabMinSize, 4, 4, category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_SliderGrab, (255, 255, 0, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_SliderGrabActive, (255, 255, 0, 128), category=dpg.mvThemeCat_Core)
                # dpg.add_theme_color(dpg.mvThemeCol_CheckMark, (200, 200, 0, 255), category=dpg.mvThemeCat_Core)
                # dpg.add_theme_color(dpg.mvThemeCol_CheckMark, (200, 200, 0, 255), category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvThemeCol_CheckMark, (255, 255, 0, 255), category=dpg.mvThemeCat_Core)

        with dpg.theme() as self.do_not_delete_theme:
            with dpg.theme_component(dpg.mvAll):
                self.core_styles()

                dpg.add_theme_color(dpg.mvNodeCol_TitleBar, (64, 0, 0, 255), category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_TitleBarHovered, (128, 0, 0, 255), category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_TitleBarSelected, (192, 0, 0, 255), category=dpg.mvThemeCat_Nodes)

                dpg.add_theme_style(dpg.mvStyleVar_GrabMinSize, 4, 4, category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_SliderGrab, (255, 255, 0, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_SliderGrabActive, (255, 255, 0, 128), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_CheckMark, (255, 255, 0, 255), category=dpg.mvThemeCat_Core)

        with dpg.theme() as self.locked_position_theme:
            with dpg.theme_component(dpg.mvAll):
                self.core_styles()

                dpg.add_theme_color(dpg.mvNodeCol_TitleBar, (0, 0, 0, 255), category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_TitleBarHovered, (32, 32, 32, 255), category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_TitleBarSelected, (64, 64, 64, 255), category=dpg.mvThemeCat_Nodes)

                dpg.add_theme_style(dpg.mvStyleVar_GrabMinSize, 4, 4, category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_SliderGrab, (255, 255, 0, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_SliderGrabActive, (255, 255, 0, 128), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_CheckMark, (255, 255, 0, 255), category=dpg.mvThemeCat_Core)

        # a help page's featured node: global_theme plus a tinted background
        # and a bright, thicker outline
        with dpg.theme() as self.highlight_theme:
            with dpg.theme_component(dpg.mvAll):
                self.core_styles()
                dpg.add_theme_style(dpg.mvStyleVar_GrabMinSize, 4, 4, category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_SliderGrab, (255, 255, 0, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_SliderGrabActive, (255, 255, 0, 128), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_CheckMark, (255, 255, 0, 255), category=dpg.mvThemeCat_Core)
                self.highlight_colors()

        with dpg.theme() as self.invisible_theme:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvNodeCol_NodeBackground, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_NodeBackgroundHovered, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_NodeBackgroundSelected, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_NodeOutline, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)

                dpg.add_theme_color(dpg.mvNodeCol_TitleBar, (0, 0, 0, 0), category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_TitleBarHovered, (0, 0, 0, 0), category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_TitleBarSelected, (0, 0, 0, 0), category=dpg.mvThemeCat_Nodes)

                dpg.add_theme_color(dpg.mvThemeCol_FrameBg, (0, 0, 0, 0), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_FrameBgActive, (0, 0, 0, 0), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_FrameBgHovered, (0, 0, 0, 0), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_Button, (0, 0, 0, 0), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (0, 0, 0, 0), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (0, 0, 0, 0), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_SliderGrab, (0, 0, 0, 0), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_SliderGrabActive, (0, 0, 0, 0), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_CheckMark, (0, 0, 0, 0), category=dpg.mvThemeCat_Core)

                dpg.add_theme_color(dpg.mvThemeCol_Text, (0, 0, 0, 0), category=dpg.mvThemeCat_Core)

                dpg.add_theme_color(dpg.mvNodeCol_Pin, (0, 0, 0, 0), category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_PinHovered, (0, 0, 0, 0), category=dpg.mvThemeCat_Nodes)

                dpg.add_theme_color(dpg.mvPlotCol_PlotBorder, (0, 0, 0, 0), category=dpg.mvThemeCat_Plots)
                dpg.add_theme_color(dpg.mvPlotCol_PlotBg, (0, 0, 0, 0), category=dpg.mvThemeCat_Plots)
                dpg.add_theme_color(dpg.mvPlotCol_Line, (0, 0, 0, 0), category=dpg.mvThemeCat_Plots)

                dpg.add_theme_color(dpg.mvNodeCol_GridBackground, (0, 0, 0, 0), category=dpg.mvThemeCat_Plots)

        with dpg.theme() as self.widget_only_theme:
            with dpg.theme_component(dpg.mvAll):
                self.core_styles()
                dpg.add_theme_color(dpg.mvNodeCol_NodeBackground, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_NodeBackgroundHovered, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_NodeBackgroundSelected, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_NodeOutline, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)

                dpg.add_theme_color(dpg.mvNodeCol_TitleBar, (0, 0, 0, 0), category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_TitleBarHovered, (0, 0, 0, 0), category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_Pin, (0, 0, 0, 0), category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_PinHovered, (0, 0, 0, 0), category=dpg.mvThemeCat_Nodes)

        with dpg.theme() as self.widget_only_node_theme:
            with dpg.theme_component(dpg.mvAll):
                self.core_styles()
                dpg.add_theme_color(dpg.mvNodeCol_NodeBackground, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_NodeBackgroundHovered, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_NodeBackgroundSelected, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_NodeOutline, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)

                dpg.add_theme_color(dpg.mvNodeCol_TitleBar, (0, 0, 0, 0), category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_TitleBarHovered, (0, 0, 0, 0), category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_TitleBarSelected, (0, 0, 0, 0), category=dpg.mvThemeCat_Nodes)

                dpg.add_theme_color(dpg.mvThemeCol_Text, (0, 0, 0, 0), category=dpg.mvThemeCat_Core)

                dpg.add_theme_color(dpg.mvNodeCol_Pin, (0, 0, 0, 0), category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_PinHovered, (0, 0, 0, 0), category=dpg.mvThemeCat_Nodes)

    def find_loaded_parent(self, loaded_parent_node_uuid):
        for loaded_patcher_node in self.loaded_patcher_nodes:
            if loaded_patcher_node.loaded_uuid == loaded_parent_node_uuid:
                parent = loaded_patcher_node
                return parent
        return None

    def find_orphaned_subpatch(self, editor_name, loaded_uuid):
        for editor in self.node_editors:
            if editor.patch_name == editor_name and editor.loaded_uuid == loaded_uuid:
                if editor.parent_patcher is None:
                    return editor
                else:
                    print('sub-patcher already claimed')

        return None

    def find_editor(self, editor_name):
        for editor in self.node_editors:
            if editor.patch_name == editor_name:
                return editor
        return None

    # Widget kinds that hover never tracked: nothing to step with the arrow
    # keys and no resize to start, so they are not offered as the hovered item.
    untracked_widget_kinds = ('checkbox', 'button', 'label', 'status', 'table', 'spacer')

    @property
    def hovered_item(self):
        """The widget or resize handle under the mouse, found when asked for.

        The node editor marks the one node the mouse is over, so only that
        node's subtree is walked, and only when a mouse or key event needs
        the answer. There is no per-widget hover handler behind this (see
        the handler registry in __init__ for why).
        """
        editor = self.get_current_editor()
        if editor is None:
            return None
        uuids = []
        for node in editor.nodes_top_first():
            uuid = getattr(node, 'uuid', -1)
            if uuid is not None and uuid != -1 and dpg.does_item_exist(uuid):
                uuids.append(uuid)
        for uuid in uuids:
            if self._is_hovered(uuid):
                return self._hovered_descendant(uuid)
        # imnodes stops reporting a hovered node the moment a click
        # interaction begins, and a mouse click handler runs a frame after
        # the click, so at mouse-down no node is hovered any more. The node's
        # screen rectangle is refreshed every frame regardless; use that.
        x, y = dpg.get_mouse_pos(local=False)
        for uuid in uuids:
            left, top = dpg.get_item_rect_min(uuid)
            right, bottom = dpg.get_item_rect_max(uuid)
            if left <= x <= right and top <= y <= bottom:
                return self._hovered_descendant(uuid)
        return None

    # What imnodes counts as near enough to a cord or a pin to take the press
    # (its LinkHoverDistance and PinHoverRadius), with a margin, so that no
    # press is near enough for imnodes and far enough for the zoom.
    patching_reach = 12.0

    def patching_under_mouse(self):
        """True if the pointer is on a patch cord or on a pin - where a
        Cmd-Shift-drag re-patches rather than zooming.

        Found by geometry, as node_under_mouse is, because imnodes stops
        reporting hover once a click begins. A cord runs from its outlet's
        pin, on the node's right edge at the outlet's height, to the inlet's
        pin on the other node's left edge, as a cubic whose handles run a
        quarter of its length out horizontally (imnodes' shape).
        """
        editor = self.get_current_editor()
        if editor is None:
            return False
        x, y = dpg.get_mouse_pos(local=False)
        reach = self.patching_reach * editor.zoom
        pin_offset = 2 * editor.zoom

        def pin(port, right):
            # An inlet or outlet has no rectangle of its own in dpg; what it
            # holds - its label, or its widget - has, and sits at the same
            # height as the pin.
            inside = getattr(port, 'label_uuid', None)
            if inside is None or not dpg.does_item_exist(inside):
                widget = getattr(port, 'widget', None)
                inside = getattr(widget, 'uuid', None)
            if inside is None or not dpg.does_item_exist(inside):
                return None
            node_uuid = port.node.uuid
            top = dpg.get_item_rect_min(inside)[1]
            bottom = dpg.get_item_rect_max(inside)[1]
            px = (dpg.get_item_rect_max(node_uuid)[0] + pin_offset if right
                  else dpg.get_item_rect_min(node_uuid)[0] - pin_offset)
            return px, (top + bottom) / 2

        for node in list(editor._nodes):
            # Pins sit just outside the node's rectangle, so only a node the
            # pointer is beside can have one under it.
            try:
                left, top = dpg.get_item_rect_min(node.uuid)
                right, bottom = dpg.get_item_rect_max(node.uuid)
            except Exception:
                continue
            span = reach + pin_offset
            if left - span <= x <= right + span and top - span <= y <= bottom + span:
                outputs = list(getattr(node, 'outputs', []))
                for port in list(getattr(node, 'inputs', [])) + outputs:
                    spot = pin(port, port in outputs)
                    if spot is not None and math.hypot(x - spot[0], y - spot[1]) <= reach:
                        return True
            for output in getattr(node, 'outputs', []):
                for inlet in list(getattr(output, '_children', [])):
                    try:
                        start, end = pin(output, True), pin(inlet, False)
                    except Exception:
                        continue
                    if start is None or end is None:
                        continue
                    (x0, y0), (x3, y3) = start, end
                    if not (min(x0, x3) - reach <= x <= max(x0, x3) + reach):
                        continue
                    handle = 0.25 * math.hypot(x3 - x0, y3 - y0)
                    x1, x2 = x0 + handle, x3 - handle
                    previous = (x0, y0)
                    for i in range(1, 25):
                        t = i / 24
                        u = 1 - t
                        point = (u * u * u * x0 + 3 * u * u * t * x1 + 3 * u * t * t * x2 + t * t * t * x3,
                                 u * u * u * y0 + 3 * u * u * t * y0 + 3 * u * t * t * y3 + t * t * t * y3)
                        if _distance_to_segment(x, y, previous, point) <= reach:
                            return True
                        previous = point
        return False

    def node_under_mouse(self):
        """The visible node whose rectangle holds the mouse, or None.

        Checked by rectangle rather than hover state because imnodes stops
        reporting a hovered node once a click begins (see hovered_item).
        """
        editor = self.get_current_editor()
        if editor is None:
            return None
        x, y = dpg.get_mouse_pos(local=False)
        for node in editor.nodes_top_first():
            uuid = getattr(node, 'uuid', -1)
            if uuid is None or uuid == -1 or not dpg.does_item_exist(uuid):
                continue
            if getattr(node, 'visibility', 'show_all') == 'hidden':
                continue
            left, top = dpg.get_item_rect_min(uuid)
            right, bottom = dpg.get_item_rect_max(uuid)
            if left <= x <= right and top <= y <= bottom:
                return node
        return None

    @staticmethod
    def _is_hovered(uuid):
        # Not every item keeps hover state (plot series, themes, handlers
        # among them), and dpg.is_item_hovered raises KeyError on those.
        return dpg.get_item_state(uuid).get('hovered', False)

    @classmethod
    def _hovered_descendant(cls, uuid):
        from dpg_system.node import ResizeHandle, BasePropertyWidget
        for children in dpg.get_item_children(uuid).values():
            for child in children:
                if cls._is_hovered(child):
                    item = dpg.get_item_user_data(child)
                    if isinstance(item, ResizeHandle):
                        return item
                    if (isinstance(item, BasePropertyWidget)
                            and getattr(item, 'widget', None) not in cls.untracked_widget_kinds):
                        return item
                found = cls._hovered_descendant(child)
                if found is not None:
                    return found
        return None

    def get_current_editor(self):
        if self.current_node_editor < len(self.node_editors) > 0:
            return self.node_editors[self.current_node_editor]
        else:
            if len(self.node_editors) > 0:
                return self.node_editors[-1]

    def get_current_root_patch(self):
        editor = self.get_current_editor()
        while editor.parent_patcher is not None:
            editor = editor.parent_patcher
        return editor

    def set_verbose(self):
        if self.verbose_menu_item != -1:
            self.verbose = dpg.get_value(self.verbose_menu_item)

    def set_colour_code_pines(self):
        if self.colour_code_pins_menu_item != -1:
            self.color_code_pins = dpg.get_value(self.colour_code_pins_menu_item)

    def set_show_active_pins(self):
        if self.show_active_pins_menu_item != -1:
            self.show_active_pins = dpg.get_value(self.show_active_pins_menu_item)

    def show_log(self):
        if self.show_log_menu_item != -1:
            show = dpg.get_value(self.show_log_menu_item)

    def show_minimap(self):
        if self.minimap_menu_item != -1:
            show = dpg.get_value(self.minimap_menu_item)
            editor = self.get_current_editor()
            if editor is not None:
                editor.show_minimap(show)

    def containerize_patch(self, editor, container=None):
        if container is None:
            container = {}

        if len(editor.subpatches) > 0:
            for index, node_editor in enumerate(editor.subpatches):
                self.containerize_patch(node_editor, container)

        container[len(container)] = editor.save_into()
        return container

    def save_patch(self, save_path):
        current_editor = self.get_current_editor()
        if current_editor is not None:
            if len(current_editor.subpatches) == 0:
                current_editor.set_path(save_path)
                current_editor.save(save_path)
                self.patches_name = self.get_current_editor().patch_name
                self.patches_path = save_path
                self.add_to_recent(self.patches_name, self.patches_path)
            else:
                if save_path is not None and save_path != '':
                    with open(save_path, 'w') as f:
                        self.patches_path = save_path
                        sp = Path(save_path)
                        patch_name = sp.stem
                        patch_suffix = sp.suffix
                        # patch_name = save_path.split('/')[-1]
                        # if '.' in patch_name:
                        #     parts = patch_name.split('.')
                        #     if len(parts) == 2:
                        #         if parts[1] == 'json':
                        #             patch_name = parts[0]

                        self.patches_name = patch_name
                        current_editor.set_name(patch_name)
                        current_editor.set_path(save_path)
                        file_container = {}
                        file_container['name'] = self.patches_name
                        file_container['patches'] = self.containerize_patch(current_editor)

                        json.dump(portable_paths.contract(file_container), f, indent=4)
                        self.add_to_recent(self.patches_name, self.patches_path)
            if current_editor.patcher_node is not None:
                current_editor.patcher_node.name_option.set(self.patches_name)
                current_editor.patcher_node.name_changed()



    def save_setup(self, save_path):
        if os.path.exists(save_path):
            with open(save_path, 'w') as f:
                self.patches_path = save_path

                sp = Path(save_path)
                patch_name = sp.stem

                # patch_name = save_path.split('/')[-1]
                # if '.' in patch_name:
                #     parts = patch_name.split('.')
                #     if len(parts) == 2:
                #         if parts[1] == 'json':
                #             patch_name = parts[0]

                self.patches_name = patch_name

                file_container = {}
                file_container['name'] = self.patches_name

                patches_container = {}
                for index, node_editor in enumerate(self.node_editors):
                    patches_container = self.containerize_patch(node_editor, patches_container)

                file_container['patches'] = patches_container
                json.dump(portable_paths.contract(file_container), f, indent=4)
                self.add_to_recent(self.patches_name, self.patches_path)

    def recent_1_callback(self):
        self.recent_callback(0)

    def recent_2_callback(self):
        self.recent_callback(1)

    def recent_3_callback(self):
        self.recent_callback(2)

    def recent_4_callback(self):
        self.recent_callback(3)

    def recent_5_callback(self):
        self.recent_callback(4)

    def recent_6_callback(self):
        self.recent_callback(5)

    def recent_7_callback(self):
        self.recent_callback(6)

    def recent_8_callback(self):
        self.recent_callback(7)

    def recent_9_callback(self):
        self.recent_callback(8)

    def recent_10_callback(self):
        self.recent_callback(9)

    def recent_callback(self, which):
        recents = list(self.recent_files.keys())
        name = recents[which]
        if name != '':
            path = self.recent_files[name]
            self.load_from_file(path)

    def add_ui(self):
        pass

    def setup_menus(self):
        recent_callback = []
        recent_callback.append(self.recent_1_callback)
        recent_callback.append(self.recent_2_callback)
        recent_callback.append(self.recent_3_callback)
        recent_callback.append(self.recent_4_callback)
        recent_callback.append(self.recent_5_callback)
        recent_callback.append(self.recent_6_callback)
        recent_callback.append(self.recent_7_callback)
        recent_callback.append(self.recent_8_callback)
        recent_callback.append(self.recent_9_callback)
        recent_callback.append(self.recent_10_callback)
        with dpg.viewport_menu_bar():
            with dpg.menu(label="File"):
                dpg.add_menu_item(label='New Patch (N)', callback=self.add_node_editor)
                dpg.add_menu_item(label='Add UI', callback=self.add_ui)
                dpg.add_separator()

                dpg.add_menu_item(label="Open in this Patcher", callback=self.load_nodes_in_patcher)
                dpg.add_menu_item(label="Open in new Patcher (O)", callback=self.load_nodes)
                with dpg.menu(label='Open Recent') as self.recent_menu:
                    for i in range(10):
                        self.recent_menus.append(dpg.add_menu_item(label="...", show=False, callback=recent_callback[i]))
                    dpg.add_separator()
                    dpg.add_menu_item(label="Clear Recent", callback=self.clear_recent)
                dpg.add_menu_item(label="Open Example", callback=self.load_example)

                dpg.add_separator()
                dpg.add_menu_item(label='Close Current Patch (W)', callback=self.close_current_node_editor)
                dpg.add_separator()
                dpg.add_menu_item(label="Save Patch (S)", callback=self.save_nodes)
                dpg.add_menu_item(label="Save Patch As", callback=self.save_as_nodes)
                dpg.add_menu_item(label="Save Help Patch As", callback=self.save_as_help)
                dpg.add_separator()
                dpg.add_menu_item(label='Set As Default Patch', callback=self.set_as_default_patch)
                dpg.add_menu_item(label='No Default Patch', callback=self.clear_default_patch)
                dpg.add_separator()
                dpg.add_menu_item(label="Save to Library", callback=self.save_to_library)
                dpg.add_separator()
                dpg.add_menu_item(label="Save All Patches", callback=self.save_patches)
                dpg.add_menu_item(label="Save All Patches As", callback=self.save_patches)
                dpg.add_separator()
                dpg.add_menu_item(label="Quit (Q)", callback=self.quit)
            with dpg.menu(label='Edit'):
                dpg.add_menu_item(label="Undo (Z)", callback=self._do_undo)
                dpg.add_menu_item(label="Redo (Shift-Z)", callback=self._do_redo)
                dpg.add_separator()
                dpg.add_menu_item(label="Cut (X)", callback=self.cut_selected)
                dpg.add_menu_item(label="Copy (C)", callback=self.copy_selected)
                dpg.add_menu_item(label="Paste (V)", callback=self.paste_selected)
                dpg.add_menu_item(label="Duplicate (D)", callback=self.duplicate_handler)
                dpg.add_separator()
                dpg.add_menu_item(label="Patchify (P)", callback=self.patchify_handler)
                dpg.add_separator()
                dpg.add_menu_item(label="Connect Selected (K)", callback=self.connect_selected)
                dpg.add_menu_item(label="Align Selected", callback=self.align_selected)
                dpg.add_menu_item(label="Align Center and Distribute Selected (Y)", callback=self.align_distribute_selected)
                dpg.add_menu_item(label="Align Edge and Distribute Selected", callback=self.align_distribute_selected_top)
                dpg.add_menu_item(label="Space Out Selected (Cmd +)", callback=self.space_out_selected)
                dpg.add_menu_item(label="Tighten Selected (Cmd -)", callback=self.tighten_selected)
                dpg.add_separator()
                dpg.add_menu_item(label="Reset Origin", callback=self.reset_node_editor_origin)
            with dpg.menu(label='Visibility'):
                dpg.add_menu_item(label="Hide Selected", callback=self.hide_selected)
                dpg.add_menu_item(label="Widget Only for Selected", callback=self.show_widget_only_for_selected)
                dpg.add_menu_item(label="Reveal Hidden", callback=self.reveal_hidden)
                dpg.add_separator()
                dpg.add_menu_item(label="Toggle Lock Position for Selected", callback=self.lock_position_for_selected)
                dpg.add_menu_item(label="Show / Hide Options for Selected", callback=self.options_for_selected)
                dpg.add_menu_item(label='Toggle Do Not Delete for Selected', callback=self.protect_selected)
                dpg.add_menu_item(label='Toggle Highlight for Selected', callback=self.highlight_selected)
                dpg.add_separator()
                dpg.add_menu_item(label="Set As Presentation", callback=self.set_presentation)
                self.presentation_edit_menu_item = dpg.add_menu_item(label="Presentation Mode", check=True, callback=self.toggle_presentation)
                dpg.add_separator()
                dpg.add_menu_item(label="Home: 100%, origin top left (H)", callback=self.home_current_editor)
                dpg.add_menu_item(label="Set Home to Current View (Option-H)", callback=self.set_home_current_editor)
                dpg.add_menu_item(label="Fit Patch to Window (Shift-H)", callback=self.fit_current_editor)
                dpg.add_menu_item(label="Fit Window to Patch (Cmd-Shift-H)", callback=self.fit_window_to_patch)
                dpg.add_separator()
                dpg.add_menu_item(label="Zoom In (Cmd + or Cmd-scroll)", callback=lambda: self.zoom_in())
                dpg.add_menu_item(label="Zoom Out (Cmd - or Cmd-scroll)", callback=lambda: self.zoom_out())
                dpg.add_menu_item(label="Actual Size (Cmd-0)", callback=lambda: self.zoom_reset())
                dpg.add_menu_item(label="(Cmd-Shift-drag on empty canvas: up in, down out)", enabled=False)


            with dpg.menu(label='Options'):
                dpg.add_menu_item(label="Show Style Editor", callback=self.show_style)
                dpg.add_menu_item(label="Show Demo", callback=self.show_demo)
                dpg.add_separator()
                self.verbose_menu_item = dpg.add_menu_item(label="verbose logging", check=True, callback=self.set_verbose)
                self.trace_menu_item = dpg.add_menu_item(label='trace', check=True, callback=self.set_trace)
                dpg.add_separator()

                self.colour_code_pins_menu_item = dpg.add_menu_item(label="Colour Code Pins", check=True,
                                                                    default_value=True,
                                                                    callback=self.set_colour_code_pines)
                self.show_active_pins_menu_item = dpg.add_menu_item(label="Show Active Pins", check=True,
                                                                    default_value=True,
                                                                    callback=self.set_show_active_pins)
                dpg.add_separator()

                dpg.add_menu_item(label='osc status', callback=self.print_osc_state)
                self.minimap_menu_item = dpg.add_menu_item(label='minimap', callback=self.show_minimap, check=True)

            with dpg.menu(label='Help'):
                dpg.add_menu_item(label='Node Browser', callback=self.open_node_browser)

    def set_trace(self):
        if self.trace_menu_item != -1:
            self.trace = dpg.get_value(self.trace_menu_item)
            self.global_trace = self.trace

    def print_osc_state(self):
        if self.osc_manager:
            self.osc_manager.print_state()

    def quit(self):
        self.do_exit = True

    def shutdown(self):
        # Every way out of the app must end here: the menu, the window's
        # close box, and Ctrl-C. Falling off the end of the script instead
        # runs a normal Python exit, whose C++ static destructors race the
        # threads that pedalboard/JUCE leave running behind a hosted plugin
        # (a segfault in 'JUCE Timer' at __cxa_finalize).
        self.do_exit = True
        # Close the audio stream first, so no callback is rendering while the
        # nodes below release their plugins and buffers. The engine can exist
        # without a sampler_engine node (any ~ object creates it), so it is
        # stopped here rather than relying on a node's cleanup.
        try:
            from dpg_system.sampler_nodes import SamplerEngineNode
            if SamplerEngineNode.engine is not None:
                SamplerEngineNode.engine.stop()
        except Exception:
            traceback.print_exc()
        # Stop daemon threads (playback workers, etc.) and release per-node
        # resources before DPG's globals start tearing down. Without this,
        # daemon threads can be killed mid-allocation by interpreter
        # finalization, corrupting the malloc heap in a way that only
        # surfaces when DPG's C++ static destructors run at __cxa_finalize.
        for editor in getattr(self, 'node_editors', []) or []:
            for node in list(getattr(editor, '_nodes', []) or []):
                try:
                    node.custom_cleanup()
                except Exception:
                    traceback.print_exc()
        # Bonsai 2 runs in a llama-server child process holding several GB of
        # weights; os._exit below skips atexit, so it is stopped here by hand.
        try:
            from dpg_system.bonsai_2_node import BonsaiServer
            BonsaiServer.shutdown_all()
        except Exception:
            pass
        try:
            dpg.stop_dearpygui()
        except Exception:
            pass
        try:
            dpg.destroy_context()
        except Exception:
            pass
        # Skip Python finalization — sidesteps races between any remaining
        # daemon threads, moderngl __del__s, and DPG's static destructors.
        os._exit(0)

    def register_nodes(self):
        register_base_nodes()

        for source_file in imported:
            register_call_name = 'register_' + source_file
            if source_file in globals():
                register_function = getattr(globals()[source_file], register_call_name)
                register_function()

    def get_variable_list(self):
        v_list = list(self.variables.keys())
        return v_list

    def get_conduit_list(self):
        c_list = list(self.conduit.keys())
        return c_list

    def update_font_scale(self, value):
        dpg.set_global_font_scale(value)

    def update_link_thickness(self, value):
        for editor in self.node_editors:
            editor.set_line_thickness(value)
        pass

    def update_gui_scale(self, value):
        for editor in self.node_editors:
            editor.scale_nodes(value)
        pass

    def add_conduit(self, conduit_name='untitled'):
        c = self.find_conduit(conduit_name)
        if c is None:
            c = Conduit(label=conduit_name)
            self.conduits[conduit_name] = c
        return c

    def find_conduit(self, conduit_name):
        if conduit_name in self.conduits:
            return self.conduits[conduit_name]
        return None

    def add_variable(self, variable_name='untitled', default_value=None, getter=None, setter=None):
        v = Variable(label=variable_name, default_value=default_value, getter=getter, setter=setter)
        self.variables[variable_name] = v
        return v

    def add_action(self, action_name, action_function):
        a = Action(label=action_name, action_function=action_function)
        self.actions[action_name] = action_function

    def find_variable(self, variable_name):
        if variable_name in self.variables:
            return self.variables[variable_name]
        return None

    def find_action(self, action_name):
        if action_name in self.actions:
            return self.actions[action_name]
        return None

    def create_node_by_name_from_file(self, node_name, pos, args=[]):
        node_model = self.node_factory_container.locate_node_by_name(node_name)
        if node_model is not None:
            new_node = self.create_node_from_model(node_model, pos, args=args, from_file=True)
            return new_node
        else:
            new_node = self.create_var_node_for_variable(node_name, pos)
            return new_node

    def create_var_node_for_variable(self, node_name, pos):
        v = self.find_variable(node_name)
        if v:
            args = [node_name]
            node_name = 'var'
            new_node = self.create_node_by_name(node_name, None, args, pos)
            return new_node
        return None

    def create_node_by_name(self, node_name, placeholder, args=[], pos=None):
        node_model = self.node_factory_container.locate_node_by_name(node_name)
        # Reading state off a deleted item raises SystemError from the DPG C
        # layer and can take the process down, so never assume the placeholder
        # is still alive.
        if placeholder and dpg.does_item_exist(placeholder.uuid):
            pos = dpg.get_item_pos(placeholder.uuid)
        if not pos:
            pos = dpg.get_mouse_pos()
        if node_model:
            new_node = self.create_node_from_model(node_model, pos, args=args)
        else:
            new_node = self.create_var_node_for_variable(node_name, pos)
        if placeholder:
            editor = placeholder.my_editor
            if editor is not None:
                editor.remove_node(placeholder)
        return new_node

    def create_node_from_model(self, model, pos, name=None, args=[], from_file=False):
        node = None
        editor = None

        # print(self, model, pos, name, args)
        try:
            node = model.create(name, args)
            editor = self.get_current_editor()
            if node is not None and editor is not None:
                node.create(editor.uuid, pos=pos, from_file=from_file)
                editor.add_node(node)
                if not from_file:
                    node.post_creation_callback()
        except Exception as e:
            # ideally create a ghost node (with connections?
            import traceback
            print('create_node_from_model', name, 'failed', e)
            traceback.print_exc()
            node = None
        return node

    def remove_frame_task(self, remove_node):
        for index, node in enumerate(self.frame_tasks):
            if node == remove_node:
                self.frame_tasks[index:] = self.frame_tasks[index + 1:]

    def get_links_into_selection(self):
        editor = self.get_current_editor()
        external_sources = []
        external_targets = []
        if editor is not None:
            node_uuids = dpg.get_selected_nodes(editor.uuid)
            for uuid in node_uuids:
                node = dpg.get_item_user_data(uuid)
                if node is not None:
                    for index, in_ in enumerate(node.inputs):
                        parents = in_.get_parents()
                        if parents is not None and len(parents) > 0:
                            for parent in parents:
                                source_output = dpg.get_item_user_data(parent.uuid)
                                source_node = source_output.node
                                if source_node.uuid not in node_uuids:
                                    external_sources.append([parent, in_, uuid, index])
                    for index, out_ in enumerate(node.outputs):
                        children = out_.get_children()
                        if children is not None and len(children) > 0:
                            for child in children:
                                dest_input = dpg.get_item_user_data(child.uuid)
                                dest_node = dest_input.node
                                if dest_node.uuid not in node_uuids:
                                    external_targets.append([child, out_, uuid, index])
        return external_sources, external_targets

    def centre_of_selection(self):
        editor = self.get_current_editor()
        if editor is not None:
            node_uuids = dpg.get_selected_nodes(editor.uuid)
            centre_acc = [0, 0]
            centre_count = 0
            for uuid in node_uuids:
                pos = dpg.get_item_pos(uuid)
                size = [dpg.get_item_width(uuid), dpg.get_item_height(uuid)]
                centre = [pos[0] + size[0] / 2, pos[1] + size[1] / 2]
                centre_acc[0] += centre[0]
                centre_acc[1] += centre[1]
                centre_count += 1
            if centre_count > 0:
                return [centre_acc[0] / centre_count, centre_acc[1] / centre_count]

    def not_focussed_on_widget(self):
        # dpg only runs item handlers for items it draws, so a widget that
        # stops being drawn while active - deleted (its patch replaced by a
        # load), hidden (presentation mode, 'show options'), or on a tab that
        # was switched away from - is never deactivated, and the stale uuid
        # would block every key command. Let it go once dpg no longer
        # reports it active.
        if self.active_widget != -1:
            try:
                still_active = (dpg.does_item_exist(self.active_widget)
                                and dpg.get_item_state(self.active_widget).get('active', False))
            except Exception:
                still_active = False
            if not still_active:
                self.active_widget = -1
        return self.active_widget == -1

    def typing_in_widget(self):
        """A widget has the keys right now - not merely the last one
        activated, which a click on the canvas does not always clear."""
        if self.not_focussed_on_widget():
            return False
        try:
            return dpg.is_item_active(self.active_widget)
        except Exception:
            return False
    
    def del_handler(self):
        if self.not_focussed_on_widget():
            editor = self.get_current_editor()
            if editor is not None and not editor.presenting:
                self.snapshot_for_undo()
                editor.delete_selected_items()

    def return_handler(self):
        self.return_pressed = True
        pass

    def place_node(self, node):
        editor = self.get_current_editor()
        if editor is None:
            return
        step = 'get_mouse_pos'
        try:
            mouse_pos = dpg.get_mouse_pos(local=False)
            step = 'snapshot_for_undo'
            self.snapshot_for_undo()
            step = 'global_pos_to_editor_pos'
            editor_mouse_pos = editor.global_pos_to_editor_pos(mouse_pos)
            step = f'node.create (label={getattr(node, "label", "?")})'
            node.create(editor.uuid, pos=editor_mouse_pos)
            step = 'add_node'
            editor.add_node(node)
        except Exception as e:
            print(f'place_node failed at step={step}: {type(e).__name__}: {e}')
            print(f'  editor.uuid={getattr(editor, "uuid", None)} '
                  f'center_panel={getattr(self, "center_panel", None)} '
                  f'origin={getattr(editor, "origin", None)} '
                  f'origin.uuid={getattr(getattr(editor, "origin", None), "uuid", None)}')
            traceback.print_exc()

    def int_handler(self):
        if self.not_focussed_on_widget():
            if self.get_current_editor() is not None and not self.get_current_editor().presenting:
                node = interface_nodes.ValueNode.factory("int", None)
                self.place_node(node)
                node.name_id = dpg.generate_uuid()
                self.set_widget_focus(node.uuid)

    def float_handler(self):
        if self.not_focussed_on_widget():
            if self.get_current_editor() is not None and not self.get_current_editor().presenting:
                node = interface_nodes.ValueNode.factory("float", None)
                self.place_node(node)
                self.set_widget_focus(node.uuid)

    def vector_handler(self):
        if self.not_focussed_on_widget():
            if self.get_current_editor() is not None and not self.get_current_editor().presenting:
                node = interface_nodes.Vector2DNode.factory("vector", None, args=['4'])
                self.place_node(node)
                self.set_widget_focus(node.uuid)

    def comment_handler(self):
        if self.not_focussed_on_widget():
            if self.get_current_editor() is not None and not self.get_current_editor().presenting:
                self.new_handler('comment')

    def toggle_handler(self):
        if self.not_focussed_on_widget():
            if self.get_current_editor() is not None and not self.get_current_editor().presenting:
                node = interface_nodes.ToggleNode.factory("toggle", None)
                self.place_node(node)

    def button_handler(self):
        if self.not_focussed_on_widget():
            if self.get_current_editor() is not None and not self.get_current_editor().presenting:
                node = interface_nodes.ButtonNode.factory("b", None)
                self.place_node(node)

    def message_handler(self):
        if self.not_focussed_on_widget():
            if self.get_current_editor() is not None and not self.get_current_editor().presenting:
                node = interface_nodes.ValueNode.factory("message", None)
                self.place_node(node)
                self.set_widget_focus(node.input.widget.uuid)

    def list_handler(self):
        if self.not_focussed_on_widget():
            if self.get_current_editor() is not None and not self.get_current_editor().presenting:
                node = interface_nodes.ValueNode.factory("list", None)
                self.place_node(node)
                self.set_widget_focus(node.input.widget.uuid)

    def options_handler(self):
        if self.not_focussed_on_widget():
            if self.get_current_editor() is not None and not self.get_current_editor().presenting:
                selected_nodes_uuids = dpg.get_selected_nodes(self.get_current_editor().uuid)
                for selected_nodes_uuid in selected_nodes_uuids:
                    node_object = dpg.get_item_user_data(selected_nodes_uuid)
                    node_object.toggle_show_hide_options()

    def help_handler(self, node=None):
        if not self.not_focussed_on_widget():
            return
        editor = self.get_current_editor()
        if editor is None or editor.presenting:
            return
        if node is None:
            selected_nodes_uuids = dpg.get_selected_nodes(editor.uuid)
            if not selected_nodes_uuids:
                return
            node = dpg.get_item_user_data(selected_nodes_uuids[0])
        if node is not None and hasattr(node, 'get_help'):
            node.get_help()

    def M_handler(self):
        if self.control_or_command_down():
            if self.get_current_editor() is not None:
                self.show_minimap()

    def Q_handler(self):
        if self.control_or_command_down():
            self.quit()

    # Cmd-C / V / X belong to a text field while one is being typed in: the
    # field does its own copy, paste and cut, and the patch must not also copy,
    # paste - or cut, deleting - the selected nodes.
    def C_handler(self):
        if self.control_or_command_down():
            if self.typing_in_widget():
                return
            if self.get_current_editor() is not None:
                self.clipboard = self.get_current_editor().copy_selection()
        else:
            if self.get_current_editor() is not None and not self.get_current_editor().presenting:
                self.comment_handler()

    def plus_handler(self):
        # With nodes selected Cmd-+ spreads them; with none it zooms in.
        if self.control_or_command_down():
            if self.nodes_are_selected():
                self.space_out_selected()
            else:
                self.zoom_in(at_pointer=True)

    def minus_handler(self):
        if self.control_or_command_down():
            if self.nodes_are_selected():
                self.tighten_selected()
            else:
                self.zoom_out(at_pointer=True)

    def nodes_are_selected(self):
        editor = self.get_current_editor()
        if editor is None:
            return False
        try:
            return len(dpg.get_selected_nodes(editor.uuid)) > 0
        except Exception:
            return False

    def space_handler(self):
        pass

    def P_handler(self):
        if self.control_or_command_down():
            if self.get_current_editor() is not None:
                self.clipboard = self.get_current_editor().patchify_selection()

    def R_handler(self):
        if self.control_or_command_down():
            if self.get_current_editor() is not None:
                self.get_current_editor().reset_origin()

    def hide_selected(self):
        if self.get_current_editor() is not None:
            selected_nodes_uuids = dpg.get_selected_nodes(self.get_current_editor().uuid)
            for selected_nodes_uuid in selected_nodes_uuids:
                node = dpg.get_item_user_data(selected_nodes_uuid)
                if node is not None:
                    node.set_visibility('hidden')

    def lock_position_for_selected(self):
        if self.get_current_editor() is not None:
            selected_nodes_uuids = dpg.get_selected_nodes(self.get_current_editor().uuid)
            for selected_nodes_uuid in selected_nodes_uuids:
                node = dpg.get_item_user_data(selected_nodes_uuid)
                node.set_draggable(not node.draggable)
                node.set_visibility(node.visibility)

    def protect_selected(self):
        if self.get_current_editor() is not None:
            selected_nodes_uuids = dpg.get_selected_nodes(self.get_current_editor().uuid)
            for selected_nodes_uuid in selected_nodes_uuids:
                node = dpg.get_item_user_data(selected_nodes_uuid)
                node.do_not_delete = not node.do_not_delete
                node.set_visibility(node.visibility)

    def highlight_selected(self):
        editor = self.get_current_editor()
        if editor is None:
            return
        nodes = [dpg.get_item_user_data(uuid) for uuid in dpg.get_selected_nodes(editor.uuid)]
        nodes = [node for node in nodes if node is not None]
        if not nodes:
            return
        self.snapshot_for_undo()
        for node in nodes:
            node.set_highlight(not node.highlighted)
        editor.modified = True

    def options_for_selected(self):
        if self.get_current_editor() is not None:
            selected_nodes_uuids = dpg.get_selected_nodes(self.get_current_editor().uuid)
            for selected_nodes_uuid in selected_nodes_uuids:
                node = dpg.get_item_user_data(selected_nodes_uuid)
                node.toggle_show_hide_options()

    def show_widget_only_for_selected(self):
        if self.get_current_editor() is not None:
            selected_nodes_uuids = dpg.get_selected_nodes(self.get_current_editor().uuid)
            for selected_nodes_uuid in selected_nodes_uuids:
                node = dpg.get_item_user_data(selected_nodes_uuid)
                # print(node)

                if node is not None:
                    node.set_visibility('widgets_only')

    def reveal_hidden(self):
        if self.get_current_editor() is not None:
            self.get_current_editor().reveal_hidden()

    def set_presentation(self):
        if self.get_current_editor() is not None:
            self.get_current_editor().remember_presentation()

    def toggle_presentation(self):
        if self.get_current_editor() is not None:
            editor = self.get_current_editor()
            if editor.presenting:
                editor.enter_edit_state()
                dpg.set_item_label(self.presentation_edit_menu_item, 'Enter Presentation Mode (E)')
            else:
                editor.enter_presentation_state()
                dpg.set_item_label(self.presentation_edit_menu_item, 'Enter Edit Mode (E)')

    def control_or_command_down(self):
        return dpg.is_key_down(dpg.mvKey_LControl) or dpg.is_key_down(dpg.mvKey_RControl) or dpg.is_key_down(dpg.mvKey_LWin) or dpg.is_key_down(dpg.mvKey_RWin)
        # return dpg.is_key_down(dpg.mvKey_ModCtrl) or dpg.is_key_down(dpg.mvKey_LWin) or dpg.is_key_down(dpg.mvKey_RWin)

    def alt_down(self):
        if hasattr(dpg, 'mvKey_LAlt'):
            return dpg.is_key_down(dpg.mvKey_LAlt) or dpg.is_key_down(dpg.mvKey_RAlt)
        else:
            return dpg.is_key_down(dpg.mvKey_Alt)

    def shift_down(self):
        if hasattr(dpg, 'mvKey_LShift'):
            return dpg.is_key_down(dpg.mvKey_LShift) or dpg.is_key_down(dpg.mvKey_RShift)
        return dpg.is_key_down(dpg.mvKey_Shift)

    def X_handler(self):
        if self.control_or_command_down():
            if self.typing_in_widget():
                return
            if self.get_current_editor() is not None:
                if not self.get_current_editor().presenting:
                    self.snapshot_for_undo()
                    self.clipboard = self.get_current_editor().cut_selection()

    def S_handler(self):
        if self.control_or_command_down():
            self.save_nodes()

    def O_handler(self):
        if self.control_or_command_down():
            self.load_nodes()
        else:
            if self.get_current_editor() is not None and not self.get_current_editor().presenting:
                self.options_handler()

    def QuestionMark_handler(self):
        if self.control_or_command_down():
            if self.get_current_editor() is not None and not self.get_current_editor().presenting:
                self.help_handler()

    def K_handler(self):
        if self.get_current_editor() is not None and not self.get_current_editor().presenting:
            if self.control_or_command_down():
                self.connect_selected()

    def Y_handler(self):
        if self.get_current_editor() is not None and not self.get_current_editor().presenting:
            if self.control_or_command_down():
                self.align_distribute_selected()

    def N_handler(self):
        if self.control_or_command_down():
            self.add_node_editor()
        else:
            if self.not_focussed_on_widget():
                if self.get_current_editor() is not None and not self.get_current_editor().presenting:
                    self.new_handler()

    def W_handler(self):
        if self.control_or_command_down():
            self.close_current_node_editor()

    def H_handler(self):
        # H: back to the view the patch opened with. Shift-H: the whole patch
        # in the window. Cmd-Shift-H: the window around the whole patch.
        # Option-H: the present view becomes home (Cmd-H is macOS's Hide).
        if self.not_focussed_on_widget():
            if self.get_current_editor() is not None and not self.get_current_editor().presenting:
                if self.alt_down() and not self.shift_down() and not self.control_or_command_down():
                    self.get_current_editor().set_home_here()
                elif self.shift_down() and self.control_or_command_down():
                    self.fit_window_to_patch()
                elif self.shift_down():
                    self.get_current_editor().fit_nodes()
                elif not self.control_or_command_down():
                    self.get_current_editor().home_nodes()

    def _push_snapshot(self, stack):
        editor = self.get_current_editor()
        if editor is None or editor.presenting:
            return None
        try:
            snap = editor.capture_snapshot()
            stack.append((editor, snap))
            if len(stack) > self.undo_stack_max:
                stack.pop(0)
            return editor
        except Exception as e:
            print(f'_push_snapshot failed: {e}')
            return None

    def snapshot_for_undo(self):
        # New edit branches the timeline — any pending redo is discarded.
        self.redo_stack.clear()
        self._push_snapshot(self.undo_stack)

    def _speculative_snapshot_for_undo(self):
        # Push undo without clearing redo. Used when an edit *might* happen
        # (e.g. mouse-down before we know if a drag occurred). The matching
        # commit path is responsible for clearing redo once the edit is confirmed.
        self._push_snapshot(self.undo_stack)

    def _property_widget_for(self, widget_uuid):
        """The PropertyWidget drawn as widget_uuid, and whether it is an
        option, or (None, False)."""
        try:
            item = dpg.get_item_user_data(widget_uuid)
        except Exception:
            return None, False
        node = item if isinstance(item, Node) else getattr(item, 'node', None)
        if node is None:
            return None, False
        for ports, is_option in ((list(node.inputs) + list(node.properties), False),
                                 (list(node.options), True)):
            for port in ports:
                widget = getattr(port, 'widget', None)
                if widget is not None and not isinstance(widget, str) \
                        and widget_uuid in getattr(widget, 'uuids', ()):
                    return widget, is_option
        return None, False

    def _push_undo_step(self, editor, step):
        self.undo_stack.append((editor, step))
        if len(self.undo_stack) > self.undo_stack_max:
            self.undo_stack.pop(0)

    def snapshot_for_widget_edit(self, widget_uuid):
        editor = self.get_current_editor()
        if editor is None or editor.presenting:
            return
        # The click went to a widget, so it is not a node drag.
        self._pending_drag_snapshot = None
        try:
            before = dpg.get_value(widget_uuid)
        except Exception:
            before = None
        widget, is_option = self._property_widget_for(widget_uuid)
        if widget is not None and not is_option:
            # Recorded now, pushed on commit if the value changed.
            try:
                whole = _WidgetEdit(widget, None)
                whole.value = whole.read()
            except Exception:
                whole = None
            self._pending_widget_edit = (editor, widget_uuid, before, whole)
            return
        # Options can rebuild a node (inputs, outputs, links), which a
        # widget value alone can't undo: keep the whole-patch snapshot.
        self._speculative_snapshot_for_undo()
        self._pending_widget_edit = (editor, widget_uuid, before, None)

    def commit_widget_edit_snapshot(self):
        if self._pending_widget_edit is None:
            return
        editor, widget_uuid, before, step = self._pending_widget_edit
        self._pending_widget_edit = None
        try:
            after = dpg.get_value(widget_uuid)
        except Exception:
            after = None
        if before == after:
            # No actual edit — discard the speculative snapshot if it's still on top.
            if step is None and self.undo_stack and self.undo_stack[-1][0] is editor:
                self.undo_stack.pop()
        else:
            # Real edit confirmed — branches the timeline, drop pending redo.
            self.redo_stack.clear()
            if step is not None:
                self._push_undo_step(editor, step)

    def Z_handler(self):
        if not self.control_or_command_down():
            return
        if not self.not_focussed_on_widget():
            return
        if self.shift_down():
            self._do_redo()
        else:
            self._do_undo()

    def _do_undo(self):
        if not self.undo_stack:
            return
        editor, snap = self.undo_stack[-1]
        if editor is None:
            self.undo_stack.pop()
            return
        if isinstance(snap, _WidgetEdit):
            self.undo_stack.pop()
            self._swap_widget_edit(editor, snap, self.redo_stack)
            return
        # Save current state to redo before mutating.
        try:
            current = editor.capture_snapshot()
            self.redo_stack.append((editor, current))
            if len(self.redo_stack) > self.undo_stack_max:
                self.redo_stack.pop(0)
        except Exception as e:
            print(f'undo: failed to capture redo snapshot: {e}')
        self.undo_stack.pop()
        try:
            editor.apply_snapshot(snap)
        except Exception as e:
            print(f'undo apply_snapshot failed: {e}')

    def _do_redo(self):
        if not self.redo_stack:
            return
        editor, snap = self.redo_stack[-1]
        if editor is None:
            self.redo_stack.pop()
            return
        if isinstance(snap, _WidgetEdit):
            self.redo_stack.pop()
            self._swap_widget_edit(editor, snap, self.undo_stack)
            return
        # Save current state to undo before mutating (without clearing redo).
        try:
            current = editor.capture_snapshot()
            self.undo_stack.append((editor, current))
            if len(self.undo_stack) > self.undo_stack_max:
                self.undo_stack.pop(0)
        except Exception as e:
            print(f'redo: failed to capture undo snapshot: {e}')
        self.redo_stack.pop()
        try:
            editor.apply_snapshot(snap)
        except Exception as e:
            print(f'redo apply_snapshot failed: {e}')

    def _swap_widget_edit(self, editor, step, other_stack):
        """Put a widget back, leaving its present value on other_stack."""
        try:
            if not step.alive():
                return
            other_stack.append((editor, _WidgetEdit(step.widget, step.read())))
            if len(other_stack) > self.undo_stack_max:
                other_stack.pop(0)
            step.apply()
        except Exception as e:
            print(f'undo widget edit failed: {e}')

    def home_current_editor(self):
        if self.get_current_editor() is not None:
            self.get_current_editor().home_nodes()

    def set_home_current_editor(self):
        if self.get_current_editor() is not None and not self.get_current_editor().presenting:
            self.get_current_editor().set_home_here()

    def fit_current_editor(self):
        if self.get_current_editor() is not None:
            self.get_current_editor().fit_nodes()

    # The smallest window fit_window_to_patch will make, in pixels.
    fit_window_minimum = (480, 320)

    def fit_window_to_patch(self, tries=3):
        """Size the window to the patch at the zoom it is at: the canvas
        just holds the patch and the fit margin around it. Kept on the
        screen - moved left or up if it would run off - and if the patch is
        too big for the screen at this zoom, the window takes what the
        screen allows and the patch is zoomed to fit it."""
        editor = self.get_current_editor()
        if editor is None:
            return
        if not editor.rects_settled():
            if tries > 0:
                self.queue_main_thread_call(self.fit_window_to_patch, tries - 1)
            return
        box = editor.patch_box()
        if box is None:
            return
        left, top, canvas_width, canvas_height = editor.screen_rect()
        client_width = dpg.get_viewport_client_width()
        client_height = dpg.get_viewport_client_height()
        margin = editor.fit_margin
        # Everything around the canvas - menu, tabs, borders - stays as it is.
        width = box[2] - box[0] + 2 * margin + (client_width - canvas_width)
        height = box[3] - box[1] + 2 * margin + (client_height - canvas_height)
        width = max(width, self.fit_window_minimum[0])
        height = max(height, self.fit_window_minimum[1])

        cut = self.place_window(width, height)
        if cut:
            # Once the new size is laid out, zoom the patch into it.
            def later(frames):
                if frames > 0:
                    self.queue_main_thread_call(later, frames - 1)
                elif editor in self.node_editors:
                    editor.fit_nodes()
            later(3)
        else:
            # The canvas's top left does not move with the window's size.
            editor.pan_nodes(left + margin - box[0], top + margin - box[1])

    def place_window(self, width, height):
        """Give the window content `width` x `height`, kept on the screen it
        is on: made smaller if the screen is, and moved left or up if it
        would run off the right or bottom. True if it had to be made smaller
        than asked. Without a screen to go by, just the size."""
        x, y = dpg.get_viewport_pos()
        cut = False
        area = self._screen_area()
        if area is not None:
            (s_left, s_top, s_width, s_height), title = area
            if width > s_width:
                width, cut = s_width, True
            if height > s_height - title:
                height, cut = s_height - title, True
            # dpg's viewport position is the top left of the content, under
            # the title bar.
            x = min(max(x, s_left), s_left + s_width - width)
            y = min(max(y, s_top + title), s_top + s_height - height)
        dpg.set_viewport_width(int(width))
        dpg.set_viewport_height(int(height))
        if area is not None:
            dpg.set_viewport_pos([int(x), int(y)])
        return cut

    def _screen_area(self):
        """((left, top, width, height), title bar height) of the usable
        screen the window is on, or None if it cannot be found."""
        area = mac_gestures.window_screen_area()
        if area is not None:
            return area
        try:
            # Elsewhere, the monitor whose work area holds the window's top
            # left - never the primary by default, which would drag a window
            # off a second screen.
            import glfw
            x, y = dpg.get_viewport_pos()
            for monitor in glfw.get_monitors() or []:
                s_left, s_top, s_width, s_height = glfw.get_monitor_workarea(monitor)
                if s_left <= x < s_left + s_width and s_top <= y < s_top + s_height:
                    return (s_left, s_top, s_width, s_height), 30
        except Exception:
            pass
        return None

    def V_handler(self):
        if self.control_or_command_down():
            if self.typing_in_widget():
                return
            self.paste_selected()
        else:
            if self.get_current_editor() is not None and not self.get_current_editor().presenting:
                self.vector_handler()

    def D_handler(self):
        if self.control_or_command_down():
            if self.not_focussed_on_widget():
                if self.get_current_editor() is not None and not self.get_current_editor().presenting:
                    self.snapshot_for_undo()
                    self.get_current_editor().duplicate_selection()

    def E_handler(self):
        if self.control_or_command_down():
            if self.get_current_editor() is not None:
                self.toggle_presentation()

    def duplicate_handler(self):
        if self.get_current_editor() is not None and not self.get_current_editor().presenting:
            if self.not_focussed_on_widget():
                self.get_current_editor().duplicate_selection()

    def patchify_handler(self):
        if self.get_current_editor() is not None and not self.get_current_editor().presenting:
            self.get_current_editor().patchify_selection()

    def cut_selected(self):
        if self.not_focussed_on_widget():
            if self.get_current_editor() is not None and not self.get_current_editor().presenting:
                self.get_current_editor().cut_selection()

    def copy_selected(self):
        if self.not_focussed_on_widget():
            if self.get_current_editor() is not None and not self.get_current_editor().presenting:
                self.get_current_editor().copy_selection()

    def mouse_down_handler(self):
        from dpg_system.node import ResizeHandle, _get_resize_handle_dragging_theme
        self._note_node_raise()
        hovered = self.hovered_item
        if isinstance(hovered, ResizeHandle):
            rh = hovered
            if dpg.does_item_exist(rh.uuid) and dpg.is_item_hovered(rh.uuid) and dpg.does_item_exist(rh.target_uuid):
                self.resize_drag = rh
                self.resize_start_mouse = dpg.get_mouse_pos(local=False)
                w = dpg.get_item_width(rh.target_uuid) or 0
                h = dpg.get_item_height(rh.target_uuid) or 0
                self.resize_start_size = (w, h)
                dpg.bind_item_theme(rh.uuid, _get_resize_handle_dragging_theme())
                return
        if self.control_or_command_down() and self.shift_down() and dpg.is_mouse_button_down(0):
            # Cmd-Shift-drag on empty canvas zooms (Cmd-click alone still
            # switches modes). On a cord it belongs to the cord, which
            # Cmd-Shift-drag moves to another outlet - and either way,
            # holding shift is not a request to switch modes.
            self.start_zoom_drag()
            return
        if self.control_or_command_down():
            # Only a click on empty canvas switches modes; on a node the
            # modifier belongs to the node (selection, the widget itself).
            if self.node_under_mouse() is None:
                self.toggle_presentation()
        else:
            editor = self.get_current_editor()
            if editor is not None and not editor.presenting:
                if self.alt_down():
                    # Resolve a help target now, but defer the tab switch
                    # until mouse-up. If we open the help tab on mouse-down,
                    # DPG keeps tracking a drag on the clicked node across
                    # the switch — the mouse travels to the help-tab close
                    # button, and when the user returns to the original
                    # editor, DPG snaps the node to the far-away cursor.
                    target = getattr(hovered, 'node', hovered)
                    if target is None or not hasattr(target, 'get_help'):
                        selected = dpg.get_selected_nodes(editor.uuid)
                        if selected:
                            target = dpg.get_item_user_data(selected[0])
                    if target is not None and hasattr(target, 'get_help'):
                        self._pending_help_target = (target, dpg.get_mouse_pos(local=False))
                else:
                    # Speculative undo capture for node drags. DPG handles node movement
                    # internally with no callback, so we snapshot now and rollback on
                    # mouse-up if no node actually moved.
                    # Only positions now; the snapshot waits for mouse-up and
                    # is taken only if something moved (a whole-patch
                    # snapshot on every click stretched the audio callback).
                    try:
                        positions = self._node_position_fingerprint(editor)
                        self._pending_drag_snapshot = (editor, positions)
                    except Exception as e:
                        print(f'drag capture setup failed: {e}')
                        self._pending_drag_snapshot = None
            self.dragging_created_nodes = False

    def _note_node_raise(self):
        """imnodes raised the clicked node if the click selected it rather
        than going to one of its widgets; follow it in the child order."""
        try:
            node = self.node_under_mouse()
            if node is None:
                return
            editor = self.get_current_editor()
            if node.uuid not in dpg.get_selected_nodes(editor.uuid):
                return
            if self._subtree_active(node.uuid):
                return
            editor.raise_node(node.uuid)
        except Exception as e:
            print(f'node raise check failed: {e}')

    @classmethod
    def _subtree_active(cls, uuid):
        for children in dpg.get_item_children(uuid).values():
            for child in children:
                if dpg.get_item_state(child).get('active', False):
                    return True
                if cls._subtree_active(child):
                    return True
        return False

    def _node_position_fingerprint(self, editor):
        return tuple((n.uuid, *dpg.get_item_pos(n.uuid)) for n in editor._nodes)

    def mouse_up_handler(self, sender=None, app_data=None, user_data=None):
        self.end_zoom_drag()
        if self._pending_help_target is not None:
            target, down_pos = self._pending_help_target
            self._pending_help_target = None
            try:
                up_pos = dpg.get_mouse_pos(local=False)
                dx = up_pos[0] - down_pos[0]
                dy = up_pos[1] - down_pos[1]
                if dx * dx + dy * dy <= 25:  # ≤5px = click, not drag
                    self.help_handler(node=target)
            except Exception as e:
                print(f'help fire on mouse-up failed: {e}')
        if self.resize_drag is not None:
            from dpg_system.node import _get_resize_handle_theme
            rh = self.resize_drag
            if dpg.does_item_exist(rh.uuid):
                dpg.bind_item_theme(rh.uuid, _get_resize_handle_theme())
            self.resize_drag = None
        if self._pending_drag_snapshot is not None:
            editor, before = self._pending_drag_snapshot
            self._pending_drag_snapshot = None
            try:
                after = self._node_position_fingerprint(editor)
                if after != before and not editor.presenting:
                    # Real drag: snapshot the patch as it was before it, which
                    # is now with the moved nodes back where they started.
                    snap = editor.capture_snapshot(
                        positions={uuid: (x, y) for uuid, x, y in before})
                    self._push_undo_step(editor, snap)
                    self.redo_stack.clear()
            except Exception as e:
                print(f'drag commit check failed: {e}')

    def drag_create_nodes(self):
        if self._zoom_drag is not None:
            self.follow_zoom_drag()
            return
        if self.resize_drag is not None:
            if not dpg.is_mouse_button_down(0):
                from dpg_system.node import _get_resize_handle_theme
                rh = self.resize_drag
                if dpg.does_item_exist(rh.uuid):
                    dpg.bind_item_theme(rh.uuid, _get_resize_handle_theme())
                self.resize_drag = None
            else:
                mp = dpg.get_mouse_pos(local=False)
                dx = mp[0] - self.resize_start_mouse[0]
                dy = mp[1] - self.resize_start_mouse[1]
                rh = self.resize_drag
                # The item is sized on screen, at the zoom; the option that
                # remembers it - and is saved with the patch - is at 100%.
                zoom = self.current_zoom() if rh.zoom_aware else 1.0
                def remember(option, size):
                    if option is not None:
                        option.set(max(1, int(round(size / zoom))))
                if dpg.does_item_exist(rh.target_uuid):
                    new_w = self.resize_start_size[0]
                    new_h = self.resize_start_size[1]
                    if rh.square:
                        delta = dx if abs(dx) >= abs(dy) else dy
                        new_size = max(20, int(self.resize_start_size[0] + delta))
                        new_w = new_size
                        new_h = new_size
                        dpg.set_item_width(rh.target_uuid, new_size)
                        dpg.set_item_height(rh.target_uuid, new_size)
                        for extra_uuid in rh.extra_target_uuids:
                            if dpg.does_item_exist(extra_uuid):
                                dpg.set_item_width(extra_uuid, new_size)
                                dpg.set_item_height(extra_uuid, new_size)
                        if rh.sync_width and dpg.does_item_exist(rh.uuid):
                            dpg.set_item_width(rh.uuid, new_size)
                        if rh.sync_height and dpg.does_item_exist(rh.uuid):
                            dpg.set_item_height(rh.uuid, new_size)
                        remember(rh.width_option, new_size)
                    else:
                        if 'x' in rh.axis:
                            new_w = max(20, int(self.resize_start_size[0] + dx))
                            dpg.set_item_width(rh.target_uuid, new_w)
                            for extra_uuid in rh.extra_target_uuids:
                                if dpg.does_item_exist(extra_uuid):
                                    dpg.set_item_width(extra_uuid, new_w)
                            if rh.sync_width and dpg.does_item_exist(rh.uuid):
                                dpg.set_item_width(rh.uuid, new_w)
                            remember(rh.width_option, new_w)
                        if 'y' in rh.axis:
                            new_h = max(20, int(self.resize_start_size[1] + dy))
                            dpg.set_item_height(rh.target_uuid, new_h)
                            for extra_uuid in rh.extra_target_uuids:
                                if dpg.does_item_exist(extra_uuid):
                                    dpg.set_item_height(extra_uuid, new_h)
                            if rh.sync_height and dpg.does_item_exist(rh.uuid):
                                dpg.set_item_height(rh.uuid, new_h)
                            remember(rh.height_option, new_h)
                    if rh.on_resize is not None:
                        try:
                            # at 100%, as the options are
                            rh.on_resize(new_w / zoom, new_h / zoom)
                        except Exception as e:
                            print(f'resize handle on_resize failed: {e}')
        if self.dragging_created_nodes:
            if dpg.is_mouse_button_down(0):
                self.dragging_created_nodes = False
            else:
                mouse_pos = dpg.get_mouse_pos()
                delta = [0, 0]
                delta[0] = mouse_pos[0] - self.dragging_ref[0]
                delta[1] = mouse_pos[1] - self.dragging_ref[1]
                for node_uuid in self.created_nodes:
                    node = self.created_nodes[node_uuid]
                    start = self.drag_starts[node_uuid]
                    dest = [0, 0]
                    dest[0] = start[0] + delta[0]
                    dest[1] = start[1] + delta[1]
                    dpg.set_item_pos(node.uuid, dest)

    def set_widget_focus(self, widget_uuid):
        if dpg.does_item_exist(widget_uuid):
            dpg.focus_item(widget_uuid)
            self.focussed_widget = widget_uuid

    # def mouse_drag_handler(self):
    #     print('dragged', self.active_widget)

    def key_handler(self, sender, app_data, user_data):
        from dpg_system.interface_nodes import KeyNode
        for node in KeyNode.node_list:
            node.key_down(app_data)

    def key_release_handler(self, sender, app_data, user_data):
        from dpg_system.interface_nodes import KeyNode
        for node in KeyNode.node_list:
            node.key_up(app_data)

    pan_step = 60

    def up_handler(self):
        if self.control_or_command_down() and self.not_focussed_on_widget():
            editor = self.get_current_editor()
            if editor is not None and not editor.presenting:
                editor.pan_nodes(0, self.pan_step)
                return
        handled = False
        hovered = self.hovered_item
        if hovered is not None:
            uuid = hovered.uuid
            if dpg.does_item_exist(uuid):
                if dpg.is_item_hovered(uuid):
                    handled = True
                    hovered.node.increment_widget(hovered)
                    if hovered.callback is not None:
                        hovered.callback_because_edit()
        if not handled:
            if not self.not_focussed_on_widget():
                if dpg.does_item_exist(self.active_widget):
                    widget = dpg.get_item_user_data(self.active_widget)
                    if widget is not None:
                        if widget.node is not None:
                            widget.node.increment_widget(widget)
                            if widget.callback is not None:
                                widget.callback_because_edit()

    def create_gui(self):
        pass

    def down_handler(self):
        if self.control_or_command_down() and self.not_focussed_on_widget():
            editor = self.get_current_editor()
            if editor is not None and not editor.presenting:
                editor.pan_nodes(0, -self.pan_step)
                return
        handled = False
        hovered = self.hovered_item
        if hovered is not None:
            uuid = hovered.uuid
            if dpg.does_item_exist(uuid):
                if dpg.is_item_hovered(uuid):
                    handled = True
                    hovered.node.decrement_widget(hovered)
                    if hovered.callback is not None:
                        hovered.callback_because_edit()
        if not handled:
            if not self.not_focussed_on_widget():
                if dpg.does_item_exist(self.active_widget):
                    widget = dpg.get_item_user_data(self.active_widget)
                    if widget is not None:
                        if widget.node is not None:
                            widget.node.decrement_widget(widget)
                            if widget.callback is not None:
                                widget.callback_because_edit()

    def left_handler(self):
        if self.control_or_command_down() and self.not_focussed_on_widget():
            editor = self.get_current_editor()
            if editor is not None and not editor.presenting:
                editor.pan_nodes(self.pan_step, 0)

    def right_handler(self):
        if self.control_or_command_down() and self.not_focussed_on_widget():
            editor = self.get_current_editor()
            if editor is not None and not editor.presenting:
                editor.pan_nodes(-self.pan_step, 0)


    def new_handler(self, name=None):
        if self.get_current_editor() is not None and not self.get_current_editor().presenting:
            editor = self.get_current_editor()
            if name is not None:
                node_model = NodeFactory('new_node', PlaceholderArgsNode.factory, data=None)
                mouse_pos = dpg.get_mouse_pos(local=False)
                editor_mouse_pos = editor.global_pos_to_editor_pos(mouse_pos)
                if node_model:
                    new_node = Node.app.create_node_from_model(node_model, editor_mouse_pos, args=[name])
                    return
            if self.not_focussed_on_widget():
                node = PlaceholderNameNode.factory("New Node", None)
                self.place_node(node)
                # mouse_pos = dpg.get_mouse_pos(local=False)
                # editor_mouse_pos = editor.global_pos_to_editor_pos(mouse_pos)
                # node.create(editor.uuid, pos=editor_mouse_pos)
                # editor.add_node(node)
                self.set_widget_focus(node.name_property.widget.uuid)

    def update(self):
        pass

    def connect_link(self, links_container, index, link_index, node_editor_uuid):
        source_node = None
        dest_node = None
        link_container = links_container[link_index]
        new_link = link_container

        source_node_loaded_uuid = link_container['source_node']
        if source_node_loaded_uuid in self.created_nodes:
            source_node = self.created_nodes[source_node_loaded_uuid]
            new_link['source_node'] = source_node.uuid
        dest_node_loaded_uuid = link_container['dest_node']
        if dest_node_loaded_uuid in self.created_nodes:
            dest_node = self.created_nodes[dest_node_loaded_uuid]
            new_link['dest_node'] = dest_node.uuid
        if source_node is not None and dest_node is not None:
            source_output_name = ''
            source_output_index = link_container['source_output_index']
            if 'source_output_name' in link_container:
                source_output_name = link_container['source_output_name']
            dest_input_index = link_container['dest_input_index']
            dest_input_name = ''
            if 'dest_input_name' in link_container:
                dest_input_name = link_container['dest_input_name']
            # An outlet removed from a node moves those after it down: a saved
            # index can now be past the end, and the name below still finds it.
            if source_output_index >= len(source_node.outputs) and source_output_name != '':
                source_output_index = 0
            if source_output_index < len(source_node.outputs):
                source_output = source_node.outputs[source_output_index]
                found_output = True
                if source_output_name != '':
                    found_output = False
                    if source_output.get_label() != source_output_name:
                        # Search the outputs, not the inputs. Searching the
                        # wrong list could only ever fail to find the outlet --
                        # or worse, match an input that happens to share its
                        # name and bind the link to it -- so a saved outlet
                        # whose index had moved fell through to the
                        # single-outlet fallback below and was lost.
                        for index, output in enumerate(source_node.outputs):
                            if output.get_label() == source_output_name:
                                source_output_index = index
                                source_output = output
                                found_output = True
                                break
                        if not found_output:
                            #  check archive of names
                            for index, output in enumerate(source_node.outputs):
                                if source_output_name in output.name_archive:
                                    source_output_index = index
                                    source_output = output
                                    found_output = True
                                    break
                        if not found_output:
                            if len(source_node.outputs) == 1:
                                source_output_index = 0
                                source_output = source_node.outputs[0]
                                found_output = True
                    else:
                        found_output = True

                # An index past the end still finds its input by name: a node
                # that has lost inlets since the patch was saved keeps the
                # cords to the ones that remain.
                if dest_input_index < len(dest_node.inputs) or dest_input_name != '':
                    dest_input = dest_node.inputs[dest_input_index] if dest_input_index < len(dest_node.inputs) else None
                    found_input = True
                    if dest_input_name != '':
                        found_input = False
                        if dest_input is None or dest_input.get_label() != dest_input_name:
                            for index, input in enumerate(dest_node.inputs):
                                if input.get_label() == dest_input_name:
                                    dest_input_index = index
                                    dest_input = input
                                    found_input = True
                                    break
                            if not found_input:
                                for index, input in enumerate(dest_node.inputs):
                                    if dest_input_name in input.name_archive:
                                        dest_input_index = index
                                        dest_input = input
                                        found_input = True
                                        break
                            if not found_input:
                                if len(dest_node.inputs) == 1:
                                    dest_input_index = 0
                                    dest_input = dest_node.inputs[0]
                                    found_input = True
                        else:
                            found_input = True

                    if found_output and found_input:
                        source_output.add_child(dest_input, node_editor_uuid)
                    else:
                        if not found_output:
                            print('could not locate output', source_output_name, 'in', source_node)
                        if not found_input:
                            print('could not locate input', dest_input_name, 'in', dest_node)
        return new_link

    def load_from_file(self, path):
        self.loading = True
        self.loaded_patcher_nodes = []
        self.links_containers = {}
        self.created_nodes = {}
        main_editor = None
        if len(self.node_editors) == 0:
            self.add_node_editor()
        hold_current_editor = self.current_node_editor
        parent_tab = self.get_current_tab()
        try:
            with open(path, 'r') as f:
                p = Path(path)
                patch_name = p.stem
                # patch_name = sp.stem
                # patch_name = path.split('/')[-1]
                # if '.' in patch_name:
                #     parts = patch_name.split('.')
                #     if len(parts) == 2:
                #         if parts[1] == 'json':
                #             patch_name = parts[0]
                file_container = portable_paths.expand(json.load(f))

                patch_count = 0
                if 'patches' in file_container:
                    patches_container = file_container['patches']
                    patch_count = len(patches_container)

                patch_assign = {}
                available_editors = {}

                for editor_index, editor in enumerate(self.node_editors):
                    if editor is not None:
                        if editor.num_nodes <= 1:
                            available_editors[len(list(available_editors.keys()))] = (editor_index, editor)
                for i in range(patch_count):
                    if len(list(available_editors.keys())) > 0:
                        patch_assign[i] = available_editors[0]
                        del available_editors[0]
                    else:
                        patch_assign[i] = (len(self.node_editors), self.add_node_editor())

                if 'patches' in file_container:
                    self.patches_path = path
                    self.patches_name = patch_name
                    self.add_to_recent(patch_name, path)

                    patches_container = file_container['patches']
                    patch_count = len(patch_assign)
                    for index, patch_index in enumerate(patches_container):
                        nodes_container = patches_container[patch_index]
                        if len(patch_assign) > 0:
                            editor_index, editor = patch_assign[patch_count - index - 1]
                        else:
                            editor = None
                        if editor is not None:
                            self.current_node_editor = editor_index
                            editor.load_(nodes_container)
                            if editor.loaded_parent_node_uuid == -1:
                                # the top-level patch saves back to this file
                                editor.file_path = path
                                if main_editor is None:
                                    main_editor = self.current_node_editor

                else:  # single patch
                    if self.fresh_patcher:
                        if len(patch_assign) > 0:
                            editor_index, editor = patch_assign[0]
                            self.current_node_editor = editor_index
                        else:
                            editor = self.get_current_editor()
                            if editor.num_nodes > 1:
                                self.add_node_editor()
                                # self.current_node_editor = len(self.node_editors) - 1
                        main_editor = self.current_node_editor
                    else:
                        if self.get_current_editor() is None:
                            self.add_node_editor()
                            main_editor = self.current_node_editor
                            # self.current_node_editor = len(self.node_editors) - 1
                    self.add_to_recent(patch_name, path)
                    self.select_tab(self.tabs[self.current_node_editor])
                    # dpg.set_value(self.tab_bar, self.tabs[self.current_node_editor])
                    self.get_current_editor().load_(file_container, path, patch_name)

                for node_editor_uuid in self.links_containers:
                    links_container = self.links_containers[node_editor_uuid]
                    for index, link_index in enumerate(links_container):
                        self.connect_link(links_container, index, link_index, node_editor_uuid)
                        # source_node = None
                        # dest_node = None
                        # link_container = links_container[link_index]
                        # source_node_loaded_uuid = link_container['source_node']
                        # if source_node_loaded_uuid in self.created_nodes:
                        #     source_node = self.created_nodes[source_node_loaded_uuid]
                        # dest_node_loaded_uuid = link_container['dest_node']
                        # if dest_node_loaded_uuid in self.created_nodes:
                        #     dest_node = self.created_nodes[dest_node_loaded_uuid]
                        # if source_node is not None and dest_node is not None:
                        #     source_output_index = link_container['source_output_index']
                        #     dest_input_index = link_container['dest_input_index']
                        #     if source_output_index < len(source_node.outputs):
                        #         source_output = source_node.outputs[source_output_index]
                        #         if dest_input_index < len(dest_node.inputs):
                        #             dest_input = dest_node.inputs[dest_input_index]
                        #             source_output.add_child(dest_input, node_editor_uuid)

                for uuid in self.created_nodes:
                    node = self.created_nodes[uuid]
                    if node is not None:
                        node.post_load_callback()
                for uuid in self.created_nodes:
                    node = self.created_nodes[uuid]
                    node.loaded_uuid = -1
                for editor in self.node_editors:
                    editor.loaded_uuid = -1
                    editor.loaded_parent_node_uuid = -1
                # now reorder deeper subpatchers?

        except Exception as exc_:
            print('load failed while loading', self.currently_loading_patch_name, self.currently_loading_node_name)
            traceback.print_exception(exc_)

        if main_editor is not None:
            self.current_node_editor = main_editor
        self.select_editor_tab(self.current_node_editor)
        self.loading = False

    def load_nodes(self):
        self.load('', fresh_patcher=True)

    def load_nodes_in_patcher(self):
        fresh = False
        if len(self.patchers) == 0:
            fresh = True
        self.load('', fresh_patcher=fresh)

    def clear_recent(self):
        self.recent_files = {}
        with open(self.project_name + '_recent_patchers.json', 'w') as f:
            json.dump(self.recent_files, f, indent=4)
        self.update_recent_menu()

    def add_to_recent(self, name, path):
        if name in self.recent_files:
            self.recent_files[name] = path
        elif len(self.recent_files) >= 10:
            keys = list(self.recent_files.keys())
            del self.recent_files[keys[0]]
            self.recent_files[name] = path
        else:
            self.recent_files[name] = path
        with open(self.project_name + '_recent_patchers.json', 'w') as f:
            json.dump(self.recent_files, f, indent=4)
        self.update_recent_menu()

    def update_recent_menu(self):
        names = list(self.recent_files.keys())
        for i in range(10):
            if i < len(self.recent_files):
                dpg.configure_item(self.recent_menus[i], label=names[i], show=True)
            else:
                dpg.configure_item(self.recent_menus[i], show=False)

    def load(self, path='', fresh_patcher=True):
        if path != '':
            if self.get_current_editor() is None:
                self.add_node_editor()
            elif fresh_patcher:
                editor = self.get_current_editor()
                if editor.num_nodes > 1:
                    self.add_node_editor()
            if self.get_current_editor() is not None:
                self.get_current_editor().load(path)
                return
        try:
            self.fresh_patcher = fresh_patcher
            LoadDialog(self, default_path='patches', callback=self.load_patches_callback, extensions=['.json'])
        except Exception as e:
            print('error loading file')
        # self.active_widget = -1

    def load_patches_callback(self, load_path):
        if load_path != '':
            self.load_from_file(load_path)
        else:
            print('no file chosen')

    def load_example(self):
        self.active_widget = 1
        self.fresh_patcher = True
        LoadDialog(self, default_path='examples', callback=self.load_patches_callback, extensions=['.json'])

    def save_as_nodes(self):
        self.save('patches')

    def save_as_help(self):
        help_path = Path('dpg_system') / 'help'
        self.save(str(help_path.resolve()))

    def save_internal(self, path):
        self.save_patch(path)
        if self.saving_to_lib:
            self.register_patcher(Node.app.patches_name)
            self.saving_to_lib = False

    def save_to_library(self):
        patch_path = Path('dpg_system') / 'patch_library'
        if not os.path.exists(patch_path):
            os.makedirs(patch_path)
        if os.path.exists(patch_path):
            self.saving_to_lib = True
            self.save('', default_directory=str(patch_path))
            self.patchers.append(self.patches_name)

    def save_nodes(self):
         if self.get_current_editor() is not None:
            if exists(self.get_current_editor().file_path):
                self.save_internal(self.get_current_editor().file_path)
            else:
                self.save_as_nodes()

    def save_as_patches(self):
        self.save_patches('')

    def connect_selected(self):
        self.get_current_editor().connect_selected()

    def paste_selected(self):
        if self.clipboard is not None:
            self.snapshot_for_undo()
            self.clear_remembered_ids()
            self.get_current_editor().paste(self.clipboard)
        else:
            print('clipboard is empty')

    def align_selected(self):
        if self.get_current_editor() is not None:
            self.get_current_editor().align_selected()

    def space_out_selected(self):
        if self.get_current_editor() is not None:
            self.get_current_editor().align_and_distribute_selected(align=-2, spread_factor=1.1)

    def tighten_selected(self):
        if self.get_current_editor() is not None:
            self.get_current_editor().align_and_distribute_selected(align=-2, spread_factor=0.9)

    def align_distribute_selected(self):
        if self.get_current_editor() is not None:
            self.get_current_editor().align_and_distribute_selected(0)

    def align_distribute_selected_top(self):
        if self.get_current_editor() is not None:
            self.get_current_editor().align_and_distribute_selected(-1)

    def reset_node_editor_origin(self):
        if self.get_current_editor() is not None:
            self.get_current_editor().reset_origin()

    def show_style(self):
        dpg.show_style_editor()

    def show_demo(self):
        dpg.show_imgui_demo()

    def save_with_path(self, sender, data):
        if self.get_current_editor() is not None:
            filename = os.sep.join(data)
            for i in open(filename, "rt"):
                self.get_current_editor().save(filename)

    def save(self, default_directory='patches'):
        default_name = 'untitled.json'
        editor = self.get_current_editor()
        if editor and hasattr(editor, 'patch_name') and editor.patch_name:
            name = editor.patch_name
            if not name.endswith('.json'):
                name += '.json'
            default_name = name
        SaveDialog(self, default_path=default_directory, callback=self.save_file_callback, extensions=['.json'], default_filename=default_name)

    def save_file_callback(self, save_path):
        if save_path != '':
            self.save_internal(save_path)
        else:
            print('no file chosen')

    def save_patches(self, path=''):
        SaveDialog(self, default_path='patches', callback=self.save_patches_callback, extensions=['.json'])

    def save_patches_callback(self, save_path):
        if save_path != '':
            self.save_setup(save_path)
        else:
            print('no file chosen')

    def add_frame_task(self, dest):
        if dest not in self.frame_tasks:
            self.frame_tasks.append(dest)

    def queue_main_thread_call(self, fn, *args, **kwargs):
        """Queue a callable to run on the main thread on the next frame.
        Safe to call from any thread. Useful for off-thread workers (file
        dialogs, network handlers) that need to invoke dpg APIs or trigger
        node logic without racing the main render loop."""
        with self._main_thread_calls_lock:
            self._main_thread_calls.append((fn, args, kwargs))

    def register_node(self, label, factory, data=None):
        self.node_factory_container.add_node_factory(NodeFactory(label, factory, data))
        self.node_list.append(label)

    def select_tab(self, which_tab):
        dpg.set_value(self.tab_bar, which_tab)

    def select_editor_tab(self, which_editor):
        if 0 <= which_editor < len(self.tabs):
            self.select_tab(self.tabs[which_editor])

    def get_current_tab(self):
        return dpg.get_value(self.tab_bar)

    def set_current_tab_title(self, title):
        if len(self.tabs) > self.current_node_editor:
            dpg.configure_item(self.tabs[self.current_node_editor], label=title)

    def set_tab_title(self, tab_index, title):
        if len(self.tabs) > tab_index >= 0:
            dpg.configure_item(self.tabs[tab_index], label=title)

    def set_editor_tab_title(self, editor, name):
        for index, ed in enumerate(self.node_editors):
            if ed is editor:
                self.set_tab_title(index, name)

    def select_editor(self, editor, restore_size=True):
        if editor in self.node_editors:
            index = self.node_editors.index(editor)
            self.current_node_editor = index
            self.select_tab(self.tabs[index])
            if restore_size:
                self.restore_window_size(editor)

    # Every patch resizes the one window to its own saved size as it loads,
    # and nothing put it back: close a help patch and the patch underneath
    # came back at the help patch's size, mostly hidden. So the current patch
    # notes the window size each frame -- before any callback runs, so a load
    # or close in this frame cannot have changed it yet -- along with the
    # order patches were visited in, and closing one goes back to the last
    # patch visited, at the size it was shown at.
    def remember_window_size(self):
        editor = self.get_current_editor()
        if editor is None:
            return
        editor.window_size = (dpg.get_viewport_width(), dpg.get_viewport_height())
        if not self.editor_history or self.editor_history[-1] is not editor:
            if editor in self.editor_history:
                self.editor_history.remove(editor)
            self.editor_history.append(editor)

    def restore_window_size(self, editor):
        size = getattr(editor, 'window_size', None)
        if size is not None and size != (dpg.get_viewport_width(), dpg.get_viewport_height()):
            self.place_window(size[0], size[1])

    def return_to_previous_editor(self):
        self.editor_history = [e for e in self.editor_history if e in self.node_editors]
        if self.editor_history:
            self.select_editor(self.editor_history[-1])

    def open_node_browser(self):
        # Back to the top page, replacing whatever browser page is open.
        leaving = None
        for editor in self.node_editors:
            if os.path.join('help', 'browser') in str(editor.file_path) and editor.patch_name != 'nodes':
                leaving = editor
                break
        basic_nodes.HelpLinkNode.open_page('nodes', leaving=leaving)

    def selected_tab(self):
        chosen_tab_uuid = dpg.get_value(self.tab_bar)
        # The tab's position, not its user_data: user_data is the index the tab
        # had when it was created, and closing an earlier tab never renumbers
        # it -- so after any close, clicking a later tab selected the wrong
        # editor.
        if chosen_tab_uuid in self.tabs:
            chosen_tab_index = self.tabs.index(chosen_tab_uuid)
        else:
            chosen_tab_index = dpg.get_item_user_data(chosen_tab_uuid)
        self.current_node_editor = chosen_tab_index
        if self.get_current_editor() is not None:
            dpg.set_value(self.minimap_menu_item, self.get_current_editor().mini_map)
            self.get_current_editor().bind_theme()
            # each patch comes back at the window size it was last shown at
            self.restore_window_size(self.get_current_editor())

    def remove_node_editor(self, stale_editor):
        if stale_editor is None:
            return
        for i, editor in enumerate(self.node_editors):
            if editor == stale_editor:
                if editor.modified:
                    self.save_as_nodes()
                if stale_editor.parent_patcher is not None:
                    stale_editor.parent_patcher.subpatches.remove(stale_editor)
                editor.remove_all_nodes()
                stale_tab = self.tabs[i]
                self.tabs.remove(stale_tab)
                dpg.delete_item(stale_tab)
                del editor
                self.node_editors.remove(stale_editor)
                if self.current_node_editor >= len(self.node_editors):
                    self.current_node_editor = len(self.node_editors) - 1
                break

    def clear_default_patch(self):
        if self.get_current_editor() is not None:
            patch = self.get_current_editor()
            if patch.file_path != '':
                default_patcher_dict = {}
                default_patcher_dict['path'] = ''
                with open(self.project_name + '_default_patcher.json', 'w') as f:
                    json.dump(default_patcher_dict, f, indent=4)

    def set_as_default_patch(self):
        if self.get_current_editor() is not None:
            patch = self.get_current_editor()
            if patch.file_path != '':
                default_patcher_path = patch.file_path
                default_patcher_dict = {}
                default_patcher_dict['path'] = default_patcher_path
                with open(self.project_name + '_default_patcher.json', 'w') as f:
                    json.dump(portable_paths.contract(default_patcher_dict), f, indent=4)

    def open_default_patch(self):
        if os.path.exists(self.project_name + '_default_patcher.json'):
            with open(self.project_name + '_default_patcher.json', 'r') as f:
                default_patcher_dict = portable_paths.expand(json.load(f))
                if 'path' in default_patcher_dict:
                    default_patcher_path = default_patcher_dict['path']
                    if default_patcher_path != '' and default_patcher_path is not None:
                        self.load_from_file(default_patcher_path)
                        return True
        return False

    def close_current_node_editor(self):
        # don't close node editor if it is a subpatcher
        if self.get_current_editor() is not None:
            patcher = self.get_current_editor()
            if patcher.parent_patcher is None:
                self.remove_node_editor(self.get_current_editor())
                # If no editors remain, create a fresh empty one
                if len(self.node_editors) == 0:
                    self.add_node_editor()
                else:
                    self.return_to_previous_editor()

    def add_node_editor(self):
        editor_name = 'patch ' + str(self.new_patcher_index)
        self.new_patcher_index += 1
        with dpg.tab(label=editor_name, parent=self.tab_bar, user_data=len(self.tabs)) as tab:
            self.tabs.append(tab)
            panel_uuid = dpg.generate_uuid()
            with dpg.group(id=panel_uuid):
                new_editor = NodeEditor()
                if editor_name is not None:
                    new_editor.patch_name = editor_name
                self.node_editors.append(new_editor)
                self.node_editors[len(self.node_editors) - 1].create(panel_uuid)
                self.current_node_editor = len(self.node_editors) - 1
                self.center_panel = panel_uuid
                self.select_tab(tab)
        return new_editor

    def start(self):
        dpg.set_viewport_title("Patchers")
        self.node_editors = [NodeEditor()]

        with dpg.window() as main_window:
            global dpg_app
            if opengl_active:
                glfw.init()
                self.window_context = glfw.get_current_context()
            self.main_window_id = main_window
            dpg.bind_item_theme(main_window, self.chrome_theme)
            dpg.add_spacer(height=14)
            with dpg.tab_bar(callback=self.selected_tab) as self.tab_bar:
                with dpg.tab(label='patch ' + str(self.new_patcher_index), user_data=len(self.tabs)) as tab:
                    self.new_patcher_index += 1
                    self.tabs.append(tab)
                    with dpg.group(id=self.center_panel):
                        self.node_editors[0].create(self.center_panel)
                        with dpg.handler_registry():
                            # dpg.add_mouse_drag_handler(callback=self.mouse_drag_handler)
                            dpg.add_key_press_handler(callback=self.key_handler)
                            dpg.add_key_release_handler(callback=self.key_release_handler)
                            dpg.add_key_press_handler(dpg.mvKey_Up, callback=self.up_handler)
                            dpg.add_key_press_handler(dpg.mvKey_Down, callback=self.down_handler)
                            dpg.add_key_press_handler(dpg.mvKey_Left, callback=self.left_handler)
                            dpg.add_key_press_handler(dpg.mvKey_Right, callback=self.right_handler)
                            dpg.add_key_press_handler(dpg.mvKey_I, callback=self.int_handler)
                            dpg.add_key_press_handler(dpg.mvKey_F, callback=self.float_handler)
                            dpg.add_key_press_handler(dpg.mvKey_T, callback=self.toggle_handler)
                            dpg.add_key_press_handler(dpg.mvKey_B, callback=self.button_handler)
                            dpg.add_key_press_handler(dpg.mvKey_M, callback=self.message_handler)
                            dpg.add_key_press_handler(dpg.mvKey_L, callback=self.list_handler)
                            dpg.add_key_press_handler(dpg.mvKey_Q, callback=self.Q_handler)

                            dpg.add_key_press_handler(dpg.mvKey_E, callback=self.E_handler)
                            dpg.add_key_press_handler(dpg.mvKey_D, callback=self.D_handler)
                            dpg.add_key_press_handler(dpg.mvKey_C, callback=self.C_handler)
                            dpg.add_key_press_handler(dpg.mvKey_V, callback=self.V_handler)
                            dpg.add_key_press_handler(dpg.mvKey_X, callback=self.X_handler)
                            dpg.add_key_press_handler(dpg.mvKey_W, callback=self.W_handler)
                            dpg.add_key_press_handler(dpg.mvKey_O, callback=self.O_handler)
                            dpg.add_key_press_handler(dpg.mvKey_Slash, callback=self.QuestionMark_handler)
                            dpg.add_key_press_handler(dpg.mvKey_S, callback=self.S_handler)
                            dpg.add_key_press_handler(dpg.mvKey_N, callback=self.N_handler)
                            dpg.add_key_press_handler(dpg.mvKey_K, callback=self.K_handler)
                            dpg.add_key_press_handler(dpg.mvKey_Y, callback=self.Y_handler)
                            dpg.add_key_press_handler(dpg.mvKey_P, callback=self.P_handler)
                            dpg.add_key_press_handler(dpg.mvKey_R, callback=self.R_handler)
                            dpg.add_key_press_handler(dpg.mvKey_H, callback=self.H_handler)
                            dpg.add_key_press_handler(dpg.mvKey_Z, callback=self.Z_handler)
                            dpg.add_key_press_handler(dpg.mvKey_Plus, callback=self.plus_handler)
                            dpg.add_key_press_handler(dpg.mvKey_Minus, callback=self.minus_handler)
                            dpg.add_key_press_handler(dpg.mvKey_Spacebar, callback=self.space_handler)

                            dpg.add_key_press_handler(dpg.mvKey_Back, callback=self.del_handler)
                            dpg.add_key_press_handler(dpg.mvKey_Return, callback=self.return_handler)
                            dpg.add_key_press_handler(dpg.mvKey_0, callback=self.zero_handler)
                            dpg.add_mouse_wheel_handler(callback=self.zoom_wheel_handler)
                            dpg.add_mouse_move_handler(callback=self.drag_create_nodes)
                            dpg.add_mouse_click_handler(callback=self.mouse_down_handler)
                            dpg.add_mouse_release_handler(callback=self.mouse_up_handler)

        dpg.set_primary_window(main_window, True)
        dpg.show_viewport()
        self.open_default_patch()

    def set_dpg_gl_context(self):
        if opengl_active:
            hold_context = glfw.get_current_context()
            glfw.make_context_current(self.window_context)
            return hold_context
        return None

    def restore_gl_context(self, held_context):
        if held_context:
            glfw.make_context_current(held_context)

    def run_loop(self):
        import dpg_system.gl_nodes
        elapsed = 0
        do_gl = False
        do_osc_async = False
        if 'gl_nodes' in globals():
            do_gl = True
        if 'osc_nodes' in globals():
            do_osc_async = True

        while dpg.is_dearpygui_running():
            try:
                if not self.pausing:
                    hold_context = None
                    if not self.gl_on_separate_thread:
                        hold_context = self.set_dpg_gl_context()

                    now = time.perf_counter()
                    self.remember_window_size()
                    for node_editor in self.node_editors:
                        node_editor.frame_shift_check()
                    self.follow_space_pan()
                    self.trace_indent = ''
                    if self.trace:
                        print()
                        print('cycle:', self.frame_number)
                    for task in self.frame_tasks:
                        if task.created:
                            if self.trace:
                                self.trace_indent = ''
                                print('node \'' + task.label + '\': frame task')
                            try:
                                task.frame_task()
                            except Exception as exc_:
                                print(f"Exception in frame_task for node '{task.label}':")
                                traceback.print_exception(exc_)
                    for node_editor in self.node_editors:
                        if node_editor.is_first_frame:
                            node_editor.first_frame()
                    # Option-drag fine adjustment on sliders: before the
                    # callbacks, and before the frame that sees a press.
                    SliderFineDrag.poll()
                    # Status lines refit to their node's width now and then.
                    StatusLabel.poll()
                    # Port tooltips, a few per frame after nodes are made.
                    HelpTooltips.poll()
                    jobs = dpg.get_callback_queue()  # retrieves and clears queue
                    try:
                        dpg.run_callbacks(jobs)
                    except Exception as exc_:
                        print('Exception in DPG callback:')
                        traceback.print_exception(exc_)
                    # Drain cross-thread main-thread calls (file dialogs, etc.).
                    with self._main_thread_calls_lock:
                        pending_calls = self._main_thread_calls
                        self._main_thread_calls = []
                    for fn, fn_args, fn_kwargs in pending_calls:
                        try:
                            fn(*fn_args, **fn_kwargs)
                        except Exception as exc_:
                            print('Exception in queued main-thread call:')
                            traceback.print_exception(exc_)
                    self.frame_number += 1
                    self.frame_variable.set(self.frame_number)
                    self.frame_clock_conduit.transmit('bang')
                    self.frame_time_variable.set(elapsed)
                    if do_osc_async:
                        osc_nodes.OSCThreadingSource.osc_manager.relay_pending_messages()
                    for node_editor in self.node_editors:
                        node_editor.reset_pins()
                    self.render_count += 1
                    dpg.render_dearpygui_frame()
                    for node_editor in self.node_editors:
                        try:
                            node_editor.flush_raises(self.render_count)
                        except Exception as exc_:
                            print('Exception reordering nodes:')
                            traceback.print_exception(exc_)
                    if not self.global_trace:
                        self.trace = False
                    then = time.perf_counter()

                    #  openGL separate thread?
                    if not self.gl_on_separate_thread:
                        if opengl_active:
                            if do_gl:
                                dpg_system.gl_nodes.GLContextNode.maintenance_loop()
                            self.restore_gl_context(hold_context)

                    elapsed = then - now

                if self.do_exit:
                    self.shutdown()
                    return

            except Exception as exc_:
                print('run_loop exception:')
                traceback.print_exception(exc_)
                continue

        # The viewport's close box ends the loop without setting do_exit;
        # it needs the same orderly teardown as the menu's quit.
        self.shutdown()

