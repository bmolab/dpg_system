# import dearpygui.dearpygui as dpg
import dearpygui.dearpygui as dpg
import math
import numpy as np
from dpg_system.conversion_utils import *
import json
from typing import List, Any, Callable, Union, Tuple, Optional, Dict, Set, Type, TypeVar, cast
from rapidfuzz import fuzz, process as fuzz_process
import sys
import os
import threading
import time
import textwrap
import weakref
import collections
from pathlib import Path


def node_zoom(node) -> float:
    """The zoom of the patcher a node sits in; 1.0 when it has none."""
    editor = getattr(node, 'my_editor', None) if node is not None else None
    return getattr(editor, 'zoom', 1.0) if editor is not None else 1.0


def zoomed_size(node, size):
    """A size given at 100%, as drawn in the node's patcher."""
    zoom = node_zoom(node)
    if zoom == 1.0 or size is None or size <= 0:
        return size
    return max(1, int(round(size * zoom)))


def zoomed_font(node, font):
    """A font given at 100%, as drawn in the node's patcher."""
    app = getattr(node, 'app', None)
    if app is None or not hasattr(app, 'zoomed_font'):
        return font
    return app.zoomed_font(font, node_zoom(node))


def _tidy(value):
    """A saved coordinate: whole when it is whole, else to a thousandth."""
    value = round(float(value), 3)
    return int(value) if value == int(value) else value


def scale_item_size(uuid, ratio, exact, keys=('width', 'height')):
    """Scale an item's configured size by `ratio`, for a patcher zoom change.

    Each size is scaled from what the item has NOW, so a width a node set for
    itself (a combo sized to its items, a text box the user widened) zooms as
    faithfully as one that came from widget_width. `exact` keeps the unrounded
    size between steps, so zooming in and back out lands where it started
    rather than drifting a pixel a step; it is dropped for any size someone
    else has changed in the meantime. Zero means 'automatic' and is left alone.
    """
    if uuid is None or not dpg.does_item_exist(uuid):
        return
    config = dpg.get_item_configuration(uuid)
    remembered = exact.setdefault(uuid, {})
    changes = {}
    for key in keys:
        current = config.get(key)
        if not current or current <= 0:
            continue
        size = remembered.get(key)
        if size is None or int(round(size)) != current:
            size = float(current)
        size *= ratio
        remembered[key] = size
        changes[key] = max(1, int(round(size)))
    if changes:
        dpg.configure_item(uuid, **changes)


_tight_group_theme = None
_resize_handle_theme = None
_resize_handle_dragging_theme = None


def _get_tight_group_theme():
    global _tight_group_theme
    if _tight_group_theme is None or not dpg.does_item_exist(_tight_group_theme):
        spacing = [2, 4]
        with dpg.theme() as _tight_group_theme:
            with dpg.theme_component(dpg.mvAll):
                item = dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, spacing[0], spacing[1],
                                           category=dpg.mvThemeCat_Core)
        # Tight rows are inside nodes, so this spacing follows the zoom too.
        if Node.app is not None and hasattr(Node.app, 'register_scalable_style'):
            Node.app.register_scalable_style(item, spacing)
            Node.app.scale_node_styles(Node.app.current_zoom())
    return _tight_group_theme


def _get_resize_handle_theme():
    global _resize_handle_theme
    if _resize_handle_theme is None or not dpg.does_item_exist(_resize_handle_theme):
        with dpg.theme() as _resize_handle_theme:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_Button, (65, 22, 90, 200), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (133, 52, 165, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (200, 80, 240, 255), category=dpg.mvThemeCat_Core)
    return _resize_handle_theme


def _get_resize_handle_dragging_theme():
    global _resize_handle_dragging_theme
    if _resize_handle_dragging_theme is None or not dpg.does_item_exist(_resize_handle_dragging_theme):
        with dpg.theme() as _resize_handle_dragging_theme:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_Button, (200, 80, 240, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (200, 80, 240, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (200, 80, 240, 255), category=dpg.mvThemeCat_Core)
    return _resize_handle_dragging_theme


# Pin themes — built once per process, shared by every NodeInput and NodeOutput.
# Previously each pin instance created its own six themes because the guard
# flag was per-instance, leaking 6 themes per pin.
_pin_active_theme = None
_pin_active_array_theme = None
_pin_active_tensor_theme = None
_pin_active_list_theme = None
_pin_active_string_theme = None
_pin_active_bang_theme = None


def _make_pin_theme(color):
    with dpg.theme() as theme:
        with dpg.theme_component(0):
            dpg.add_theme_color(dpg.mvNodeCol_Pin, color, category=dpg.mvThemeCat_Nodes)
    return theme


def _get_pin_active_theme():
    global _pin_active_theme
    if _pin_active_theme is None or not dpg.does_item_exist(_pin_active_theme):
        _pin_active_theme = _make_pin_theme((153, 212, 255))
    return _pin_active_theme


def _get_pin_active_array_theme():
    global _pin_active_array_theme
    if _pin_active_array_theme is None or not dpg.does_item_exist(_pin_active_array_theme):
        _pin_active_array_theme = _make_pin_theme((0, 255, 0))
    return _pin_active_array_theme


def _get_pin_active_tensor_theme():
    global _pin_active_tensor_theme
    if _pin_active_tensor_theme is None or not dpg.does_item_exist(_pin_active_tensor_theme):
        _pin_active_tensor_theme = _make_pin_theme((255, 0, 0))
    return _pin_active_tensor_theme


def _get_pin_active_list_theme():
    global _pin_active_list_theme
    if _pin_active_list_theme is None or not dpg.does_item_exist(_pin_active_list_theme):
        _pin_active_list_theme = _make_pin_theme((255, 0, 255))
    return _pin_active_list_theme


def _get_pin_active_string_theme():
    global _pin_active_string_theme
    if _pin_active_string_theme is None or not dpg.does_item_exist(_pin_active_string_theme):
        _pin_active_string_theme = _make_pin_theme((255, 128, 0))
    return _pin_active_string_theme


def _get_pin_active_bang_theme():
    global _pin_active_bang_theme
    if _pin_active_bang_theme is None or not dpg.does_item_exist(_pin_active_bang_theme):
        _pin_active_bang_theme = _make_pin_theme((255, 255, 0))
    return _pin_active_bang_theme


class ResizeHandle:
    def __init__(self, uuid, target_uuid, axis='x', width_option=None, height_option=None,
                 sync_width=False, sync_height=True, square=False, extra_target_uuids=None,
                 on_resize=None, zoom_aware=False):
        self.uuid = uuid
        self.target_uuid = target_uuid
        self.axis = axis
        self.width_option = width_option
        self.height_option = height_option
        self.sync_width = sync_width
        self.sync_height = sync_height
        self.square = square
        self.extra_target_uuids = list(extra_target_uuids) if extra_target_uuids else []
        self.on_resize = on_resize
        # Set where the owner draws at the patcher's zoom: the size it is
        # told to remember is then the size at 100%, as a patch stores it.
        # Families that have not been through that yet keep the old reading.
        self.zoom_aware = zoom_aware


# Width, in pixels, at which hover text wraps onto a new line.
TOOLTIP_WRAP = 420

# Every tooltip container made by this module. A tooltip is a child item of
# the widget it belongs to, so anything that walks a node's items to measure
# it (StatusLabel) must step over these: a shown tooltip is a visible item
# far to the right, and would make the node look as wide as its text.
TOOLTIP_ITEMS = set()


def attach_label_tooltip(port, text, delay=0.5):
    """Hover text on a port drawn as its name only (an outlet, or an inlet
    with no widget). Does nothing until the name has been drawn; set it
    through the port's tooltip, and HelpTooltips puts it on after create."""
    target = getattr(port, 'label_uuid', None)
    if target is None or not dpg.does_item_exist(target):
        return
    tip = getattr(port, 'label_tooltip_text_uuid', None)
    if tip is not None and dpg.does_item_exist(tip):
        dpg.set_value(tip, text or '')
        return
    if not text:
        return
    with dpg.tooltip(parent=target, delay=delay) as tooltip:
        port.label_tooltip_text_uuid = dpg.add_text(text, wrap=TOOLTIP_WRAP)
    TOOLTIP_ITEMS.add(tooltip)


class HelpTooltips:
    """Hover text on every port, from code or from the node's help page.

    A port's own tooltip (add_input(..., tooltip=...), or set_tooltip in
    code) wins. Otherwise the text is the help page's description of that
    port, read from help/tooltips.json, which help/tools/make_tooltips.py
    builds from the INPUTS and OUTPUTS sections of the help pages.

    Tooltips are put on a few at a time, after the node exists, from the main
    loop (poll). Creating one costs time in proportion to every item in the
    app, so making them while a patch loads would make big patches load
    quadratically slower.
    """
    _table = None
    _queue = collections.deque()
    budget = 0.002  # seconds of tooltip creation per frame

    @classmethod
    def table(cls):
        if cls._table is None:
            path = Path(__file__).parent / 'help' / 'tooltips.json'
            try:
                with open(path) as f:
                    cls._table = json.load(f)
            except Exception as e:
                print('could not read help/tooltips.json:', e)
                cls._table = {}
        return cls._table

    @staticmethod
    def port_name(label):
        # '###in' hides its label; 'freq##2' shows 'freq'. A few nodes label
        # a port with a number.
        label = '' if label is None else str(label)
        if label.startswith('#'):
            return label.lstrip('#')
        return label.split('##')[0]

    @classmethod
    def schedule(cls, node):
        # Hover text is a nicety: nothing here may stop a node being made.
        try:
            cls._schedule(node)
        except Exception as e:
            print(f"tooltips for '{node.label}' skipped:", e)

    @classmethod
    def _schedule(cls, node):
        try:
            page = cls.table().get(node.help_stem(), {})
        except Exception:
            page = {}
        shared = page.get('*', {})
        own = page.get(node.label, {})

        def from_help(kind, name):
            text = own.get(kind, {}).get(name)
            return text if text is not None else shared.get(kind, {}).get(name)

        for port in node.ordered_elements:
            if isinstance(port, NodeOutput):
                kind, label, widget = 'out', port.get_save_label(), None
            elif isinstance(port, NodeInput):
                kind, label, widget = 'in', port.get_label(), port.widget
            elif isinstance(port, NodeProperty):
                kind, label, widget = 'in', port.label, port.widget
            else:
                continue
            text = port.tooltip or from_help(kind, cls.port_name(label))
            if text:
                cls._queue.append((port, widget, text))

    @classmethod
    def poll(cls):
        if not cls._queue:
            return
        start = time.perf_counter()
        while cls._queue and time.perf_counter() - start < cls.budget:
            port, widget, text = cls._queue.popleft()
            try:
                if widget is not None:
                    # Already given one in code (set_tooltip): that one stays.
                    if not widget.tooltip_text and dpg.does_item_exist(widget.uuid):
                        widget.set_tooltip(text)
                elif port.label_tooltip_text_uuid is None:
                    attach_label_tooltip(port, text)
            except Exception:
                # A widget kind that takes no tooltip, or a node deleted
                # while its tooltips were waiting: it just goes without.
                pass


class NodeOutput:
    # Hover text written in code (add_output(..., tooltip=...)); it wins over
    # the help page's description of this outlet.
    tooltip = None
    label_tooltip_text_uuid = None

    def __init__(self, label: str = "output", node=None, pos=None):
        self.uuid = -1
        self._label = label
        self.label_uuid = None
        self._children = []  # output attributes
        self.links = []
        self.pos = pos
        self.node = node
        self.output_always = True
        self.new_output = False
        self.output_type = None
        self.name_archive = []
        # a node that writes readouts into its outlet labels (t.info) sets
        # this to the outlet's real name, so saved links use it and reconnect
        self.save_name = None
        self.sent_type = None
        self.sent_bang = False

    def get_label(self) -> str:
        return self._label

    def get_save_label(self) -> str:
        return self.save_name if self.save_name is not None else self._label

    def set_tooltip(self, text, delay=None):
        self.tooltip = text
        attach_label_tooltip(self, text)

    def set_label(self, name: str) -> None:
        self._label = name
        if self.label_uuid is None:
            self.label_uuid = dpg.add_text(self._label)
        else:
            dpg.set_value(self.label_uuid, self._label)

    def set_visibility(self, visibility_state: str = 'show_all') -> None:
        if visibility_state == 'show_all':
            if self.node.do_not_delete:
                print('node output protected')
                dpg.bind_item_theme(self.uuid, theme=Node.app.do_not_delete_theme)
            else:
                dpg.bind_item_theme(self.uuid, theme=Node.app.global_theme)
        elif visibility_state == 'widgets_only':
            dpg.bind_item_theme(self.uuid, theme=Node.app.invisible_theme)
        else:
            dpg.bind_item_theme(self.uuid, theme=Node.app.invisible_theme)

    def add_child(self, child: 'NodeInput', parent: int) -> None:
        link_uuid = dpg.add_node_link(self.uuid, child.uuid, parent=parent)
        # print('added link', link_uuid, self.uuid, child.uuid, self.node.label)
        child.set_parent(self)
        self._children.append(child)
        self.links.append(link_uuid)
        dpg.set_item_user_data(link_uuid, [self, child])

    def remove_links(self) -> None:
        for child in self._children:
            child.remove_parent(self)
        for link in self.links:
            if dpg.does_item_exist(link):
                dpg.delete_item(link)
        self.links = []
        self._children = []

    def remove_link(self, link: int, child: 'NodeInput') -> None:
        # print('remove_link')
        if link in self.links:
            if dpg.does_item_exist(link):
                self.links.remove(link)
        if child in self._children:
            self._children.remove(child)
        child.remove_parent(self)
        dpg.delete_item(link)

    def remove_child(self, child: 'NodeInput') -> None:
        for kid in self._children:
            if kid == child:
                self._children.remove(kid)
                break

    def set_value(self, data: Any) -> Any:
        # Inline to break the circular import: basic_nodes.py imports Node from this module.
        # After the first call this is a sys.modules dict lookup + getattr, not a re-execution.
        from dpg_system.basic_nodes import print_info
        if data is not None:
            self.new_output = True
            for child in self._children:
                if Node.app.trace:
                    print(Node.app.trace_indent, end='')
                    print('node \'' + self.node.label + '\' output ', end='')
                    if self.get_label() != '':
                        print('\'' + self.get_label() + '\' -> ', end='')
                    type_string, value_string = print_info(input_=data)
                    print(type_string, end='')
                    if len(value_string) > 0:
                        print(':' + value_string, end='')
                    print(' -> node \'' + child.node.label + '\' input', end='')
                    if child.get_label() != '':
                        print(' \'' +  child.get_label() + '\'')
                    else:
                        print()
                    child.receive_data(data)
                else:
                    child.receive_data(data)

            self.sent_type = type(data)
            if self.sent_type == str and data == 'bang':
                self.sent_bang = True
            else:
                self.sent_bang = False

        return data

    def send(self, data: Optional[Any] = None, no_trigger=False) -> None:  # called every time
        if data is None:
            self.send_internal(no_trigger)
        elif self.set_value(data) is not None:
            self.send_internal(no_trigger)
        self.new_output = False

    def send_internal(self, no_trigger=False) -> None:
        if self.output_always or self.new_output:
            if Node.app.show_active_pins and self.node.visibility == 'show_all' and not self.node.presenting() and dpg.does_item_exist(self.uuid):
                try:
                    theme = _get_pin_active_theme()
                    if Node.app.color_code_pins:
                        t = self.sent_type
                        if t is np.ndarray:
                            theme = _get_pin_active_array_theme()
                        elif torch_available and t is torch.Tensor:
                            theme = _get_pin_active_tensor_theme()
                        elif t is list:
                            theme = _get_pin_active_list_theme()
                        elif t is str:
                            theme = _get_pin_active_bang_theme() if self.sent_bang else _get_pin_active_string_theme()
                    Node.app.get_current_editor().flash_pin(self.uuid, theme)
                except Exception as e:
                    print(f"NodeOutput pin theme error (node='{self.node.label}'): {e}")
            if not no_trigger:
                for child in self._children: # we want to be able to step debug...dialog
                    self.send_to_one_child(child)

    def send_to_one_child(self, child: 'NodeInput') -> None:
        child.node.active_input = child
        if Node.app.trace:
            if child.triggers_execution or child.callback is not None:
                print(Node.app.trace_indent, end='')
                if child.triggers_execution:
                    print('node \'' + child.node.label + '\' execute')
                else:
                    print('node', child.node.label, 'input', child.get_label(), 'callback')
        child.trigger()
        child.node.active_input = None

    # would be called to make a step. App must record the node, output and which_child for next step
    # if returns -1, then step has to know how to move to next bit of code that causes output.
    # maybe just suspend the main thread? and continue on step to next output point
    def step_output(self, which_child) -> int:
        if which_child < len(self._children):
            child = self._children[which_child]
            self.send_to_one_child(child)
            which_child += 1
            if which_child >= len(self._children):
                return -1
            return which_child
        else:
            return -1

    def create(self, parent: int) -> None:
        if self.pos is not None:
            with dpg.node_attribute(parent=parent, attribute_type=dpg.mvNode_Attr_Output,
                                    user_data=self, pos=self.pos) as self.uuid:
                self.label_uuid = dpg.add_text(self._label)
        else:
            with dpg.node_attribute(parent=parent, attribute_type=dpg.mvNode_Attr_Output,
                                    user_data=self) as self.uuid:
                self.label_uuid = dpg.add_text(self._label)

    def get_children(self) -> List['NodeInput']:
        return self._children

    def save(self, output_container: Dict[str, Any]) -> None:
        output_container['name'] = self._label
        output_container['id'] = self.uuid
        children = {}
        for index, child in enumerate(self._children):
            children[index] = child.uuid
        output_container['children'] = children


class NodeIntOutput(NodeOutput):
    def __init__(self, label: str = "output", node=None, pos=None):
        super().__init__(label, node, pos)
        self.output_type = int

    def send(self, data: Optional[Any] = None) -> None:
        if data is None:
            super().send()
        elif type(data) is int:
            super().send(data)
        else:
            super().send(any_to_int(data))

    def set_value(self, data: Any) -> int:
        int_data = any_to_int(data)
        super().set_value(int_data)
        return int_data


class NodeFloatOutput(NodeOutput):
    def __init__(self, label: str = "output", node=None, pos=None):
        super().__init__(label, node, pos)
        self.output_type = float

    def send(self, data: Optional[Any] = None) -> None:
        if data is None:
            super().send()
        elif type(data) is float:
            super().send(data)
        else:
            super().send(any_to_float(data))

    def set_value(self, data: Any) -> float:
        float_data = any_to_float(data)
        super().set_value(float_data)
        return float_data


class NodeBoolOutput(NodeOutput):
    def __init__(self, label: str = "output", node=None, pos=None):
        super().__init__(label, node, pos)
        self.output_type = bool

    def send(self, data: Optional[Any] = None) -> None:
        if data is None:
            super().send()
        elif type(data) is bool:
            super().send(data)
        else:
            super().send(any_to_bool(data))

    def set_value(self, data: Any) -> bool:
        bool_data = any_to_bool(data)
        super().set_value(bool_data)
        return bool_data


class NodeListOutput(NodeOutput):
    def __init__(self, label: str = "output", node=None, pos=None):
        super().__init__(label, node, pos)
        self.output_type = list

    def send(self, data: Optional[Any] = None) -> None:
        if data is None:
            super().send()
        elif type(data) is list:
            super().send(data)
        else:
            # if len(list_data) == 1 and type(data) is str:
            #     super().send(data)
            # else:
            super().send(any_to_list(data))

    def set_value(self, data: Any) -> Union[str, List[Any]]:
        list_data = any_to_list(data)
        if len(list_data) == 1 and isinstance(data, str):
            super().set_value(data)
            return data
        else:
            super().set_value(list_data)
            return list_data

class NodeStringOutput(NodeOutput):
    def __init__(self, label: str = "output", node=None, pos=None):
        super().__init__(label, node, pos)
        self.output_type = str
        self.strip_returns = True

    def set_strip_returns(self, value: bool) -> None:
        self.strip_returns = value

    def send(self, data: Optional[Any] = None) -> None:
        if data is not None:
            string_data = any_to_string(data, strip_returns=self.strip_returns)
            super().send(string_data)
        else:
            super().send()

    def set_value(self, data: Any) -> str:
        string_data = any_to_string(data, strip_returns=self.strip_returns)
        super().set_value(string_data)
        return string_data


class NodeArrayOutput(NodeOutput):
    def __init__(self, label: str = "output", node=None, pos=None):
        super().__init__(label, node, pos)
        self.output_type = np.ndarray

    def send(self, data: Optional[Any] = None) -> None:
        if data is None:
            super().send()
        elif type(data) is np.ndarray:
            super().send(data)
        else:
            super().send(any_to_array(data))

    def set_value(self, data: Any) -> np.ndarray:
        array_value = any_to_array(data)
        super().set_value(array_value)
        return array_value


class NodeTensorOutput(NodeOutput):
    def __init__(self, label: str = "output", node=None, pos=None):
        super().__init__(label, node, pos)
        self.output_type = torch.Tensor if torch_available else None

    def send(self, data: Optional[Any] = None) -> None:
        if data is None or not torch_available:
            super().send()
        elif type(data) is torch.Tensor:
            super().send(data)
        else:
            super().send(any_to_tensor(data))
    def set_value(self, data: Any) -> Optional[torch.Tensor]:
        if torch_available:
            tensor_value = any_to_tensor(data)
            super().set_value(tensor_value)
            return tensor_value


class NodeDisplay:
    def __init__(self, label: str = "", uuid=None, node=None, width=80):
        self.uuid = dpg.generate_uuid()
        self.callback = None
        self.user_data = None
        self.node = node
        self.submit_callback = None

    def create(self, parent: int) -> None:
        self.node_attribute = dpg.node_attribute(parent=parent, attribute_type=dpg.mvNode_Attr_Static, user_data=self, id=self.uuid)
        with self.node_attribute:
            if self.submit_callback is not None:
                self.submit_callback()
            if self.callback is not None:
                dpg.set_item_callback(self.widget.uuid, self.callback)
                dpg.set_item_user_data(self.widget.uuid, self.user_data)

    def set_visibility(self, visibility_state: str = 'show_all') -> None:
        if visibility_state == 'show_all':
            if self.node.do_not_delete:
                dpg.bind_item_theme(self.uuid, theme=Node.app.do_not_delete_theme)
            else:
                dpg.bind_item_theme(self.uuid, theme=Node.app.global_theme)
        elif visibility_state == 'widgets_only':
            dpg.bind_item_theme(self.uuid, theme=Node.app.widget_only_theme)
        else:
            dpg.bind_item_theme(self.uuid, theme=Node.app.invisible_theme)

    def load(self, property_container: Dict[str, Any]) -> None:
        pass

    def save(self, property_container: Dict[str, Any]) -> None:
        pass

    def add_callback(self, callback: Callable, user_data: Optional[Any] = None) -> None:
        if user_data is None:
            self.user_data = self
        else:
            self.user_data = user_data
        self.callback = callback

    def get_widget_value(self) -> Any:
        return 0

    def set(self, data: Any) -> None:
        pass


class NodeProperty:
    # Hover text written in code (add_option(..., tooltip=...)); it wins over
    # the help page's description of this option.
    tooltip = None

    def __init__(self, label: str = "", uuid=None, node=None, widget_type=None, width=80, triggers_execution=False, trigger_button=False, default_value=None, min=None, max=None, **kwargs):
        self.label = label
        if uuid == None:
            self.uuid = dpg.generate_uuid()
        self.widget = PropertyWidget(label, uuid, node=node, widget_type=widget_type, width=width, triggers_execution=triggers_execution, trigger_button=trigger_button, default_value=default_value, min=min, max=max, **kwargs)
        self.callback = None
        self.user_data = None
        self.node_attribute = None
        self.variable = None
        self.action = None
        self.edited = False
        self.node = node
        self.name_archive = []
        # When set to another widget, this property draws itself into that
        # widget's row rather than claiming an attribute of its own -- the way
        # an attenuverter belongs beside the knob it attenuates. It stays a
        # normal option for saving, loading and messages; only where it is
        # drawn changes.
        self.inline_with = None

    def create(self, parent):
        if self.inline_with is not None and self.inline_with.h_group_uuid:
            if self.callback is not None:
                self.widget.callback = self.callback
                self.widget.user_data = self.user_data
            # Pushed rather than wrapped in a group: the widget opens a group
            # of its own, and a second one around it would nest for nothing.
            dpg.push_container_stack(self.inline_with.h_group_uuid)
            try:
                self.widget.create()
            finally:
                dpg.pop_container_stack()
            return
        self.node_attribute = dpg.node_attribute(parent=parent, attribute_type=dpg.mvNode_Attr_Static, user_data=self, id=self.uuid)
        with self.node_attribute:
            if self.callback is not None:
                self.widget.callback = self.callback
                self.widget.user_data = self.user_data
            self.widget.create()

    # def set_node(self, node):
    #     self.node = node
    #     if self.widget:
    #         self.widget.node = node
    def set_default_value(self, data):
        self.widget.set_default_value(data)

    def set_visibility(self, visibility_state='show_all'):
        if visibility_state == 'show_all':
            if self.node.do_not_delete:
                dpg.bind_item_theme(self.uuid, theme=Node.app.do_not_delete_theme)
            else:
                dpg.bind_item_theme(self.uuid, theme=Node.app.global_theme)
        elif visibility_state == 'widgets_only':
            dpg.bind_item_theme(self.uuid, theme=Node.app.widget_only_theme)
        else:
            dpg.bind_item_theme(self.uuid, theme=Node.app.invisible_theme)

        if self.widget is not None:
            self.widget.set_visibility(visibility_state)

    def attach_to_variable(self, variable):
        self.variable = variable
        self.variable.property = self
        self.widget.attach_to_variable(variable)

    def attach_to_action(self, action):
        self.action = action
        self.widget.attach_to_action(action)

    def load(self, property_container):
        self.widget.load(property_container)

    def save(self, property_container):
        self.widget.save(property_container)

    def add_callback(self, callback, user_data=None):
        if user_data is None:
            self.user_data = self
        else:
            self.user_data = user_data
        self.callback = callback

    def __call__(self):
        return self.widget.value

    def get_widget_value(self):
        return self.widget.value

    def set_label(self, new_name):
        self.label = new_name
        if self.widget:
            self.widget.set_label(new_name)

    def set_tooltip(self, text, delay=None):
        self.tooltip = text
        if self.widget:
            self.widget.set_tooltip(text, delay)

    # def set_and_callback(self, data, propagate=True):
    #     self.set(data, propagate)
    #     if self.callback is not None:
    #         self.callback()
    #
    def value_changed(self, uuid, force=False):
        pass

    def set(self, data, propagate=True):
        if isinstance(data, list):
            if len(data) == 1:
                data = data[0]
            else:
                if self.widget.widget in ['text_input', 'combo', 'radio_group', 'text_editor', 'text_display']:
                    data = any_to_string(data)
                elif self.widget.widget == 'color_picker':
                    # a colour is the whole list, not its first (red) value
                    pass
                else:
                    data = data[0]
        self.widget.set(data, propagate)
        if self.variable and propagate:
            self.variable.set_value(data)  # will propagate to all instances


class BasePropertyWidget:
    def __init__(self, label: str, uuid=None, node=None, widget_type=None,
                 width=80, triggers_execution=False, trigger_button=False,
                 default_value=None, **kwargs):

        self._label = label
        self.uuid = uuid if uuid is not None else dpg.generate_uuid()
        self.uuids = [self.uuid]  # List for handling vectors/multi-item widgets
        self.node = node
        self.widget = widget_type  # Stored for save/load identification
        self.widget_width = width

        # Execution & Trigger Logic
        self.triggers_execution = triggers_execution
        self.widget_has_trigger = trigger_button
        self.trigger_widget = None
        self.wants_resize_handle = False
        self.h_group_uuid = None

        # A name drawn to the *left* of the widget, with a spacer after it so
        # a column of them lines up. Dear PyGui puts a widget's own label on
        # the right, which is fine for one widget on a line and unreadable once
        # there are two -- the pair reads as one control with a name in front
        # of it rather than two controls with a name between them.
        self.prefix_label = None
        self.prefix_uuid = None
        self.prefix_spacer_uuid = None

        # Column captions drawn on their own line above this widget, inside
        # the same attribute so both lines start from the same edge. Their
        # spacers are nudged into position from where the widgets actually
        # landed, which is the only way to be sure of it: the gap between
        # items is a theme value, and the text is proportional.
        self.header_labels = None
        self.header_group_uuid = None
        self.header_spacers = []
        self.header_texts = []

         # Hover tooltip (lazily created). Useful when a widget's visible text
        # is truncated but the full value should stay accessible on hover.
        self.tooltip_text = None
        self.tooltip_uuid = None
        self.tooltip_text_uuid = None
        self.tooltip_delay = 0.5  # seconds to hover before the tooltip shows

        # State
        self.default_value = default_value
        self.value = None
        self.user_data = self
        self.tag = self.uuid
        self.input = None  # assigned externally usually

        # Callbacks
        self.callback = None
        self.trigger_callback = None
        self.variable = None  # Attached variable
        self.action = None  # Attached action
        self.edited = False
        # Theme
        self.active_theme = getattr(node, 'active_theme_base', None) if node else None

    def create(self) -> None:
        """Template Method: Defines the skeleton of widget creation."""
        # 1. Determine layout
        horizontal = (self.widget_has_trigger or self._force_horizontal()
                      or self.wants_resize_handle
                      or self.prefix_label is not None)

        # 2. Initialize Value
        self._init_default_value()
        # 3. Draw
        if self.header_labels:
            # Stacked so the captions sit directly over the row they describe.
            with dpg.group():
                self._draw_header()
                self._draw_row(horizontal)
        else:
            self._draw_row(horizontal)
        # Tooltip text may have been set before the widget was drawn.
        if self.tooltip_text:
            self._create_tooltip()
        self._bind_horizontal_theme(horizontal)

    def _draw_row(self, horizontal):
        with dpg.group(horizontal=horizontal) as self.h_group_uuid:
            if self.prefix_label is not None:
                self.prefix_uuid = dpg.add_text(self.prefix_label)
                # Widened later to square the column off; text cannot be
                # measured until something has been rendered.
                self.prefix_spacer_uuid = dpg.add_spacer(width=1)
            self._draw_widget()
            self._setup_interaction()
            self._create_trigger_button()

    def _draw_header(self):
        """A caption per column, each preceded by a spacer that positions it."""
        with dpg.group(horizontal=True) as self.header_group_uuid:
            self.header_spacers = []
            self.header_texts = []
            for caption in self.header_labels:
                self.header_spacers.append(dpg.add_spacer(width=1))
                self.header_texts.append(dpg.add_text(caption))

    def align_header(self, targets, tolerance=1.0):
        """Nudge each caption over the widget it describes.

        Rather than working the positions out -- which would mean knowing the
        theme's item spacing and measuring proportional text -- each caption is
        moved by the distance it is currently out by. That converges in a frame
        or two and stays right whatever the theme does. Returns True once every
        caption is within `tolerance` of its target.
        """
        if not self.header_texts:
            return True
        settled = True
        for caption, spacer, target in zip(self.header_texts,
                                           self.header_spacers, targets):
            if target is None or not dpg.does_item_exist(caption):
                continue
            try:
                here = dpg.get_item_rect_min(caption)[0]
                width = dpg.get_item_configuration(spacer)['width']
            except Exception:
                return False
            if here is None:
                return False
            error = target - here
            if abs(error) <= tolerance:
                continue
            dpg.configure_item(spacer, width=max(1, int(width + error)))
            settled = False
        return settled

    def _bind_horizontal_theme(self, horizontal):
        if horizontal:
            dpg.bind_item_theme(self.h_group_uuid, _get_tight_group_theme())

    def _draw_widget(self):
        """Subclasses must implement the specific DPG draw call."""
        raise NotImplementedError

    def _force_horizontal(self):
        """Hook for subclasses (like vectors) to force horizontal layout."""
        return False

    def _init_default_value(self):
        """Subclasses can normalize default_value type here."""
        if self.default_value is None:
            self.default_value = self._get_zero_value()
        self.set_default_value(self.default_value)
        self.value = self.default_value

    def _get_zero_value(self):
        """Fallback value if None provided."""
        return None

    def _setup_interaction(self):
        """Binds callbacks to the generated UUIDs."""
        # text_display's uuid is a child_window, which takes no value callback.
        if self.widget in ['spacer', 'label', 'status', 'table', 'text_display']:
            return

        # Specific widgets use 'clickable_changed', others 'value_changed'
        clickable = ['checkbox', 'radio_group', 'button', 'combo', 'color_picker', 'text_input']

        handler = self.clickable_changed if self.widget in clickable else \
            lambda s, a, u: self.value_changed(a)

        for uid in self.uuids:
            dpg.set_item_user_data(uid, user_data=self)
            dpg.set_item_callback(uid, callback=handler)

    def _create_trigger_button(self):
        if not self.widget_has_trigger:
            return

        cb = self.trigger_callback if self.trigger_callback else self.trigger_value
        self.trigger_widget = dpg.add_button(label='', width=self._zoomed(14), callback=cb)
        if self.active_theme:
            dpg.bind_item_theme(self.trigger_widget, self.active_theme)

    def _create_tooltip(self):
        """Create the dpg tooltip container bound to this widget's item."""
        self.tooltip_text_uuid = dpg.generate_uuid()
        with dpg.tooltip(parent=self.uuid, delay=self.tooltip_delay) as self.tooltip_uuid:
            dpg.add_text(self.tooltip_text, tag=self.tooltip_text_uuid, wrap=TOOLTIP_WRAP)
        TOOLTIP_ITEMS.add(self.tooltip_uuid)

    def set_tooltip(self, text, delay=None):
        """Attach or update a hover tooltip on this widget.

        Safe to call before the widget is drawn (the tooltip is created in
        create()) or after (created/updated immediately). Pass '' or None to
        clear the tooltip text. ``delay`` is the hover time in seconds before
        the tooltip appears (defaults to self.tooltip_delay).
        """
        self.tooltip_text = text
        if delay is not None:
            self.tooltip_delay = delay
        if not dpg.does_item_exist(self.uuid):
            return  # deferred: created during create()
        if self.tooltip_uuid is None or not dpg.does_item_exist(self.tooltip_uuid):
            if text:
                self._create_tooltip()
        else:
            dpg.set_value(self.tooltip_text_uuid, text if text else '')
            dpg.configure_item(self.tooltip_uuid, delay=self.tooltip_delay)

    # --- Core Logic (Visibility, Themes, Execution) ---

    def trigger_value(self) -> None:
        if self.node:
            self.node.active_input = self.input
            self.node.execute()
            self.node.active_input = None

    def set_visibility(self, visibility_state: str = 'show_all') -> None:
        # Determine themes based on state
        item_theme = None
        trigger_theme = None
        enable_item = True
        enable_trigger = True

        if visibility_state == 'show_all':
            if self.node and self.node.do_not_delete:
                item_theme = self.node.app.do_not_delete_theme
            else:
                item_theme = self.node.app.global_theme
            trigger_theme = self.active_theme
        elif visibility_state == 'widgets_only':
            item_theme = self.node.app.widget_only_theme
            # Custom theme for trigger in widgets_only mode
            # Note: In a real app, creating a theme every frame/call is bad for performance.
            # Ideally this theme is cached, but keeping logic identical to source:
            with dpg.theme() as t_theme:
                with dpg.theme_component(dpg.mvAll):
                    dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 8, category=dpg.mvThemeCat_Core)
            trigger_theme = t_theme
        else:  # Hidden
            item_theme = self.node.app.invisible_theme
            trigger_theme = self.node.app.invisible_theme
            enable_item = False
            enable_trigger = False

        # Apply to main widget(s)
        for uid in self.uuids:
            dpg.bind_item_theme(uid, item_theme)
            # A table cannot be enabled or disabled; its cells can (see TableWidget).
            if self.widget not in ('label', 'status', 'text_display', 'table'):
                if enable_item:
                    dpg.enable_item(uid)
                else:
                    dpg.disable_item(uid)

        # Apply to trigger
        if self.trigger_widget:
            dpg.bind_item_theme(self.trigger_widget, trigger_theme)
            if enable_trigger:
                dpg.enable_item(self.trigger_widget)
            else:
                dpg.disable_item(self.trigger_widget)
        elif self.widget == 'button':
            if visibility_state != 'hidden':
                dpg.bind_item_theme(self.uuid, self.active_theme)

    def set_active_theme(self, theme):
        self.active_theme = theme
        if self.trigger_widget:
            dpg.bind_item_theme(self.trigger_widget, self.active_theme)
            dpg.enable_item(self.trigger_widget)
        elif self.widget == 'button':
            dpg.bind_item_theme(self.uuid, self.active_theme)

    def set_height(self, height):
        if self.input and hasattr(self.input.widget, 'uuid'):
            dpg.set_item_height(self.input.widget.uuid, height)

    # --- Data Flow & Callbacks ---

    def _update_value_from_dpg(self):
        if len(self.uuids) > 1:
            self.value = [dpg.get_value(uid) for uid in self.uuids]
        else:
            self.value = dpg.get_value(self.uuid)

    def value_changed(self, uuid: int = -1, force: bool = False) -> None:
        if not dpg.is_mouse_button_down(0) and not force:
            return

        hold_active_input = self.node.active_input if self.node else None

        self._update_value_from_dpg()
        self._propagate_changes(hold_active_input)

    def clickable_changed(self) -> None:
        self._update_value_from_dpg()
        # Clickables don't check mouse down
        self._propagate_changes(None)

    def _propagate_changes(self, hold_active_input):
        if self.variable:
            self.variable.set_value(self.value)
        if self.action:
            self.action()

        if self.callback:
            if self.node:
                self.node.active_input = self.input
            self.callback_because_edit()
            if self.node:
                self.node.active_input = hold_active_input

        if self.triggers_execution and self.node and not getattr(self.node, 'in_loading_process', False):
            self.node.active_input = self.input
            self.node.execute()
            self.node.active_input = hold_active_input

    def callback_because_edit(self):
        self.edited = True
        if self.callback:
            self.callback()
        self.edited = False

    def set(self, data: Any, propagate: bool = True) -> None:
        """Abstract set. Subclasses implement _convert_and_set."""
        self._convert_and_set(data)

        if self.variable and propagate:
            self.variable.set_value(self.value)
        if self.action and propagate:
            self.action()

    def _convert_and_set(self, data):
        """Override in subclasses."""
        pass

    # --- Public API Utils ---

    def set_label(self, name: str) -> None:
        self._label = name
        dpg.set_item_label(self.uuid, name)

    def set_limits(self, min_: Union[int, float], max_: Union[int, float]) -> None:
        # Base implementation, overridden by scalars
        pass

    def set_format(self, format: str) -> None:
        pass

    def attach_to_variable(self, variable) -> None:
        self.variable = variable

    def attach_to_action(self, action) -> None:
        self.action = action

    def increment(self) -> None:
        pass

    def decrement(self) -> None:
        pass

    def get_text_width(self, pad: int = 12, minimum_width: int = 100) -> float:
        ttt = any_to_string(self.value)
        return self._calculate_width(ttt, pad, minimum_width)

    def get_label_width(self, pad: int = 12, minimum_width: int = 100) -> float:
        label = dpg.get_item_label(self.uuid)
        return self._calculate_width(label, pad, minimum_width)

    def measure_prefix(self):
        """Width of this widget's prefix name, or None if not measurable yet.

        dpg cannot measure text before something has been rendered, which is
        exactly when nodes are built during a patch load, so callers retry.
        """
        if self.prefix_label is None:
            return None
        try:
            size = dpg.get_text_size(self.prefix_label,
                                     font=self._effective_font())
        except Exception:
            return None
        if size is None:
            return None
        return float(size[0])

    def set_prefix_column(self, width: float) -> bool:
        """Pad the prefix out to `width` so a column of them squares off."""
        if self.prefix_spacer_uuid is None:
            return False
        measured = self.measure_prefix()
        if measured is None:
            return False
        if dpg.does_item_exist(self.prefix_spacer_uuid):
            dpg.configure_item(self.prefix_spacer_uuid,
                               width=max(1, int(width - measured)))
        return True

    def _calculate_width(self, text, pad, minimum_width):
        font_id = self._effective_font()
        size = dpg.get_text_size(text, font=font_id)
        width = minimum_width
        if size is not None:
            width = size[0] + pad
        font_scale = 1.0
        if font_id is not None and self.node:
            font_scale = self.node.app.font_scale_variable()
        if width < minimum_width / font_scale:
            width = minimum_width / font_scale
        return width * font_scale

    def adjust_to_text_width(self, max: int = 0) -> float:
        width = self.get_text_width()
        if width is not None:
            dpg.configure_item(self.uuid, width=width)
        return width

    def set_font(self, font: Any) -> None:
        # The font asked for is the 100% one; what is bound follows the zoom.
        self._base_font = font
        dpg.bind_item_font(self.uuid, zoomed_font(self.node, font))

    # --- Zoom ---

    def _zoomed(self, size):
        return zoomed_size(self.node, size)

    def _effective_font(self):
        """The font this widget is actually drawn in: its own if it has one,
        otherwise the zoomed patcher's (None at 100%, meaning the default)."""
        font_id = dpg.get_item_font(self.uuid)
        if font_id:
            return font_id
        editor = getattr(self.node, 'my_editor', None)
        return getattr(editor, 'zoom_font', None)

    def zoom_items(self):
        """The items whose size follows the patcher's zoom."""
        items = list(self.uuids)
        if self.trigger_widget is not None:
            items.append(self.trigger_widget)
        if self.prefix_spacer_uuid is not None:
            items.append(self.prefix_spacer_uuid)
        return items

    def apply_zoom(self, ratio: float, exact: Dict) -> None:
        """Follow a change of the patcher's zoom by `ratio`."""
        for uuid in self.zoom_items():
            scale_item_size(uuid, ratio, exact)
        base_font = getattr(self, '_base_font', None)
        if base_font and dpg.does_item_exist(self.uuid):
            self.set_font(base_font)

    # --- Load / Save ---

    def load(self, widget_container: Dict[str, Any]) -> None:
        if 'value' in widget_container:
            self.set(widget_container['value'])

    def save(self, widget_container: Dict[str, Any]) -> None:
        property_label = self._label.strip('#')
        widget_container['name'] = property_label

        # Get value directly from DPG to ensure sync
        if len(self.uuids) > 1:
            value = [dpg.get_value(u) for u in self.uuids]
        else:
            value = dpg.get_value(self.uuid)

        widget_container['value'] = value

        value_type = type(value).__name__
        if value_type == 'str':
            widget_container['value_type'] = 'string'
        else:
            widget_container['value_type'] = value_type

    # --- Helpers ---
    def get_as_float(self, data):
        return any_to_float(data)

    def get_as_bool(self, data):
        return any_to_bool(data)

    def get_as_string(self, data):
        return any_to_string(data)

    def get_as_list(self, data):
        return any_to_list(data)

    def get_as_int(self, data):
        return any_to_int(data)

    def get_as_array(self, data):
        return any_to_array(data)

    def set_default_value(self, data):
        self.default_value = data  # Generic fallback


# --- 2. Intermediate Category Classes ---

class ScalarWidget(BasePropertyWidget):
    """Base for Float and Int widgets handling clamping and limits."""

    def __init__(self, *args, min=None, max=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.min = min
        self.max = max
        # Defaults for step/speed are handled in concrete classes or kwargs

    def set_limits(self, min_: Union[int, float], max_: Union[int, float]) -> None:
        self.min = min_
        self.max = max_
        dpg.configure_item(self.uuid, min_value=self.min, max_value=self.max)

    def _clamp(self, val):
        if val is None: return val
        if self.min is not None and val < self.min: return self.min
        if self.max is not None and val > self.max: return self.max
        return val

    def value_changed(self, uuid=-1, force=False):
        # While an Option fine drag drives this slider, ImGui's own edits are
        # not the value (see SliderFineDrag).
        if getattr(self, 'fine_driven', False):
            return
        super().value_changed(uuid, force)

    def _get_limits(self, default_min, default_max):
        # Logic from original create() to determine dpg args
        mn = self.min if self.min is not None else default_min
        mx = self.max if self.max is not None else default_max
        return mn, mx

    def set_format(self, format: str) -> None:
        dpg.configure_item(self.uuid, format=format)

    def set_speed(self, speed: float) -> None:
        dpg.configure_item(self.uuid, speed=speed)



class NumericInteractionWidget(ScalarWidget):
    """Adds increment/decrement logic."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.speed = 1
        self.step = 1

    def increment(self) -> None:
        val = dpg.get_value(self.uuid)
        self.set(val + self.speed)

    def decrement(self) -> None:
        val = dpg.get_value(self.uuid)
        self.set(val - self.speed)


# --- 3. Specific Implementations ---

class FloatWidget(NumericInteractionWidget):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Original logic: drag_float defaults speed 0.01, others 1
        if self.widget and self.widget.startswith('drag_float'):
            self.speed = 0.01
        if self.widget == 'input_float':
            self.step = 0.1

    def _get_zero_value(self):
        return 0.0

    def set_default_value(self, data):
        self.default_value = any_to_float(data)

    def _convert_and_set(self, data):
        if is_number(data):
            val = any_to_float(data)
            if val is not None:
                val = self._clamp(val)
            if dpg.does_item_exist(self.uuid):
                dpg.set_value(self.uuid, val)
            else:
                self.default_value = val
            self.value = val
        elif isinstance(data, bool):
            val = 1.0 if data else 0.0
            if dpg.does_item_exist(self.uuid):
                dpg.set_value(self.uuid, val)
            else:
                self.default_value = val
            self.value = val


class DragFloat(FloatWidget):
    def _draw_widget(self):
        mn, mx = self._get_limits(-math.inf, math.inf)
        dpg.add_drag_float(width=self._zoomed(self.widget_width), clamped=True, label=self._label,
                           tag=self.uuid, max_value=mx, min_value=mn, user_data=self.node,
                           default_value=self.default_value, speed=self.speed)


class SliderFloat(FloatWidget):
    def _draw_widget(self):
        mn, mx = self._get_limits(0.0, 100.0)
        dpg.add_slider_float(label=self._label, width=self._zoomed(self.widget_width), tag=self.uuid,
                             user_data=self.node, default_value=self.default_value,
                             min_value=mn, max_value=mx)


class VerticalSliderFloat(FloatWidget):
    """A long-throw vertical slider: the fader~ handle.

    Height is the travel, so it is settable (slider_height, before drawing)
    where horizontal widgets set width. Everything else -- value, save,
    callbacks -- is the ordinary slider. Set meter_count (before drawing)
    and the slider draws that many empty meter lanes beside itself in a
    drawlist (meter_drawlist, meter_lane_width) for the node to paint --
    the widget owns the layout, the node owns the eyes."""
    def zoom_items(self):
        # The lanes' canvas goes with the slider; what is painted on it is
        # the node's to redraw (custom_zoom).
        items = super().zoom_items()
        drawlist = getattr(self, 'meter_drawlist', None)
        if drawlist is not None:
            items.append(drawlist)
        return items

    def _draw_widget(self):
        mn, mx = self._get_limits(0.0, 1.0)
        height = getattr(self, 'slider_height', 120)
        meters = getattr(self, 'meter_count', 0)
        if meters:
            self.meter_lane_width = 7
            with dpg.group(horizontal=True):
                dpg.add_slider_float(label=self._label, vertical=True,
                                     width=self._zoomed(min(self.widget_width, 32)),
                                     height=self._zoomed(height),
                                     tag=self.uuid, user_data=self.node,
                                     default_value=self.default_value,
                                     min_value=mn, max_value=mx)
                self.meter_drawlist = dpg.add_drawlist(
                    width=self._zoomed(meters * self.meter_lane_width + 2),
                    height=self._zoomed(height))
        else:
            dpg.add_slider_float(label=self._label, vertical=True,
                                 width=self._zoomed(min(self.widget_width, 32)),
                                 height=self._zoomed(height),
                                 tag=self.uuid, user_data=self.node,
                                 default_value=self.default_value,
                                 min_value=mn, max_value=mx)


class KnobFloat(FloatWidget):
    def _draw_widget(self):
        if self.min is None: self.min = 0
        if self.max is None: self.max = 1.0
        dpg.add_knob_float(label=self._label, width=self._zoomed(self.widget_width), tag=self.uuid,
                           user_data=self.node, default_value=self.default_value,
                           min_value=self.min, max_value=self.max)

    def set_format(self, format: str) -> None:
        pass


class InputFloat(FloatWidget):
    def _draw_widget(self):
        if self.min is None: self.min = -sys.float_info.max
        if self.max is None: self.max = sys.float_info.max
        dpg.add_input_float(label=self._label, width=self._zoomed(self.widget_width), tag=self.uuid,
                            user_data=self.node, default_value=self.default_value,
                            step=self.step, min_value=self.min, max_value=self.max)


class IntWidget(NumericInteractionWidget):
    def _get_zero_value(self):
        return 0

    def set_default_value(self, data):
        self.default_value = any_to_int(data)

    def _convert_and_set(self, data):
        if is_number(data):
            val = any_to_int(data)
            if val is not None:
                val = self._clamp(val)
            if dpg.does_item_exist(self.uuid):
                dpg.set_value(self.uuid, val)
            else:
                self.default_value = val
            self.value = val
        elif isinstance(data, bool):
            val = 1 if data else 0
            if dpg.does_item_exist(self.uuid):
                dpg.set_value(self.uuid, val)
            else:
                self.default_value = val
            self.value = val


class DragInt(IntWidget):
    def _draw_widget(self):
        mn, mx = self._get_limits(-math.inf, math.inf)
        dpg.add_drag_int(label=self._label, width=self._zoomed(self.widget_width), tag=self.uuid,
                         max_value=mx, min_value=mn, user_data=self.node,
                         default_value=self.default_value)


class SliderInt(IntWidget):
    def _draw_widget(self):
        # Original logic set default limits to 0-100 AND updated self.min/max
        if self.min is None: self.min = 0
        if self.max is None: self.max = 100
        dpg.add_slider_int(label=self._label, width=self._zoomed(self.widget_width), tag=self.uuid,
                           user_data=self.node, default_value=self.default_value,
                           min_value=self.min, max_value=self.max)


class SliderFineDrag:
    """Option-drag on a slider or knob for fine adjustment: the handle stops
    tracking the mouse and moves at a tenth of its travel (Option+Shift: a
    hundredth). A knob already turns by sideways travel; it turns the same
    way here, at that fraction of its usual speed, with its indicator line
    drawn in place of its own as a slider's handle is.

    ImGui sets an active slider's value from the mouse's position every
    frame and draws its handle under the mouse, so it cannot be slowed from
    outside. Instead, while Option is held over a slider, its range is
    collapsed to the current value -- so ImGui's press and drag change
    nothing -- and its own handle is made transparent while one is drawn at
    the true position on the full track. The drag is then driven from here:
    the value moves by the mouse's travel since the press, in pixels, scaled
    by the rate, and is sent to the node directly (ImGui's callbacks are
    ignored meanwhile: ScalarWidget.value_changed). It is not rounded to the
    display format, and it keeps working past the ends of the slider.

    Changing Option or Shift mid-drag re-anchors, so nothing jumps; with
    Option gone the drag goes on, relative, at full speed. At a limit the
    anchor follows, so turning back responds at once. On release the real
    range and handle come back. App.run_loop calls poll() once a frame,
    before the callbacks -- arming happens before the frame that sees the
    press, since ImGui moves a slider in that same frame.
    """
    FINE_RATE = 0.1
    FINER_RATE = 0.01
    GRAB_PADDING = 2.0      # ImGui SliderBehaviorT's grab_padding
    GRAB_MIN_SIZE = 4.0     # the app's mvStyleVar_GrabMinSize
    GRAB_COLOR = (255, 255, 0, 255)
    GRAB_ACTIVE_COLOR = (255, 255, 0, 128)

    widget = None           # the armed slider
    real_limits = None
    saved_theme = None
    value = None            # the value as driven here, unrounded
    dragging = False
    rate = None
    anchor_mouse = None
    anchor_value = None
    hover_mouse = None      # the mouse where the press will be
    hidden_theme = None
    drawlist = None

    # Dear PyGui's knob turns by the mouse's sideways travel: this much of
    # its range per pixel, and sweeps between these angles (screen y down).
    KNOB_PIXELS = 200.0
    KNOB_ANGLE_MIN = math.pi * 0.75
    KNOB_ANGLE_MAX = math.pi * 2.25

    @classmethod
    def slider_kinds(cls):
        return (SliderFloat, SliderInt, VerticalSliderFloat, KnobFloat)

    @classmethod
    def poll(cls):
        try:
            cls._poll()
        except Exception as exc:
            print(f'slider fine drag: {exc}')
            try:
                cls.disarm()
            except Exception:
                cls.forget()

    @classmethod
    def _poll(cls):
        app = Node.app
        rate = None
        if app.alt_down():
            rate = cls.FINER_RATE if app.shift_down() else cls.FINE_RATE
        pressed = dpg.is_mouse_button_down(0)
        mouse = dpg.get_mouse_pos(local=False)
        widget = cls.widget
        if widget is not None:
            if not dpg.does_item_exist(widget.uuid):
                cls.forget()
                return
            if cls.dragging or (pressed and dpg.is_item_active(widget.uuid)):
                if pressed:
                    cls.drag(mouse, rate if rate is not None else 1.0)
                    return
                cls.dragging = False
            if pressed:
                # A press elsewhere while armed: stand down. (On the slider,
                # wait for ImGui to make it active.)
                if not cls.mouse_over(widget):
                    cls.disarm()
                return
            if rate is None or not cls.mouse_over(widget):
                cls.disarm()
                return
            cls.hold(widget, mouse)
            return
        if rate is None:
            return
        hovered = app.hovered_item
        if not isinstance(hovered, cls.slider_kinds()):
            return
        if not pressed:
            cls.arm(hovered)
            if cls.widget is hovered:
                cls.hold(hovered, mouse)
        elif dpg.is_item_active(hovered.uuid):
            # Option arriving during an ordinary drag: take it over here.
            cls.arm(hovered)
            if cls.widget is hovered:
                cls.hover_mouse = mouse
                cls.drag(mouse, rate)

    @classmethod
    def arm(cls, widget):
        config = dpg.get_item_configuration(widget.uuid)
        # A knob is configured with min_value/max_value but reports them as
        # min_scale/max_scale.
        low = config.get('min_value', config.get('min_scale'))
        high = config.get('max_value', config.get('max_scale'))
        if low is None or high is None:
            return
        cls.real_limits = (low, high)
        cls.widget = widget
        cls.saved_theme = dpg.get_item_theme(widget.uuid)
        cls.value = dpg.get_value(widget.uuid)
        cls.dragging = False
        cls.rate = None
        widget.fine_driven = True
        dpg.bind_item_theme(widget.uuid, cls._hidden_theme())

    @classmethod
    def hold(cls, widget, mouse):
        """Armed, not pressed: follow the value (it may arrive from an inlet)
        and keep the range collapsed onto it."""
        value = dpg.get_value(widget.uuid)
        if value is not None:
            cls.value = value
            dpg.configure_item(widget.uuid, min_value=value, max_value=value)
        cls.hover_mouse = mouse
        cls.draw_grab(active=False)

    @classmethod
    def drag(cls, mouse, rate):
        widget = cls.widget
        low, high = cls.real_limits
        if not cls.dragging or rate != cls.rate:
            cls.dragging = True
            cls.rate = rate
            cls.anchor_mouse = cls.hover_mouse if cls.hover_mouse is not None else mouse
            cls.anchor_value = cls.value
            cls.hover_mouse = None
        vertical = isinstance(widget, VerticalSliderFloat)
        axis = 1 if vertical else 0
        travel = mouse[axis] - cls.anchor_mouse[axis]
        if vertical:
            travel = -travel    # up is more
        if isinstance(widget, KnobFloat):
            per_pixel = (high - low) / cls.KNOB_PIXELS
        else:
            per_pixel = (high - low) / max(cls.track(widget)[2], 1.0)
        value = cls.anchor_value + travel * per_pixel * rate
        if value < low or value > high:
            value = min(max(value, low), high)
            cls.anchor_value = value
            cls.anchor_mouse = mouse
        if isinstance(widget, SliderInt):
            # Rounded only for output: the position comes from the anchor
            # each frame, so slow motion still accumulates.
            value = int(round(value))
        changed = value != cls.value
        cls.value = value
        if changed:
            dpg.configure_item(widget.uuid, min_value=value, max_value=value)
            dpg.set_value(widget.uuid, value)
            hold_active_input = widget.node.active_input if widget.node else None
            widget.value = value
            widget._propagate_changes(hold_active_input)
        cls.draw_grab(active=True)

    @classmethod
    def disarm(cls):
        widget = cls.widget
        if (widget is not None and cls.real_limits is not None
                and dpg.does_item_exist(widget.uuid)):
            low, high = cls.real_limits
            # The widget's own limits win if they changed meanwhile.
            if widget.min is not None:
                low = widget.min
            if widget.max is not None:
                high = widget.max
            dpg.configure_item(widget.uuid, min_value=low, max_value=high)
            if cls.value is not None:
                dpg.set_value(widget.uuid, min(max(cls.value, low), high))
            dpg.bind_item_theme(widget.uuid, cls.saved_theme or 0)
        cls.forget()

    @classmethod
    def forget(cls):
        if cls.widget is not None:
            cls.widget.fine_driven = False
        cls.widget = None
        cls.dragging = False
        cls.rate = None
        cls.hover_mouse = None
        if cls.drawlist is not None and dpg.does_item_exist(cls.drawlist):
            dpg.delete_item(cls.drawlist, children_only=True)

    @classmethod
    def mouse_over(cls, widget):
        x, y = dpg.get_mouse_pos(local=False)
        left, top = dpg.get_item_rect_min(widget.uuid)
        right, bottom = dpg.get_item_rect_max(widget.uuid)
        return left <= x <= right and top <= y <= bottom

    @classmethod
    def track(cls, widget):
        """(start of usable track, grab size, usable length, frame rect) by
        ImGui's own sums (SliderBehaviorT), on the slider's axis."""
        vertical = isinstance(widget, VerticalSliderFloat)
        axis = 1 if vertical else 0
        left, top = dpg.get_item_rect_min(widget.uuid)
        right, bottom = dpg.get_item_rect_max(widget.uuid)
        if vertical:
            length = dpg.get_item_height(widget.uuid) or (bottom - top)
            width = dpg.get_item_width(widget.uuid) or (right - left)
            rect = (left, top, left + width, top + length)
        else:
            length = dpg.get_item_width(widget.uuid) or (right - left)
            rect = (left, top, left + length, bottom)
        slider_size = length - cls.GRAB_PADDING * 2.0
        grab = cls.GRAB_MIN_SIZE
        if isinstance(widget, SliderInt):
            low, high = cls.real_limits
            grab = max(slider_size / (abs(high - low) + 1), grab)
        grab = min(grab, slider_size)
        start = rect[axis] + cls.GRAB_PADDING + grab * 0.5
        return start, grab, slider_size - grab, rect

    @classmethod
    def draw_grab(cls, active):
        """The handle ImGui would draw at the value on the full track."""
        widget = cls.widget
        if cls.drawlist is None or not dpg.does_item_exist(cls.drawlist):
            cls.drawlist = dpg.add_viewport_drawlist(front=True)
        dpg.delete_item(cls.drawlist, children_only=True)
        low, high = cls.real_limits
        if widget is None or cls.value is None or high == low:
            return
        t = min(max((cls.value - low) / (high - low), 0.0), 1.0)
        color = cls.GRAB_ACTIVE_COLOR if active else cls.GRAB_COLOR
        if isinstance(widget, KnobFloat):
            left, top = dpg.get_item_rect_min(widget.uuid)
            right = dpg.get_item_rect_max(widget.uuid)[0]
            p0, p1 = cls.knob_line(left, top, right, t)
            # The knob draws its line in the active grab color always.
            dpg.draw_line(p0, p1, color=cls.GRAB_ACTIVE_COLOR, thickness=2,
                          parent=cls.drawlist)
            return
        start, grab, usable, rect = cls.track(widget)
        pad = cls.GRAB_PADDING
        if isinstance(widget, VerticalSliderFloat):
            centre = start + (1.0 - t) * usable
            p0 = (rect[0] + pad, centre - grab * 0.5)
            p1 = (rect[2] - pad, centre + grab * 0.5)
        else:
            centre = start + t * usable
            p0 = (centre - grab * 0.5, rect[1] + pad)
            p1 = (centre + grab * 0.5, rect[3] - pad)
        dpg.draw_rectangle(p0, p1, color=color, fill=color, parent=cls.drawlist)

    @classmethod
    def knob_line(cls, left, top, right, t):
        """The knob's indicator line at fraction t, by Dear PyGui's KnobFloat:
        from 0.4 of the radius out to 2 pixels inside the rim."""
        radius = (right - left) * 0.5
        cx, cy = left + radius, top + radius
        angle = cls.KNOB_ANGLE_MIN + (cls.KNOB_ANGLE_MAX - cls.KNOB_ANGLE_MIN) * t
        c, s = math.cos(angle), math.sin(angle)
        inner, outer = radius * 0.4, radius - 2.0
        return (cx + c * inner, cy + s * inner), (cx + c * outer, cy + s * outer)

    @classmethod
    def _hidden_theme(cls):
        if cls.hidden_theme is None or not dpg.does_item_exist(cls.hidden_theme):
            with dpg.theme() as cls.hidden_theme:
                with dpg.theme_component(dpg.mvAll):
                    clear = (0, 0, 0, 0)
                    dpg.add_theme_color(dpg.mvThemeCol_SliderGrab, clear,
                                        category=dpg.mvThemeCat_Core)
                    dpg.add_theme_color(dpg.mvThemeCol_SliderGrabActive, clear,
                                        category=dpg.mvThemeCat_Core)
        return cls.hidden_theme


class InputInt(IntWidget):
    def _draw_widget(self):
        # The dpg limits here are not clamped, so typing below them works; keep
        # self.min/max None unless given, or set()/load() would clamp to them
        # (a saved -1 reopening as 0).
        mn, mx = self._get_limits(-2 ** 31, 2 ** 31 - 1)
        dpg.add_input_int(label=self._label, width=self._zoomed(self.widget_width), tag=self.uuid,
                          user_data=self.node, default_value=self.default_value,
                          step=self.step, min_value=mn, max_value=mx)

    def set_format(self, format: str) -> None:
        pass

class CheckboxWidget(BasePropertyWidget):
    def _get_zero_value(self):
        return False

    def _draw_widget(self):
        dpg.add_checkbox(label=self._label, tag=self.uuid,
                         default_value=self.default_value, user_data=self)

    def set_default_value(self, data):
        self.default_value = any_to_bool(data)

    def _convert_and_set(self, data):
        if data == 'bang':
            val = not self.value
        else:
            val = any_to_bool(data)
        if dpg.does_item_exist(self.uuid):
            dpg.set_value(self.uuid, val)
        else:
            self.default_value = val
        self.value = val

    def increment(self):  # Toggle
        val = not dpg.get_value(self.uuid)
        self.set(val)

    def decrement(self):  # Toggle
        self.increment()


class StringWidget(BasePropertyWidget):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Combo items stored here
        self.combo_items = []

    def _get_zero_value(self):
        return ""

    def set_default_value(self, data):
        self.default_value = any_to_string(data)

    def _convert_and_set(self, data, strip=True):
        # Specialized set handling
        if isinstance(data, list) and len(data) > 0 and isinstance(data[0], list):
            val = str(data)
        elif isinstance(data, str) and data == '\n':
            val = data
        else:
            val = any_to_string(data, strip_returns=strip)
        if dpg.does_item_exist(self.uuid):
            dpg.set_value(self.uuid, val)
        else:
            self.default_value = val
        self.value = val


class TextInput(StringWidget):
    def _draw_widget(self):
        dpg.add_input_text(label=self._label, width=self._zoomed(self.widget_width), tag=self.uuid,
                           user_data=self.node, default_value=self.default_value, on_enter=True,
                           callback=self.clickable_changed)

    # Enter fires the on_enter callback AND deactivates the field, and the
    # deactivated-after-edit handler sends again: one Enter, two sends (a
    # prompt typed into a 'string' node reached qwen_moe twice). Whichever
    # path comes first sends; the other, carrying the same text within a
    # moment, is the same keystroke and is dropped.
    _PAIR_WINDOW = 0.5

    def _is_echo(self, path):
        text = dpg.get_value(self.uuid) if dpg.does_item_exist(self.uuid) else None
        now = time.time()
        last = getattr(self, '_last_send', None)
        self._last_send = (path, text, now)
        if last is None:
            return False
        last_path, last_text, last_time = last
        if last_path != path and last_text == text and now - last_time < self._PAIR_WINDOW:
            self._last_send = None   # the pair is consumed
            return True
        return False

    def clickable_changed(self) -> None:
        if self._is_echo('enter'):
            return
        super().clickable_changed()

    def value_changed(self, uuid: int = -1, force: bool = False) -> None:
        if force and self._is_echo('deactivate'):
            return
        super().value_changed(uuid, force)

    def _convert_and_set(self, data):
        super()._convert_and_set(data, strip=True)


class TextEditor(StringWidget):
    """Editable multiline text.

    ImGui's InputTextMultiline cannot word-wrap, so long incoming strings run
    off to the right. We fake it by inserting hard newlines into what the
    widget *displays*, while self.value keeps the original unwrapped string.
    Downstream readers go through self.value, so they never see the inserted
    breaks. If the user edits the field, whatever they typed becomes the value
    verbatim (their newlines are real from then on).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.wrap_enabled = True
        self._font = 0
        self._raw = ''      # unwrapped value
        self._shown = ''    # exactly what we last pushed into the widget
        self._inserted = set()  # indices in _shown of the newlines _wrap added

    def _draw_widget(self):
        dpg.add_input_text(label=self._label, width=self._zoomed(self.widget_width), tag=self.uuid, user_data=self.node,
                           default_value=self.default_value, on_enter=False, multiline=True)
        self._raw = self.default_value
        self._shown = self.default_value
        self._inserted = set()

    def _convert_and_set(self, data):
        super()._convert_and_set(data, strip=False)
        self._raw = self.value
        self._shown, self._inserted = self._wrap_marked(self.value)
        if self._shown != self.value and dpg.does_item_exist(self.uuid):
            dpg.set_value(self.uuid, self._shown)

    def _update_value_from_dpg(self):
        # Called when the user edits the widget. If the contents still match
        # what we pushed, nothing was typed and the unwrapped original stands.
        shown = dpg.get_value(self.uuid)
        if shown == self._shown:
            self.value = self._raw
            return
        # Something was typed. The display still holds the line breaks _wrap
        # inserted; they must not become part of the text, or every edit bakes
        # the current wrap into the patch (and a wider box then shows ragged
        # lines). Line the new display up with the old one: unchanged stretches
        # carry their inserted-break marks across and those breaks are dropped;
        # whatever the user typed (newlines included) is kept as typed.
        import difflib
        raw = []
        inserted = set()
        ops = difflib.SequenceMatcher(None, self._shown, shown, autojunk=False).get_opcodes()
        for tag, i1, i2, j1, j2 in ops:
            if tag == 'equal':
                for k in range(i2 - i1):
                    if (i1 + k) in self._inserted:
                        inserted.add(j1 + k)
                    else:
                        raw.append(shown[j1 + k])
            elif tag in ('replace', 'insert'):
                raw.append(shown[j1:j2])
        self._raw = ''.join(raw)
        self.value = self._raw
        self._shown = shown
        self._inserted = inserted

    def _glyph_width(self):
        """On-screen advance of one character, in item-width units.

        get_text_size reports *unscaled* font metrics when given an explicit
        font, but render-space metrics when given none -- while item widths are
        always in globally-scaled units. On macOS the app loads Inconsolata at
        24pt with global_font_scale 0.5 for hiDPI, so the explicit-font reading
        is 2x too wide and has to be scaled down to match.
        """
        # Measured over a run because DPG rounds a single glyph to whole
        # pixels, which would cost ~6% of the usable width.
        run = 'M' * 64
        font_id = self._effective_font() or self._font
        try:
            if font_id:
                size = dpg.get_text_size(run, font=font_id)
                scale = dpg.get_global_font_scale() or 1.0
            else:
                size = dpg.get_text_size(run)  # already in render units
                scale = 1.0
        except Exception:
            return 0  # get_text_size is unavailable before the first frame
        if not size or size[0] <= 0:
            return 0
        return (size[0] / len(run)) * scale

    def _wrap_columns(self):
        """Character columns that fit the current widget width.

        The app binds Inconsolata-g (monospace), so a single glyph advance
        gives an exact column count rather than an estimate.
        """
        if not self.wrap_enabled or not dpg.does_item_exist(self.uuid):
            return 0
        glyph = self._glyph_width()
        if glyph <= 0:
            return 0
        width = dpg.get_item_width(self.uuid) or self.widget_width
        return max(8, int((width - 24) / glyph))  # frame padding + scrollbar

    def _wrap(self, text):
        return self._wrap_marked(text)[0]

    def _wrap_marked(self, text):
        """The text as displayed, and the indices of the newlines added to it."""
        cols = self._wrap_columns()
        if not cols or not text:
            return text, set()
        out = []
        inserted = set()
        pos = 0
        for n, para in enumerate(text.split('\n')):
            if n:
                out.append('\n')       # a real newline of the text
                pos += 1
            pieces = [para]
            if len(para) > cols:
                pieces = textwrap.wrap(para, cols, break_long_words=True,
                                       break_on_hyphens=False, expand_tabs=False,
                                       replace_whitespace=False,
                                       drop_whitespace=False) or ['']
                if ''.join(pieces) != para:     # never lose characters
                    pieces = [para]
                # break after a space, not before it: a line that starts with
                # the space reads as indented
                for k in range(1, len(pieces)):
                    lead = len(pieces[k]) - len(pieces[k].lstrip(' '))
                    if lead and len(pieces[k]) > lead:
                        pieces[k - 1] += pieces[k][:lead]
                        pieces[k] = pieces[k][lead:]
            for k, piece in enumerate(pieces):
                if k:
                    out.append('\n')
                    inserted.add(pos)
                    pos += 1
                out.append(piece)
                pos += len(piece)
        return ''.join(out), inserted

    def rewrap(self):
        """Re-flow the displayed text. Call after a width or font change."""
        if not dpg.does_item_exist(self.uuid):
            return
        shown, inserted = self._wrap_marked(self._raw)
        if shown != self._shown:
            self._shown = shown
            self._inserted = inserted
            dpg.set_value(self.uuid, shown)

    def set_wrap_enabled(self, enabled):
        self.wrap_enabled = enabled
        if not enabled and dpg.does_item_exist(self.uuid):
            self._shown = self._raw
            self._inserted = set()
            dpg.set_value(self.uuid, self._raw)
        else:
            self.rewrap()

    def set_font(self, font):
        self._font = font
        super().set_font(font)
        self.rewrap()

    def apply_zoom(self, ratio, exact):
        super().apply_zoom(ratio, exact)
        self.rewrap()

    def save(self, widget_container):
        # Save the unwrapped text -- otherwise display-only line breaks would
        # get baked into the patch file.
        super().save(widget_container)
        widget_container['value'] = self._raw


class TextDisplay(StringWidget):
    """Read-only wrapped text view: child_window + add_text(wrap=).

    Used instead of an input_text because DPG cannot scroll an input_text
    programmatically (set_y_scroll raises on it), so auto-scroll-to-bottom is
    only possible inside a real scrolling container. ImGui wraps natively here,
    which also means no column math and free re-flow on resize.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.text_uuid = dpg.generate_uuid()
        self.widget_height = kwargs.get('height', 200)
        self.max_lines = 500      # 0 disables capping
        self.autoscroll = True
        self._pin_pending = False
        self._raw = ''

    def _draw_widget(self):
        # The label is what restore_properties matches on at load time, so it
        # has to be carried even though a child_window never displays one.
        with dpg.child_window(label=self._label, tag=self.uuid, width=self._zoomed(self.widget_width),
                              height=self._zoomed(self.widget_height), user_data=self.node):
            dpg.add_text(self.default_value, tag=self.text_uuid, wrap=self._wrap_px())
        self._raw = self.default_value
        self.value = self.default_value

    def _wrap_px(self):
        width = self._zoomed(self.widget_width)
        if dpg.does_item_exist(self.uuid):
            width = dpg.get_item_width(self.uuid) or width
        return max(32, width - 20)  # window padding + scrollbar

    def _tail(self, text):
        """Keep the last max_lines lines -- console behaviour."""
        if not self.max_lines or self.max_lines <= 0:
            return text
        lines = text.split('\n')
        if len(lines) <= self.max_lines:
            return text
        return '\n'.join(lines[-self.max_lines:])

    def _convert_and_set(self, data):
        if isinstance(data, list) and len(data) > 0 and isinstance(data[0], list):
            val = str(data)
        elif isinstance(data, str):
            val = data
        else:
            val = any_to_string(data, strip_returns=False)

        # value stays the full string; the tail cap is display-only so the
        # node still outputs everything it received.
        self._raw = val
        self.value = val
        shown = self._tail(val)
        if dpg.does_item_exist(self.text_uuid):
            dpg.set_value(self.text_uuid, shown)
            if self.autoscroll:
                # Deferred to frame_task: input can arrive off the main thread.
                self._pin_pending = True
        else:
            self.default_value = shown

    def _update_value_from_dpg(self):
        # Read-only: self.uuid is a child_window and has no value of its own,
        # so the base implementation would clobber self.value with None. The
        # value only ever arrives through set().
        pass

    def pin_to_bottom(self):
        """Main thread only. -1.0 resolves at layout time, so it stays correct
        even though get_y_scroll_max is a frame stale after content grows."""
        self._pin_pending = False
        if dpg.does_item_exist(self.uuid):
            dpg.set_y_scroll(self.uuid, -1.0)

    def service_scroll(self):
        if self._pin_pending and self.autoscroll:
            self.pin_to_bottom()

    def refit(self):
        """Re-apply the wrap width. Call after a resize."""
        if dpg.does_item_exist(self.text_uuid):
            dpg.configure_item(self.text_uuid, wrap=self._wrap_px())
            if self.autoscroll:
                self._pin_pending = True

    # ImGui re-flows add_text on its own, so the TextEditor entry point for
    # "the width changed" just needs to update the wrap column.
    rewrap = refit

    def set_wrap_enabled(self, enabled):
        pass  # always wrapped

    def set_max_lines(self, count):
        self.max_lines = count
        if dpg.does_item_exist(self.text_uuid):
            dpg.set_value(self.text_uuid, self._tail(self._raw))
            if self.autoscroll:
                self._pin_pending = True

    def copy_to_clipboard(self):
        dpg.set_clipboard_text(self._raw)

    def set_font(self, font):
        self._base_font = font
        if dpg.does_item_exist(self.text_uuid):
            dpg.bind_item_font(self.text_uuid, zoomed_font(self.node, font))

    def apply_zoom(self, ratio, exact):
        super().apply_zoom(ratio, exact)
        if dpg.does_item_exist(self.text_uuid):
            dpg.configure_item(self.text_uuid, wrap=self._wrap_px())

    def save(self, widget_container):
        # self.uuid is a child_window; dpg.get_value on it returns None, so the
        # base implementation cannot be used here.
        widget_container['name'] = self._label.strip('#')
        widget_container['value'] = self._raw
        widget_container['value_type'] = 'string'


class SelectorWidget(StringWidget):
    """Base for Combos and Radio Groups."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.horizontal_layout = kwargs.get('horizontal', False)

    def _convert_and_set(self, data):
        val = any_to_string(data)
        if dpg.does_item_exist(self.uuid):
            dpg.set_value(self.uuid, val)
        else:
            self.default_value = val
        self.value = val

    def increment(self):
        val = dpg.get_value(self.uuid)
        try:
            idx = self.combo_items.index(val)
            if idx + 1 < len(self.combo_items):
                self.set(self.combo_items[idx + 1])
        except ValueError:
            pass

    def decrement(self):
        val = dpg.get_value(self.uuid)
        try:
            idx = self.combo_items.index(val)
            if idx - 1 >= 0:
                self.set(self.combo_items[idx - 1])
        except ValueError:
            pass


class Combo(SelectorWidget):
    def _draw_widget(self):
        dpg.add_combo(self.combo_items, label=self._label, width=self._zoomed(self.widget_width),
                      tag=self.uuid, user_data=self.node, default_value=self.default_value)

    def fit_to_items(self, pad: int = 12, minimum_width: int = 20):
        """Widen the combo to its longest item at the bound font, plus the arrow.

        Returns the width applied, or None when text cannot be measured yet --
        dpg cannot measure text before a frame has been drawn, which is when
        nodes are built during a patch load, so callers retry on a later frame.
        """
        if not dpg.does_item_exist(self.uuid):
            return None
        items = [any_to_string(item) for item in self.combo_items] or ['']
        # Measured with an explicit font whenever one is known: get_text_size
        # then reports unscaled font metrics consistently, which we scale by
        # the global font scale. Without a font argument it reports unscaled
        # metrics on the first rendered frame and scaled ones after, so the
        # app's default font stands in for an unbound widget.
        font_id = self._effective_font()
        if not font_id and self.node is not None:
            font_id = getattr(self.node.app, 'font_24', None)
        text_width = 0.0
        text_height = 0.0
        try:
            for text in items:
                if font_id:
                    size = dpg.get_text_size(text, font=font_id)
                else:
                    size = dpg.get_text_size(text)
                if size is None or size[1] <= 0:
                    return None
                text_width = max(text_width, size[0])
                text_height = max(text_height, size[1])
        except Exception:
            return None
        scale = 1.0
        if font_id:
            scale = dpg.get_global_font_scale() or 1.0
        # The drop-down arrow is a square one frame-height wide.
        width = (text_width + text_height) * scale + pad
        width = max(width, minimum_width)
        dpg.configure_item(self.uuid, width=int(width))
        return width


class RadioGroup(SelectorWidget):
    def _draw_widget(self):
        dpg.add_radio_button(self.combo_items, label=self._label, tag=self.uuid,
                             user_data=self.node, horizontal=self.horizontal_layout)


class ListBox(SelectorWidget):
    def _draw_widget(self):
        dpg.add_listbox(label=self._label, width=self._zoomed(self.widget_width), tag=self.uuid,
                        user_data=self.node, num_items=8)


class ColorPicker(BasePropertyWidget):
    def _get_zero_value(self):
        return (0, 0, 0, 255)

    def set_default_value(self, data):
        self.default_value = tuple(any_to_list(data))

    def _draw_widget(self):
        dpg.add_color_picker(label=self._label, width=self._zoomed(self.widget_width), display_type=dpg.mvColorEdit_float,
                             tag=self.uuid, picker_mode=dpg.mvColorPicker_wheel, no_side_preview=False,
                             no_alpha=False, alpha_bar=True, alpha_preview=dpg.mvColorEdit_AlphaPreviewHalf,
                             user_data=self.node, no_inputs=True, default_value=self.default_value)

    def _convert_and_set(self, data):
        if not isinstance(data, tuple):
            val = tuple(any_to_array(data))
        else:
            val = data
        if dpg.does_item_exist(self.uuid):
            dpg.set_value(self.uuid, val)
        else:
            self.default_value = val
        self.value = val


class Button(BasePropertyWidget):
    def _draw_widget(self):
        btn = dpg.add_button(label=self._label, width=self._zoomed(self.widget_width), tag=self.uuid, user_data=self.node)
        if self.active_theme:
            dpg.bind_item_theme(btn, self.active_theme)


class Label(BasePropertyWidget):
    def _draw_widget(self):
        dpg.add_text(self._label, tag=self.uuid)

    def _convert_and_set(self, data):
        label_string = any_to_string(data)
        if dpg.does_item_exist(self.uuid):
            dpg.set_value(self.uuid, label_string)


class StatusLabel(Label):
    """A status line that never widens its node.

    A status that changes length every few moments made its node grow and
    shrink with it. This one takes the width the node already has from its
    other widgets (and its title), cuts longer text off with '...', and
    shows the whole text in a tooltip when it has been cut. Only the first
    line is shown; the tooltip has all of it.

    Made by Node.add_status(text, min_width=None); set it like a label.
    min_width (pixels at 100%) is a floor for nodes whose status was their
    widest element. App.run_loop calls poll() once a frame; every POLL_FRAMES
    frames it refits the status lines in view, which follows zoom, options
    being shown and other widgets resizing.
    """
    POLL_FRAMES = 10
    REWALK_POLLS = 30           # re-gather the node's other widgets this often
    FALLBACK_CHARS = 24         # before anything can be measured
    ELLIPSIS = '...'            # the fonts carry no U+2026

    _instances = weakref.WeakSet()
    _frame = 0

    def __init__(self, *args, min_width=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.min_width = min_width
        self.full_text = self._label or ''
        self.shown_text = None
        self.clipped = False
        self.status_tooltip = None
        self.status_tooltip_text = None
        self._siblings = None
        self._polls = 0
        StatusLabel._instances.add(self)

    def _draw_widget(self):
        dpg.add_text('', tag=self.uuid)
        self.status_tooltip_text = dpg.generate_uuid()
        with dpg.tooltip(parent=self.uuid, delay=0.3, show=False) as self.status_tooltip:
            dpg.add_text('', tag=self.status_tooltip_text, wrap=480)
        self.shown_text = None
        self._siblings = None
        self.refit()

    def _convert_and_set(self, data):
        text = any_to_string(data)
        if text == self.full_text and self.shown_text is not None:
            return
        self.full_text = text
        self.value = text
        self.refit()

    def apply_zoom(self, ratio, exact):
        # Text follows the zoom by itself; only the fit has to be redone.
        self.shown_text = None
        self.refit()

    @classmethod
    def poll(cls):
        cls._frame += 1
        if cls._frame % cls.POLL_FRAMES:
            return
        editor = Node.app.get_current_editor() if Node.app is not None else None
        for status in list(cls._instances):
            node = status.node
            if node is None or getattr(node, 'my_editor', None) is not editor:
                continue
            try:
                if dpg.does_item_exist(status.uuid) and dpg.is_item_visible(status.uuid):
                    status._polls += 1
                    if status._polls % cls.REWALK_POLLS == 0:
                        status._siblings = None
                    status.refit()
            except Exception as exc:
                print(f'status line: {exc}')

    # -- fitting -------------------------------------------------------------

    def refit(self):
        if not dpg.does_item_exist(self.uuid):
            return
        lines = self.full_text.split('\n')
        first = lines[0]
        glyph = self._glyph_width()
        room = self._room()
        if glyph > 0 and room is not None:
            chars = max(int(room / glyph), 1)
        else:
            chars = self.FALLBACK_CHARS
        if self.min_width and glyph > 0:
            chars = max(chars, int(self._zoomed(self.min_width) / glyph))
        if len(first) <= chars:
            shown = first
        else:
            keep = max(chars - len(self.ELLIPSIS), 1)
            shown = first[:keep].rstrip() + self.ELLIPSIS
        clipped = shown != self.full_text
        if shown != self.shown_text:
            dpg.set_value(self.uuid, shown)
            self.shown_text = shown
        if self.status_tooltip is not None and dpg.does_item_exist(self.status_tooltip):
            if clipped:
                dpg.set_value(self.status_tooltip_text, self.full_text)
            if clipped != self.clipped:
                dpg.configure_item(self.status_tooltip, show=clipped)
        self.clipped = clipped

    def _room(self):
        """Pixels from the start of the status to the node's right edge as
        its other widgets and title set it; None if not yet drawn."""
        node = self.node
        if node is None or not dpg.does_item_exist(node.uuid):
            return None
        state = dpg.get_item_state(self.uuid)
        if not state.get('visible') or 'rect_min' not in state:
            return None
        left = state['rect_min'][0]
        right = 0.0
        for item in self._sibling_items():
            if not dpg.does_item_exist(item):
                continue
            state = dpg.get_item_state(item)    # one lookup: rect and visibility
            if state.get('visible') and 'rect_max' in state:
                right = max(right, state['rect_max'][0])
        title = node.label if not node._title_bar_hidden() else ''
        if title:
            node_left = dpg.get_item_rect_min(node.uuid)[0]
            editor = getattr(node, 'my_editor', None)
            pad = editor.node_padding()[0] if editor is not None else 4
            right = max(right, node_left + self._zoomed(pad) + len(title) * self._glyph_width())
        if right <= left:
            return 0.0
        return right - left

    def _sibling_items(self):
        """The node's other leaf items: what sets its width besides this.
        Gathered by walking the node, so cached."""
        if self._siblings is not None:
            return self._siblings
        skip = {self.uuid}
        found = []

        def walk(item):
            for children in dpg.get_item_children(item).values():
                for child in children:
                    if child in skip or child == self.status_tooltip or child in TOOLTIP_ITEMS:
                        continue
                    # A widget carrying a tooltip has it as a child, and is
                    # still a leaf as far as width goes.
                    grand = [g for gs in dpg.get_item_children(child).values()
                             for g in gs if g not in TOOLTIP_ITEMS]
                    if grand:
                        walk(child)
                    else:
                        found.append(child)

        walk(self.node.uuid)
        self._siblings = found
        return found

    def _glyph_width(self):
        """On-screen advance of one character (the fonts are monospaced),
        measured over a run as TextEditor does."""
        # From what the node knows, not dpg.get_item_font, which walks every
        # item in the app (get_item_info).
        node = self.node
        font_id = None
        if node is not None:
            base = getattr(node, '_base_font', None)
            if base:
                font_id = zoomed_font(node, base)
            else:
                editor = getattr(node, 'my_editor', None)
                font_id = getattr(editor, 'zoom_font', None) or getattr(node.app, 'font_24', None)
        run = 'M' * 64
        try:
            if font_id:
                size = dpg.get_text_size(run, font=font_id)
                scale = dpg.get_global_font_scale() or 1.0
            else:
                size = dpg.get_text_size(run)
                scale = 1.0
        except Exception:
            return 0
        if not size or size[0] <= 0:
            return 0
        return (size[0] / len(run)) * scale


class Spacer(BasePropertyWidget):
    def _draw_widget(self):
        dpg.add_spacer(label='', height=13)


class TableWidget(BasePropertyWidget):
    """A grid of editable cells.

    The value is a list of rows, each a list of strings, one per cell. Every
    cell is a text input, so the table is a readout and a control at once:
    typing into a cell and pressing Enter reports the edit the way any other
    widget does. The table and its cells carry their own ids, so any number of
    tables can share a patch.
    """

    def __init__(self, *args, rows=1, columns=1, cell_width=60, **kwargs):
        super().__init__(*args, **kwargs)
        self.rows = max(1, int(rows))
        self.columns = max(1, int(columns))
        self.cell_width = cell_width
        self.cell_uuids = []

    # --- value shape ---

    def _get_zero_value(self):
        return [['0'] * self.columns for _ in range(self.rows)]

    def set_default_value(self, data):
        self.default_value = self._as_grid(data)

    def _as_grid(self, data):
        """Coerce anything array-like into rows x columns of strings.

        Accepts a list of rows, a flat list of rows*columns values, an array,
        or a single value for every cell; anything missing reads '0'.
        """
        grid = self._get_zero_value()
        if data is None:
            return grid
        if isinstance(data, np.ndarray):
            data = data.tolist()
        elif torch_available and isinstance(data, torch.Tensor):
            data = data.tolist()
        if isinstance(data, (list, tuple)):
            if len(data) > 0 and isinstance(data[0], (list, tuple)):
                for i, row in enumerate(data[:self.rows]):
                    for j, cell in enumerate(list(row)[:self.columns]):
                        grid[i][j] = any_to_string(cell)
            else:
                for index, cell in enumerate(list(data)[:self.rows * self.columns]):
                    grid[index // self.columns][index % self.columns] = any_to_string(cell)
        else:
            text = any_to_string(data)
            grid = [[text] * self.columns for _ in range(self.rows)]
        return grid

    # --- drawing ---

    def _draw_widget(self):
        # The label is what a saved patch matches this inlet by (see
        # restore_properties); tables never draw theirs, so no ## is needed.
        # Inside a node the content region is unbounded, so a table with no
        # width of its own stretches without limit. Size it from the cells:
        # each cell carries the theme's cell padding on both sides, plus the
        # outer borders.
        table_width = self._zoomed(self.columns * (self.cell_width + 8) + 2)
        with dpg.table(tag=self.uuid, label=self._label, header_row=False, user_data=self.node,
                       policy=dpg.mvTable_SizingFixedFit, width=table_width,
                       borders_innerH=True, borders_innerV=True,
                       borders_outerH=True, borders_outerV=True):
            for _ in range(self.columns):
                dpg.add_table_column(width_fixed=True, init_width_or_weight=self._zoomed(self.cell_width))
            self.cell_uuids = []
            for i in range(self.rows):
                row_uuids = []
                with dpg.table_row():
                    for j in range(self.columns):
                        row_uuids.append(dpg.add_input_text(
                            default_value=self.default_value[i][j], width=self._zoomed(self.cell_width),
                            on_enter=True, user_data=self, callback=self._cell_edited))
                self.cell_uuids.append(row_uuids)
        self.value = [list(row) for row in self.default_value]

    def zoom_items(self):
        return super().zoom_items() + [uuid for row in self.cell_uuids for uuid in row]

    def _cell_edited(self, sender=None, app_data=None, user_data=None):
        hold_active_input = self.node.active_input if self.node else None
        self._update_value_from_dpg()
        self._propagate_changes(hold_active_input)

    # --- value sync ---

    def _update_value_from_dpg(self):
        if self.cell_uuids:
            self.value = [[dpg.get_value(uid) for uid in row] for row in self.cell_uuids]

    def _convert_and_set(self, data):
        grid = self._as_grid(data)
        if self.cell_uuids:
            for i, row in enumerate(self.cell_uuids):
                for j, uid in enumerate(row):
                    dpg.set_value(uid, grid[i][j])
        else:
            self.default_value = grid
        self.value = grid

    def get_cell(self, row, col):
        if 0 <= row < self.rows and 0 <= col < self.columns:
            if self.cell_uuids:
                return dpg.get_value(self.cell_uuids[row][col])
            return self.value[row][col]
        return None

    def set_cell(self, row, col, value):
        if 0 <= row < self.rows and 0 <= col < self.columns:
            text = any_to_string(value)
            if self.cell_uuids:
                dpg.set_value(self.cell_uuids[row][col], text)
            if self.value is None:
                self.value = self._get_zero_value()
            self.value[row][col] = text
            return True
        return False

    def set_visibility(self, visibility_state: str = 'show_all') -> None:
        super().set_visibility(visibility_state)
        enable = visibility_state != 'hidden'
        for row in self.cell_uuids:
            for uid in row:
                if enable:
                    dpg.enable_item(uid)
                else:
                    dpg.disable_item(uid)

    # --- persistence ---

    def save(self, widget_container: Dict[str, Any]) -> None:
        widget_container['name'] = self._label.strip('#')
        self._update_value_from_dpg()
        widget_container['value'] = [list(row) for row in self.value]
        widget_container['value_type'] = 'list'

    def load(self, widget_container: Dict[str, Any]) -> None:
        if 'value' in widget_container:
            self.set(widget_container['value'])


class DragFloatN(ScalarWidget):
    """A row of drag_floats whose width follows the data.

    The row starts `columns` wide and grows on demand, up to max_columns,
    when a wider list is set on it: new items are added into the live row.
    A narrower list parks the surplus items hidden as spares rather than
    deleting them, and a later widening takes the spares back first, so the
    row never destroys an item and never holds more than its widest shape.

    `uuids` always holds exactly the active, existing columns. Everything
    that walks it (value reads, save, restore's compare, show/hide, format
    and width) sees the row's current width and nothing else; spares live
    in `spare_uuids`.

    A row marked `deferred` before its node is created draws nothing at
    creation: its items do not exist, `uuids` is empty, and its value lives
    in default_value until draw_deferred() builds it into its attribute.
    Every dpg call that binds, labels or generates ids walks the whole item
    tree, so a row that is not shown costs nothing until it is.
    """
    max_columns = 8

    def __init__(self, *args, columns=1, **kwargs):
        super().__init__(*args, **kwargs)
        self.columns = max(1, min(int(columns), self.max_columns))
        # Generate extra UUIDs
        for _ in range(self.columns - 1):
            self.uuids.append(dpg.generate_uuid())
        self.spare_uuids = []
        self.deferred = False
        self.speed = 0.01

    def _force_horizontal(self):
        return True

    def _get_zero_value(self):
        return [0.0] * self.columns

    def _column_label(self, index):
        # The visible label sits after the last column. With more than one
        # column the first carries the same name hidden ('##'), which is what
        # a saved row is matched against on restore.
        if index == self.columns - 1:
            return self._label
        if index == 0:
            return '##' + self._label
        return ''

    # ------------------------------------------------------------ drawing

    def create(self) -> None:
        if self.deferred:
            # Nothing exists yet. Keep the value in default_value and leave
            # uuids empty so nothing that walks it touches a missing item.
            self._init_default_value()
            self.uuids = []
            return
        super().create()

    def _draw_widget(self):
        mn, mx = self._get_limits(-math.inf, math.inf)
        # Default value comes as list from init
        for i in range(self.columns):
            val = 0.0
            if self.default_value and i < len(self.default_value):
                val = self.default_value[i]
            dpg.add_drag_float(width=self._zoomed(self.widget_width), clamped=True, label=self._column_label(i), tag=self.uuids[i],
                               max_value=mx, min_value=mn, user_data=self.node,
                               default_value=val, speed=self.speed)

    def draw_deferred(self, template=None):
        """Build a deferred row into its attribute, on first show. `template`
        is a column state from template_state() to copy the look from; the
        row has no drawn column of its own to copy."""
        if not self.deferred or self._drawn():
            return
        if self.input is None or not dpg.does_item_exist(self.input.uuid):
            return
        self.uuids = [self.uuid] + [dpg.generate_uuid() for _ in range(self.columns - 1)]
        self.deferred = False
        dpg.push_container_stack(self.input.uuid)
        try:
            BasePropertyWidget.create(self)
        finally:
            dpg.pop_container_stack()
        if template is not None:
            for uuid in self.uuids:
                self._sync_column(uuid, template)

    def _drawn(self):
        return bool(self.uuids) and dpg.does_item_exist(self.uuid)

    @staticmethod
    def _off_main_thread():
        app = Node.app
        if app is None:
            return False
        return threading.get_ident() != getattr(app, 'main_thread_id', threading.get_ident())

    def _draw_column(self, uuid):
        """Add one more drag_float into the live row, right after the last
        active column (so ahead of any trigger button that follows the row)."""
        siblings = dpg.get_item_children(self.h_group_uuid, 1)
        before = 0
        last = self.uuids[-1]
        if last in siblings:
            at = siblings.index(last) + 1
            if at < len(siblings):
                before = siblings[at]
        dpg.add_drag_float(tag=uuid, parent=self.h_group_uuid, before=before, width=self._zoomed(self.widget_width),
                           clamped=True, label='', user_data=self, default_value=0.0, speed=self.speed,
                           callback=lambda s, a, u: self.value_changed(a))

    @staticmethod
    def template_state(uuid):
        """The look of a drawn column, read once so many columns can copy it:
        each of these reads walks the item tree."""
        cfg = dpg.get_item_configuration(uuid)
        info = dpg.get_item_info(uuid)
        return {'settings': {key: cfg[key] for key in ('width', 'format', 'speed', 'min_value', 'max_value') if key in cfg},
                'theme': info.get('theme'), 'handlers': info.get('handlers'),
                'enabled': dpg.is_item_enabled(uuid)}

    def _sync_column(self, uuid, template=None):
        """Give a column a drawn column's current look. Width, format, speed,
        limits, theme, handlers and enabled state can all have been changed on
        the row since it was drawn, by code that walks uuids -- which a spare,
        or an item that did not exist yet, was not in."""
        if template is None:
            template = self.template_state(self.uuid)
        if template['settings']:
            dpg.configure_item(uuid, **template['settings'])
        if template['theme']:
            dpg.bind_item_theme(uuid, template['theme'])
        if template['handlers']:
            dpg.bind_item_handler_registry(uuid, template['handlers'])
        if template['enabled']:
            dpg.enable_item(uuid)
        else:
            dpg.disable_item(uuid)

    def set_columns(self, n, template=None):
        """Resize the row to n active columns (1..max_columns), growing into
        the live widget if it has been drawn. Once drawn this must run on the
        main thread; set() defers there itself."""
        n = max(1, min(int(n), self.max_columns))
        if n == self.columns:
            return
        if not self._drawn():
            self.columns = n
            self._plan_uuids()
            if isinstance(self.default_value, list):
                self.default_value = (list(self.default_value) + [0.0] * n)[:n]
                self.value = list(self.default_value)
            return
        while self.columns < n:
            if self.spare_uuids:
                uuid = self.spare_uuids.pop(0)
                dpg.show_item(uuid)
            else:
                uuid = dpg.generate_uuid()
                self._draw_column(uuid)
            self.uuids.append(uuid)
            self.columns += 1
            self._sync_column(uuid, template)
        while self.columns > n:
            uuid = self.uuids.pop()
            self.spare_uuids.insert(0, uuid)
            self.columns -= 1
            dpg.hide_item(uuid)
        if isinstance(self.default_value, list):
            self.default_value = (list(self.default_value) + [0.0] * n)[:n]
        for i, uuid in enumerate(self.uuids):
            dpg.configure_item(uuid, label=self._column_label(i))
        for uuid in self.spare_uuids:
            dpg.configure_item(uuid, label='')
        self._update_value_from_dpg()

    # ------------------------------------------------------------ values

    def _plan_uuids(self):
        """A row that has ids allocated but no items yet (created normally,
        not deferred, and set before its node is drawn) keeps one id per
        column so _draw_widget finds them."""
        if not self.uuids:
            return
        while len(self.uuids) < self.columns:
            self.uuids.append(dpg.generate_uuid())
        del self.uuids[self.columns:]

    def _set_undrawn(self, vals):
        """Hold values for a row that has no items yet."""
        self.columns = max(1, min(len(vals), self.max_columns))
        self._plan_uuids()
        self.default_value = list(vals[:self.columns])
        self.value = list(self.default_value)

    def _convert_and_set(self, data):
        if isinstance(data, np.ndarray):
            data = data.flatten().tolist()
        if isinstance(data, list):
            if len(data) == 0:
                return
            if len(data) == 1 and is_number(data[0]):
                self._apply_val_to_all(any_to_float(data[0]))
                self.value = data
                return
            width = min(len(data), self.max_columns)
            if not self._drawn():
                vals = [self._clamp(any_to_float(d)) if is_number(d) else 0.0 for d in data[:width]]
                self._set_undrawn(vals)
                return
            if width != self.columns:
                if self._off_main_thread():
                    # Creating items off the render thread is unsafe: land the
                    # whole set on the main thread instead.
                    Node.app.queue_main_thread_call(self._convert_and_set, data)
                    return
                self.set_columns(width)
            vals = []
            for index, datum in enumerate(data[:width]):
                if is_number(datum):
                    val = self._clamp(any_to_float(datum))
                    dpg.set_value(self.uuids[index], val)
                    vals.append(val)
            self.value = vals
        elif is_number(data):
            val = any_to_float(data)
            self._apply_val_to_all(val)
            self.value = data

    def _apply_val_to_all(self, val):
        clamped = self._clamp(val)
        if not self._drawn():
            self._set_undrawn([clamped] * max(1, self.columns))
            return
        for uuid in self.uuids:
            dpg.set_value(uuid, clamped)

    def _update_value_from_dpg(self):
        if not self._drawn():
            return          # the value is already what we hold
        super()._update_value_from_dpg()

    def save(self, widget_container: Dict[str, Any]) -> None:
        if self._drawn():
            super().save(widget_container)
            return
        widget_container['name'] = self._label.strip('#')
        value = any_to_list(self.value) if self.value is not None else list(self.default_value or [0.0])
        if self.columns == 1 and len(value) == 1:
            value = value[0]
        widget_container['value'] = value
        widget_container['value_type'] = type(value).__name__

    def set_format(self, format: str) -> None:
        for uuid in self.uuids:
            dpg.configure_item(uuid, format=format)

    def set_default_value(self, data):
        self.default_value = any_to_list(data)


# --- 4. The Factory ---

class WidgetFactory:
    """
    Replaces the monolithic __init__ dispatch.
    Usage: widget = WidgetFactory.create('drag_float', label="My Float", node=self, ...)
    """
    _REGISTRY = {
        'drag_float': DragFloat,
        'slider_float': SliderFloat,
        'slider_float_vertical': VerticalSliderFloat,
        'knob_float': KnobFloat,
        'input_float': InputFloat,
        'drag_int': DragInt,
        'slider_int': SliderInt,
        'input_int': InputInt,
        'checkbox': CheckboxWidget,
        'text_input': TextInput,
        'text_editor': TextEditor,
        'text_display': TextDisplay,
        'combo': Combo,
        'radio_group': RadioGroup,
        'list_box': ListBox,
        'color_picker': ColorPicker,
        'button': Button,
        'label': Label,
        'status': StatusLabel,
        'spacer': Spacer,
        'table': TableWidget,
        'drag_float_n': DragFloatN
    }

    @staticmethod
    def create(widget_type, label, **kwargs) -> BasePropertyWidget:
        widget_class = WidgetFactory._REGISTRY.get(widget_type)
        if widget_class is None:
            raise ValueError(
                f"WidgetFactory: unknown widget_type {widget_type!r} "
                f"(label={label!r}). Known types: {sorted(WidgetFactory._REGISTRY)}"
            )
        return widget_class(label, widget_type=widget_type, **kwargs)


# --- Backwards Compatibility Wrapper (Optional) ---
# If you don't want to change the code instantiation in Node class, use this:

def PropertyWidget(label: str = "", uuid=None, node=None, widget_type=None, **kwargs):
    return WidgetFactory.create(widget_type, label, uuid=uuid, node=node, **kwargs)


class NodeInput:
    # Hover text written in code (add_input(..., tooltip=...)); it wins over
    # the help page's description of this inlet.
    tooltip = None
    label_tooltip_text_uuid = None

    def __init__(self, label: str = "", uuid=None, node=None, widget_type=None, widget_uuid=None, widget_width=80, triggers_execution=False, trigger_button=False, default_value=None, min=None, max=None, cross_thread_latest=False, **kwargs):
        self._label = label
        if uuid is None:
            self.uuid = dpg.generate_uuid()
        else:
            self.uuid = uuid
        self.label_uuid = None
        self._parents = []  # input attribute
        self._data = None  # (was zero)
        if default_value is not None:
            self._data = default_value
        self.executor = False
        self.triggers_execution = triggers_execution
        self.node = node
        self.input = None
        self.input_index = -1
        self.fresh_input = False
        self.node_attribute = None
        self.received_bang = False
        self.received_type = None

        # Cross-thread "latest-wins" mailbox. When a non-main thread sends
        # data into this input, the write is stashed under a lock and the
        # main-thread side effects (widget/theme updates, callback, execute)
        # are deferred to the owning node's mailbox pump. Same-thread sends
        # bypass this entirely and behave identically to before.
        self.cross_thread_latest = cross_thread_latest
        self._mailbox_lock = threading.Lock() if cross_thread_latest else None
        self._mailbox_pending = False
        self._mailbox_data = None
        self._mailbox_orig_type = None
        self._mailbox_dropped = 0
        if cross_thread_latest and node is not None:
            node._register_mailboxed_input(self)

        self.bang_repeats_previous = True
        if widget_type == 'checkbox':
            self.bang_repeats_previous = False

        self.widget = None
        self.widget_has_trigger = trigger_button
        self.trigger_widget = None
        if widget_type:
            self.widget = PropertyWidget(label, uuid=widget_uuid, node=node, widget_type=widget_type, width=widget_width, triggers_execution=triggers_execution, trigger_button=trigger_button, default_value=default_value, min=min, max=max, **kwargs)
            self.widget.input = self
        self.callback = None
        self.trigger_callback = None
        self.user_data = None
        self.variable = None
        self.action = None
        self.accepted_types = None
        self.type_mask = 0
        self.name_archive = []

    def get_label(self) -> str:
        return self._label

    def set_label(self, name: str) -> None:
        self._label = name
        if self.widget is None:
            dpg.set_value(self.label_uuid, self._label)
        else:
            dpg.set_item_label(self.widget.uuid, self._label)

    def set_tooltip(self, text, delay=None):
        self.tooltip = text
        if self.widget is not None:
            self.widget.set_tooltip(text, delay)
        else:
            attach_label_tooltip(self, text)

    def set_input(self, widget_input: 'NodeInput') -> None:
        self.input = widget_input
        if self.widget is not None:
            self.widget.input = self.input

    def show(self) -> None:
        dpg.show_item(self.uuid)

    def hide(self) -> None:
        dpg.hide_item(self.uuid)

    def conform_to_int_list(self):
        data = self()
        int_list = None
        if data is not None:
            int_list = any_to_int_list(data)
            if self.widget is not None:
                if not self.widget.edited:
                    display_str = str(int_list)[1:-1]
                    self.set(display_str)
        return int_list

    def set_visibility(self, visibility_state: str = 'show_all') -> None:
        if visibility_state == 'show_all':
            if self.node.do_not_delete:
                dpg.bind_item_theme(self.uuid, theme=Node.app.do_not_delete_theme)
            else:
                dpg.bind_item_theme(self.uuid, theme=Node.app.global_theme)
        elif visibility_state == 'widgets_only':
            if self.widget is None:
                dpg.bind_item_theme(self.uuid, theme=Node.app.invisible_theme)
            else:
                dpg.bind_item_theme(self.uuid, theme=Node.app.widget_only_theme)
        else:
            dpg.bind_item_theme(self.uuid, theme=Node.app.invisible_theme)
        if self.widget is not None:
            self.widget.set_visibility(visibility_state)

    def create(self, parent: int) -> None:
        self.node_attribute = dpg.node_attribute(parent=parent, attribute_type=dpg.mvNode_Attr_Input, user_data=self, id=self.uuid)

        with self.node_attribute:
            if self.widget is None:
                with dpg.group(horizontal=self.widget_has_trigger):
                    if self.widget_has_trigger:
                        if self.trigger_callback is not None:
                            self.trigger_widget = dpg.add_button(label='', width=zoomed_size(self.node, 14), callback=self.trigger_callback)
                        else:
                            self.trigger_widget = dpg.add_button(label='', width=zoomed_size(self.node, 14), callback=self.trigger)
                        with dpg.theme() as item_theme:
                            with dpg.theme_component(dpg.mvAll):
                                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 8, category=dpg.mvThemeCat_Core)
                        dpg.bind_item_theme(self.trigger_widget, item_theme)
                    self.label_uuid = dpg.add_text(self._label)

            else:
                if self.callback:
                    self.widget.callback = self.callback
                if self.widget_has_trigger and self.trigger_callback is not None:
                    self.widget.trigger_callback = self.trigger_callback
                self.widget.user_data = self.user_data
                self.widget.create()

    def set_default_value(self, data: Any) -> None:
        if self.widget is not None:
            self.widget.set_default_value(data)

    def add_callback(self, callback: Callable, user_data: Optional[Any] = None) -> None:
        self.callback = callback
        self.user_data = user_data

    def add_trigger_callback(self, callback: Callable, user_data: Optional[Any] = None) -> None:
        self.trigger_callback = callback
        self.user_data = user_data
        if self.trigger_widget is not None:
            self.trigger_widget.add_callback(callback, user_data)

    def __call__(self) -> Any:
        if self.fresh_input:
            self.fresh_input = False
            return self._data
        self.fresh_input = False
        if self.widget:
            return self.get_widget_value()
        return self._data

    def get_received_data(self) -> Any:
        self.fresh_input = False
        return self._data

    def get_data(self) -> Any:
        self.fresh_input = False
        if self.widget:
            return self.get_widget_value()
        return self._data

    def attach_to_variable(self, variable: 'Variable') -> None:
        self.variable = variable
        self.variable.property = self
        self.widget.attach_to_variable(variable)

    def attach_to_action(self, action: 'Action') -> None:
        self.action = action
        self.widget.attach_to_action(action)

    def delete_parents(self) -> None:
        for p in self._parents:  # output linking to this
            p.remove_child(self)
            for l in p.links:
                if dpg.does_item_exist(l):
                    d = dpg.get_item_user_data(l)
                    input_ = d[1]
                    if input_.uuid == self.uuid:
                        dpg.delete_item(l)

        self._parents = []

    def remove_parent(self, parent: 'NodeOutput') -> None:
        if parent in self._parents:
            self._parents.remove(parent)

    def receive_data(self, data: Any, orig_type: Optional[Type] = None) -> None:
        # Cross-thread "latest-wins" mailbox. Off-thread writers drop the
        # value into a slot and return; the owning node's main-thread pump
        # replays receive_data on the next frame_task tick. Same-thread
        # sends (including the existing 60 Hz patches) fall through to the
        # original code path unchanged.
        if (self.cross_thread_latest
                and Node.app is not None
                and threading.get_ident() != getattr(Node.app, 'main_thread_id', threading.get_ident())):
            with self._mailbox_lock:
                if self._mailbox_pending:
                    self._mailbox_dropped += 1
                self._mailbox_data = data
                self._mailbox_orig_type = orig_type
                self._mailbox_pending = True
            self.node._mailbox_dirty = True
            return
        # if Node.app.trace:
        #     Node.app.increment_trace_indent()
        #     print(Node.app.trace_indent, end='')
        #     print('->', self.node.label + ':[' + self.get_label() + ']')
        if data is not None:
            if orig_type is None:
                self.received_type = type(data)
            if not self.node.check_for_messages(data):
                self.node.active_input = self
                if isinstance(data, list) and len(data) == 1 and isinstance(data[0], str) and data[0] == 'bang':
                    data = data[0]
                if isinstance(data, str) and data == 'bang':
                    self.received_bang = True
                    if self.bang_repeats_previous:
                        if self.widget:
                            data = self.get_widget_value()
                        else:
                            data = self._data

                self._data = data
                self.fresh_input = True
                if Node.app.show_active_pins and self.node.visibility == 'show_all' and not self.node.presenting() and dpg.does_item_exist(self.uuid):
                    try:
                        theme = _get_pin_active_theme()
                        if Node.app.color_code_pins:
                            t = self.received_type
                            if t is list:
                                theme = _get_pin_active_list_theme()
                            elif t is np.ndarray:
                                theme = _get_pin_active_array_theme()
                            elif torch_available and t is torch.Tensor:
                                theme = _get_pin_active_tensor_theme()
                            elif t is str:
                                theme = _get_pin_active_bang_theme() if self.received_bang else _get_pin_active_string_theme()
                        Node.app.get_current_editor().flash_pin(self.uuid, theme)
                    except Exception as e:
                        print(f"NodeInput pin theme error (node='{self.node.label}'): {e}")
                if self.accepted_types:
                    if self.type_mask == 0:
                        self.type_mask = create_type_mask_from_list(self.accepted_types)
                    data = conform_to_type_mask(data, self.type_mask)
                if self.widget:
                    self.widget.set(data)
                if self.callback:
                    self.callback()
                self.received_bang = False
                self.node.active_input = None
        else:
            self._data = data
            self.fresh_input = True
        self.received_bang = False
        # if Node.app.trace:
        #     Node.app.decrement_trace_indent()

    def conform_to_accepted_types(self, data: Any) -> Any:
        if self.accepted_types:
            t = type(data)
            if t in self.accepted_types:
                return data

        return data

    def trigger(self) -> None:
        # Off-thread trigger: receive_data has already deposited the value
        # in the mailbox; execute() will fire from the main-thread pump.
        if (self.cross_thread_latest
                and Node.app is not None
                and threading.get_ident() != getattr(Node.app, 'main_thread_id', threading.get_ident())):
            return
        if self.triggers_execution and not self.node.message_handled:
            self.node.active_input = self
            if Node.app.trace:
                Node.app.increment_trace_indent()
                # print(Node.app.trace_indent, end='')
                # print('>> ' + self.node.label + ':[' + self.get_label() + ']')
            try:
                self.node.execute()
            except Exception as exc_:
                import traceback
                print(f"Exception in node '{self.node.label}' execute:")
                traceback.print_exception(exc_)
            if Node.app.trace:
                Node.app.decrement_trace_indent()
            self.node.active_input = None
        else:
            self.node.message_handled = False

    def set_parent(self, parent: 'NodeOutput') -> None:
        if parent not in self._parents:
            self._parents.append(parent)

    def get_parents(self) -> List['NodeOutput']:
        return self._parents

    def save(self, input_container: Dict[str, Any]) -> bool:
        if self.widget:
            self.widget.save(input_container)
            return True
        return False

    def load(self, input_container: Dict[str, Any]) -> None:
        if self.widget:
            self.widget.load(input_container)

    def get_widget_value(self) -> Any:
        if self.widget:
            return self.widget.value

    def set(self, data: Any, propagate: bool = True) -> None:
        if isinstance(data, list):
            if len(data) == 1:
                data = data[0]
            else:
                if self.widget is not None and self.widget.widget in ['text_input', 'combo', 'radio_group', 'text_editor', 'text_display']:
                    data = any_to_string(data)
                elif self.widget is not None and self.widget.widget in ('drag_float_n', 'color_picker'):
                    pass
                else:
                    data = data[0]
        self._data = data
        if self.widget:
            self.widget.set(data, False)
        if self.variable and propagate:
            self.variable.set_value(data)

    def set_font(self, font: Any) -> None:
        self._base_font = font
        dpg.bind_item_font(self.uuid, zoomed_font(self.node, font))
        if self.widget:
            self.widget.set_font(font)

    @property
    def data(self):
        return self._data


class NodeIntInput(NodeInput):
    def __init__(self, label: str = "", uuid=None, node=None, widget_type=None, widget_uuid=None, widget_width=80, triggers_execution=False, trigger_button=False, default_value=None, min=None, max=None):
        super().__init__(label, uuid, node, widget_type, widget_uuid, widget_width, triggers_execution, trigger_button, default_value, min, max)

    def receive_data(self, data: Any, orig_type: Optional[Type] = None) -> None:
        self.received_type = type(data)
        if self.received_type is str and data == 'bang':
            self.received_bang = True
            data = self._data
        else:
            self.received_bang = False
        if data is None:
            super().receive_data(None, self.received_type)
            return
        int_data = any_to_int(data, validate=True)
        super().receive_data(int_data, self.received_type)


class NodeFloatInput(NodeInput):
    def __init__(self, label: str = "", uuid=None, node=None, widget_type=None, widget_uuid=None, widget_width=80, triggers_execution=False, trigger_button=False, default_value=None, min=None, max=None):
        super().__init__(label, uuid, node, widget_type, widget_uuid, widget_width, triggers_execution, trigger_button, default_value, min, max)

    def receive_data(self, data: Any, orig_type: Optional[Type] = None) -> None:
        self.received_type = type(data)
        if self.received_type is str and data == 'bang':
            self.received_bang = True
            data = self._data
        else:
            self.received_bang = False
        if data is None:
            super().receive_data(None, self.received_type)
            return
        float_data = any_to_float(data, validate=True)
        super().receive_data(float_data, self.received_type)


class NodeBoolInput(NodeInput):
    def __init__(self, label: str = "", uuid=None, node=None, widget_type=None, widget_uuid=None, widget_width=80, triggers_execution=False, trigger_button=False, default_value=None, min=None, max=None):
        super().__init__(label, uuid, node, widget_type, widget_uuid, widget_width, triggers_execution, trigger_button, default_value, min, max)

    def receive_data(self, data: Any, orig_type: Optional[Type] = None) -> None:
        self.received_type = type(data)
        if self.received_type is str and data == 'bang':
            self.received_bang = True
            data = self._data
        else:
            self.received_bang = False
        if data is None:
            super().receive_data(None, self.received_type)
            return
        bool_data = any_to_bool(data)
        super().receive_data(bool_data, self.received_type)


class NodeStringInput(NodeInput):
    def __init__(self, label: str = "", uuid=None, node=None, widget_type=None, widget_uuid=None, widget_width=80, triggers_execution=False, trigger_button=False, default_value=None, min=None, max=None):
        super().__init__(label, uuid, node, widget_type, widget_uuid, widget_width, triggers_execution, trigger_button, default_value, min, max)
        self.strip_returns = True

    def set_strip_returns(self, value: bool) -> None:
        self.strip_returns = value

    def receive_data(self, data: Any, orig_type: Optional[Type] = None) -> None:
        self.received_type = type(data)
        if self.received_type is str and data == 'bang':
            self.received_bang = True
            if self.bang_repeats_previous:
                if self.widget:
                    data = self.get_widget_value()
                else:
                    data = self._data
        else:
            self.received_bang = False
        if data is None:
            super().receive_data(None, self.received_type)
            return
        string_data = any_to_string(data, strip_returns=self.strip_returns)
        super().receive_data(string_data, self.received_type)


class NodeListInput(NodeInput):
    def __init__(self, label: str = "", uuid=None, node=None, widget_type=None, widget_uuid=None, widget_width=80, triggers_execution=False, trigger_button=False, default_value=None, min=None, max=None):
        super().__init__(label, uuid, node, widget_type, widget_uuid, widget_width, triggers_execution, trigger_button, default_value, min, max)

    def receive_data(self, data: Any, orig_type: Optional[Type] = None) -> None:
        self.received_type = type(data)
        if self.received_type is str and data == 'bang':
            self.received_bang = True
            data = self._data
        else:
            self.received_bang = False
        if data is None:
            super().receive_data(None, self.received_type)
            return
        list_data = any_to_list(data)
        super().receive_data(list_data, self.received_type)


class NodeArrayInput(NodeInput):
    def __init__(self, label: str = "", uuid=None, node=None, widget_type=None, widget_uuid=None, widget_width=80, triggers_execution=False, trigger_button=False, default_value=None, min=None, max=None):
        super().__init__(label, uuid, node, widget_type, widget_uuid, widget_width, triggers_execution, trigger_button, default_value, min, max)

    def receive_data(self, data: Any, orig_type: Optional[Type] = None) -> None:
        self.received_type = type(data)
        if self.received_type is str and data == 'bang':
            self.received_bang = True
            data = self._data
        else:
            self.received_bang = False
        if data is None:
            super().receive_data(None, self.received_type)
            return
        array_data = any_to_array(data, validate=True)
        super().receive_data(array_data, self.received_type)


class NodeTensorInput(NodeInput):
    def __init__(self, label: str = "", uuid=None, node=None, widget_type=None, widget_uuid=None, widget_width=80, triggers_execution=False, trigger_button=False, default_value=None, min=None, max=None):
        super().__init__(label, uuid, node, widget_type, widget_uuid, widget_width, triggers_execution, trigger_button, default_value, min, max)

    def receive_data(self, data: Any, orig_type: Optional[Type] = None) -> None:
        self.received_type = type(data)
        if torch_available:
            if self.received_type is str and data == 'bang':
                data = self._data
                self.received_bang = True
            else:
                self.received_bang = False
            if data is None:
                super().receive_data(None, self.received_type)
                return
            tensor_data = any_to_tensor(data, validate=True)
            super().receive_data(tensor_data, self.received_type)


class NodeNumericalInput(NodeInput):
    def __init__(self, label: str = "", uuid=None, node=None, widget_type=None, widget_uuid=None, widget_width=80, triggers_execution=False, trigger_button=False, default_value=None, min=None, max=None):
        super().__init__(label, uuid, node, widget_type, widget_uuid, widget_width, triggers_execution, trigger_button, default_value, min, max)
        self.numerical_data = None
        if default_value is not None:
            self.to_numerical(default_value)

    def to_numerical(self, data: Any) -> None:
        if data is None:
            self.numerical_data = None
            return
        t = type(data)
        if t == str:
            self.numerical_data = string_to_float_or_int(data)
        elif t == list:
            numerical_data = list_to_array(data)
            if numerical_data is not None:
                self.numerical_data = numerical_data
        elif t in [bool, np.bool_]:
            if data:
                self.numerical_data = 1
            else:
                self.numerical_data = 0
        else:
            self.numerical_data = data

    def receive_data(self, data: Any, orig_type: Optional[Type] = None) -> None:
        super().receive_data(data, orig_type)
        self.to_numerical(data)

    def __call__(self) -> Any:
        self.fresh_input = False
        if self.widget:
            return self.get_widget_value()
        return self.numerical_data


class Conduit:
    def __init__(self, label: str) -> None:
        self.label = label
        self.clients = []

    def transmit(self, data: Any, from_client: Optional[Any] = None) -> None:
        for client in self.clients:
            if client != from_client:
                client.receive(self.label, data)

    def attach_client(self, client: Any) -> None:
        if client not in self.clients:
            self.clients.append(client)

    def detach_client(self, client: Any) -> None:
        if client in self.clients:
            self.clients.remove(client)


class Variable:
    def __init__(self, label: str, default_value=0.0, setter=None, getter=None) -> None:
        self.label = label
        self.property = None
        self.clients = []
        self.value = default_value
        self.set_callback = setter
        self.get_callback = getter

    def notify_clients_of_value_change(self, from_client: Optional[Any] = None) -> None:
        for client in self.clients:
            if client != from_client:
                client.variable_update()

    def set(self, data: Any, from_client: Optional[Any] = None) -> None:
        if self.property and from_client != self.property.node:
            self.property.set(data, propagate=False)
        self.set_value(data)
        self.notify_clients_of_value_change(from_client)

    def __call__(self) -> Any:
        if self.property:
            self.value = self.property()
        else:
            self.value = self.get_value()
        return self.value

    def get(self) -> Any:
        if self.property:
            self.value = self.property()
        else:
            self.value = self.get_value()
        return self.value

    def attach_client(self, client: Any) -> None:
        if client not in self.clients:
            self.clients.append(client)

    def detach_client(self, client: Any) -> None:
        if client in self.clients:
            if self.property is not None and self.property.node == client:
                self.property = None
            self.clients.remove(client)

    def set_value(self, data: Any) -> None:  # does not notify_clients_of_value_change
        self.value = data
        if self.set_callback:
            self.set_callback(data)

    def get_value(self) -> Any:
        if self.get_callback:
            return self.get_callback()
        return self.value


# Action allows you to set a function in your python code that will be called
# if bound button is clicked or bound menu option is selected
class Action:
    def __init__(self, label: str, action_function):
        self.label = label
        self.property = None
        self.clients = []
        self.action_function = action_function

    def perform(self) -> None:
        if self.action_function is not None:
            self.action_function()

class NodeGroup:
    """A wrapper for a Dear PyGui group widget within a Node."""

    def __init__(self, tag: Union[str, int], parent_node: 'Node', **kwargs):
        self.tag = tag
        self.parent_node = parent_node
        self.kwargs = kwargs  # Store extra dpg options like 'horizontal'

class Node:
    app = None
    inactive_theme = None
    active_theme = None
    active_theme_red = None
    active_theme_green = None
    active_theme_yellow = None
    active_theme_blue = None
    active_theme_pink = None
    active_theme_base = None

    def __init__(self, label: str, data: Any, args: Optional[List[str]] = None) -> None:
        self.label = label
        self.data = data
        self.uuid = dpg.generate_uuid()
        self.static_uuid = dpg.generate_uuid()
        self.inputs = []
        self.outputs = []
        self.options = []
        self.properties = []
        self.displays = []
        self.ordered_elements = []
        # Items the node draws for itself - a plot, a canvas, an image - whose
        # size is in pixels and so follows the patcher's zoom. A node puts
        # them here as it makes them, at self.zoomed() size, and custom_zoom
        # keeps them in step.
        self.zoom_scaled_items = []
        self.message_handlers = {}
        self.message_handlers['set_preset'] = self.set_preset_state
        self.message_handlers['get_preset'] = self.get_preset_state
        self.message_handlers['options'] = self.show_options
        self.message_handled = False

        self.property_registery = {}

        self._data = data
        self.unparsed_args = args
        self.ordered_args = []
        self.horizontal = False
        self.loaded_uuid = -1
        self.stable_id = None  # editor-local sticky id; assigned by NodeEditor.add_node
        self.options_visible = False
        self.has_frame_task = False
        self.created = False
        self.parse_args()
        self.my_editor = self.app.get_current_editor()
        self.draggable = True
        self.visibility = 'show_all'
        self.presentation_state = 'show_all'
        # What the node showed in edit mode, kept while presenting so leaving
        # presentation puts it back rather than revealing everything.
        self.edit_visibility = 'show_all'
        self.edit_draggable = True
        self.do_not_delete = False
        # drawn in the highlight theme: a help page's featured node
        self.highlighted = False
        self.active_input = None
        self.in_loading_process = False
        self.show_options_check = None
        self.help_file_name = None
        # Cross-thread mailbox state (see NodeInput.cross_thread_latest).
        self._mailboxed_inputs = []
        self._mailbox_dirty = False
        if Node.active_theme is None:
            self.create_button_themes()

    def first_frame(self):
        pass

    def custom_cleanup(self) -> None:
        pass

    def get_patcher_path(self):
        path = ''
        if self.my_editor is not None:
            patcher = self.my_editor
            
            # Build the path from this patcher up to the root
            while True:
                # Does this patcher have an oscq_host actively asserting a namespace?
                host_name = None
                for n in getattr(patcher, '_nodes', []):
                    if getattr(n, '_is_oscq_host', False):
                        if hasattr(n, '_service_name_property') and n._service_name_property is not None:
                            val = n._service_name_property()
                            if val and val != '':
                                host_name = val
                                break
                        if hasattr(n, 'service_name') and n.service_name != '':
                            host_name = n.service_name
                            break
                            
                # If we found an explicit host naming claim, use it and terminate traversal
                if host_name:
                    path = '/' + host_name + path
                    break
                    
                # Otherwise gracefully fallback to using the file name
                path = '/' + patcher.patch_name + path
                
                if getattr(patcher, 'parent_patcher', None) is not None:
                    patcher = patcher.parent_patcher
                else:
                    break
                    
        return path

    def get_patcher_name(self):
        if self.my_editor is not None:
            return self.my_editor.patch_name

    def cleanup(self) -> None:
        # Safe to run twice, and on items that were never drawn or are already
        # gone: some nodes call this again from __del__ as a fallback, and a
        # deferred widget has no item until first shown.
        def delete(uuid):
            if uuid is not None and dpg.does_item_exist(uuid):
                dpg.delete_item(uuid)
        self.remove_frame_tasks()
        self.custom_cleanup()
        for input_ in self.inputs:
            input_.delete_parents()
            if input_.widget is not None:
                delete(input_.widget.uuid)
            delete(input_.uuid)
        for output_ in self.outputs:
            output_.remove_links()
            delete(output_.uuid)
        for property_ in self.properties:
            if property_.widget:
                delete(property_.widget.uuid)
            delete(property_.uuid)

    def set_draggable(self, can_drag: bool) -> None:
        self.draggable = can_drag
        dpg.configure_item(self.uuid, draggable=self.draggable)

    def set_highlight(self, on: bool) -> None:
        self.highlighted = on
        self.set_visibility(self.visibility)

    def set_visibility(self, visibility_state: str = 'show_all') -> None:
        self.visibility = visibility_state
        if visibility_state == 'show_all':
            if self.highlighted:
                dpg.bind_item_theme(self.uuid, theme=self.app.highlight_theme)
            elif self.do_not_delete:
                dpg.bind_item_theme(self.uuid, theme=self.app.do_not_delete_theme)
            elif not self.draggable:
                dpg.bind_item_theme(self.uuid, theme=self.app.locked_position_theme)
            else:
                dpg.bind_item_theme(self.uuid, theme=self.app.global_theme)
            dpg.configure_item(self.uuid, draggable=self.draggable)
            dpg.configure_item(self.uuid, label=self.label)
        elif visibility_state == 'widgets_only':
            dpg.bind_item_theme(self.uuid, theme=self.app.widget_only_theme)
            dpg.configure_item(self.uuid, draggable=self.draggable)
            dpg.configure_item(self.uuid, label='')
        else:
            dpg.bind_item_theme(self.uuid, theme=self.app.invisible_theme)
            dpg.configure_item(self.uuid, draggable=False)

        for in_ in self.inputs:
            in_.set_visibility(visibility_state)
        for out_ in self.outputs:
            out_.set_visibility(visibility_state)
        for property_ in self.properties:
            property_.set_visibility(visibility_state)
        for display_ in self.displays:
            display_.set_visibility(visibility_state)

        self.set_custom_visibility()
        if visibility_state == 'show_all' and self._title_bar_hidden():
            self.bind_chromeless_theme()
            dpg.configure_item(self.uuid, label='')

    def create_button_themes(self):
        with dpg.theme() as Node.active_theme:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_Button, (255, 255, 0), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (255, 255, 0), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (255, 255, 0), category=dpg.mvThemeCat_Core)
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 8, category=dpg.mvThemeCat_Core)
        with dpg.theme() as Node.inactive_theme:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 8, category=dpg.mvThemeCat_Core)
        with dpg.theme() as Node.active_theme_green:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_Button, (0, 208, 0), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (255, 255, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (0, 255, 0), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_Text, (0, 0, 0), category=dpg.mvThemeCat_Core)
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 8, category=dpg.mvThemeCat_Core)
        with dpg.theme() as Node.active_theme_blue:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_Button, (29, 151, 236, 103), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (255, 255, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (29, 151, 236, 180), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_Text, (255, 255, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 8, category=dpg.mvThemeCat_Core)
        with dpg.theme() as Node.active_theme_red:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_Button, (192, 0, 0), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (255, 255, 0), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (255, 0, 0), category=dpg.mvThemeCat_Core)
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 8, category=dpg.mvThemeCat_Core)
        with dpg.theme() as Node.active_theme_pink:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_Button, (192, 0, 128), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (255, 255, 0), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (255, 0, 192), category=dpg.mvThemeCat_Core)
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 8, category=dpg.mvThemeCat_Core)
        with dpg.theme() as Node.active_theme_yellow:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_Button, (255, 255, 0), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (255, 255, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (255, 255, 128), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_Text, (0, 0, 0), category=dpg.mvThemeCat_Core)
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 8, category=dpg.mvThemeCat_Core)
        with dpg.theme() as Node.active_theme_base:
            with dpg.theme_component(dpg.mvAll):
                # dpg.add_theme_color(dpg.mvThemeCol_Button, (32, 64, 64), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (255, 255, 0), category=dpg.mvThemeCat_Core)
                # dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (128, 128, 0), category=dpg.mvThemeCat_Core)
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 8, category=dpg.mvThemeCat_Core)

    # Add this method inside your base Node class
    def _install_group(self, group: 'NodeGroup'):
        """Creates the dpg.group widget and parents it to this node."""
        # self.uuid should be the tag of the main dpg.node item
        dpg.add_group(tag=group.tag, parent=self.uuid, **group.kwargs)

    def set_custom_visibility(self) -> None:
        pass

    # --- hidden title bar ---
    # A class opting in with title_bar_hideable = True gets a hide_title_bar
    # option added at creation; the option renders the node chromeless
    # (transparent background, outline and title, no label) so only its
    # widgets show. Nodes that add the option themselves keep their order.
    title_bar_hideable = False
    _chromeless_theme = None

    @classmethod
    def chromeless_theme(cls):
        if Node._chromeless_theme is None:
            with dpg.theme() as Node._chromeless_theme:
                with dpg.theme_component(dpg.mvAll):
                    dpg.add_theme_color(dpg.mvNodeCol_NodeBackground, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)
                    dpg.add_theme_color(dpg.mvNodeCol_NodeBackgroundHovered, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)
                    dpg.add_theme_color(dpg.mvNodeCol_NodeBackgroundSelected, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)
                    dpg.add_theme_color(dpg.mvNodeCol_NodeOutline, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)
                    dpg.add_theme_color(dpg.mvNodeCol_TitleBar, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)
                    # Hovering must not paint the bar back in; the selected
                    # colour is left alone so a selected node still shows it.
                    dpg.add_theme_color(dpg.mvNodeCol_TitleBarHovered, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)
        return Node._chromeless_theme

    _highlighted_chromeless_themes = {}

    @classmethod
    def highlighted_chromeless_theme(cls, frameless=False):
        """The chromeless theme with the highlight's background and outline,
        so a highlighted comment or button still shows it. frameless also
        clears the frame background, as text_block's own theme does."""
        if frameless not in Node._highlighted_chromeless_themes:
            with dpg.theme() as theme:
                with dpg.theme_component(dpg.mvAll):
                    Node.app.highlight_colors()
                    dpg.add_theme_color(dpg.mvNodeCol_TitleBar, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)
                    dpg.add_theme_color(dpg.mvNodeCol_TitleBarHovered, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)
                    if frameless:
                        dpg.add_theme_color(dpg.mvThemeCol_FrameBg, [0, 0, 0, 0], category=dpg.mvThemeCat_Core)
            Node._highlighted_chromeless_themes[frameless] = theme
        return Node._highlighted_chromeless_themes[frameless]

    def bind_chromeless_theme(self, theme=None, frameless=False):
        """Bind a node's transparent-chrome theme (the shared one unless theme
        is given), or its highlighted version when the node is highlighted."""
        if self.highlighted:
            theme = Node.highlighted_chromeless_theme(frameless)
        elif theme is None:
            theme = Node.chromeless_theme()
        dpg.bind_item_theme(self.uuid, theme)

    def _add_hide_title_bar_option(self, default_value=False):
        self.hide_title_bar = self.add_option(
            'hide_title_bar', widget_type='checkbox',
            default_value=default_value, callback=self._apply_title_bar_visibility)

    def _title_bar_hidden(self) -> bool:
        option = getattr(self, 'hide_title_bar', None)
        if option is None or option.widget is None:
            return False
        return bool(option())

    def _apply_title_bar_visibility(self):
        if self._title_bar_hidden():
            self.bind_chromeless_theme()
            dpg.configure_item(self.uuid, label='')
        else:
            # Re-run visibility to restore the right base theme (global / locked / do_not_delete).
            self.set_visibility(getattr(self, 'visibility', 'show_all'))

    def presenting(self) -> bool:
        """True while this node's editor is in presentation mode, when pins
        and links are hidden and must not be lit up by activity."""
        return bool(getattr(self.my_editor, 'presenting', False))

    def set_font(self, font: Any) -> None:
        self._base_font = font
        dpg.bind_item_font(self.uuid, zoomed_font(self, font))

    def apply_zoom(self, ratio: float) -> None:
        """Follow a change of the patcher's zoom by `ratio` (new zoom / old).

        Text follows by itself - the patcher's font is inherited - so this is
        for everything sized in pixels: the widgets' widths, and any font a
        node or widget chose for itself. Anything a node draws on its own
        (drawlists, plots, images) belongs to custom_zoom.
        """
        exact = self.__dict__.setdefault('_zoom_exact', {})
        self.bind_zoom_font()
        seen = set()
        for element in self.inputs + self.properties + self.options + list(getattr(self, 'ordered_elements', [])):
            widget = getattr(element, 'widget', None)
            if widget is None or id(widget) in seen:
                continue
            seen.add(id(widget))
            try:
                widget.apply_zoom(ratio, exact)
            except Exception as e:
                print(f'zoom: {self.label} {getattr(widget, "_label", "")}: {type(e).__name__}: {e}')
            element_font = getattr(element, '_base_font', None)
            if element_font and element is not widget and dpg.does_item_exist(element.uuid):
                dpg.bind_item_font(element.uuid, zoomed_font(self, element_font))
        base_font = getattr(self, '_base_font', None)
        if base_font:
            self.set_font(base_font)
        self.custom_zoom(ratio, exact)

    def bind_zoom_font(self) -> None:
        """Text follows the zoom through a font bound on the node - a font
        bound on the patcher itself does not reach inside its nodes. A node
        that chose a font of its own has it zoomed by set_font instead."""
        if getattr(self, '_base_font', None) or not dpg.does_item_exist(self.uuid):
            return
        editor = getattr(self, 'my_editor', None)
        font = getattr(editor, 'zoom_font', None)
        if font or getattr(self, '_zoom_font_bound', False):
            dpg.bind_item_font(self.uuid, font or 0)
            self._zoom_font_bound = font is not None

    def custom_zoom(self, ratio: float, exact: Dict) -> None:
        """Scale what this node draws for itself. Anything in
        zoom_scaled_items is resized; a node that has to redraw its contents
        as well overrides this, calls super, and repaints from the size the
        item has then (vu~ and fader~ do)."""
        for uuid in self.zoom_scaled_items:
            scale_item_size(uuid, ratio, exact)

    def scroll_items(self):
        """Items in this node that take the scroll wheel themselves, beyond
        the plots, scrolling child windows and listboxes that are found
        without asking - a two-finger drag starting over one is theirs rather
        than a pan of the patcher."""
        return []

    def zoomed(self, size):
        """A size given at 100%, in the units this patcher is drawn at."""
        return zoomed_size(self, size)

    def unzoomed(self, size):
        """A size measured on screen, back at 100% - what an option that is
        saved with the patch should hold."""
        zoom = node_zoom(self)
        if zoom == 1.0 or size is None:
            return size
        return max(1, int(round(size / zoom)))

    def set_title(self, title: str) -> None:
        dpg.configure_item(self.uuid, label=title)

    def post_load_callback(self) -> None:
        pass

    def send_all(self) -> None:
        for j in reversed(range(len(self.outputs))):
            output = self.outputs[j]
            output.send_internal()  # should not always trigger!!! make flag to indicate trigger always or trigger on change...

    def add_label(self, label: str = "") -> None:
        new_property = NodeProperty(label, node=self, widget_type='label')
        # self.properties.append(new_property)
        self.ordered_elements.append(new_property)
        return new_property

    def add_status(self, text: str = '', min_width: Optional[int] = None):
        """A status line that never widens the node: longer text is cut
        off, and the whole of it is shown in a tooltip (StatusLabel)."""
        new_property = NodeProperty(text, node=self, widget_type='status', min_width=min_width)
        self.ordered_elements.append(new_property)
        return new_property

    def add_spacer(self) -> None:
        new_property = NodeProperty('', node=self, widget_type='spacer')
        # self.properties.append(new_property)
        self.ordered_elements.append(new_property)
        return new_property

    def add_property(self, label: str = "", uuid: Optional[int] = None,
                    widget_type: Optional[str] = None, width: int = 80,
                    triggers_execution: bool = False, trigger_button: bool = False,
                    default_value: Any = None, min: Optional[float] = None,
                    max: Optional[float] = None, callback: Optional[Callable] = None, **kwargs) -> 'NodeProperty':
        tooltip = kwargs.pop('tooltip', None)
        new_property = NodeProperty(label, uuid, self, widget_type, width, triggers_execution, trigger_button, default_value, min, max, **kwargs)
        new_property.tooltip = tooltip
        self.properties.append(new_property)
        self.ordered_elements.append(new_property)
        if callback is not None:
            new_property.add_callback(callback=callback, user_data=self)
        self.property_registery[label] = new_property
        self.message_handlers[label] = self.property_message
        return new_property

    def add_option(self, label: str = "", uuid: Optional[int] = None,
                    widget_type: Optional[str] = None, width: int = 80,
                    triggers_execution: bool = False, trigger_button: bool = False,
                    default_value: Any = None, min: Optional[float] = None,
                    max: Optional[float] = None, callback: Optional[Callable] = None, **kwargs) -> 'NodeProperty':
        if self.show_options_check is None and self.app.easy_mode:
            self.show_options_check = self.add_property('show options', widget_type='checkbox', default_value=False, callback=self.show_hide_options)

        tooltip = kwargs.pop('tooltip', None)
        new_option = NodeProperty(label, uuid, self, widget_type, width, triggers_execution, trigger_button, default_value, min, max, **kwargs)
        new_option.tooltip = tooltip
        self.options.append(new_option)
        self.ordered_elements.append(new_option)
        if callback is not None:
            new_option.add_callback(callback=callback, user_data=self)
        self.property_registery[label] = new_option
        self.message_handlers[label] = self.property_message
        return new_option

    # A presets node (in its default 'ui' mode) stores and restores every input
    # that has a widget, every property and every option of a node, except the
    # options named in PRESET_SKIPPED_OPTIONS. Restoring fires widget callbacks
    # for changed values only, as restore_properties does, so an unchanged
    # path does not reload its file. Classes with their own get_preset_state
    # (the interface widgets) keep it. A class sets preset_widgets = False to
    # stay out of presets altogether (the presets node itself, comments).
    preset_widgets = True
    # A preset also carries what save_custom writes (drawn curves, mode tables,
    # sample paths...), restored through load_custom, and only when it differs
    # from what the node holds now. Set False where save_custom has side
    # effects, holds data rather than settings, or load_custom defers.
    preset_custom = True
    # Labels a preset leaves alone on any input, property or option: device
    # and port pickers, connection switches, status read-outs.
    preset_exclude = ()
    # Labels from PRESET_SKIPPED_OPTIONS that this class's presets do store
    # (finger_zones: its 'width' and 'height' are the layout, not a window).
    preset_include = ()
    # Options no preset stores unless a class lists them in preset_include:
    # setup (where the node connects, which device or model it runs on, what
    # it is called) and appearance (window, widget and font sizes).
    PRESET_SKIPPED_OPTIONS = frozenset({
        # setup
        'host', 'ip', 'port', 'password', 'user', 'device', 'audio device',
        'target ip', 'in port', 'out port', 'address', 'model', 'model_size',
        'service name', 'worker_process', 'show_connection_options',
        'input name', 'output name', 'patcher name',
        # appearance
        'width', 'height', 'font size', 'text_size', 'display_width',
        'display_height', 'display_mode', 'editor width', 'editor height',
        'wrap', 'widget width', 'indices field width', 'uniform_width',
        'profile height', 'marker size', 'title', 'title_bar', 'hide_title_bar',
    })

    def get_preset_state(self):
        preset = {}
        if self.preset_widgets:
            properties_container = {}
            excluded = set(self.preset_exclude) | {'show options'}
            skipped_options = (self.PRESET_SKIPPED_OPTIONS - set(self.preset_include)) | excluded
            ports = [(port, excluded) for port in list(self.inputs) + list(self.properties)]
            ports += [(option, skipped_options) for option in self.options]
            for port, leave_out in ports:
                if port.widget is None or port.widget.widget in ('button', 'label', 'status', 'spacer', 'text_display'):
                    continue
                if port.widget._label.strip('#') in leave_out:
                    continue
                port_container = {}
                port.save(port_container)
                if 'name' in port_container and 'value' in port_container:
                    properties_container[len(properties_container)] = port_container
            if properties_container:
                preset['properties'] = properties_container
            if self.preset_custom:
                self.save_custom(preset)
        return preset

    def set_preset_state(self, preset):
        if not (self.preset_widgets and isinstance(preset, dict)):
            return
        properties = {'properties': preset['properties']} if 'properties' in preset else {}
        self.restore_properties(properties, custom=False)
        if not self.preset_custom:
            return
        custom = {key: value for key, value in preset.items() if key != 'properties'}
        if not custom:
            return
        # Compared after the widgets are restored: a widget callback can change
        # what save_custom reports (additive~ seeds its bars when 'edit' turns
        # to bars), and the preset's own custom state must win.
        current = {}
        try:
            self.save_custom(current)
            unchanged = all(key in current and bool(current[key] == value) for key, value in custom.items())
        except Exception:
            # arrays and the like do not compare to a plain bool: apply
            unchanged = False
        if not unchanged:
            self.load_custom(custom)

    # label -> help file stem, loaded once from help/help_index.json. Lets one
    # help patch serve a whole family of node names without setting
    # help_file_name in every class.
    _help_index = None

    @staticmethod
    def load_help_index(help_path):
        if Node._help_index is not None:
            return Node._help_index
        Node._help_index = {}
        index_path = help_path / 'help_index.json'
        if index_path.exists():
            try:
                with open(str(index_path), 'r') as f:
                    families = json.load(f)
                for stem, labels in families.items():
                    if stem.startswith('_'):     # '_comment' etc: notes, not a family
                        continue
                    for label in labels:
                        Node._help_index[label] = stem
            except Exception as e:
                print('could not read help_index.json:', e)
        return Node._help_index

    def help_stem(self, help_path=None):
        """The help file this node opens: 'trig' for trig_help.json."""
        if help_path is None:
            help_path = Path(__file__).parent / 'help'
        if self.help_file_name is not None:
            # Accept both spellings: 't.special' and 't.special_help'. The
            # suffix is appended here, so a name that already carries it
            # would otherwise resolve to 't.special_help_help.json'.
            stem = self.help_file_name
            if stem.endswith('_help'):
                stem = stem[:-len('_help')]
            return stem
        # A node's own name wins; otherwise fall back to its family.
        stem = self.label
        if not (help_path / (stem + '_help.json')).exists():
            stem = Node.load_help_index(help_path).get(self.label, self.label)
        return stem

    def get_help(self):
        help_path = Path('dpg_system') / 'help'
        if os.path.exists(str(help_path.resolve())):
            stem = self.help_stem(help_path)
            temp_path = help_path / (stem + '_help.json')
            if temp_path.exists():
                # if patcher is already open?
                tabs = Node.app.tabs
                for tab in tabs:
                    config = dpg.get_item_configuration(tab)
                    if 'label' in config:
                        title = config['label']
                        # Match on the resolved stem, not the label: a family
                        # help file is shared by many labels, and comparing to
                        # the label would reopen it in a second tab.
                        if title == stem + '_help':
                            Node.app.select_tab(tab)
                            return
                # Force a new tab — without this, load_from_file falls into
                # its merge-into-current-editor branch when fresh_patcher is
                # False, silently dropping help nodes into the active patch.
                Node.app.fresh_patcher = True
                Node.app.load_from_file(str(temp_path.resolve()))

    def add_display(self, label: str = "", uuid=None, width=80, callback=None):
        new_display = NodeDisplay(label, uuid, self, width)
        self.displays.append(new_display)
        self.ordered_elements.append(new_display)
        # new_display.node = self
        if callback is not None:
            new_display.add_callback(callback=callback, user_data=self)
        return new_display

    def add_group(self, tag: Optional[Union[str, int]] = None,
                  horizontal: bool = False,
                  width: int = -1) -> 'NodeGroup':
        """
        Adds a container group to the node.

        Args:
            tag (Optional[Union[str, int]]): The unique identifier for this group.
                If None, DPG will generate one.
            horizontal (bool): If True, widgets added to this group will be
                arranged horizontally. Defaults to False.
            width (int): The width of the group. -1 means auto-fit.

        Returns:
            NodeGroup: A wrapper object representing the created group.
                Use its .tag attribute to parent other widgets to it.
        """
        # If no tag is provided, generate a unique one using DPG's internal system
        group_tag = dpg.generate_uuid() if tag is None else tag

        # Create the wrapper object, storing the dpg options in kwargs
        new_group = NodeGroup(group_tag, self, horizontal=horizontal, width=width)

        # Use the helper to create the actual DPG widget
        self._install_group(new_group)
        return new_group

    def add_input(self, label: str = "", uuid: Optional[int] = None,
                 widget_type: Optional[str] = None, widget_uuid: Optional[int] = None,
                 widget_width: int = 80, triggers_execution: bool = False,
                 trigger_button: bool = False, default_value: Any = None,
                 min: Optional[float] = None, max: Optional[float] = None,
                 callback: Optional[Callable] = None,
                 trigger_callback: Optional[Callable] = None,
                 **kwargs) -> 'NodeInput':
        tooltip = kwargs.pop('tooltip', None)
        new_input = NodeInput(label, uuid, self, widget_type, widget_uuid, widget_width, triggers_execution, trigger_button, default_value, min, max, **kwargs)
        new_input.tooltip = tooltip
        self.install_input(new_input, callback=callback, trigger_callback=trigger_callback)
        return new_input

    def install_input(self, new_input, callback, trigger_callback=None):
        self.inputs.append(new_input)
        new_input.input_index = len(self.inputs) - 1

        self.ordered_elements.append(new_input)
        if callback is not None:
            new_input.add_callback(callback=callback, user_data=self)
        if trigger_callback is not None:
            new_input.add_trigger_callback(callback=trigger_callback, user_data=self)
        if new_input.widget is not None:
            self.property_registery[new_input.get_label()] = new_input
            self.message_handlers[new_input.get_label()] = self.property_message

    def add_int_input(self, label: str = "", uuid: Optional[int] = None,
                     widget_type: Optional[str] = None, widget_uuid: Optional[int] = None,
                     widget_width: int = 80, triggers_execution: bool = False,
                     trigger_button: bool = False, default_value: Optional[int] = None,
                     min: Optional[int] = None, max: Optional[int] = None,
                     callback: Optional[Callable] = None, tooltip: Optional[str] = None) -> 'NodeIntInput':
        new_input = NodeIntInput(label, uuid, self, widget_type, widget_uuid, widget_width, triggers_execution, trigger_button, default_value, min, max)
        new_input.tooltip = tooltip
        self.install_input(new_input, callback=callback)
        return new_input

    def add_float_input(self, label: str = "", uuid: Optional[int] = None,
                       widget_type: Optional[str] = None, widget_uuid: Optional[int] = None,
                       widget_width: int = 80, triggers_execution: bool = False,
                       trigger_button: bool = False, default_value: Optional[float] = None,
                       min: Optional[float] = None, max: Optional[float] = None,
                       callback: Optional[Callable] = None, tooltip: Optional[str] = None) -> 'NodeFloatInput':
        new_input = NodeFloatInput(label, uuid, self, widget_type, widget_uuid, widget_width, triggers_execution, trigger_button, default_value, min, max)
        new_input.tooltip = tooltip
        self.install_input(new_input, callback=callback)
        return new_input

    def add_bool_input(self, label: str = "", uuid: Optional[int] = None,
                       widget_type: Optional[str] = None, widget_uuid: Optional[int] = None,
                       widget_width: int = 80, triggers_execution: bool = False,
                       trigger_button: bool = False, default_value: Any = None,
                       min: Optional[float] = None, max: Optional[float] = None,
                       callback: Optional[Callable] = None, tooltip: Optional[str] = None) -> 'NodeBoolInput':
        new_input = NodeBoolInput(label, uuid, self, widget_type, widget_uuid, widget_width, triggers_execution, trigger_button, default_value, min, max)
        new_input.tooltip = tooltip
        self.install_input(new_input, callback=callback)
        return new_input

    def add_string_input(self, label: str = "", uuid: Optional[int] = None,
                         widget_type: Optional[str] = None, widget_uuid: Optional[int] = None,
                         widget_width: int = 80, triggers_execution: bool = False,
                         trigger_button: bool = False, default_value: Any = None,
                         min: Optional[float] = None, max: Optional[float] = None,
                         callback: Optional[Callable] = None, tooltip: Optional[str] = None) -> 'NodeStringInput':
        new_input = NodeStringInput(label, uuid, self, widget_type, widget_uuid, widget_width, triggers_execution, trigger_button, default_value, min, max)
        new_input.tooltip = tooltip
        self.install_input(new_input, callback=callback)
        return new_input

    def add_list_input(self, label: str = "", uuid: Optional[int] = None,
                       widget_type: Optional[str] = None, widget_uuid: Optional[int] = None,
                       widget_width: int = 80, triggers_execution: bool = False,
                       trigger_button: bool = False, default_value: Any = None,
                       min: Optional[float] = None, max: Optional[float] = None,
                       callback: Optional[Callable] = None, tooltip: Optional[str] = None) -> 'NodeListInput':
        new_input = NodeListInput(label, uuid, self, widget_type, widget_uuid, widget_width, triggers_execution, trigger_button, default_value, min, max)
        new_input.tooltip = tooltip
        self.install_input(new_input, callback=callback)
        return new_input

    def add_array_input(self, label: str = "", uuid: Optional[int] = None,
                        widget_type: Optional[str] = None, widget_uuid: Optional[int] = None,
                        widget_width: int = 80, triggers_execution: bool = False,
                        trigger_button: bool = False, default_value: Any = None,
                        min: Optional[float] = None, max: Optional[float] = None,
                        callback: Optional[Callable] = None, tooltip: Optional[str] = None) -> 'NodeArrayInput':
        new_input = NodeArrayInput(label, uuid, self, widget_type, widget_uuid, widget_width, triggers_execution, trigger_button, default_value, min, max)
        new_input.tooltip = tooltip
        self.install_input(new_input, callback=callback)
        return new_input

    def add_tensor_input(self, label: str = "", uuid: Optional[int] = None,
                         widget_type: Optional[str] = None, widget_uuid: Optional[int] = None,
                         widget_width: int = 80, triggers_execution: bool = False,
                         trigger_button: bool = False, default_value: Any = None,
                         min: Optional[float] = None, max: Optional[float] = None,
                         callback: Optional[Callable] = None, tooltip: Optional[str] = None) -> 'NodeTensorInput':
        new_input = NodeTensorInput(label, uuid, self, widget_type, widget_uuid, widget_width, triggers_execution, trigger_button, default_value, min, max)
        new_input.tooltip = tooltip
        self.install_input(new_input, callback=callback)
        return new_input

    def add_output(self, label: str = "output", pos: Optional[List[float]] = None, tooltip: Optional[str] = None) -> 'NodeOutput':
        new_output = NodeOutput(label, self, pos)
        new_output.tooltip = tooltip
        self.outputs.append(new_output)
        self.ordered_elements.append(new_output)
        return new_output

    def add_int_output(self, label: str = "output", pos: Optional[List[float]] = None, tooltip: Optional[str] = None) -> 'NodeIntOutput':
        new_output = NodeIntOutput(label, self, pos)
        new_output.tooltip = tooltip
        self.outputs.append(new_output)
        self.ordered_elements.append(new_output)
        return new_output

    def add_float_output(self, label: str = "output", pos: Optional[List[float]] = None, tooltip: Optional[str] = None) -> 'NodeFloatOutput':
        new_output = NodeFloatOutput(label, self, pos)
        new_output.tooltip = tooltip
        self.outputs.append(new_output)
        self.ordered_elements.append(new_output)
        return new_output

    def add_bool_output(self, label: str = "output", pos: Optional[List[float]] = None, tooltip: Optional[str] = None) -> 'NodeBoolOutput':
        new_output = NodeBoolOutput(label, self, pos)
        new_output.tooltip = tooltip
        self.outputs.append(new_output)
        self.ordered_elements.append(new_output)
        return new_output

    def add_string_output(self, label: str = "output", pos: Optional[List[float]] = None, tooltip: Optional[str] = None) -> 'NodeStringOutput':
        new_output = NodeStringOutput(label, self, pos)
        new_output.tooltip = tooltip
        self.outputs.append(new_output)
        self.ordered_elements.append(new_output)
        return new_output

    def add_list_output(self, label: str = "output", pos: Optional[List[float]] = None, tooltip: Optional[str] = None) -> 'NodeListOutput':
        new_output = NodeListOutput(label, self, pos)
        new_output.tooltip = tooltip
        self.outputs.append(new_output)
        self.ordered_elements.append(new_output)
        return new_output

    def add_array_output(self, label: str = "output", pos: Optional[List[float]] = None, tooltip: Optional[str] = None) -> 'NodeArrayOutput':
        new_output = NodeArrayOutput(label, self, pos)
        new_output.tooltip = tooltip
        self.outputs.append(new_output)
        self.ordered_elements.append(new_output)
        return new_output

    def add_tensor_output(self, label: str = "output", pos: Optional[List[float]] = None, tooltip: Optional[str] = None) -> 'NodeTensorOutput':
        if torch_available:
            new_output = NodeTensorOutput(label, self, pos)
            new_output.tooltip = tooltip
            self.outputs.append(new_output)
            self.ordered_elements.append(new_output)
            return new_output
        return None

    def add_resize_handle(self, widget, axis='x', width_option=None, height_option=None, extra_targets=None,
                          on_resize=None, zoom_aware=False):
        parent = widget.h_group_uuid
        if parent is None:
            return None
        handle_height = 0
        if height_option is not None:
            try:
                v = height_option()
                if v:
                    handle_height = int(v)
            except Exception as e:
                print(f"add_resize_handle: height_option failed: {e}")
        btn_uuid = dpg.add_button(parent=parent, label='', width=self.zoomed(4),
                                  height=self.zoomed(handle_height))
        extra_uuids = [w.uuid for w in extra_targets] if extra_targets else None
        handle = ResizeHandle(btn_uuid, widget.uuid, axis, width_option, height_option,
                              extra_target_uuids=extra_uuids, on_resize=on_resize,
                              zoom_aware=zoom_aware)
        if zoom_aware:
            self.zoom_scaled_items.append(btn_uuid)
        dpg.set_item_user_data(btn_uuid, handle)
        dpg.bind_item_theme(btn_uuid, _get_resize_handle_theme())
        return handle

    def add_handler_to_widgets(self):
        for input_ in self.inputs:
            if input_.widget and input_.widget.widget not in['checkbox', 'button', 'combo', 'knob_float', 'label', 'status', 'table', 'text_display']:
                for uuid in input_.widget.uuids:
                    dpg.bind_item_handler_registry(uuid, "widget handler")

        for property_ in self.properties:
            if property_.widget is not None and property_.widget.widget not in ['checkbox', 'button', 'spacer', 'label', 'status', 'table', 'text_display']:
                for uuid in property_.widget.uuids:
                    dpg.bind_item_handler_registry(uuid, "widget handler")

        for option in self.options:
            if option.widget is not None and option.widget.widget not in ['checkbox', 'button', 'spacer', 'label', 'status', 'table']:
                for uuid in option.widget.uuids:
                    dpg.bind_item_handler_registry(uuid, "widget handler")


    def value_changed(self, widget_uuid, force=False):
        pass

    def variable_update(self) -> None:
        self.execute()

    def execute(self) -> None:
        for attribute in self.outputs:
            attribute.set_value(self._data)
        self.send_all()

    def custom_create(self, from_file):
        pass

    def trigger(self) -> None:
        pass

    def increment_widget(self, widget):
        widget.increment()

    def decrement_widget(self, widget):
        widget.decrement()

    def add_frame_task(self) -> None:
        Node.app.add_frame_task(self)
        self.has_frame_task = True

    def remove_frame_tasks(self) -> None:
        if self.has_frame_task:
            Node.app.remove_frame_task(self)
            self.has_frame_task = False

    def _register_mailboxed_input(self, inp: 'NodeInput') -> None:
        """Called by NodeInput when cross_thread_latest=True."""
        self._mailboxed_inputs.append(inp)

    def enable_mailbox_pump(self) -> None:
        """Call after declaring cross_thread_latest inputs so the node's
        frame_task runs on the main thread once per dpg tick. The
        subclass's frame_task should invoke self._pump_mailboxes()."""
        if not self.has_frame_task:
            self.add_frame_task()

    def _pump_mailboxes(self) -> bool:
        """Drain pending off-thread writes on the main thread. Replays
        receive_data for each pending input so widget/theme/callback side
        effects run in main-thread context, then fires execute() once if
        any triggering input was written. Returns True if anything fired."""
        if not self._mailbox_dirty:
            return False
        self._mailbox_dirty = False
        fired = False
        last_trigger_input = None
        for inp in self._mailboxed_inputs:
            # Lock-free fast path. Safe because:
            # (a) Only this thread (main) ever sets _mailbox_pending = False.
            # (b) Writer threads set _mailbox_pending = True under the lock and only
            #     after that set self.node._mailbox_dirty = True, which we already
            #     observed above. CPython's GIL acts as a release barrier on the
            #     writer's GIL drop, so seeing dirty=True implies the pending=True
            #     write is visible. A stale False read on the next tick is harmless —
            #     the writer's next send re-fires both flags.
            if not inp._mailbox_pending:
                continue
            with inp._mailbox_lock:
                inp._mailbox_pending = False
                data = inp._mailbox_data
                orig_type = inp._mailbox_orig_type
                inp._mailbox_data = None
            # Same-thread replay: receive_data will skip the off-thread
            # branch and run widget set / theme bind / callback normally.
            inp.receive_data(data, orig_type=orig_type)
            fired = True
            if inp.triggers_execution:
                last_trigger_input = inp
        if last_trigger_input is not None and not self.message_handled:
            self.active_input = last_trigger_input
            try:
                self.execute()
            except Exception:
                import traceback
                print(f"Exception in node '{self.label}' execute (mailbox pump):")
                traceback.print_exc()
            self.active_input = None
        return fired

    def create(self, parent: int, pos: List[float], from_file: bool = False) -> None:
        with dpg.node(parent=parent, label=self.label, tag=self.uuid, pos=pos):
            dpg.set_item_pos(self.uuid, pos)
            self.handle_parsed_args()
            if self.title_bar_hideable and getattr(self, 'hide_title_bar', None) is None:
                self._add_hide_title_bar_option()
            if len(self.ordered_elements) > 0:
                for attribute in self.ordered_elements:
                    attribute.create(self.uuid)
                self.custom_create(from_file)
                self.update_parsed_args()
            else:
                self.custom_create(from_file)
        dpg.set_item_user_data(self.uuid, self)
        self.add_handler_to_widgets()
        self.set_options_visible(False)
        if self.presentation_state != 'hidden':
            self.set_visibility('show_all')
        HelpTooltips.schedule(self)
        self.created = True

    def show_hide_options(self) -> None:
        if self.show_options_check():
            if not self.options_visible:
                self.toggle_show_hide_options()
        else:
            if self.options_visible:
                self.toggle_show_hide_options()

    def args_as_list(self, supplied_args: Optional[List[str]] = None) -> List[str]:
        if supplied_args is not None:
            return supplied_args
        return self.ordered_args

    def arg_as_number(self, default_value: Union[int, float] = 0, index: int = 0) -> Union[int, float]:
        value = default_value
        if len(self.ordered_args) > index:
            val, t = decode_arg(self.ordered_args, index)
            if t == float:
                value = val
            else:
                value = any_to_int(val)
        return value

    def arg_as_int(self, default_value: int = 0, index: int = 0) -> int:
        value = default_value
        if len(self.ordered_args) > index:
            value = any_to_int(self.ordered_args[index])
        return value

    def arg_as_float(self, default_value: float = 0.0, index: int = 0) -> float:
        value = default_value
        if len(self.ordered_args) > index:
            value = any_to_float(self.ordered_args[index])
        return value

    def arg_as_string(self, default_value: str = '', index: int = 0) -> str:
        value = default_value
        if len(self.ordered_args) > index:
            value = any_to_string(self.ordered_args[index])
        return value

    def arg_as_bool(self, default_value: bool = False, index: int = 0) -> bool:
        value = default_value
        if len(self.ordered_args) > index:
            value = any_to_bool(self.ordered_args[index])
        return value

    def block_options(self) -> List['NodeProperty']:
        """The options that live in the options block, and so can be hidden.

        An inline option is drawn in an inlet's row and never made an attribute
        of its own, so showing or hiding the block must pass it over. Every
        place that toggles the block asks here rather than each remembering.
        """
        return [option for option in self.options
                if getattr(option, 'inline_with', None) is None]

    def set_options_visible(self, visible: bool) -> None:
        for option_att in self.block_options():
            if visible:
                dpg.show_item(option_att.uuid)
                if option_att.widget is not None:
                    dpg.show_item(option_att.widget.uuid)
            else:
                dpg.hide_item(option_att.uuid)
                if option_att.widget is not None:
                    dpg.hide_item(option_att.widget.uuid)

    def toggle_show_hide_options(self) -> None:
        if len(self.options) > 0:
            self.options_visible = not self.options_visible
            self.set_options_visible(self.options_visible)

    def show_options(self, message, value) -> None:
        if len(self.options) > 0:
            self.options_visible = bool(any_to_int(value))
            self.set_options_visible(self.options_visible)

    def check_for_messages(self, in_data: Union[str, List[Any]]) -> bool:
        self.message_handled = False
        if isinstance(in_data, (str, list)):
            message = ''
            message_data = []
            if isinstance(in_data, str):
                message_list = in_data.split(' ')
                message = message_list[0]
                message_data = message_list[1:]
            else:
                if len(in_data) > 0 and isinstance(in_data[0], str):
                    message = in_data[0]
                    message_data = in_data[1:]
            if message != '':
                if len(self.message_handlers) > 0:
                    if message in self.message_handlers:
                        self.message_handlers[message](message, message_data)
                        self.message_handled = True
                if not self.message_handled:
                    # could be a property, option, inpupt
                    pass
        return self.message_handled

    def save_custom(self, container: Dict[str, Any]):
        pass

    def load_custom(self, container: Dict[str, Any]):
        pass

    def on_edit(self, widget):
        pass

    def on_deactivate(self, widget):
        pass

    def property_message(self, message: str = '', args: Optional[List[Any]] = None) -> None:
        if args is None:
            args = []
        property = self.property_registery.get(message)
        if property is None:
            return
        # A message to a button is the press itself, with or without
        # arguments. It does exactly what a click does, which includes
        # executing the node when its input triggers execution. Arguments
        # ride along for that one press ('save /path/take.npz', 'clear_sound 3'):
        # the callback reads them from the button, which otherwise holds
        # nothing, so a later plain click does not see them.
        if property.widget is not None and property.widget.widget == 'button':
            widget = property.widget
            if len(args) == 0:
                widget._propagate_changes(self.active_input)
                return
            data = args[0] if len(args) == 1 else list(args)
            is_input = isinstance(property, NodeInput)
            held_value = widget.value
            if is_input:
                held_data = property._data
                property._data = data
                property.fresh_input = True
            else:
                widget.value = data
            try:
                widget._propagate_changes(self.active_input)
            finally:
                widget.value = held_value
                if is_input:
                    property._data = held_data
                    property.fresh_input = False
            return
        if len(args) == 1:
            property.set(args[0])
        elif len(args) > 0:
            property.set(args)
        if property.widget is not None:
            if property.widget.callback is not None:
                property.widget.edited = True
                property.widget.callback_because_edit()
                property.widget.edited = False

    def copy_to_clipboard(self) -> Dict[str, Any]:
        node_container = {}
        self.save(node_container, 0)
        nodes_container = {self.label: node_container}
        clipboard_container = {'nodes': nodes_container}
        return clipboard_container

    def save(self, node_container: Dict[str, Any], index: int) -> None:
        if node_container is not None:
            if self.unparsed_args and len(self.unparsed_args) > 0:
                args_container = {}
                args_string = self.label
                for index, arg in enumerate(self.unparsed_args):
                    args_container[index] = arg
                    args_string = args_string + ' ' + arg
                node_container['init'] = args_string
            node_container['name'] = self.label
            node_container['id'] = self.uuid
            if self.stable_id is not None:
                node_container['sid'] = self.stable_id
            # Stored at 100%, whatever the patcher's zoom; load() puts it back.
            zoom = node_zoom(self)
            if self.my_editor is not None and hasattr(self.my_editor, 'exact_pos'):
                pos = self.my_editor.exact_pos(self)
            else:
                pos = dpg.get_item_pos(self.uuid)
            node_container['position_x'] = _tidy(pos[0] / zoom)
            node_container['position_y'] = _tidy(pos[1] / zoom)
            size = dpg.get_item_rect_size(self.uuid)
            node_container['width'] = _tidy(size[0] / zoom)
            node_container['height'] = _tidy(size[1] / zoom)
            # While presenting the node wears its presentation look; the patch
            # stores what it is in edit mode.
            presenting = self.presenting()
            node_container['visibility'] = self.edit_visibility if presenting else self.visibility
            node_container['draggable'] = self.edit_draggable if presenting else self.draggable
            if self.do_not_delete:
                node_container['protected'] = True
            if self.highlighted:
                node_container['highlight'] = True
            node_container['presentation_state'] = self.presentation_state

            self.store_properties(node_container)

    def post_creation_callback(self) -> None:
        pass

    def load(self, node_container: Optional[Dict[str, Any]], offset: Optional[List[float]] = None) -> None:
        self.in_loading_process = True
        try:
            if offset is None:
                offset = [0, 0]
            if node_container is not None:
                if 'init' in node_container:
                    arg_container = node_container['init']
                    self.unparsed_args = arg_container.split(' ')[1:]
                if 'name' in node_container:
                    self.label = node_container['name']
                if 'id' in node_container:
                    self.loaded_uuid = node_container['id']
                if 'sid' in node_container:
                    self.stable_id = node_container['sid']
                    if self.my_editor is not None and self.stable_id >= self.my_editor._next_stable_id:
                        self.my_editor._next_stable_id = self.stable_id + 1
                if 'position_x' in node_container and 'position_y' in node_container:
                    # Saved at 100%; offset is already in the patcher's units.
                    zoom = node_zoom(self)
                    pos = [0, 0]
                    pos[0] = node_container['position_x'] * zoom + offset[0]
                    pos[1] = node_container['position_y'] * zoom + offset[1]
                    dpg.set_item_pos(self.uuid, pos)
                if 'protected' in node_container:
                    self.do_not_delete = True
                # set before the visibility, which binds the theme; undo
                # reloads in place, so a missing key turns it off
                highlighted = bool(node_container.get('highlight', False))
                if highlighted != self.highlighted:
                    self.highlighted = highlighted
                    if 'visibility' not in node_container:
                        self.set_visibility(self.visibility)
                if 'visibility' in node_container:
                    self.set_visibility(node_container['visibility'])
                if 'draggable' in node_container:
                    self.set_draggable(node_container['draggable'])
                if 'presentation_state' in node_container:
                    self.presentation_state = node_container['presentation_state']
                self.restore_properties(node_container)
        finally:
            self.in_loading_process = False

    def store_properties(self, node_container: Dict[str, Any]) -> None:
        properties_container = {}
        property_number = 0
        for index, _input in enumerate(self.inputs):
            input_container = {}
            if _input.save(input_container):
                properties_container[property_number] = input_container
                property_number += 1
        for index, _property in enumerate(self.properties):
            property_container = {}
            _property.save(property_container)
            properties_container[property_number] = property_container
            property_number += 1
        for index, _option in enumerate(self.options):
            option_container = {}
            _option.save(option_container)
            properties_container[property_number] = option_container
            property_number += 1
        if property_number > 0:
            node_container['properties'] = properties_container
        self.save_custom(node_container)

    def restore_properties(self, node_container: Dict[str, Any], custom: bool = True) -> None:
        def apply(widget, value):
            # Skip set + value_changed when the widget already holds this value.
            # Avoids firing custom widget callbacks on no-op restores (matters most
            # for matched-path reconcile-undo, where unrelated edits would otherwise
            # re-run callbacks like _on_skeleton_mode_changed).
            # Mirror BasePropertyWidget.save()'s read pattern so we compare apples
            # to apples — there's no widget.get(), and self.value can lag the DPG state.
            try:
                if not widget.uuids or not dpg.does_item_exist(widget.uuid):
                    # Not drawn yet (a deferred widget): what it holds is the state.
                    current = widget.value
                    if isinstance(current, list) and len(current) == 1 and not isinstance(value, list):
                        current = current[0]
                elif len(widget.uuids) > 1:
                    current = [dpg.get_value(u) for u in widget.uuids]
                else:
                    current = dpg.get_value(widget.uuid)
            except Exception as e:
                print(f"restore_properties: could not read current widget value: {e}")
                current = None
            if current == value:
                return False
            widget.set(value)
            widget.value_changed(force=True)
            return True

        if 'properties' in node_container:
            # Index every port by the name it saves under (BasePropertyWidget.save
            # writes the widget's own label with '#' stripped) and by its archived
            # old names. First port wins, as the sequential scan this replaces
            # did. The labels come from the widgets, not from dpg: asking dpg for
            # a label walks the whole item tree, and doing that once per saved
            # property per port made loading a patch quadratic in its size.
            def index(ports, with_archive):
                table = {}
                for port in ports:
                    if port.widget is None:
                        continue
                    names = [port.widget._label.strip('#')]
                    if with_archive and getattr(port, 'name_archive', None):
                        names += [old.strip('#') for old in port.name_archive]
                    for name in names:
                        table.setdefault(name, port)
                return table
            inputs_by_name = index(self.inputs, True)
            properties_by_name = index(self.properties, False)
            options_by_name = index(self.options, True)

            properties_container = node_container['properties']
            for property_index in properties_container:
                property_container = properties_container[property_index]
                if 'name' not in property_container:
                    continue
                property_label = property_container['name'].strip('#')
                has_value = 'value' in property_container
                value = property_container.get('value')

                input = inputs_by_name.get(property_label)
                if input is not None:
                    if has_value and input.widget.widget != 'button':
                        self.active_input = input
                        apply(input.widget, value)
                    continue
                property = properties_by_name.get(property_label)
                if property is not None:
                    if has_value and property.widget.widget != 'button':
                        apply(property.widget, value)
                    continue
                option = options_by_name.get(property_label)
                if option is not None:
                    if has_value and option.widget.widget != 'button':
                        apply(option.widget, value)
                    continue
                if property_label == '' and len(self.inputs) > 0:
                    input = self.inputs[0]
                    if input.widget is not None and has_value and input.widget.widget != 'button':
                        self.active_input = input
                        apply(input.widget, value)

        if custom:
            self.load_custom(node_container)
        self.update_parameters_from_widgets()

    def update_parameters_from_widgets(self) -> None:
        pass

    # def set_value(self, uuid: int, type: Any, input: Any) -> None:
    #     if type in ['drag_float', 'input_float', 'slider_float', 'knob_float']:
    #         dpg.set_value(uuid, any_to_float(input))
    #     elif type in ['drag_int', 'input_int', 'slider_int']:
    #         dpg.set_value(uuid, any_to_int(input))
    #     elif type in ['input_text']:
    #         dpg.set_value(uuid, any_to_string(input))
    #     elif type in ['toggle']:
    #         dpg.set_value(uuid, any_to_bool(input))

    def parse_args(self) -> None:
        self.ordered_args = []
        self.parsed_args = {}
        if self.unparsed_args is not None:
            for arg in self.unparsed_args:
                handled = False
                if '=' in arg and arg != '=':
                    arg_parts = arg.split('=')
                    # both sides must be there: '>=', '<=' and '!=' are words in
                    # a comment, not name=value settings with an empty side
                    if len(arg_parts) == 2 and arg_parts[0].strip() and arg_parts[1].strip():
                        if arg_parts[0][-1] == ' ':
                            arg_parts[0] = arg_parts[0][:-1]
                        if arg_parts[1][0] == ' ':
                            arg_parts[1] = arg_parts[1][1:]
                        self.parsed_args[arg_parts[0]] = arg_parts[1]
                        handled = True
                if not handled:
                    self.ordered_args.append(arg)

    def handle_parsed_args(self) -> None:
        for arg_name in self.parsed_args:
            if arg_name in self.property_registery:
                property = self.property_registery[arg_name]
                property.set_default_value(self.parsed_args[arg_name])

    def update_parsed_args(self) -> None:
        for arg_name in self.parsed_args:
            if arg_name in self.property_registery:
                property = self.property_registery[arg_name]
                if property.widget is not None:
                    if property.widget.callback is not None:
                        property.widget.callback_because_edit()


def register_base_nodes():
    Node.app.register_node('patcher', PatcherNode.factory)
    Node.app.register_node('p', PatcherNode.factory)
    Node.app.register_node('in', PatcherInputNode.factory)
    Node.app.register_node('out', PatcherOutputNode.factory)


class PatcherInputNode(Node):
    @staticmethod
    def factory(name: str, data: Any, args: Optional[List[str]] = None) -> 'PatcherInputNode':
        node = PatcherInputNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)
        self.input_name = ''
        if args and len(args) > 0:
            s, t = decode_arg(args, 0)
            if t == str:
                self.input_name = s

        text_width = dpg.get_text_size('source')
        if text_width is None:
            text_width = [80, 14]
        self.go_property = self.add_property('source', widget_type='button', width=text_width[0] + 8, callback=self.jump_to_patcher)
        self.input_out = self.add_output(self.input_name)
        self.patcher_node = self.app.get_current_editor().patcher_node
        self.name_option = self.add_option('input name', widget_type='text_input', default_value=self.input_name, callback=self.name_changed)

    def name_changed(self):
        self.input_name = self.name_option()
        old_name = self.input_out.get_label()
        self.input_out.set_label(self.input_name)
        if self.patcher_node:
            self.patcher_node.change_input_name(old_name, self.input_name)

    def jump_to_patcher(self):
        parent_patcher = self.app.get_current_editor().parent_patcher
        if parent_patcher is not None:
            for i, editor in enumerate(self.app.node_editors):
                if editor == parent_patcher:
                    tab = self.app.tabs[i]
                    self.app.current_node_editor = i
                    dpg.set_value(self.app.tab_bar, tab)
                    break

    def connect_to_parent(self, patcher_node: 'PatcherNode') -> None:
        # print('in connect to parent', self.input_name)
        self.patcher_node = patcher_node
        self.custom_create(False)  # ??

    def custom_create(self, from_file):
        if self.patcher_node is not None:
            remote_input = self.patcher_node.add_patcher_input(self.input_name, self.input_out)
            if remote_input is None:
                print(f"PatcherInputNode: parent patcher is full, cannot add input '{self.input_name}'")
                return
            if self.input_name == '':
                self.input_name = remote_input.get_label()
                self.input_out.set_label(self.input_name)
                self.name_option.set(self.input_name)

    def custom_cleanup(self):
        if self.patcher_node is not None:
            self.patcher_node.remove_patcher_input(self.input_name, self.input_out)


class PatcherOutputNode(Node):
    @staticmethod
    def factory(name: str, data: Any, args: Optional[List[str]] = None) -> 'PatcherOutputNode':
        node = PatcherOutputNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)
        # print('create out')
        self.output_name = ''
        if args and len(args) > 0:
            s, t = decode_arg(args, 0)
            if t == str:
                self.output_name = s
        text_width = dpg.get_text_size('dest')
        if text_width is None:
            text_width = [80, 14]
        self.go_property = self.add_property('dest', widget_type='button', width=text_width[0] + 8, callback=self.jump_to_patcher)
        self.output_in = self.add_input(self.output_name, callback=self.send_to_patcher)
        # pass a bang through as a bang: by default an inlet swaps a bang for
        # its previous value, which here is None, so the bang never left
        self.output_in.bang_repeats_previous = False
        self.patcher_node = self.app.get_current_editor().patcher_node
        self.target_output = None
        self.name_option = self.add_option('output name', widget_type='text_input', default_value=self.output_name, callback=self.name_changed)

    def name_changed(self):
        self.output_name = self.name_option()
        old_name = self.output_in.get_label()
        self.output_in.set_label(self.output_name)
        if self.patcher_node:
            self.patcher_node.change_output_name(old_name, self.output_name)

    def send_to_patcher(self):
        if self.target_output is not None:
            if self.output_in.fresh_input:
                self.output_in.fresh_input = False
                data = self.output_in()
                if data is not None:
                    self.target_output.send(data)

    def jump_to_patcher(self):
        parent_patcher = self.app.get_current_editor().parent_patcher
        if parent_patcher is not None:
            for i, editor in enumerate(self.app.node_editors):
                if editor == parent_patcher:
                    tab = self.app.tabs[i]
                    self.app.current_node_editor = i
                    dpg.set_value(self.app.tab_bar, tab)
                    break

    def connect_to_parent(self, patcher_node: 'PatcherNode') -> None:
        # print('out connect to parent', self.output_name)
        self.patcher_node = patcher_node
        self.custom_create(False)

    def custom_create(self, from_file):
        if self.patcher_node is not None:
            self.target_output = self.patcher_node.add_patcher_output(self.output_name, self.output_in)
            if self.output_name == '':
                self.output_name = self.target_output.get_label()
                self.output_in.set_label(self.output_name)
                self.name_option.set(self.output_name)

    def custom_cleanup(self):
        if self.patcher_node is not None:
            self.patcher_node.remove_patcher_output(self.output_name, self.output_in)


class PatcherNode(Node):
    '''
    PatcherNode instantiates a new Node Editor
    Inside this editor window, create InputNodes and OutputNodes
    These open up (make visible) previously hidden inputs and outputs on the PatcherNode
    Node Editor must have a PatcherNode member that can be set when created this way
    This provides the communication conduit
    Things received in inputs of the PatcherNode are passed to the inputs in the attached Editor
    Things sent to an output of an attached Editor, are passed to the outputs of the PatcherNode
    - How are these saved (as groups) - patcher node must save attached editor nodes

    '''
    # a subpatch's nodes store their own presets; its save_custom names the
    # subpatch editor, which a preset must not re-link
    preset_custom = False

    @staticmethod
    def factory(name: str, data: Any, args: Optional[List[str]] = None) -> 'PatcherNode':
        node = PatcherNode('patcher', data, args)
        return node

    def __init__(self, label: str, data: Any, args: Optional[List[str]]) -> None:
        super().__init__(label, data, args)
        self.max_input_count = 20
        self.max_output_count = 20
        self.subpatcher_loaded_uuid = -1

        self.patcher_name = 'untitled'
        if args and len(args) > 0:
            s, t = decode_arg(args, 0)
            if t == str:
                self.patcher_name = s
        self.home_editor = self.app.get_current_editor()
        self.home_editor_index = self.app.current_node_editor
        self.patch_editor = None
        text_size = dpg.get_text_size(text=self.patcher_name)
        if text_size is None:
            text_size = [80, 14]
        self.button = self.add_property(self.patcher_name, widget_type='button', width=text_size[0] + 8, callback=self.open_patcher)
        self.show_input = [False] * self.max_input_count
        self.show_output = [False] * self.max_output_count
        self.patcher_inputs = [None] * self.max_input_count
        self.patcher_outputs = [None] * self.max_output_count
        self.input_outs = [None] * self.max_input_count
        self.output_ins = [None] * self.max_output_count
        for i in range(self.max_input_count):
            in_temp = self.add_input('in ' + str(i), callback=self.receive_)
            in_temp.bang_repeats_previous = False   # a bang goes in as a bang
            self.patcher_inputs[i] = in_temp
        for i in range(self.max_output_count):
            out_temp = self.add_output('out ' + str(i))
            self.patcher_outputs[i] = out_temp
        self.name_option = self.add_option('patcher name', widget_type='text_input', default_value=self.patcher_name, callback=self.name_changed)

    def set_name(self, name: str) -> None:
        self.name_option.set(name)
        self.name_changed()

    def name_changed(self) -> None:
        new_name = self.name_option()
        self.unparsed_args = [new_name]
        self.button.set_label(new_name)
        size = dpg.get_text_size(new_name, font=self.app.font_24)
        if size is not None:
            dpg.set_item_width(self.button.widget.uuid, int(size[0] * self.app.font_scale_variable() + 12))

        if self.patch_editor:
            self.patch_editor.set_name(new_name)

    def change_input_name(self, old_name: str, new_name: str) -> None:
        for in_ in self.inputs:
            if in_.get_label() == old_name:
                in_.set_label(new_name)

    def change_output_name(self, old_name: str, new_name: str) -> None:
        for out_ in self.outputs:
            if out_.get_label() == old_name:
                out_.set_label(new_name)

    def receive_(self, input: Optional['NodeInput'] = None) -> None:
        if self.active_input is not None:
            index = self.active_input.input_index
            if self.input_outs[index] is not None:
                data = self.patcher_inputs[index]()
                self.input_outs[index].send(data)

    def open_patcher(self) -> None:
        for i, editor in enumerate(self.app.node_editors):
            if editor == self.patch_editor:
                tab = self.app.tabs[i]
                self.app.current_node_editor = i
                dpg.set_value(self.app.tab_bar, tab)
                break

    def add_patcher_output(self, output_name: str, output: 'NodeOutput') -> Optional['NodeOutput']:
        for i in range(self.max_output_count):
            if self.output_ins[i] is None:
                self.output_ins[i] = output
                self.show_output[i] = True
                if output_name != '':
                    self.patcher_outputs[i].set_label(output_name)
                self.update_outputs()
                return self.patcher_outputs[i]
        return None

    def remove_patcher_output(self, output_name: str, output: 'NodeOutput') -> None:
        for i in range(self.max_output_count):
            if self.output_ins[i] == output:
                self.output_ins[i] = None
                self.show_output[i] = False
                self.patcher_outputs[i].set_label('out ' + str(i))
                self.patcher_outputs[i].remove_links()
            # must remove connections!
        self.update_outputs()

    def update_outputs(self) -> None:
        for i in range(self.max_output_count):
            if self.show_output[i]:
                dpg.show_item(self.patcher_outputs[i].uuid)
            else:
                dpg.hide_item(self.patcher_outputs[i].uuid)

    def add_patcher_input(self, input_name: str, output: 'NodeOutput') -> Optional['NodeInput']:
        for i in range(self.max_input_count):
            if self.input_outs[i] is None:
                self.input_outs[i] = output
                self.show_input[i] = True
                if input_name != '':
                    self.patcher_inputs[i].set_label(input_name)
                self.update_inputs()
                return self.patcher_inputs[i]
        return None

    def remove_patcher_input(self, input_name: str, input: 'NodeInput') -> None:
        for i in range(self.max_input_count):
            if self.input_outs[i] == input:
                self.input_outs[i] = None
                self.show_input[i] = False
                dpg.set_value(self.patcher_inputs[i].label_uuid, 'in ' + str(i))
                self.patcher_inputs[i].delete_parents()
        self.update_inputs()

    def update_inputs(self) -> None:
        for i in range(self.max_input_count):
            if self.show_input[i]:
                dpg.show_item(self.patcher_inputs[i].uuid)
            else:
                dpg.hide_item(self.patcher_inputs[i].uuid)

    def custom_create(self, from_file: bool) -> None:
        if not from_file:
            self.patch_editor = self.app.add_node_editor()
            self.patch_editor.set_name(self.patcher_name)
            self.app.set_tab_title(len(self.app.node_editors) - 1, self.patcher_name)

            self.connect()

        # note that this happens before custom load setup... so 'self.subpatcher_loaded_uuid' is not yet valid
        # self.patch_editor = self.app.find_orphaned_subpatch(self.patcher_name, self.subpatcher_loaded_uuid)
        # # note that patch_editor may not have been opened yet if opening from file
        # reattached = False
        # if self.patch_editor is None and not self.app.loading:
        #     self.patch_editor = self.app.add_node_editor(self.patcher_name)
        #     self.app.set_tab_title(len(self.app.node_editors) - 1, self.patcher_name)
        # elif self.patch_editor is not None:
        #     reattached = True
        #
        # if self.patch_editor is not None:
        #     self.reconnect(self.patch_editor, attaching=reattached)
        # else:
        #     print('patch editor not loaded yet')
        #     self.app.loaded_patcher_nodes.append(self)
        #     # patch not yet loaded so will be attached when it loads

    def connect(self, patch_editor: Optional['NodeEditor'] = None) -> None:
        if patch_editor is not None:
            self.patch_editor = patch_editor
        if self.patch_editor is not None:
            self.home_editor.add_subpatch(self.patch_editor)
            self.patch_editor.patcher_node = self
            self.patch_editor.parent_patcher = self.home_editor
            self.update_inputs()
            self.update_outputs()
            # self.loaded_uuid = -1
            self.patch_editor.reconnect_to_parent(self)

    def custom_cleanup(self) -> None:  # should delete associated patcher
       self.app.remove_node_editor(self.patch_editor)

    def save_custom(self, container: Dict[str, Any]) -> None:
        container['show inputs'] = self.show_input
        container['show outputs'] = self.show_output
        container['patcher id'] = self.patch_editor.uuid

    def load_custom(self, container: Dict[str, Any]) -> None:  # called after custom setup...
        # print('load_custom', self.patcher_name)
        if 'show inputs' in container:
            self.show_input = container['show inputs']
        if 'show outputs' in container:
            self.show_output = container['show outputs']
        if 'patcher id' in container:
            self.subpatcher_loaded_uuid = container['patcher id']

        # undo reloads a live node in place: it already has its subpatch,
        # which is not orphaned, so the search below would add an empty
        # patcher tab and move this node's ins and outs over to it
        if self.patch_editor is not None and self.patch_editor in self.app.node_editors:
            self.update_inputs()
            self.update_outputs()
            return

        self.patch_editor = self.app.find_orphaned_subpatch(self.patcher_name, self.subpatcher_loaded_uuid)
        # note that patch_editor may not have been opened yet if opening from file
        if self.patch_editor is None:
            # print('added node editor for', self.patcher_name)
            self.patch_editor = self.app.add_node_editor()
            self.app.set_tab_title(len(self.app.node_editors) - 1, self.patcher_name)
        elif self.patch_editor is not None:
            # print('found existing node editor for', self.patcher_name)
            self.update_inputs()
            self.update_outputs()

        if self.patch_editor is not None:
            # print('connected patcher')
            self.connect()
        else:
            # print('patch editor not loaded yet')
            self.app.loaded_patcher_nodes.append(self)
            # patch not yet loaded so will be attached when it loads

        self.app.current_node_editor = self.home_editor_index



class OriginNode(Node):
    @staticmethod
    def factory(name: str, data: Any, args: Optional[List[str]] = None) -> 'OriginNode':
        node = OriginNode('', data, args)
        return node

    def __init__(self, label: str, data: Any, args: Optional[List[str]]) -> None:
        super().__init__(label, data, args)
        # Origin is always hidden — keep self.visibility in sync with the
        # invisible_theme bound in custom_create so undo snapshots round-trip
        # correctly (snapshot stores 'hidden' → load() rebinds invisible_theme).
        self.visibility = 'hidden'
        # Never draggable: home and saved positions are measured from the
        # origin, and a box-select that catches it (it sits invisibly at the
        # patch's top left) would otherwise carry it along with the nodes,
        # moving home with them for good.
        self.draggable = False
        self.edit_draggable = False
        self.ref_property = self.add_property('', widget_type='button', width=1)

    def set_draggable(self, can_drag: bool) -> None:
        self.draggable = False
        dpg.configure_item(self.uuid, draggable=False)

    def custom_create(self, from_file: bool) -> None:
        with dpg.theme() as item_theme:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvNodeCol_NodeBackground, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_NodeBackgroundHovered, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_NodeBackgroundSelected, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)

                dpg.add_theme_color(dpg.mvNodesCol_MiniMapNodeBackground, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodesCol_MiniMapBackgroundHovered, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodesCol_MiniMapNodeBackgroundSelected, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)

                dpg.add_theme_color(dpg.mvNodeCol_NodeOutline, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodesCol_MiniMapNodeOutline, [0, 0, 0, 0], category=dpg.mvThemeCat_Nodes)

                dpg.add_theme_color(dpg.mvNodeCol_TitleBar, (0, 0, 0, 0), category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_TitleBarHovered, (0, 0, 0, 0), category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_TitleBarSelected, (0, 0, 0, 0), category=dpg.mvThemeCat_Nodes)

        dpg.bind_item_theme(self.ref_property.uuid, self.app.invisible_theme)
        dpg.bind_item_theme(self.uuid, self.app.invisible_theme)
        dpg.configure_item(self.uuid, draggable=False)


class PlaceholderNameNode(Node):
    node_list: List[str] = []

    @staticmethod
    def factory(name: str, data: Any, args: Optional[List[str]] = None) -> 'PlaceholderNameNode':
        node = PlaceholderNameNode('New Node', data, args)
        return node

    def __init__(self, label: str, data: Any, args: Optional[List[str]]) -> None:
        super().__init__(label, data, args)
        self.filtered_list: List[str] = []
        self.name_property = self.add_property(label='##node_name', widget_type='text_input', width=180)
        if len(self.node_list) == 0:
            self.node_list = self.app.node_factory_container.get_node_list()
        self.variable_list = self.app.get_variable_list()
        self.patcher_list = self.app.patchers
        self.action_list = list(self.app.actions.keys())
        self.node_list_box = self.add_property('###options', widget_type='list_box', width=180)
        self.list_box_arrowed: bool = False
        self.current_name: str = ''
        self.enter_args = False

    def custom_create(self, from_file: bool) -> None:
        dpg.configure_item(self.node_list_box.widget.uuid, show=False)

    def word_score(self, test: str, node_name: str) -> float:
        # Score test as a match starting on a word boundary in node_name
        # (name start, or after '_', '.', '~' etc.). Edit distance alone ranks
        # 'print' above 'mgl_orbit_camera' for 'orbit'. Always below 100 so an
        # exact name stays the only perfect score.
        best = 0.0
        name_len = len(node_name)
        test_len = len(test)
        for pos in range(name_len - test_len + 1):
            if pos > 0 and node_name[pos - 1].isalnum():
                continue
            if not node_name.startswith(test, pos):
                continue
            end = pos + test_len
            if end == name_len or not node_name[end].isalnum() or not node_name[end - 1].isalnum():
                # whole word(s): 90-99, shorter names first
                score = 90 + 9 * test_len / name_len
            else:
                # start of a word: 70-90 by how much of the word is typed
                word_end = end
                while word_end < name_len and node_name[word_end].isalnum():
                    word_end += 1
                score = 70 + 20 * test_len / (word_end - pos)
            best = max(best, score)
        return best

    def fuzzy_score(self, test: str) -> None:
        # Runs on every keystroke. The edit-distance part goes through
        # rapidfuzz's cdist, which scores every name in C with the GIL
        # released; scoring name by name in Python (fuzzywuzzy) held the GIL
        # ~16 ms per key and stretched the Python audio callback past its
        # block period -> clicks while typing into a placeholder.
        test = test.lower()
        names = list(dict.fromkeys(list(self.node_list) + list(self.variable_list)
                                   + list(self.patcher_list) + list(self.action_list)))
        if len(names) == 0 or len(test) == 0:
            self.filtered_list = []
            return
        lowered = [n.lower() for n in names]
        partial = np.round(fuzz_process.cdist(lowered, [test], scorer=fuzz.partial_ratio, workers=1)[:, 0])
        full = np.round(fuzz_process.cdist(lowered, [test], scorer=fuzz.ratio, workers=1)[:, 0])

        # a substring match that is not at the start of the name counts less
        test_len = len(test)
        for i in np.nonzero(partial == 100)[0]:
            name = lowered[i]
            n = min(test_len, len(name))
            if name[:n] != test[:n]:
                partial[i] = (full[i] * 2 + partial[i]) / 3

        name_lens = np.array([len(n) for n in lowered], dtype=np.float64)
        len_ratio = test_len / np.maximum(name_lens, 1)
        len_ratio = np.where(len_ratio < 1, len_ratio ** 4, len_ratio) * .5 + .5
        scores = partial * (1 - len_ratio) + full * len_ratio

        for i, name in enumerate(lowered):
            if name == test:
                scores[i] = 100
            elif test in name:  # word_score needs test as a substring
                scores[i] = max(scores[i], self.word_score(test, name))

        order = sorted(range(len(names)), key=lambda i: scores[i], reverse=True)
        self.filtered_list = []
        for i in order:
            if scores[i] == 100:
                self.filtered_list.append(names[i])
            elif scores[i] > 20 and len(self.filtered_list) < 10:
                self.filtered_list.append(names[i])

    def increment_widget(self, widget: PropertyWidget) -> None:
        filter_name = dpg.get_value(self.node_list_box.widget.uuid)
        if filter_name in self.filtered_list:
            index = self.filtered_list.index(filter_name)
            index -= 1
            if index >= 0:
                self.list_box_arrowed = True
                filter_name = self.filtered_list[index]
                self.node_list_box.set(filter_name)

    def decrement_widget(self, widget: PropertyWidget) -> None:
        filter_name = dpg.get_value(self.node_list_box.widget.uuid)
        if filter_name in self.filtered_list:
            index = self.filtered_list.index(filter_name)
            index += 1
            if index < len(self.filtered_list):
                self.list_box_arrowed = True
                filter_name = self.filtered_list[index]
                self.node_list_box.set(filter_name)

    def on_edit(self, widget: PropertyWidget) -> None:
        if widget == self.name_property.widget and len(self.node_list) > 0:
            self.list_box_arrowed = False
            self.filtered_list = []
            filter_name = dpg.get_value(self.name_property.widget.uuid)
            self.current_name = filter_name

            if len(filter_name) > 0:
                dpg.configure_item(self.node_list_box.widget.uuid, show=True)
            if len(filter_name) > 0 and filter_name[-1] == ' ':
                selection = dpg.get_value(self.node_list_box.widget.uuid)
                self.current_name = selection
                self.enter_args = True
                self.execute()
            else:
                f = filter_name.lower()
                self.fuzzy_score(f)
                dpg.configure_item(self.node_list_box.widget.uuid, items=self.filtered_list)
                if len(self.filtered_list) > 0:
                    dpg.set_value(self.node_list_box.widget.uuid, self.filtered_list[0])
                    self.current_name = self.filtered_list[0]

        elif widget == self.node_list_box.widget:
            selection = dpg.get_value(self.node_list_box.widget.uuid)
            self.current_name = selection
            self.execute()

    def on_deactivate(self, widget: PropertyWidget) -> None:
        if widget == self.name_property.widget:
            if dpg.is_item_hovered(self.node_list_box.widget.uuid) or dpg.is_item_clicked(self.node_list_box.widget.uuid):
                pass
            else:
                self.execute()
        elif widget == self.node_list_box.widget:
            self.execute()

    def execute(self) -> None:
        if self.enter_args:
            self.current_name = dpg.get_value(self.node_list_box.widget.uuid)
            from dpg_system.node_editor import NodeFactory
            node_model = NodeFactory('new_node', PlaceholderArgsNode.factory, data=None)
            pos = dpg.get_item_pos(self.uuid)
            if node_model:
                new_node = Node.app.create_node_from_model(node_model, pos, args=[self.current_name])
            # else:
            #     new_node = Node.app.create_var_node_for_variable('placeholder_2', pos)
            editor = self.my_editor
            if editor is not None:
                editor.remove_node(self)
        else:
            self.current_name = dpg.get_value(self.node_list_box.widget.uuid)
            found = False
            v = None
            action = False
            if self.current_name in self.node_list:
                node_model = Node.app.node_factory_container.locate_node_by_name(self.current_name)
                pos = dpg.get_item_pos(self.uuid)

                if node_model:
                    new_node = Node.app.create_node_from_model(node_model, pos, args=[])
                else:
                    new_node = Node.app.create_var_node_for_variable(self.current_name, pos)
                editor = self.my_editor
                if editor is not None:
                    editor.remove_node(self)
                # A registered node name wins outright. Without returning here a
                # name that is also a patcher (patch_library/<name>.json) would
                # fall through to the patcher branch below and use this
                # placeholder after it had already been removed.
                return

            elif self.current_name in self.variable_list:
                v = self.app.find_variable(self.current_name)
                if v is not None:
                    found = True
            elif self.current_name in self.action_list:
                v = self.app.find_action(self.current_name)
                if v is not None:
                    found = True
                    action = True
            new_node_args = None
            if found and v is not None:
                found = False
                new_node_args = []
                if not action:
                    t = type(v.value)
                    if t == int:
                        new_node_args = ['int', self.current_name]
                        found = True
                    elif t == float:
                        new_node_args = ['float', self.current_name]
                        found = True
                    elif t == str:
                        new_node_args = ['string', self.current_name]
                        found = True
                    elif t == bool:
                        new_node_args = ['toggle', self.current_name]
                        found = True
                    elif t == list:
                        new_node_args = ['message', self.current_name]
                        found = True
                else:
                    new_node_args = ['button', self.current_name]
                    found = True
            if found and new_node_args is not None:
                Node.app.create_node_by_name(new_node_args[0], self, args = new_node_args[1:])
            else:
                if self.current_name in self.patcher_list:
                    hold_node_editor_index = Node.app.current_node_editor
                    patcher_node = Node.app.create_node_by_name('patcher', self, )
                    Node.app.current_node_editor = len(Node.app.node_editors) - 1
                    Node.app.load_from_file('dpg_system/patch_library/' + self.current_name + '.json')
                    if patcher_node is not None:
                        patcher_node.set_name(self.current_name)
                    Node.app.current_node_editor = hold_node_editor_index
                    tab = self.app.tabs[Node.app.current_node_editor]
                    dpg.set_value(self.app.tab_bar, tab)
                    # Node.app.select_tab(Node.app.tabs[Node.app.current_node_editor])
            editor = self.my_editor
            if editor is not None:
                editor.remove_node(self)


class PlaceholderArgsNode(Node):
    node_list: List[str] = []

    @staticmethod
    def factory(name: str, data: Any, args: Optional[List[str]] = None) -> 'PlaceholderArgsNode':
        node = PlaceholderArgsNode('New Node', data, args)
        return node

    def __init__(self, label: str, data: Any, args: Optional[List[str]]) -> None:
        super().__init__(label, data, args)
        self.name = ''

        if args and len(args) > 0:
            self.name = any_to_string(args[0])
        self.static_name = self.add_property(label='##static_name', widget_type='label', width=180)
        self.args_property = self.add_property(label='args', widget_type='text_input', width=180)
        self.node_list = self.app.node_factory_container.get_node_list()
        self.variable_list = self.app.get_variable_list()
        self.patcher_list = self.app.patchers
        self.action_list = list(self.app.actions.keys())

    def prompt_for_args(self) -> None:
        pass

    def on_edit(self, widget: PropertyWidget) -> None:
        pass

    def custom_create(self, from_file):
        self.static_name.set(self.name)
        Node.app.set_widget_focus(self.args_property.widget.uuid)

    def on_deactivate(self, widget: PropertyWidget) -> None:
        self.execute()

    def execute(self) -> None:
        arg_string = dpg.get_value(self.args_property.widget.uuid)
        new_node_args: List[str] = []
        selection_name = self.name
        if len(arg_string) > 0:
            args = arg_string.split(' ')
            new_node_args = [selection_name] + args
        else:
            new_node_args = [selection_name]

        node_model = None
        found = False
        v = None
        action = False
        if new_node_args[0] in self.node_list:
            found = True

        if found:
            if len(new_node_args) > 1:
                # print(new_node_args)
                Node.app.create_node_by_name(new_node_args[0], self, new_node_args[1:])
            else:
                Node.app.create_node_by_name(new_node_args[0], self, )
            return
        elif new_node_args[0] in self.variable_list:
            v = self.app.find_variable(new_node_args[0])
            if v is not None:
                found = True
        elif selection_name in self.variable_list:
            new_node_args[0] = selection_name
            v = self.app.find_variable(new_node_args[0])
            if v is not None:
                found = True
        elif selection_name in self.action_list:
            new_node_args[0] = selection_name
            v = self.app.find_action(new_node_args[0])
            if v is not None:
                found = True
                action = True
        if found:
            additional = []
            if len(new_node_args) > 1:
                additional = new_node_args[1:]
            found = False

            if not action:
                t = type(v.value)
                if t == int:
                    new_node_args = ['int', new_node_args[0]]
                    found = True
                elif t == float:
                    new_node_args = ['float', new_node_args[0]]
                    found = True
                elif t == str:
                    new_node_args = ['string', new_node_args[0]]
                    found = True
                elif t == bool:
                    new_node_args = ['toggle', new_node_args[0]]
                    found = True
                elif t == list:
                    new_node_args = ['message', new_node_args[0]]
                    found = True
            else:
                new_node_args = ['button', new_node_args[0]]
                found = True
            if found:
                if len(additional) > 0:
                    new_node_args += additional
                if len(new_node_args) > 1:
                    Node.app.create_node_by_name(new_node_args[0], self, new_node_args[1:])
                else:
                    Node.app.create_node_by_name(new_node_args[0], self, )


def dialog_cancel_callback(sender, app_data):
    try:
        if sender is not None:
            dpg.delete_item(sender)
    except Exception as e:
        print(f"dialog_cancel_callback delete error: {e}")
    Node.app.active_widget = -1

def _windows_file_dialog(action="open", target_dir=".", default_name="", extensions=None):
    import subprocess
    import os
    
    script = f'''
[System.Reflection.Assembly]::LoadWithPartialName("System.Windows.Forms") | Out-Null
$dialog = New-Object System.Windows.Forms.{"SaveFileDialog" if action=="save" else "OpenFileDialog"}
$dialog.InitialDirectory = "{os.path.abspath(target_dir)}"
    '''
    if action == "save":
        script += f'$dialog.FileName = "{default_name}"\n'
        
    script += '''
if($dialog.ShowDialog() -eq "OK") {
    Write-Output $dialog.FileName
}
'''
    try:
        result = subprocess.run(["powershell", "-Command", script], capture_output=True, text=True)
        return result.stdout.strip()
    except Exception as e:
        print(f"Windows Dialog Exception: {e}")
        return ""

class _LinuxDialogServer:
    """Persistent GTK file-chooser process.

    GTK is initialised once when the server starts; subsequent dialogs appear
    with no subprocess-spawn or library-load overhead.
    """
    _proc = None
    _lock = threading.Lock()
    _SERVER_SCRIPT = os.path.join(os.path.dirname(__file__), '_dialog_server.py')
    _python = None
    _unavailable = False

    @classmethod
    def _find_python(cls):
        """Find an interpreter that can import gi (PyGObject).

        Conda/venv pythons often lack PyGObject while the system python has it,
        so probe sys.executable first, then common system interpreters. The
        result (including total failure) is cached so dialogs after the first
        never pay the probe cost.
        """
        import subprocess
        import shutil
        candidates = [sys.executable, '/usr/bin/python3', shutil.which('python3')]
        seen = set()
        for python in candidates:
            if not python or python in seen or not os.path.exists(python):
                continue
            seen.add(python)
            try:
                probe = subprocess.run(
                    [python, '-c', 'import gi'],
                    capture_output=True, timeout=10,
                )
                if probe.returncode == 0:
                    return python
            except Exception:
                pass
        return None

    @classmethod
    def _start(cls):
        import subprocess
        if cls._unavailable:
            raise RuntimeError("no python with PyGObject (gi) available")
        if cls._python is None:
            cls._python = cls._find_python()
            if cls._python is None:
                cls._unavailable = True
                raise RuntimeError("no python with PyGObject (gi) available")
        cls._proc = subprocess.Popen(
            [cls._python, cls._SERVER_SCRIPT],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        ready = cls._proc.stdout.readline().strip()
        if ready != "READY":
            cls._proc.kill()
            cls._proc = None
            raise RuntimeError(f"Dialog server did not send READY (got {ready!r})")

    @classmethod
    def request(cls, action, target_dir, default_name=""):
        with cls._lock:
            if cls._proc is None or cls._proc.poll() is not None:
                cls._start()
            req = json.dumps({"action": action, "dir": target_dir, "name": default_name})
            cls._proc.stdin.write(req + "\n")
            cls._proc.stdin.flush()
            resp = json.loads(cls._proc.stdout.readline().strip())
            return resp.get("path", "")


def _linux_file_dialog(action="open", target_dir=".", default_name="", extensions=None):
    try:
        return _LinuxDialogServer.request(action, target_dir, default_name)
    except Exception as e:
        print(f"Linux dialog server error: {e}; falling back to zenity/kdialog")

    import subprocess
    import shutil

    target_posix = os.path.abspath(target_dir) if target_dir else os.getcwd()
    if action == "save":
        initial_path = os.path.join(target_posix, default_name)
    else:
        initial_path = target_posix + "/" if os.path.isdir(target_posix) else target_posix

    if shutil.which("zenity"):
        cmd = ["zenity", "--file-selection", f"--filename={initial_path}"]
        if action == "save":
            cmd.extend(["--save", "--confirm-overwrite"])
    elif shutil.which("kdialog"):
        cmd = ["kdialog"]
        if action == "open":
            cmd.extend(["--getopenfilename", initial_path])
        else:
            cmd.extend(["--getsavefilename", initial_path])
    else:
        print("Linux Dialog Error: zenity or kdialog not found. Cannot launch native dialog.")
        return ""

    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            return result.stdout.strip()
        return ""
    except Exception as e:
        print(f"Linux Dialog Exception: {e}")
        return ""

def _macos_file_dialog(action="open", target_dir=".", default_name=""):
    import subprocess
    import os
    
    target_posix = os.path.abspath(target_dir) if target_dir else os.getcwd()
    location_str = ""
    if os.path.isdir(target_posix):
        location_str = f'default location POSIX file "{target_posix}"'
        
    if action == "save":
        cmd_str = f'choose file name default name "{default_name}" {location_str}'
    else:
        cmd_str = f'choose file {location_str}'
        
    script = f'''
    try
        tell current application
            activate
            set myPath to {cmd_str}
            return POSIX path of myPath
        end tell
    on error errMsg number errNum
        if errNum is -128 then
            return ""
        else
            return "ERROR: " & errMsg
        end if
    end try
    '''
    
    try:
        result = subprocess.run(['osascript', '-e', script], capture_output=True, text=True)
        out = result.stdout.strip()
        if out.startswith("ERROR:"):
            print(f"macOS Dialog {out}")
            return ""
        return out
    except Exception as e:
        print(f"macOS Dialog Exception: {e}")
        return ""


def _resolve_existing_dir(path):
    """Return an absolute, existing directory by walking up `path` until one exists.
    Falls back to cwd if nothing usable is found. Returns "" if even cwd is unusable."""
    import os
    try:
        candidate = os.path.abspath(path) if path else os.getcwd()
    except Exception:
        candidate = ""
    while candidate and not os.path.isdir(candidate):
        parent = os.path.dirname(candidate)
        if parent == candidate:
            candidate = ""
            break
        candidate = parent
    if not candidate:
        try:
            cwd = os.getcwd()
            if os.path.isdir(cwd):
                return cwd
        except Exception:
            pass
        return ""
    return candidate


class LoadDialog:
    def __init__(self, parent, callback, extensions, default_path=''):
        Node.app.active_widget = 1
        self.callback = callback
        self.parent = parent
        start_dir = _resolve_existing_dir(default_path)

        def _main_thread_finish(load_path):
            try:
                if load_path:
                    self.callback(load_path)
                else:
                    print('Load cancelled')
            except Exception as e:
                print(f'LoadDialog callback error: {e}')
            Node.app.active_widget = -1

        def _run():
            load_path = ""
            try:
                if sys.platform == "darwin":
                    load_path = _macos_file_dialog(action="open", target_dir=start_dir)
                elif sys.platform == "win32":
                    load_path = _windows_file_dialog(action="open", target_dir=start_dir, extensions=extensions)
                elif sys.platform == "linux":
                    load_path = _linux_file_dialog(action="open", target_dir=start_dir, extensions=extensions)
                else:
                    try:
                        import crossfiledialog
                        load_path = crossfiledialog.open_file(title="Open", start_dir=start_dir)
                    except Exception as e:
                        print(f'LoadDialog crossfiledialog error: {e}')
            except Exception as e:
                print(f'LoadDialog error: {e}')
            # Marshal callback + dpg state mutation back to the main thread.
            Node.app.queue_main_thread_call(_main_thread_finish, load_path)

        threading.Thread(target=_run, daemon=True).start()


class SaveDialog:
    def __init__(self, parent, callback, extensions, default_path='', default_filename='untitled.json'):
        Node.app.active_widget = 1
        self.callback = callback
        self.parent = parent
        start_dir = _resolve_existing_dir(default_path)
        if default_path:
            try:
                os.makedirs(os.path.abspath(default_path), exist_ok=True)
                start_dir = _resolve_existing_dir(default_path)
            except Exception as e:
                print(f'SaveDialog could not create {default_path}: {e}')

        def _main_thread_finish(save_path):
            try:
                if save_path:
                    self.callback(save_path)
                else:
                    print('Save cancelled')
            except Exception as e:
                print(f'SaveDialog callback error: {e}')
            Node.app.active_widget = -1

        def _run():
            save_path = ""
            try:
                if sys.platform == "darwin":
                    save_path = _macos_file_dialog(action="save", target_dir=start_dir, default_name=default_filename)
                elif sys.platform == "win32":
                    save_path = _windows_file_dialog(action="save", target_dir=start_dir, default_name=default_filename, extensions=extensions)
                elif sys.platform == "linux":
                    save_path = _linux_file_dialog(action="save", target_dir=start_dir, default_name=default_filename, extensions=extensions)
                else:
                    try:
                        import crossfiledialog
                        save_path = crossfiledialog.save_file(title="Save As", start_dir=start_dir)
                    except Exception as e:
                        print(f'SaveDialog crossfiledialog error: {e}')
            except Exception as e:
                print(f'SaveDialog error: {e}')
            # Marshal callback + dpg state mutation back to the main thread.
            Node.app.queue_main_thread_call(_main_thread_finish, save_path)

        threading.Thread(target=_run, daemon=True).start()
