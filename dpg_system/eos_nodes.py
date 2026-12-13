import dearpygui.dearpygui as dpg
from dpg_system.node import Node, NodeInput
from dpg_system.conversion_utils import *
import threading
import re
import time
from dpg_system.osc_nodes import *
from dpg_system.light_avoid import (BeamAvoider, PushAway, parse_points, parse_axis_map, segment_distance,
                                    mirror_targets, ring_targets, offset_targets, push_colour)

def register_eos_nodes():
    Node.app.register_node('eos_console', EOSConsoleNode.factory)
    Node.app.register_node('color_source', ColorSourceNode.factory)
    Node.app.register_node('eos_send', OSCSendEOSNode.factory)
    Node.app.register_node('eos_int', OSCSendEOSNode.factory)
    Node.app.register_node('eos_float', OSCSendEOSNode.factory)
    Node.app.register_node('eos_slider', OSCSendEOSNode.factory)
    Node.app.register_node('eos_knob', OSCSendEOSNode.factory)
    Node.app.register_node('eos_toggle', OSCSendEOSNode.factory)
    Node.app.register_node('eos_avoid', EOSAvoidNode.factory)

class EOSConsoleNode(OSCDeviceNode):
    @staticmethod
    def factory(name, data, args=None):
        node = EOSConsoleNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        # Supply the console defaults as args rather than assigning them after
        # OSCDeviceNode.__init__. OSCAsyncIOSource.__init__ calls start_serving()
        # immediately, binding source_port at that moment — assigning 1102
        # afterwards came too late, so the node listened on an auto-picked port
        # and never heard the console. Feeding them through the normal arg
        # parsing sets name/ip/ports before either base class needs them.
        if args is None or len(args) == 0:
            args = ['eos', '10.1.3.11', '1101', '1102']
        OSCDeviceNode.__init__(self, label, data, args)

    def custom_create(self, from_file):
        OSCDeviceNode.custom_create(self, from_file)


class ColorSourceNode(Node, OSCBase, OSCSender):
    @staticmethod
    def factory(name, data, args=None):
        node = ColorSourceNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        # OSCSender.__init__ reads self.osc_manager (when given a single
        # argument, to auto-pick the only local target). That lives on OSCBase,
        # which this class did not inherit -- its siblings all do. Without it
        # 'color_source 7' died with AttributeError and the node could not be
        # created at all, while a bare 'color_source' happened to work, because
        # that branch is only taken when there is exactly one argument.
        Node.__init__(self, label, data, args)
        OSCSender.__init__(self, label, data, args)

        self.changed = False
        self.channel = 1
        self.intensity = 0
        self.red = 0
        self.green = 0
        self.blue = 0
        self.lime = 0
        self.indigo = 0
        # Separate names from the callbacks above. These used to be
        # self.<param>_changed, the same name as the method, so before a
        # slider had ever moved the flag WAS the bound method -- truthy.
        # The first change to any one parameter therefore sent all five,
        # including intensity 0, which blacks out the channel.
        self.intensity_dirty = False
        self.red_dirty = False
        self.green_dirty = False
        self.blue_dirty = False
        self.lime_dirty = False
        self.indigo_dirty = False

        if self.name == '':
            self.name = 'eos'
        # A lone numeric argument means the CHANNEL here (see the loop below),
        # but OSCSender has already taken any single argument as the address --
        # so 'color_source 7' arrived with address '/7' and composed
        # '/7/7/param/red'. Treat a purely numeric address as "not given".
        if self.address == '' or self.address.lstrip('/').isdigit():
            self.address = '/eos/user/99/chan'

        if len(args) > 0:
            for i in range(len(args)):
                if is_number(args[i]):
                    self.channel = any_to_int(args[i])
                    break

        self.intensity_input = self.add_input('intensity', widget_type='slider_int', widget_width=120, min=0, max=100, default_value=self.intensity, callback=self.intensity_changed)
        self.red_input = self.add_input('red', widget_type='slider_int', widget_width=120, min=0, max=100,
                                              default_value=self.red, callback=self.red_changed)

        self.green_input = self.add_input('green', widget_type='slider_int', widget_width=120, min=0, max=100,
                                              default_value=self.green, callback=self.green_changed)

        self.blue_input = self.add_input('blue', widget_type='slider_int', widget_width=120, min=0, max=100,
                                              default_value=self.blue, callback=self.blue_changed)

        self.lime_input = self.add_input('lime', widget_type='slider_int', widget_width=120, min=0, max=100,
                                              default_value=self.lime, callback=self.lime_changed)

        self.target_name_property = self.add_input('target name', widget_type='text_input', default_value=self.name, callback=self.name_changed)
        self.target_address_property = self.add_input('address', widget_type='text_input', default_value=self.address, callback=self.address_changed)
        self.target_channel_property = self.add_input('target channel', widget_type='input_int', default_value=self.channel, min=1)

        self.add_frame_task()

    def custom_create(self, from_file):
        if self.name != '':
            self.find_target_node(self.name)

    def custom_cleanup(self):
        # Node is first in the MRO, so OSCSender.cleanup is never reached on its
        # own; without this a deleted node stays registered with its target.
        OSCSender.cleanup(self)

    def intensity_changed(self):
        self.intensity = self.intensity_input()
        self.changed = True
        self.intensity_dirty = True

    def red_changed(self):
        self.red = self.red_input()
        self.changed = True
        self.red_dirty = True

    def green_changed(self):
        self.green = self.green_input()
        self.changed = True
        self.green_dirty = True

    def blue_changed(self):
        self.blue = self.blue_input()
        self.changed = True
        self.blue_dirty = True

    def lime_changed(self):
        self.lime = self.lime_input()
        self.changed = True
        self.lime_dirty = True

    # def indigo_changed(self):
    #     self.indigo = self.indigo_input()
    #     self.changed = True
    #     self.indigo_changed = True

    def address_changed(self):
        # OSCSender supplies name_changed but not this one, and the widget was
        # wired to it regardless -- so the node raised AttributeError while
        # being built. The address is only ever used to compose the outgoing
        # path in frame_task, so keeping self.address in step is all it needs.
        self.address = any_to_string(self.target_address_property())
        if self.address != '' and not self.address.startswith('/'):
            self.address = '/' + self.address

    def frame_task(self):
        if self.target and self.address != '':
            if self.changed:
                address = self.address + '/' + str(self.target_channel_property()) + '/param/'

                self.changed = False
                if self.intensity_dirty:
                    self.intensity_dirty = False
                    self.target.send_message(address + 'intens', self.intensity)

                if self.red_dirty:
                    self.red_dirty = False
                    self.target.send_message(address + 'red', self.red)

                if self.green_dirty:
                    self.green_dirty = False
                    self.target.send_message(address + 'green', self.green)

                if self.blue_dirty:
                    self.blue_dirty = False
                    self.target.send_message(address + 'blue', self.blue)

                if self.lime_dirty:
                    self.lime_dirty = False
                    self.target.send_message(address + 'lime', self.lime)

                # if self.indigo_dirty:
                #     self.indigo_dirty = False
                #     self.target.send_message(address + 'indigo', self.indigo)




class OSCSendEOSNode(Node, OSCBase, OSCSender, OSCRegistrableMixin):
    """One value to one named parameter of one Eos channel.

    The registered name picks the input widget - the same idiom as the value
    nodes (int / float / slider / knob / toggle). Everything else is shared:
    the composed path is

        /eos/user/<user>/chan/<channel>/param/<parameter>

    and it is shown in full under the inputs so what goes out is never a guess.
    'target channel' is a channel SPEC, not one number - '1-10', '1 3 5 7 9',
    '1,3,5' or '1 thru 10' - and one message goes out per channel, because the
    parameter path on the desk takes exactly one channel.
    'eos_send' keeps its original drag_int, so patches saved before the family
    existed load unchanged.
    """
    # registered name suffix -> (input widget, value family, limit widget)
    _VARIANTS = {
        'send':   ('drag_int',     int,   'drag_int'),
        'int':    ('drag_int',     int,   'drag_int'),
        'float':  ('drag_float',   float, 'drag_float'),
        'slider': ('slider_float', float, 'drag_float'),
        'knob':   ('knob_float',   float, 'drag_float'),
        'toggle': ('checkbox',     float, 'drag_float'),
    }

    @staticmethod
    def factory(name, data, args=None):
        node = OSCSendEOSNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)

        variant = label.split('_')[-1]
        self.widget_type, self.value_family, limit_widget = self._VARIANTS.get(variant, self._VARIANTS['send'])

        self.channel_spec = '1'
        self.user = 99
        self.address = 'empty'

        # Anything that reads as channels (numbers, ranges) is channels, in the
        # order given, so 'eos_send intens 1 3 5' and 'eos_send intens 1-10'
        # both work; the one word that is not is the parameter name.
        channel_tokens = []
        for arg in args:
            arg = any_to_string(arg)
            if arg.lower() in ('thru', 'to') or re.fullmatch(r'[\d,\-]+', arg):
                channel_tokens.append(arg)
            else:
                self.address = arg
        if channel_tokens:
            self.channel_spec = ' '.join(channel_tokens)
        self.name = 'eos'
        min = 0
        max = 100
        if self.address in ['pan', 'tilt']:
            min = -360
            max = 360
        if self.value_family is float:
            min = float(min)
            max = float(max)

        if self.widget_type == 'checkbox':
            self.input = self.add_input('osc to send', widget_type='checkbox', callback=self.change_in_value)
        else:
            self.input = self.add_input('osc to send', widget_type=self.widget_type, callback=self.change_in_value, min=min, max=max)
        self.target_address_property = self.add_input('parameter', widget_type='text_input', default_value=self.address, callback=self.address_changed)
        self.target_channel_property = self.add_input('target channel', widget_type='text_input', default_value=self.channel_spec, widget_width=120, callback=self.refresh_address_display)
        # A label is display only: never saved, never restored, never an inlet.
        self.address_display = self.add_label(self.displayed_address())

        self.target_name_property = self.add_option('target name', widget_type='text_input', default_value=self.name, callback=self.name_changed)
        self.user_property = self.add_option('user', widget_type='input_int', default_value=self.user, min=1, callback=self.refresh_address_display)

        self.min_property = self.add_option('min', widget_type=limit_widget, default_value=min, callback=self.min_max_changed)
        self.max_property = self.add_option('max', widget_type=limit_widget, default_value=max, callback=self.min_max_changed)

        self._registerable_init()

    def min_max_changed(self):
        self.input.widget.set_limits(min_=self.min_property(), max_=self.max_property())

    _CHAN_TOKEN = re.compile(r'^\d+(-\d+)?$')

    @staticmethod
    def parse_channels(spec):
        """'1-10', '1 3 5', '1,3,5', '1 thru 10', '1 to 4 7' -> [ints], in order, no repeats."""
        text = any_to_string(spec).lower().replace(',', ' ')
        text = re.sub(r'\s*(thru|to|-)\s*', '-', text)
        channels = []
        for token in text.split():
            if not OSCSendEOSNode._CHAN_TOKEN.match(token):
                continue
            if '-' in token:
                a, b = (int(x) for x in token.split('-'))
                step = 1 if b >= a else -1
                run = range(a, b + step, step)
            else:
                run = [int(token)]
            for c in run:
                if c > 0 and c not in channels:
                    channels.append(c)
        return channels

    @staticmethod
    def format_channels(channels):
        """[1,2,3,5,7,8] -> '1-3,5,7-8'; consecutive runs collapse."""
        if not channels:
            return '?'
        parts = []
        start = prev = channels[0]
        for c in channels[1:] + [None]:
            if c is not None and c == prev + 1:
                prev = c
                continue
            parts.append(str(start) if start == prev else f'{start}-{prev}')
            if c is not None:
                start = prev = c
        return ','.join(parts)

    def current_user(self):
        # The widgets exist only after create; before that the parsed defaults
        # are what the display should show.
        if hasattr(self, 'user_property') and self.user_property() is not None:
            return any_to_int(self.user_property())
        return self.user

    def current_channels(self):
        spec = self.channel_spec
        if hasattr(self, 'target_channel_property') and self.target_channel_property() is not None:
            spec = self.target_channel_property()
        return self.parse_channels(spec)

    def composed_address(self, channel):
        return '/eos/user/' + str(self.current_user()) + '/chan/' + str(channel) + '/param/' + self.address

    def displayed_address(self):
        channels = self.current_channels()
        shown = self.composed_address(self.format_channels(channels))
        if len(channels) > 1:
            shown += f'  ({len(channels)} channels)'
        return shown

    def refresh_address_display(self):
        if hasattr(self, 'address_display'):
            self.address_display.set(self.displayed_address())

    def custom_create(self, from_file):
        if self.name != '':
            self.find_target_node(self.name)
        self._registerable_custom_create()
        self.refresh_address_display()

    def find_target_node(self, name):
        if self.osc_manager is not None:
            self.target = self.osc_manager.find_target(name)
            if self.target is not None:
                self.osc_manager.connect_send_node_to_target(self, self.target)
                return True
            else:
                self.osc_manager.connect_send_node_to_target(self, None)
        return False

    def cleanup(self):
        super().cleanup()
        # super() is Node.cleanup, which does not chain on to OSCSender's.
        OSCSender.cleanup(self)
        self._registerable_cleanup()

    def _get_registry_path_components(self) -> list:
        return [self.get_patcher_path(), self.name, self.address]

    def _create_registry_entry(self, path_components: list) -> str:
        return self.osc_manager.registry.add_generic_sender_to_registry(path_components)

    def change_in_value(self):
        data = self.input()
        if data is None:
            return
        if self.widget_type == 'checkbox':
            # A toggle is full or out: max when on, min when off.
            data = self.max_property() if any_to_bool(data) else self.min_property()
        t = type(data)
        if t not in [str, int, float, bool, np.int64, np.double]:
            try:
                data = list(data)
            except TypeError:
                return
            data, homogenous, types = list_to_hybrid_list(data)
        elif t is not str:
            data = any_to_int(data) if self.value_family is int else any_to_float(data)
        if data is not None and self.target and self.address != '':
            for channel in self.current_channels():
                self.target.send_message(self.composed_address(channel), data)

    def execute(self):
        self.change_in_value()

    def address_changed(self):
        """
        Handles changes to the node's OSC address, ensuring the registry is
        updated correctly.
        """
        address_property = None
        if hasattr(self, 'target_address_property'):
            address_property = self.target_address_property

        if address_property is None:
            return

        new_address = any_to_string(address_property())

        if new_address != self.address:
            # 1. CAPTURE the old path components BEFORE changing the state.
            old_path_components = self._get_registry_path_components()

            # 2. CHANGE the internal state.
            # This is the logic that was in the base OSCReceiver/OSCSender.
            if self.target is not None:
                self.target.unregister_send_node(self)  # For senders

            self.address = new_address

            # Re-register with the source/target under the new address
            if self.target is not None:
                self.target.register_send_node(self)

            # 3. UPDATE the registry, passing in the captured old path.
            self._update_registration(old_path_components=old_path_components)

        self.refresh_address_display()



class EOSAvoidNode(Node, OSCBase, OSCSender):
    """Steers a set of Eos lights so their beams miss a tracked person.

    Each light has a HOME focus point (x/y/z_focus, stage metres) and, ideally,
    its FIXTURE position. The person is a vertical body from the floor up to
    a little above the tracker, padded by 'radius'. When a light's beam from
    fixture to home would pass within 'radius' of the body, its focus moves to
    the edge of the shadow the padded body casts on the floor, as seen from
    that fixture -- and slides round that edge, the short way, as the person
    moves, so the beam goes round them rather than across them. When the home
    is clear again the focus glides back to it.

    Without fixture positions every beam is taken as straight down from
    'overhead' above its home -- right for lights rigged above their focus,
    less so for steep side light.

    Sends /eos/user/<user>/chan/<n>/param/x_focus, y_focus and z_focus per
    channel (only values that have moved), at no more than 'rate' per second.
    """

    TRACKERS = 3

    # mode -> what it does (also the order of the selector)
    MODES = {
        'shadow': 'beams steered round the shadow of the body (uses homes, fixtures)',
        'push':   'homes, pushed out to radius when the tracker comes near (flat)',
        'push colour': 'push, and each light coloured by how hard it is pushed (blue..red)',
        'mirror': 'all lights on the tracker mirrored through mirror centre',
        'ring':   'lights spread on a circle of radius round the tracker',
        'offset': 'all lights at the tracker plus follow offset',
    }

    @staticmethod
    def factory(name, data, args=None):
        node = EOSAvoidNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        Node.__init__(self, label, data, args)
        OSCSender.__init__(self, label, data, [])
        self.name = 'eos'
        self.address = 'focus'

        channel_tokens = [any_to_string(a) for a in (args or [])
                          if any_to_string(a).lower() in ('thru', 'to') or re.fullmatch(r'[\d,\-]+', any_to_string(a))]
        channel_spec = ' '.join(channel_tokens) if channel_tokens else '1-10'

        self.avoider = BeamAvoider()
        self.pusher = PushAway()
        self.last_targets = None
        self.people = [None] * self.TRACKERS        # eos coordinates, per tracker
        self.people_time = [0.0] * self.TRACKERS
        self.last_solve = None
        self.last_sent = {}         # (channel, param) -> value
        self.sent_count = 0
        self.last_state = None
        self.last_live = 0.0
        self.last_target_search = 0.0
        self.was_active = True
        self.homes = None
        self.fixtures = None
        self.axis_idx, self.axis_sgn = parse_axis_map('-z -x y')
        self.offset = np.array([-0.02, -0.29, -1.22])

        self.tracker_input = self.add_input('tracker', triggers_execution=True)
        self.tracker_inputs = [self.tracker_input] + [
            self.add_input(f'tracker {k + 1}', triggers_execution=True) for k in range(1, self.TRACKERS)]
        self.mode_input = self.add_input('mode', widget_type='combo', widget_width=100, default_value='shadow', callback=self.mode_changed)
        self.mode_input.widget.combo_items = list(self.MODES)
        self.homes_input = self.add_input('homes', widget_type='text_input', default_value='0 0 0', widget_width=200, callback=self.homes_changed)
        # not 'active_input': Node uses that name for the input being fed
        self.enable_input = self.add_input('active', widget_type='checkbox', default_value=True)
        self.radius_input = self.add_input('radius', widget_type='drag_float', default_value=0.8, min=0.0, max=5.0)
        self.channel_input = self.add_input('target channel', widget_type='text_input', default_value=channel_spec, widget_width=120, callback=self.refresh_display)
        self.homes_here_button = self.add_property('homes here', widget_type='button', callback=self.homes_here)
        self.spread_homes_button = self.add_property('spread homes', widget_type='button', callback=self.spread_homes)
        self.spread_radius_property = self.add_property('spread radius', widget_type='drag_float', default_value=1.5)
        self.status_display = self.add_status('')
        self.live_display = self.add_label('')

        self.focus_out = self.add_output('focus')
        self.state_out = self.add_output('dodging')

        self.centre_option = self.add_option('mirror centre', widget_type='text_input', default_value='0 0')
        self.ring_rotation_option = self.add_option('ring rotation', widget_type='drag_float', default_value=0.0)
        self.follow_offset_option = self.add_option('follow offset', widget_type='text_input', default_value='2 0')
        self.colour_system_option = self.add_option('colour system', widget_type='combo', width=80, default_value='cmy', callback=self.colour_system_changed)
        self.colour_system_option.widget.combo_items = ['cmy', 'rgb']
        self.fixtures_option = self.add_option('fixtures', widget_type='text_input', default_value='', width=200, callback=self.fixtures_changed)
        self.axes_option = self.add_option('tracker axes', widget_type='text_input', default_value='-z -x y', callback=self.transform_changed)
        self.offset_option = self.add_option('tracker offset', widget_type='text_input', default_value='-0.02 -0.29 -1.22', callback=self.transform_changed)
        self.floor_option = self.add_option('floor z', widget_type='drag_float', default_value=0.0)
        self.body_height_option = self.add_option('body height', widget_type='drag_float', default_value=1.8)
        self.head_option = self.add_option('head above tracker', widget_type='drag_float', default_value=0.3)
        self.overhead_option = self.add_option('overhead', widget_type='drag_float', default_value=6.0)
        self.max_offset_option = self.add_option('max offset', widget_type='drag_float', default_value=4.0)
        self.swing_option = self.add_option('swing speed', widget_type='drag_float', default_value=4.0)
        self.return_option = self.add_option('return speed', widget_type='drag_float', default_value=3.0)
        self.lost_option = self.add_option('lost after', widget_type='drag_float', default_value=0.5)
        self.rate_option = self.add_option('rate', widget_type='drag_float', default_value=30.0)
        self.threshold_option = self.add_option('send threshold', widget_type='drag_float', default_value=0.005)
        self.target_name_property = self.add_option('target name', widget_type='text_input', default_value=self.name, callback=self.name_changed)
        self.user_property = self.add_option('user', widget_type='input_int', default_value=99, min=1, callback=self.refresh_display)

        self.add_frame_task()

    # --- setup -------------------------------------------------------------

    def custom_create(self, from_file):
        self.find_target_node(self.name)
        self.homes_changed()
        self.fixtures_changed()
        self.transform_changed()

    def custom_cleanup(self):
        OSCSender.cleanup(self)

    def find_target_node(self, name):
        if self.osc_manager is not None:
            self.target = self.osc_manager.find_target(name)
            self.osc_manager.connect_send_node_to_target(self, self.target)
            return self.target is not None
        return False

    def homes_changed(self):
        self.homes = parse_points(self.homes_input())
        self.avoider.reset()
        self.pusher.reset()
        self.refresh_display()

    def fixtures_changed(self):
        self.fixtures = parse_points(self.fixtures_option())
        self.avoider.reset()
        self.refresh_display()

    def transform_changed(self):
        self.axis_idx, self.axis_sgn = parse_axis_map(self.axes_option())
        off = parse_points(self.offset_option())
        self.offset = off[0] if off is not None else np.zeros(3)

    def mode(self):
        m = any_to_string(self.mode_input()).strip().lower()
        return m if m in self.MODES else 'shadow'

    def mode_changed(self):
        self.avoider.reset()
        self.pusher.reset()
        self.forget_colours()
        self.refresh_display()

    @property
    def person(self):
        """The first tracker heard from -- what the buttons place things round."""
        for p in self.people:
            if p is not None:
                return p
        return None

    def live_people(self, now):
        lost = any_to_float(self.lost_option())
        return [p for p, t in zip(self.people, self.people_time)
                if p is not None and now - t <= lost]

    def homes_here(self):
        """Every home onto the floor under the tracker: a quick way to see
        the lights dodge -- stand there and they all have to move."""
        if self.person is None:
            self.live_display.set('homes here: no tracker position yet')
            return
        floor = any_to_float(self.floor_option())
        self.homes_input.set(f'{self.person[0]:.2f} {self.person[1]:.2f} {floor:.2f}')
        self.homes_changed()

    def spread_homes(self):
        """One home per channel, evenly round a circle of 'spread radius'
        about the tracker, on the floor, in channel order."""
        if self.person is None:
            self.live_display.set('spread homes: no tracker position yet')
            return
        n = len(self.channels())
        if n == 0:
            return
        r = max(any_to_float(self.spread_radius_property()), 0.0)
        floor = any_to_float(self.floor_option())
        a = 2.0 * np.pi * np.arange(n) / n
        points = [f'{self.person[0] + r * np.cos(t):.2f} {self.person[1] + r * np.sin(t):.2f} {floor:.2f}' for t in a]
        self.homes_input.set(', '.join(points))
        self.homes_changed()

    def refresh_live(self, now, person, state, homes=None, fixtures=None, chans=None, bodies=None):
        lost = any_to_float(self.lost_option())
        lines = []
        for k, (p, t) in enumerate(zip(self.people, self.people_time)):
            name = 'tracker' if k == 0 else f'tracker {k + 1}'
            if p is None:
                if k == 0 or any(q is not None for q in self.people[k:]):
                    lines.append(f'{name}: nothing received')
                continue
            line = f'{name} (eos): {p[0]:.2f} {p[1]:.2f} {p[2]:.2f}'
            if now - t > lost:
                line += f'  STALE {now - t:.1f}s'
            lines.append(line)
        tracker = '\n'.join(lines)
        if self.target is None:
            eos = f"eos: NO TARGET named '{self.name}' - is eos_console here?"
        else:
            eos = f'eos: {self.sent_count} messages sent'
        mode = self.mode()
        if mode not in ('shadow', 'push', 'push colour'):
            self.live_display.set(tracker + '\n' + eos)
            return
        dodging = '' if state is None else f'dodging: {int((state > 0).sum())} of {len(state)}'
        if mode == 'shadow' and bodies and homes is not None:
            # How close the body is to each light's HOME beam, as this node
            # sees it -- the beams it guards run to the homes, not to wherever
            # the lights happen to be pointing.
            overhead = any_to_float(self.overhead_option())
            best = None
            for k, h in enumerate(homes):
                f = fixtures[k] if fixtures is not None else h + np.array([0.0, 0.0, overhead])
                d = min(segment_distance(f, h, lo, hi)[0] for lo, hi in bodies)
                if best is None or d < best[0]:
                    best = (d, chans[k], h)
            if best is not None:
                d, c, h = best
                dodging += (f'\nnearest home beam: chan {c}, {d:.2f} m'
                            f' (radius {any_to_float(self.radius_input()):.2f})'
                            f'\n  its home: {h[0]:.2f} {h[1]:.2f} {h[2]:.2f}')
        self.live_display.set(tracker + '\n' + eos + ('\n' + dodging if dodging else ''))

    def channels(self):
        return OSCSendEOSNode.parse_channels(self.channel_input())

    def lights(self):
        """(channels, homes (N,3), fixtures (N,3) or None, problem text)."""
        chans = self.channels()
        n = len(chans)
        if n == 0 or self.homes is None:
            return chans, None, None, 'no channels' if n == 0 else 'no homes'
        homes = self.homes
        problem = ''
        if len(homes) == 1:
            homes = np.repeat(homes, n, axis=0)
        elif len(homes) != n:
            problem = f'{len(homes)} homes for {n} channels'
            n = min(n, len(homes))
            chans, homes = chans[:n], homes[:n]
        fixtures = self.fixtures
        if fixtures is not None and len(fixtures) != n:
            problem = (problem + '; ' if problem else '') + f'{len(fixtures)} fixtures for {n} lights - beams taken as vertical'
            fixtures = None
        return chans, homes, fixtures, problem

    def refresh_display(self):
        if not hasattr(self, 'status_display'):
            return
        chans, homes, fixtures, problem = self.lights()
        text = '/eos/user/' + str(self.user_property()) + '/chan/' + OSCSendEOSNode.format_channels(chans) + '/param/x|y|z_focus'
        mode = self.mode()
        text += '\n' + mode + ': ' + self.MODES[mode]
        if mode == 'shadow':
            text += '\n' + (f'{len(chans)} lights, ' + ('fixture positions' if fixtures is not None else 'vertical beams'))
        else:
            text += f'\n{len(chans)} lights'
        if problem:
            text += '\n' + problem
        self.status_display.set(text)

    # --- data --------------------------------------------------------------

    def execute(self):
        # Node sets active_input to the inlet being fed (which is why the
        # 'active' checkbox is enable_input)
        which = 0
        for k, inp in enumerate(self.tracker_inputs):
            if inp is self.active_input:
                which = k
                break
        data = self.tracker_inputs[which]()
        if data is None:
            return
        try:
            raw = np.asarray(any_to_array(data), dtype=float).ravel()
        except Exception:
            return
        if raw.size < 3 or not np.all(np.isfinite(raw[:3])):
            return
        self.people[which] = raw[self.axis_idx] * self.axis_sgn + self.offset
        self.people_time[which] = time.time()

    def frame_task(self):
        now = time.time()
        rate = max(any_to_float(self.rate_option()), 1.0)
        if self.last_solve is not None and now - self.last_solve < 1.0 / rate:
            return
        dt = None if self.last_solve is None else min(now - self.last_solve, 0.25)
        self.last_solve = now

        if self.target is None and now - self.last_target_search > 1.0:
            # eos_console may have come into the patch after this node
            self.last_target_search = now
            self.find_target_node(self.name)

        active = any_to_bool(self.enable_input())
        chans, homes, fixtures, problem = self.lights()
        if homes is None:
            return
        if not active:
            if self.was_active:
                # Let go cleanly: everything back to home once, then silence,
                # so something else can drive the lights.
                self.avoider.reset()
                self.pusher.reset()
                self.send_focus(chans, homes, force=True)
                self.was_active = False
            return
        self.was_active = True

        live = self.live_people(now)
        person = np.array(live) if live else None    # (M,3)

        floor = any_to_float(self.floor_option())
        if person is not None:
            # Each body stands on the floor, 'body height' tall -- whatever
            # height its tracker reports; the tracker's z only matters when
            # it is held higher than that (an arm up). Building the body down
            # from the tracker instead made shadow mode depend on the z
            # calibration: a tracker reading below about -1.1 put the whole
            # body under the floor, where no beam could ever touch it.
            # (One height serves every body: the tallest.)
            top = max(floor + max(any_to_float(self.body_height_option()), 0.1),
                      float(person[:, 2].max()) + max(any_to_float(self.head_option()), 0.0))
            body_centre = person.copy()
            body_centre[:, 2] = floor
            below, above = 0.0, top - floor
        else:
            body_centre = None
            below = above = 0.0

        mode = self.mode()
        radius = any_to_float(self.radius_input())
        n = len(chans)
        if mode == 'shadow':
            targets, state = self.avoider.solve(
                fixtures, homes, body_centre, radius, below, above,
                max_offset=any_to_float(self.max_offset_option()),
                overhead=any_to_float(self.overhead_option()),
                dt=dt,
                swing_speed=any_to_float(self.swing_option()),
                return_speed=any_to_float(self.return_option()))
        elif mode in ('push', 'push colour'):
            targets, state = self.pusher.solve(homes, person, radius)
            # dodging carries how hard each light is pushed, 0..1
            state = np.round(self.pusher.amounts, 3)
            if mode == 'push colour':
                self.send_colours(chans, self.pusher.amounts)
        elif person is None:
            # Tracker-driven modes: with no tracker, hold where they were.
            targets = self.last_targets if self.last_targets is not None and len(self.last_targets) == n else homes
            state = np.zeros(n, dtype=int)
        else:
            # Following modes share the lights out: light k follows live
            # tracker k mod M, and each group does the mode round its tracker.
            m = len(person)
            groups = [list(range(j, n, m)) for j in range(m)]
            targets = np.zeros((n, 3))
            state = np.ones(n, dtype=int)
            for j, idx in enumerate(groups):
                if not idx:
                    continue
                if mode == 'mirror':
                    c = parse_points(self.centre_option() + ' 0')
                    c = c[0] if c is not None else np.zeros(3)
                    t, _ = mirror_targets(len(idx), person[j], c, floor)
                elif mode == 'ring':
                    t, _ = ring_targets(len(idx), person[j], radius, floor, any_to_float(self.ring_rotation_option()))
                else:
                    o = parse_points(self.follow_offset_option() + ' 0')
                    o = o[0] if o is not None else np.zeros(3)
                    t, _ = offset_targets(len(idx), person[j], o, floor)
                targets[idx] = t
        self.last_targets = targets

        self.send_focus(chans, targets)
        if now - self.last_live > 0.25:
            self.last_live = now
            bodies = None
            if person is not None:
                bodies = [(b - np.array([0.0, 0.0, below]), b + np.array([0.0, 0.0, above])) for b in body_centre]
            self.refresh_live(now, person, state, homes, fixtures, chans, bodies)
        self.state_out.send(state.tolist())
        self.focus_out.send(targets.tolist())

    COLOUR_PARAMS = ('red', 'green', 'blue', 'cyan', 'magenta', 'yellow')

    def forget_colours(self):
        # what the desk holds may have changed: send colours afresh
        for key in [k for k in self.last_sent if k[1] in self.COLOUR_PARAMS]:
            del self.last_sent[key]

    def colour_system_changed(self):
        self.forget_colours()

    def send_colours(self, chans, amounts):
        """Colour per channel from push amount; only what moved >= 0.5.
        'rgb': red/green/blue (LED fixtures). 'cmy': cyan/magenta/yellow
        flags, subtractive -- cyan = 100 - red and so on, so all 0 is white."""
        if self.target is None:
            return
        user = str(any_to_int(self.user_property()))
        cmy = any_to_string(self.colour_system_option()).strip().lower() != 'rgb'
        params = ('cyan', 'magenta', 'yellow') if cmy else ('red', 'green', 'blue')
        for chan, amount in zip(chans, amounts):
            rgb = push_colour(amount)
            values = 100.0 - rgb if cmy else rgb
            for param, value in zip(params, values):
                value = round(float(value), 1)
                key = (chan, param)
                last = self.last_sent.get(key)
                if last is None or abs(value - last) >= 0.5:
                    self.target.send_message('/eos/user/' + user + '/chan/' + str(chan) + '/param/' + param, value)
                    self.last_sent[key] = value
                    self.sent_count += 1

    def send_focus(self, chans, targets, force=False):
        if self.target is None:
            return
        threshold = any_to_float(self.threshold_option())
        user = str(any_to_int(self.user_property()))
        for chan, t in zip(chans, targets):
            for param, value in zip(('x_focus', 'y_focus', 'z_focus'), t):
                value = float(value)
                key = (chan, param)
                last = self.last_sent.get(key)
                if force or last is None or abs(value - last) >= threshold:
                    self.target.send_message('/eos/user/' + user + '/chan/' + str(chan) + '/param/' + param, value)
                    self.last_sent[key] = value
                    self.sent_count += 1
