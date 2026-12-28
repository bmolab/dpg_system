import queue

import dearpygui.dearpygui as dpg
from click import format_filename
from pythonosc import osc_server
from pythonosc.udp_client import SimpleUDPClient
from pythonosc.dispatcher import Dispatcher
from dpg_system.conversion_utils import *
import asyncio
from dpg_system.node import Node
import threading
from dpg_system.interface_nodes import ValueNode, ButtonNode, ToggleNode, MenuNode, RadioButtonsNode
from dpg_system.interface_nodes import SliderNode, FloatNode, IntNode, StringNode, KnobNode, NumericValueNode, TextEditorNode
import time
import netifaces
import socket
import json

try:
    from dpg_system.oscquery_service import OSCQueryServer, OSCQueryBrowser, ServiceAliasRegistry
    HAS_OSCQUERY = True
except ImportError:
    HAS_OSCQUERY = False



# what if each main patcher has a udp port for receiving OSC
# OSCSource is automatically created and all OSCReceive nodes automatically register with this
# optional OSCSources can be created
# OSCTargets are assigned through OSCQuery normally. (and invisibly in the course of creating an OSCSend or OSCUI
# OSCDevice construct is split into default OSCSource for patch and external device related OSCTargets
#

# how about create OSCSource in root patcher when an OSCReceive or OSCUI are instantiated with default name of root patcher
# and then how do we decide port number?
# as per Aidan, use the last number of the ip address as a base with 100 port addresses
# i.e. ip 10.1.1.31 would create a bank of ports 3100-3199 (or 3101-3199)
# then the program can iterate through this bank and find an empty port

# what port for 127.0.0.1 ? - get port from ip address of this computer...

# do we want osc_in and osc_out nodes that explicitly work with osc_query and keep osc_send and osc_receive nodes to be mostly like now?

# if we create an osc_send /eos/user/99/chan/1/param/red, then an OSCQuery is made looking for the registration for
# eos, verifying that the rest of the url exists, and if so, checking to see if there is already an OSCTarget for eos
# - if not, create an OSCTargetNode using the OSCQuery ip and port

# if eos is not found in the OSCQuery system, then we assume that the supplied text is a search query
# we want to supply a list of urls that satisfy the search query as a list (like in placeholder) from which the desired one can be selected
# creating the target if necessary and building the osc_send node.

# similar to the osc_source question, where do we put the auto-created osc_target?
# is there any value to having an osc tab that is auto created and those auto-created sources and targets are put there?

# add FLOW tag
#   'FLOW': 'IN' -> accepts input from sources (usually a primary actuator)
#   'FLOW': 'OUT' -> sends to external target (usually controlling a remote system)
#   'FLOW': 'BOTH' -> sends and receives (osc_device) -> a primary actuator (this is the best target to change this value (rather than a proxy)
#   'FLOW': 'PROXY' -> sends and receives but is not a primary actuator (used to control a remote system)

# NOTE OSCSource and OSCTarget cannot have the same name in the registry since this means one replaces the other and vice versa in the registry
# OSCDevice is a fabrication... the source associated with the device is not really asssociated with the device, except as a receiver
# Most importantly, the OSCSource should not broadcast any specific relationship with the target device.
# it is up to the target device to associate itself with the local source as a place to send stuff

# is there any reason to be concerned about having one OSCSource per root patcher? (for OSCSourcing)

# how does a path advertise the things that it can provide? Different from the parameter paradigm of osc query which seems
# mostly about things that can be controlled.



def register_osc_nodes():
    Node.app.register_node('osc_device', OSCDeviceNode.factory)
    Node.app.register_node('osc_source', OSCSourceNode.factory)
    Node.app.register_node('osc_source_async', OSCAsyncIOSourceNode.factory)
    Node.app.register_node('osc_receive', OSCReceiveNode.factory)
    Node.app.register_node('osc_target', OSCTargetNode.factory)
    Node.app.register_node('osc_send', OSCSendNode.factory)
    Node.app.register_node('osc_route', OSCRouteNode.factory)
    Node.app.register_node('osc_slider', OSCValueNode.factory)
    Node.app.register_node('osc_float', OSCValueNode.factory)
    Node.app.register_node('osc_int', OSCValueNode.factory)
    Node.app.register_node('osc_message', OSCValueNode.factory)
    Node.app.register_node('osc_string', OSCValueNode.factory)
    Node.app.register_node('osc_knob', OSCValueNode.factory)
    Node.app.register_node('osc_button', OSCButtonNode.factory)
    Node.app.register_node('osc_toggle', OSCToggleNode.factory)
    Node.app.register_node('osc_menu', OSCMenuNode.factory)
    Node.app.register_node('osc_radio', OSCRadioButtonsNode.factory)
    Node.app.register_node('osc_cue', OSCCueNode.factory)
    Node.app.register_node('osc_query_json', OSCQueryJSONNode.factory)
    Node.app.register_node('osc_manager', OSCManagerNode.factory)
    Node.app.register_node('osc_vector', OSCVectorNode.factory)
    Node.app.register_node('value_router', ValueRouterNode.factory)
    Node.app.register_node('pipo_range', PipoRangeSourceNode.factory)
    Node.app.register_node('pipo_motion', PipoMotionSourceNode.factory)

    # OSCQuery nodes
    from dpg_system.oscquery_nodes import register_oscquery_nodes
    register_oscquery_nodes()


class OSCBase:
    osc_manager = None

    def parse_osc_address(self, data):
        t = type(data)
        if t == str:
            data = data.split(' ')
        else:
            data = any_to_list(data)
        router = any_to_string(data[0])
        split = router.split('/')
        if split[0] == '':
            split = split[1:]
        return split

    def construct_osc_address(self, address_as_list):
        if type(address_as_list) == str:
            address_as_list = address_as_list.split(' ')
        address = '/'.join(address_as_list)
        address = '/' + address
        return address


class OSCManager:
    def __init__(self, label: str, data, args):
        self.pending_message_buffer = 0
        self.targets = {}
        self.sources = {}
        self.send_nodes = []
        self.receive_nodes = []
        self.registry = OSCQueryRegistry()
        self.service_registries = {}  # service_name -> (OSCQueryRegistry, OSCQueryServer)

        OSCBase.osc_manager = self
        self.lock = threading.Lock()
        self.pending_message_queue = queue.Queue()

        # OSCQuery integration
        self.oscquery_server = None
        self.oscquery_browser = None
        self.alias_registry = None
        if HAS_OSCQUERY:
            self.alias_registry = ServiceAliasRegistry()
            self.oscquery_browser = OSCQueryBrowser()
            self.oscquery_browser.start()
            # Server is started lazily when first source/target registers,
            # or can be started explicitly via start_oscquery_server()

    def start_oscquery_server(self, service_name=None, osc_port=2500):
        """Start the OSCQuery HTTP server and mDNS advertisement."""
        if not HAS_OSCQUERY:
            return
        if self.oscquery_server is None:
            self.oscquery_server = OSCQueryServer(
                self.registry,
                default_osc_port=osc_port,
                service_name=service_name or 'dpg_system'
            )
            self.oscquery_server.start()
        elif service_name:
            # Advertise an additional service name
            self.oscquery_server.advertise_service(service_name, osc_port)

    def cleanup_oscquery(self):
        """Stop OSCQuery server and browser."""
        if self.oscquery_server:
            self.oscquery_server.stop()
            self.oscquery_server = None
        # Stop all per-service servers
        for name, (reg, srv) in list(self.service_registries.items()):
            if srv:
                srv.stop()
        self.service_registries.clear()
        if self.oscquery_browser:
            self.oscquery_browser.stop()
            self.oscquery_browser = None

    # --- Per-service registry management ---

    def register_service(self, service_name, osc_port):
        """Create a dedicated registry + server for a named service."""
        if not HAS_OSCQUERY:
            return None
        if service_name in self.service_registries:
            return self.service_registries[service_name][0]  # already registered

        registry = OSCQueryRegistry()
        server = OSCQueryServer(registry, default_osc_port=osc_port, service_name=service_name)
        server.start()
        self.service_registries[service_name] = (registry, server)
        print(f"OSCManager: Registered service '{service_name}' on OSC port {osc_port}")
        return registry

    def unregister_service(self, service_name):
        """Stop and remove a named service."""
        if service_name in self.service_registries:
            reg, srv = self.service_registries.pop(service_name)
            if srv:
                srv.stop()
            print(f"OSCManager: Unregistered service '{service_name}'")

    def get_registry_for_editor(self, editor):
        """Walk up the patcher hierarchy to find a service-scoped registry.

        Returns the service's OSCQueryRegistry if an oscq_host ancestor is found,
        otherwise returns the global registry.
        """
        current_editor = editor
        while current_editor is not None:
            # Check if any node in this editor is an OSCQueryHostNode
            for node in current_editor._nodes:
                if hasattr(node, '_is_oscq_host') and node._is_oscq_host:
                    service_name = node.service_name
                    if service_name in self.service_registries:
                        return self.service_registries[service_name][0]
            # Walk up to parent
            parent = current_editor.parent_patcher
            if parent is not None:
                # parent_patcher is a NodeEditor; walk up
                current_editor = parent
            else:
                break
        return self.registry  # fallback to global

    def get_service_name_for_editor(self, editor):
        """Return the service name if the editor is inside a service scope, else None."""
        current_editor = editor
        while current_editor is not None:
            for node in current_editor._nodes:
                if hasattr(node, '_is_oscq_host') and node._is_oscq_host:
                    service_name = node.service_name
                    if service_name in self.service_registries:
                        return service_name
            parent = current_editor.parent_patcher
            if parent is not None:
                current_editor = parent
            else:
                break
        return None

    def resolve_service(self, name):
        """
        Resolve a service name through aliases and discovery.
        Returns a DiscoveredService or None.
        """
        if not HAS_OSCQUERY or self.oscquery_browser is None:
            return None
        # Try alias resolution first
        canonical = name
        if self.alias_registry:
            canonical = self.alias_registry.resolve(name)
        # Look up in discovered services
        service = self.oscquery_browser.get_service(canonical)
        if service is None:
            # Try case-insensitive substring match
            for svc_name in self.oscquery_browser.get_service_names():
                if canonical.lower() in svc_name.lower():
                    service = self.oscquery_browser.get_service(svc_name)
                    break
        return service

    def get_discovered_services(self):
        """Return list of discovered service names."""
        if self.oscquery_browser:
            return self.oscquery_browser.get_service_names()
        return []

    def search_param(self, query):
        """Search for a parameter across all discovered services."""
        if self.oscquery_browser:
            return self.oscquery_browser.search_param(query)
        return []

    def register_target(self, target):
        if target is not None:
            name = target.name
            if name != '' and name not in self.targets:
                self.targets[name] = target
                self.connect_new_target_to_send_nodes(target)
                for node in OSCManagerNode.instances:
                    node.update_targets()

    def remove_target(self, target):
        target.disconnect_from_send_nodes()
        if target.name in self.targets:
            self.targets.pop(target.name)
            for node in OSCManagerNode.instances:
                node.update_targets()

    def find_target(self, name):
        if name != '' and name in self.targets:
            return self.targets[name]
        return None

    def receive_pending_message(self, source, message, args):
        self.pending_message_queue.put([source, message, args], block=False)

    def relay_pending_messages(self):
        while not self.pending_message_queue.empty():
            osc_message = None
            try:
                osc_message = self.pending_message_queue.get(block=False)
            except Exception as e:
                osc_message = None
                print('relay_pending_messages exception:')
                traceback.print_exception(e)

                return
            if osc_message:
                source = osc_message[0]
                address = osc_message[1]
                args_ = osc_message[2]

                source.relay_osc(address, args_)
            else:
                with self.pending_message_queue.mutex:
                    self.pending_message_queue.queue.clear()
                print('relay_pending_messages - no osc message')
                return

    def get_target_list(self):
        return list(self.targets.keys())

    def register_source(self, source):
        if source is not None:
            name = source.name
            if name != '' and name not in self.sources:
                self.sources[name] = source
                self.connect_new_source_to_receive_nodes(source)
                for node in OSCManagerNode.instances:
                    node.update_sources()

    def remove_source(self, source):
        source.disconnect_from_receive_nodes()
        if source.name in self.sources:
            self.sources.pop(source.name)
            for node in OSCManagerNode.instances:
                node.update_sources()

    def find_source(self, name):
        if name != '' and name in self.sources:
            return self.sources[name]
        return None

    def create_source(self, name):
        if name != '' and name not in self.sources:
            editor = Node.app.get_current_editor()
            if editor is not None:
                source_port = select_root_port_address()
                args = [name, str(source_port)]
                source_node = Node.app.create_node_by_name('osc_source_async', None, args)
                if source_node is not None:
                    dpg.set_item_pos(source_node.uuid, [20.0, 0])
                    source_node.do_not_delete = True
                    source_node.presentation_state = 'hidden'
                    source_node.set_visibility(visibility_state='hidden')

    def get_source_list(self):
        return list(self.sources.keys())

    def connect_send_node_to_target(self, send_node, target):
        if target:
            target.register_send_node(send_node)
        if send_node not in self.send_nodes:
            self.send_nodes.append(send_node)

    def connect_new_target_to_send_nodes(self, target, old_name='', hold_senders=None):
        if hold_senders is None:
            hold_senders = self.send_nodes
        for send_node in hold_senders:
            if send_node.name == old_name and old_name != '':
                target.register_send_node(send_node)
            if send_node.name == target.name:
                target.register_send_node(send_node)

    def unregister_send_node(self, send_node):
        if send_node.target is not None:
            send_node.target.unregister_send_node(send_node)
            send_node.target = None
        if send_node in self.send_nodes:
            self.send_nodes.remove(send_node)

    def connect_receive_node_to_source(self, receive_node, source):
        if source:
            source.register_receive_node(receive_node)
        if receive_node not in self.receive_nodes:
            self.receive_nodes.append(receive_node)

    def connect_new_source_to_receive_nodes(self, source, old_name='', hold_receivers=None):
        if hold_receivers is None:
            hold_receivers = self.receive_nodes
        for receive_node in hold_receivers:
            if receive_node.name == old_name:
                # print('connect_new_source_to_receive_nodes:reassign receiver', receive_node.source.name)
                source.register_receive_node(receive_node)
            elif receive_node.name == source.name:
                source.register_receive_node(receive_node)
                # receive_node.source = source

    def update_receive_names(self, old_name, new_name):
        for receive_node in self.receive_nodes:
            if receive_node.source_name_property() == old_name:
                receive_node.source_name_property.set(new_name)
                self.path = self.registry.change_path(receive_node.path, new_name)

    def update_send_names(self, old_name, new_name):
        for send_node in self.send_nodes:
            if send_node.target_name_property() == old_name:
                send_node.target_name_property.set(new_name)

    def receive_node_address_changed(self, receive_node, new_address, source):
        if source is not None:
            source.unregister_receive_node(receive_node)
        receive_node.address = new_address
        if source is not None:
            source.register_receive_node(receive_node)

    def unregister_receive_node(self, receive_node):
        if receive_node.source is not None:
            receive_node.source.unregister_receive_node(receive_node)
            receive_node.source = None
        if receive_node in self.receive_nodes:
            self.receive_nodes.remove(receive_node)

    def print_state(self):
        for name in self.sources:
            print(name, self.sources[name])
        for name in self.targets:
            print(name, self.targets[name])
        for receive_node in self.receive_nodes:
            print(receive_node.name)
        for send_node in self.send_nodes:
            print(send_node.name)

    def rename_device(self, device_to_rename, new_name):
        old_name = device_to_rename.name
        if old_name == new_name or new_name == '':
            return

        if new_name in self.sources:
            print(f"Error: A source with the name '{new_name}' already exists.")
            if hasattr(device_to_rename, 'source_name_property'):
                device_to_rename.source_name_property.set(old_name, propagate=False)
            return

        dependent_senders = [
            node for node in self.send_nodes if hasattr(node, 'name') and node.name == old_name
        ]

        dependent_receivers = [
            node for node in self.receive_nodes if hasattr(node, 'name') and node.name == old_name
        ]

        patcher_path = device_to_rename.get_patcher_path()
        old_path_prefix = self.registry.sanitize_path_components([patcher_path, old_name])
        new_path_prefix = self.registry.sanitize_path_components([patcher_path, new_name])
        self.registry.rename_path(old_path_prefix, new_path_prefix)

        if old_name in self.sources:
            self.sources.pop(old_name)

        if old_name in self.targets:
            self.targets.pop(old_name)

        device_to_rename.name = new_name
        self.sources[new_name] = device_to_rename
        self.targets[new_name] = device_to_rename

        device_to_rename.source_name_property.set(new_name, propagate=False)
        device_to_rename.target_name_property.set(new_name, propagate=False)
        path_list = device_to_rename._get_registry_path_components()
        device_to_rename.adjust_path(path_list)

        for send_node in dependent_senders:
            if hasattr(send_node, 'update_target_name_state'):
                send_node.update_target_name_state(new_name)

        for receive_node in dependent_receivers:
            if hasattr(receive_node, 'update_source_name_state'):
                receive_node.update_source_name_state(new_name)

        for node in OSCManagerNode.instances:
            node.update_sources()
            node.update_targets()

    def rename_source(self, source_to_rename, new_name: str):
        old_name = source_to_rename.name
        if old_name == new_name or new_name == '':
            return

        if new_name in self.sources:
            print(f"Error: A source with the name '{new_name}' already exists.")
            if hasattr(source_to_rename, 'source_name_property'):
                source_to_rename.source_name_property.set(old_name, propagate=False)
            return

        # 1. CAPTURE all dependent nodes BEFORE making changes.
        dependent_receivers = [
            node for node in self.receive_nodes if hasattr(node, 'name') and node.name == old_name
        ]

        # 2. Tell the REGISTRY to move the source's main container.
        patcher_path = source_to_rename.get_patcher_path()
        old_path_prefix = self.registry.sanitize_path_components([patcher_path, old_name])
        new_path_prefix = self.registry.sanitize_path_components([patcher_path, new_name])
        self.registry.rename_path(old_path_prefix, new_path_prefix)

        # 3. Update the manager's internal state.
        if old_name in self.sources:
            self.sources.pop(old_name)
        source_to_rename.name = new_name
        self.sources[new_name] = source_to_rename
        source_to_rename.source_name_property.set(new_name, propagate=False)
        path_list = source_to_rename._get_registry_path_components()
        source_to_rename.adjust_path(path_list)

        # 4. INSTRUCT each dependent node to update itself.
        for receive_node in dependent_receivers:
            if hasattr(receive_node, 'update_source_name_state'):
                receive_node.update_source_name_state(new_name)

        # 5. Update the OSCManagerNode UI.
        for node in OSCManagerNode.instances:
            node.update_sources()

    def rename_target(self, target_to_rename, new_name: str):
        old_name = target_to_rename.name
        if old_name == new_name or new_name == '':
            return

        if new_name in self.targets:
            print(f"Error: A target with the name '{new_name}' already exists.")
            if hasattr(target_to_rename, 'target_name_property'):
                target_to_rename.target_name_property.set(old_name, propagate=False)
            return

        # 1. CAPTURE dependent nodes.
        dependent_senders = [
            node for node in self.send_nodes if hasattr(node, 'name') and node.name == old_name
        ]

        # 2. Tell the REGISTRY to move the target's main container.
        patcher_path = target_to_rename.get_patcher_path()
        old_path_prefix = self.registry.sanitize_path_components([patcher_path, old_name])
        new_path_prefix = self.registry.sanitize_path_components([patcher_path, new_name])
        self.registry.rename_path(old_path_prefix, new_path_prefix)

        # 3. Update manager's state.
        if old_name in self.targets:
            self.targets.pop(old_name)
        target_to_rename.name = new_name
        self.targets[new_name] = target_to_rename
        target_to_rename.target_name_property.set(new_name, propagate=False)
        path_list = target_to_rename._get_registry_path_components()
        target_to_rename.adjust_path(path_list)

        # 4. INSTRUCT dependent nodes.
        for send_node in dependent_senders:
            if hasattr(send_node, 'update_target_name_state'):
                send_node.update_target_name_state(new_name)

        # 5. Update UI.
        for node in OSCManagerNode.instances:
            node.update_targets()


class OSCQueryRegistry:
    def __init__(self):
        self.registry = {
            'DESCRIPTION': 'DPG_OSC_MANAGER',
            'CONTENTS': {}
        }

    @staticmethod
    def compose_path_string(path_input) -> str:
        """
        Takes ANY path-like input and returns a perfectly formatted OSC path string.
        This is the SINGLE SOURCE OF TRUTH for creating path strings.
        """
        sanitized_components = OSCQueryRegistry.sanitize_path_components(path_input)
        if not sanitized_components:
            return "/"
        return "/" + "/".join(sanitized_components)


    def get_param_registry_container_for_path(self, patch_path):
        return self.get_registry_container_for_path(patch_path)

    def get_registry_container_for_path(self, patch_path):
        path_list = self.sanitize_path_components(patch_path)
        reg = self.registry['CONTENTS']
        previous = self.registry['CONTENTS']
        if reg is not None:
            for domain in path_list:
                if domain in reg:
                    previous = reg[domain]
                    reg = previous['CONTENTS']
                    if reg is None:
                        print('get_param_registry_container_for_path reg = None')
                else:
                    return None
        return previous

    def remove_path_from_registry(self, patch_path):
        patch_list = self.sanitize_path_components(patch_path)
        if not patch_list:
            return

        def remove_recursive(current_reg, path_idx):
            domain = patch_list[path_idx]
            if domain not in current_reg:
                return
            
            if path_idx == len(patch_list) - 1:
                current_reg.pop(domain)
            else:
                child_node = current_reg[domain]
                next_reg = child_node.get('CONTENTS')
                if next_reg is not None:
                    remove_recursive(next_reg, path_idx + 1)
                    # Prune the directory itself if it is now empty and not a legitimate leaf parameter
                    if not next_reg and 'TYPE' not in child_node:
                        current_reg.pop(domain)

        reg = self.registry.get('CONTENTS')
        if reg is not None:
            remove_recursive(reg, 0)

    def add_path_to_registry(self, patch_path):
        patch_path = self.sanitize_path_components(patch_path)
        reg = self.registry['CONTENTS']
        node = None
        if reg is not None:
            for domain in patch_path:
                if domain not in reg:
                    reg[domain] = {'CONTENTS':{}}
                node = reg[domain]
                reg = node['CONTENTS']
                if reg is None:
                    break
        if type(patch_path) == list:
            patch_path = '/' + '/'.join(patch_path)
        return node, patch_path

    def insert_param_dict_into_registry(self, param_dict):
        path_list = self.sanitize_path_components(param_dict['FULL_PATH'])
        
        reg, path = self.add_path_to_registry(path_list)
        if reg is not None:
            keys = list(param_dict.keys())
            for key in keys:
                reg[key] = param_dict[key]
        return reg, param_dict['FULL_PATH']

    def change_path(self, old_path, new_path):
        old_path = self.sanitize_path_components(old_path)
        new_path = self.sanitize_path_components(new_path)
        reg = self.get_param_registry_container_for_path(old_path)
        if reg is not None:
            self.remove_path_from_registry(old_path)
            reg['FULL_PATH'] = self.compose_path_string(new_path)
            self.insert_param_dict_into_registry(reg)
        else:
            print('change_path', old_path, 'not found')

    def set_host_info(self, path, target_port=None, source_port=None, transport='UDP', ip=None):
        reg = self.get_registry_container_for_path(path)
        if reg is not None:
            info = {}
            if source_port is not None and target_port is not None:
                info['DPG_TYPE'] = 'OSC_DEVICE'
                info['OSC_SOURCE_PORT'] = source_port
                info['OSC_TARGET_PORT'] = target_port
            elif source_port is not None:
                info['DPG_TYPE'] = 'DPG_SOURCE'
                info['OSC_SOURCE_PORT'] = source_port
            elif target_port is not None:
                info['DPG_TYPE'] = 'DPG_TARGET'
                info['OSC_TARGET_PORT'] = target_port

            info['OSC_TRANSPORT'] = transport
            if ip is not None:
                info['OSC_IP'] = ip
            info['NAME'] = path[-1]
            reg['HOST_INFO'] = info

    def set_flow(self, path_list, flow):
        path_list = self.sanitize_path_components(path_list)
        reg = self.get_param_registry_container_for_path(path_list)
        if reg is not None:
            reg['FLOW'] = flow

    def set_description(self, path_list, description):
        path_list = self.sanitize_path_components(path_list)
        reg = self.get_param_registry_container_for_path(path_list)
        if reg is not None:
            reg['DESCRIPTION'] = description

    def set_value_for_path(self, path, value):
        if path is None or path == '':
            return

        param_container = self.get_param_registry_container_for_path(path)
        if param_container is not None:
            # The OSCQuery spec for VALUE is an array of values.
            if not isinstance(value, list):
                value = any_to_list(value)
            param_container['VALUE'] = value

    def set_value(self, path_list, value):
        path_list = self.sanitize_path_components(path_list)
        reg = self.get_param_registry_container_for_path(path_list)
        if reg is not None:
            if type(value) == list:
                reg['VALUE'] = value
            else:
                reg['VALUE'] = any_to_list(value)

    def prepare_basic_param_dict(self, type, path_list, access=3):
        path_string = self.compose_path_string(path_list)
        description = path_list[-1] if path_list else ''
        param_dict = {
            'TYPE': type,
            'DESCRIPTION': description,
            'ACCESS': access,
            'FULL_PATH': path_string,
            'FLOW': 'BOTH'
        }
        return param_dict

    def add_generic_device_to_registry(self, path_list):
        sanitized_path_list = self.sanitize_path_components(path_list)
        generic_device_dict = self.prepare_basic_param_dict('b', sanitized_path_list, access=1)
        generic_device_dict['FLOW'] = 'BOTH'
        return self.insert_param_dict_into_registry(generic_device_dict)

    def add_source_to_registry(self, path_list):
        pass

    def add_target_to_registry(self, path_list):
        pass

    def add_generic_receiver_to_registry(self, path_list):
        sanitized_path_list = self.sanitize_path_components(path_list)
        generic_receiver_dict = self.prepare_basic_param_dict('b', sanitized_path_list, access=1)
        generic_receiver_dict['FLOW'] = 'IN'
        return self.insert_param_dict_into_registry(generic_receiver_dict)

    def add_generic_sender_to_registry(self, path_list):
        sanitized_path_list = self.sanitize_path_components(path_list)
        generic_sender_dict = self.prepare_basic_param_dict('b', sanitized_path_list, access=2)
        generic_sender_dict['FLOW'] = 'OUT'
        return self.insert_param_dict_into_registry(generic_sender_dict)

    def add_float_to_registry(self, path_list, value=0.0, min=0.0, max=1.0):
        sanitized_path_list = self.sanitize_path_components(path_list)
        float_param_dict = self.prepare_basic_param_dict('f', sanitized_path_list)
        if float_param_dict is None:
            return
        float_param_dict['RANGE'] = [{'MIN': min, 'MAX': max}]
        float_param_dict['VALUE'] = [value]
        return self.insert_param_dict_into_registry(float_param_dict)

    def add_int_to_registry(self, path_list, value=0, min=0, max=100):
        sanitized_path_list = self.sanitize_path_components(path_list)
        int_param_dict = self.prepare_basic_param_dict('i', sanitized_path_list)
        if int_param_dict is None:
            return
        int_param_dict['RANGE'] = [{'MIN': min, 'MAX': max}]
        int_param_dict['VALUE'] = [value]
        return self.insert_param_dict_into_registry(int_param_dict)

    def add_multi_float_to_registry(self, path_list, count=2, values=None, mins=None, maxs=None, dimensions=None):
        """Register a multi-float parameter (TYPE 'ff', 'fff', etc.)."""
        sanitized_path_list = self.sanitize_path_components(path_list)
        type_str = 'f' * count
        param_dict = self.prepare_basic_param_dict(type_str, sanitized_path_list)
        if param_dict is None:
            return
        if values is None:
            values = [0.0] * count
        if mins is None:
            mins = [0.0] * count
        if maxs is None:
            maxs = [1.0] * count
        param_dict['VALUE'] = list(values)
        param_dict['RANGE'] = [{'MIN': mins[i], 'MAX': maxs[i]} for i in range(count)]
        if dimensions is not None:
            param_dict['DIMENSIONS'] = list(dimensions)
        return self.insert_param_dict_into_registry(param_dict)

    def add_multi_int_to_registry(self, path_list, count=2, values=None, mins=None, maxs=None, dimensions=None):
        """Register a multi-int parameter (TYPE 'ii', 'iii', etc.)."""
        sanitized_path_list = self.sanitize_path_components(path_list)
        type_str = 'i' * count
        param_dict = self.prepare_basic_param_dict(type_str, sanitized_path_list)
        if param_dict is None:
            return
        if values is None:
            values = [0] * count
        if mins is None:
            mins = [0] * count
        if maxs is None:
            maxs = [100] * count
        param_dict['VALUE'] = list(values)
        param_dict['RANGE'] = [{'MIN': mins[i], 'MAX': maxs[i]} for i in range(count)]
        if dimensions is not None:
            param_dict['DIMENSIONS'] = list(dimensions)
        return self.insert_param_dict_into_registry(param_dict)

    def add_bool_to_registry(self, path_list, value=False):
        sanitized_path_list = self.sanitize_path_components(path_list)
        bool_param_dict = self.prepare_basic_param_dict('F', sanitized_path_list)
        if bool_param_dict is None:
            return
        bool_param_dict['VALUE'] = [value]
        return self.insert_param_dict_into_registry(bool_param_dict)

    def add_string_to_registry(self, path_list, value=''):
        sanitized_path_list = self.sanitize_path_components(path_list)
        string_param_dict = self.prepare_basic_param_dict('s', sanitized_path_list)
        if string_param_dict is None:
            return
        string_param_dict['VALUE'] = [value]
        return self.insert_param_dict_into_registry(string_param_dict)

    def add_string_menu_to_registry(self, path_list, value='', choices=None):
        sanitized_path_list = self.sanitize_path_components(path_list)
        string_menu_param_dict = self.prepare_basic_param_dict('s', sanitized_path_list)
        if string_menu_param_dict is None:
            return
        string_menu_param_dict['VALUE'] = [value]
        if choices is not None and len(choices) > 0:
            string_menu_param_dict['VALS'] = list(choices)
        return self.insert_param_dict_into_registry(string_menu_param_dict)

    def add_button_to_registry(self, path_list):
        sanitized_path_list = self.sanitize_path_components(path_list)
        button_param_dict = self.prepare_basic_param_dict('N', sanitized_path_list, access=0)
        if button_param_dict is None:
            return
        return self.insert_param_dict_into_registry(button_param_dict)

    def add_float_array_to_registry(self, path_list, array, min=0.0, max=1.0):
        sanitized_path_list = self.sanitize_path_components(path_list)
        array = any_to_list(array)
        count = len(array)
        array_param_dict = self.prepare_basic_param_dict('f' * count, sanitized_path_list)
        if array_param_dict is None:
            return
        array_param_dict['VALUE'] = array

        if type(min) in [float, int]:
            array_param_dict['RANGE'] = []
            range_dict = {'MIN': min, 'MAX': max}
            for i in range(count):
                array_param_dict['RANGE'].append(range_dict)
        elif type(min) in [list, np.ndarray, torch.Tensor]:
            min = any_to_list(min)
            max = any_to_list(max)
            if len(min) == count and len(max) == count:
                for i in range(count):
                    array_param_dict['RANGE'].append({'MIN': float(min[i]), 'MAX': float(max[i])})
        return self.insert_param_dict_into_registry(array_param_dict)

    def add_int_array_to_registry(self, path_list, array, min=0.0, max=1.0):
        sanitized_path_list = self.sanitize_path_components(path_list)
        array = any_to_list(array)
        count = len(array)
        array_param_dict = self.prepare_basic_param_dict('i' * count, sanitized_path_list)
        if array_param_dict is None:
            return
        array_param_dict['VALUE'] = array

        if type(min) in [float, int]:
            array_param_dict['RANGE'] = []
            range_dict = {'MIN': int(min), 'MAX': int(max)}
            for i in range(count):
                array_param_dict['RANGE'].append(range_dict)
        elif type(min) in [list, np.ndarray, torch.Tensor]:
            min = any_to_list(min)
            max = any_to_list(max)
            if len(min) == count and len(max) == count:
                for i in range(count):
                    array_param_dict['RANGE'].append({'MIN': int(min[i]), 'MAX': int(max[i])})
        return self.insert_param_dict_into_registry(array_param_dict)

    def get_container_for_path(self, path, create_if_missing=False):
        """
        Helper function to get a container dictionary for a given path.
        Accepts either a list of components or a path string.
        Returns the parent container and the final key.
        """
        path_list = []
        if isinstance(path, str):
            print('get_container_for_path', path.split('/'))
            path_list = self.sanitize_path_components(path.split('/'))
        elif isinstance(path, list):
            print('get_container_for_path (list)', path)
            path_list = self.sanitize_path_components(path)

        if not path_list:
            return None, None

        reg = self.registry['CONTENTS']
        for domain in path_list[:-1]:
            if domain not in reg:
                if create_if_missing:
                    reg[domain] = {'CONTENTS': {}}
                else:
                    return None, None
            reg = reg[domain]['CONTENTS']

        return reg, path_list[-1]

    def rename_path(self, old_path_prefix: list, new_path_prefix: list):
        """
        Moves an entire branch of the registry from an old path to a new path
        and recursively updates the FULL_PATH attribute of all children.
        This version operates "in-place" to ensure references are maintained.
        """
        old_path_prefix_clean = self.sanitize_path_components(old_path_prefix)
        new_path_prefix_clean = self.sanitize_path_components(new_path_prefix)

        if not old_path_prefix_clean or not new_path_prefix_clean or old_path_prefix_clean == new_path_prefix_clean:
            return

        # 1. Find the parent container and the key of the branch to move.
        old_parent_container, old_key = self.get_container_for_path(old_path_prefix)
        if old_parent_container is None or old_key not in old_parent_container:
            print(f"Registry rename failed: could not find old path {'/'.join(old_path_prefix)}")
            return

        # 2. Find the new parent container and key.
        new_parent_container, new_key = self.get_container_for_path(new_path_prefix, create_if_missing=True)
        if new_parent_container is None:
            print(f"Registry rename failed: could not create new path {'/'.join(new_path_prefix)}")
            return

        # This check is crucial if old and new parent are the same
        if old_parent_container is new_parent_container and new_key in new_parent_container:
            print(f"Registry rename failed: destination key '{new_key}' already exists in the same container.")
            return

        # Get a direct reference to the dictionary that will be moved.
        node_to_move = old_parent_container[old_key]
        new_parent_container[new_key] = node_to_move
        del old_parent_container[old_key]

        # If the old parent container is now empty, we should clean it up.
        # if 'CONTENTS' in old_parent_container and not old_parent_container['CONTENTS']:
        #     # This is a bit tricky, would need to traverse back up. Let's omit for now for simplicity
        #     # and focus on the main bug. The "empty stub" bug is a separate cleanup issue.
        #     pass
        #
        # # 4. Recursively update FULL_PATH in all descendants using the reference.
        # # This will now modify the dictionaries *in their new location* within self.registry.
        # # We need to create the full path strings for the recursive update.
        # old_full_prefix_str = '/' + '/'.join(old_path_prefix)
        # new_full_prefix_str = '/' + '/'.join(new_path_prefix)
        #
        # # Update the moved node itself
        # if 'FULL_PATH' in node_to_move:
        #     # (same logic as in the recursion)
        #     current_components = self.sanitize_path_components(node_to_move['FULL_PATH'])
        #     if current_components[:len(old_path_prefix_clean)] == old_path_prefix_clean:
        #         remainder = current_components[len(old_path_prefix_clean):]
        #         node_to_move['FULL_PATH'] = self.compose_path_string(new_path_prefix_clean + remainder)

        # And recurse into its contents
        self._recursive_path_update(node_to_move.get('CONTENTS', {}), old_path_prefix_clean, new_path_prefix_clean)

    def _recursive_path_update(self, container_dict, old_prefix_list, new_prefix_list):
        """
        Recursively updates FULL_PATH using component lists, not fragile strings.
        """

        if not isinstance(container_dict, dict):
            return

        if 'FULL_PATH' in container_dict:
            current_path_components = self.sanitize_path_components(container_dict['FULL_PATH'])
            if current_path_components[:len(old_prefix_list)] == old_prefix_list:
                remainder = current_path_components[len(old_prefix_list):]
                # Reconstruct using the official composer
                container_dict['FULL_PATH'] = self.compose_path_string(new_prefix_list + remainder)

            if 'CONTENTS' in container_dict:
                # Pass the component lists down the recursion
                self._recursive_path_update(container_dict['CONTENTS'], old_prefix_list, new_prefix_list)

    @staticmethod
    def sanitize_path_components(path_input) -> list[str]:
        """
        Takes ANY path-like input (string, list) and returns a clean list of
        string components. GUARANTEES no slashes, no spaces, no empty strings.
        This is the single source of truth for cleaning path parts.
        """
        components_to_process = []
        if isinstance(path_input, str):
            clean_input = path_input.replace(' ', '_')
            components_to_process = clean_input.split('/')
        elif isinstance(path_input, (list, tuple)):
            for item in path_input:
                if item is None: continue
                clean_item_str = str(item).strip().replace(' ', '_')
                components_to_process.extend(clean_item_str.split('/'))
        elif path_input is not None:
            components_to_process = str(path_input).replace(' ', '_').split('/')

        # Filter out any empty strings that result from leading/trailing/double slashes
        sanitized = [comp for comp in components_to_process if comp]
        return sanitized



    # {
    #     'DESCRIPTION': 'DPG_OSC_MANAGER',
    #     'CONTENTS': {
    #         '<PATCH_TAB_NAME>': {
    #             'CONTENTS': {
    #                 '<PARAM_NAME>': {
    #                     'TYPE': <type> # f i s F?
    #                     'DESCRIPTION': '<PARAM_NAME>',
    #                     'FULL_PATH': '<PATCH_TAB_NAME>/<PARAM_NAME>',
    #                     'VALUE': [1.0],
    #                     'RANGE': [
    #                         {
    #                             'MAX': 1.0,
    #                             'MIN': 0.0,
    #                         }
    #                     ],
    #                     'ACCESS': 3
    # '
    #
    #                 },
    #                 '<PARAM_NAME>': {
    #             }
    #
    #         }
    #     }
    #
    # }

class OSCQueryJSONNode(OSCBase, Node):
    @staticmethod
    def factory(name, data, args=None):
        node = OSCQueryJSONNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)
        self.add_input('print osc query json', widget_type='button', triggers_execution=True)

    def execute(self):
        if self.osc_manager is not None:
            if self.osc_manager.registry is not None:
                pretty_json = json.dumps(self.osc_manager.registry.registry, indent=4, sort_keys=True)
                print(pretty_json)


class OSCManagerNode(OSCBase, Node):
    instances = []

    @staticmethod
    def factory(name, data, args=None):
        node = OSCManagerNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)
        self.source_or_target = self.add_property('type of port', widget_type='combo', callback=self.source_target_changed)
        self.source_or_target.widget.combo_items = ['source', 'target', '']

        self.current_port = None
        self.port_list = self.add_input('sources', widget_type='combo', callback=self.port_changed)
        self.name = self.add_input('name', widget_type='text_input', callback=self.name_changed)
        self.ip = self.add_input('ip address', widget_type='text_input', callback=self.ip_changed)
        self.port = self.add_input('port', widget_type='drag_int', callback=self.port_number_changed)
        self.instances.append(self)

    def custom_create(self, from_file):
        self.source_or_target.set('')

    def custom_cleanup(self):
        if self in self.instances:
            self.instances.remove(self)

    def update_sources(self):
        if self.source_or_target() == 'source':
            value = self.port_list()
            source_ports = list(self.osc_manager.sources.keys())
            self.port_list.widget.combo_items = source_ports
            dpg.configure_item(self.port_list.widget.uuid, items=source_ports)
            if value not in source_ports:
                self.source_target_changed()

    def update_targets(self):
        if self.source_or_target() == 'target':
            value = self.port_list()
            target_ports = list(self.osc_manager.targets.keys())
            self.port_list.widget.combo_items = target_ports
            dpg.configure_item(self.port_list.widget.uuid, items=target_ports)
            if value not in target_ports:
                self.source_target_changed()

    def source_target_changed(self):
        value = self.source_or_target()
        if value == 'source':
            source_ports = list(self.osc_manager.sources.keys())
            self.port_list.widget.combo_items = source_ports
            dpg.configure_item(self.port_list.widget.uuid, items=source_ports)
            self.port_list.set_label('source')

            if len(source_ports) > 0:
                name = source_ports[0]
                self.current_port = self.osc_manager.sources[name]
                self.port_list.set(name)
                self.name.set(name)
                self.ip.set('')
                self.port.set(self.current_port.source_port)
            else:
                self.port_list.set('')
                self.name.set('')

        elif value == 'target':
            target_ports = list(self.osc_manager.targets.keys())
            self.port_list.widget.combo_items = target_ports
            dpg.configure_item(self.port_list.widget.uuid, items=target_ports)

            self.port_list.set_label('target')

            if len(target_ports) > 0:
                name = target_ports[0]
                self.current_port = self.osc_manager.targets[name]
                self.port_list.set(name)
                self.name.set(name)
                self.ip.set(self.current_port.ip)
                self.port.set(self.current_port.target_port)
            else:
                self.port_list.set('')
                self.name.set('')

    def port_changed(self):
        port_name = self.port_list()
        if self.source_or_target() == 'source':
            self.current_port = self.osc_manager.sources[port_name]
            self.name.set(port_name)
            self.ip.set('')
            self.port.set(self.current_port.source_port)
        else:
            self.current_port = self.osc_manager.targets[port_name]
            self.name.set(port_name)
            self.ip.set(self.current_port.ip)
            self.port.set(self.current_port.target_port)

    def name_changed(self):
        if self.current_port is not None:
            if self.source_or_target() == 'source':
                old_name = self.current_port.source_name_property()
                self.current_port.source_name_property.set(self.name())
                self.current_port.source_changed()
                self.osc_manager.update_receive_names(old_name, self.name())
                self.source_target_changed()
            else:
                old_name = self.current_port.target_name_property()
                self.current_port.target_name_property.set(self.name())
                self.current_port.target_changed()
                self.osc_manager.update_send_names(old_name, self.name())
                self.source_target_changed()

    def port_number_changed(self):
        if self.current_port is not None:
            if self.source_or_target() == 'source':
                self.current_port.source_port_property.set(self.port())
                self.current_port.source_changed()
            else:
                self.current_port.target_port_property.set(self.port())
                self.current_port.target_changed()

    def ip_changed(self):
        if self.current_port is not None:
            if self.source_or_target() == 'target':
                self.current_port.ip_property.set(self.ip())
                self.current_port.target_changed()


class OSCRegistrableMixin:
    """
    A mixin class that provides OSC registry functionality.
    It assumes it is being mixed into a class that inherits from dpg_system.node.Node.
    """

    def _registerable_init(self):
        """
        Initializer for the mixin's attributes. Call this from the main class's __init__.
        """
        self.path = None
        # self.add_option is expected to exist on the instance (from the Node class)
        self.path_option = self.add_option('path', widget_type='text_input', width=150, callback=self.set_path)
        # the OSC path is where this node is registered, not a preset value
        self.preset_exclude = tuple(self.preset_exclude) + ('path',)

    def _registerable_custom_create(self):
        """Life-cycle hook to be called from the main class's custom_create."""
        self.register()

    def _registerable_cleanup(self):
        """Life-cycle hook to be called from the main class's cleanup."""
        self.unregister()

    def set_path(self):
        pass

    def _get_registry(self):
        """Return the correct registry for this node based on patcher hierarchy.

        Returns (registry, is_service_scoped) tuple. When is_service_scoped is True,
        callers should strip the patcher path prefix from path components since the
        service registry is already scoped by patcher name.
        """
        editor = getattr(self, 'my_editor', None)
        if editor is None and hasattr(self, 'app') and self.app is not None:
            editor = self.app.get_current_editor()

        if self.osc_manager and editor is not None:
            registry = self.osc_manager.get_registry_for_editor(editor)
            is_global = registry is self.osc_manager.registry
            return registry, not is_global
        if self.osc_manager:
            return self.osc_manager.registry, False
        return None, False



    def register(self):
        """
        Registers the node with the OSCQueryRegistry by calling the abstract
        _create_registry_entry method.
        Only called for local widgets via _setup_local().
        """
        if self.osc_manager is None:
            return

        registry, is_service_scoped = self._get_registry()
        if registry is None:
            return

        raw_path_components = self._get_registry_path_components()

        # Strip patcher path prefix and service name for service-scoped registries
        # (the service is already scoped by patcher name)
        if is_service_scoped and raw_path_components:
            # First component is get_patcher_path() — always remove it
            raw_path_components = raw_path_components[1:]
            # Second component is typically self.name (target/service name).
            # If it matches the service name, strip it too — it's redundant.
            if raw_path_components:
                svc_name = None
                if hasattr(self, 'my_editor') and self.my_editor:
                    svc_name = self.osc_manager.get_service_name_for_editor(self.my_editor)
                if svc_name and raw_path_components[0] == svc_name:
                    raw_path_components = raw_path_components[1:]

        # Use the composer to get the final, clean path string
        final_path_string = registry.compose_path_string(raw_path_components)

        # If another widget already owns this path (e.g., original slider),
        # adopt it without overwriting. This protects the original during the
        # transient 'local' phase when a proxy is first created.
        existing = registry.get_param_registry_container_for_path(raw_path_components)
        if existing is not None and 'TYPE' in existing:
            self.path = final_path_string
            self.path_option.set(self.path)
            self._is_path_owner = False
            return

        _, registered_path_string = self._create_registry_entry(raw_path_components)

        if registered_path_string:
            self.path = final_path_string
            self._is_path_owner = True
            self.path_option.set(self.path)
        else:
            self.path = ''
            self._is_path_owner = False
            self.path_option.set('Registration Failed')

    def unregister(self):
        """Unregisters the node by removing its path from the registry."""
        if self.osc_manager and self.path:
            # Only remove the registry entry if this widget created it
            if getattr(self, '_is_path_owner', True):
                registry, is_service_scoped = self._get_registry()
                if registry:
                    path_components = self._get_registry_path_components()
                    if is_service_scoped and path_components:
                        path_components = path_components[1:]
                        if path_components:
                            svc_name = None
                            if hasattr(self, 'my_editor') and self.my_editor:
                                svc_name = self.osc_manager.get_service_name_for_editor(self.my_editor)
                            if svc_name and path_components[0] == svc_name:
                                path_components = path_components[1:]

                    registry.remove_path_from_registry(path_components)
            self.path = None
            self._is_path_owner = False
            self.path_option.set('Unregistered')

    def _update_registration(self, old_path_components: list = None):
        """
        For name/address changes on LOCAL widgets. Unregisters the old path
        and registers with the new one.
        Not used for mode transitions — _apply_mode handles those.
        """
        # --- Unregister Step ---
        if self.osc_manager:
            registry, is_service_scoped = self._get_registry()
            if registry:
                path_stuff = old_path_components if old_path_components is not None else self._get_registry_path_components()

                if is_service_scoped and path_stuff:
                    path_stuff = path_stuff[1:]
                    if path_stuff:
                        svc_name = None
                        if hasattr(self, 'my_editor') and self.my_editor:
                            svc_name = self.osc_manager.get_service_name_for_editor(self.my_editor)
                        if svc_name and path_stuff[0] == svc_name:
                            path_stuff = path_stuff[1:]

                components_to_unregister = registry.sanitize_path_components(path_stuff)
                if components_to_unregister:
                    registry.remove_path_from_registry(components_to_unregister)

        # We nullify the path to ensure the register step creates a new one.
        self.path = None

        # --- Register Step ---
        self.register()  # This will use the NEW state of the node.

    # --- Abstract methods for subclasses to implement ---

    # ok
    def _get_registry_path_components(self) -> list:
        """Subclasses must implement this to define their OSC path."""
        raise NotImplementedError("Subclasses must implement _get_registry_path_components")

    # ok
    def _create_registry_entry(self, path_components: list) -> str:
        """Subclasses must implement this to define their registry entry type."""
        raise NotImplementedError("Subclasses must implement _create_registry_entry")


class OSCTarget(OSCBase):
    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)
        self.ip = '127.0.0.1'

        patcher = Node.app.get_current_editor()
        name = patcher.patch_name
        name = name.replace(' ', '_')
        self.name = name
        self.node = None
        self.target_path = None

        got_port = False
        self.target_port = 2500

        if args is not None:
            for i in range(len(args)):
                arg, t = decode_arg(args, i)
                if t == int:
                    self.target_port = arg
                    got_port = True
                elif t == str:
                    is_name = False
                    for c in arg:
                        if c not in ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '.']:
                            self.name = arg
                            is_name = True
                            break
                    if not is_name:
                        self.ip = arg

        if not got_port:
            print('no port')
            self.target_port = select_root_dest_port_address(self.ip)

        self.osc_format = 0
        self.connected = False
        self.client = None
        self.send_nodes = {}

    def register(self):
        if self.osc_manager is None:
            return

        if self.node is not None:
            patcher_path = self.node.get_patcher_path()
            _, self.target_path = self.osc_manager.registry.add_path_to_registry([patcher_path, self.name])
            self.osc_manager.registry.set_host_info(path=[patcher_path, self.name], target_port=self.target_port, ip=self.ip)
            self.node.path_option.set(self.target_path)

    def unregister(self):
        if self.node is not None:
            patcher_path = self.node.get_patcher_path()
            self.osc_manager.registry.remove_path_from_registry([patcher_path, self.name])

    def get_registry_container(self):
        if self.node is not None:
            patcher_path = self.node.get_patcher_path()
            return self.osc_manager.registry.get_param_registry_container_for_path([patcher_path, self.name])
        return None

    def custom_create(self, from_file):
        self.create_client()

    def create_client(self):
        try:
            self.client = SimpleUDPClient(self.ip, self.target_port)
            self.osc_manager.register_target(self)
        except Exception as e:
            self.client = None
            traceback.print_exception(e)

    def destroy_client(self):
        self.osc_manager.remove_target(self)
        self.client = None

    # this is really just to allow us who might call us so that we can tell them we are gone.
    def register_send_node(self, send_node):
        self.send_nodes[send_node.address] = send_node
        send_node.set_target(self)

    def unregister_send_node(self, send_node):
        if send_node.address in self.send_nodes:
            self.send_nodes.pop(send_node.address)

    def disconnect_from_send_nodes(self):
        poppers = []
        for send_address in self.send_nodes:
            send_node = self.send_nodes[send_address]
            if send_node is not None:
                send_node.target_going_away(self)
                poppers.append(send_address)
        for pop_address in poppers:
            self.send_nodes.pop(pop_address)

    def target_changed(self):
        if hasattr(self, 'target_name_property'):
            name = self.target_name_property()
            if name != self.name:
                self.update_target_name_state(name)

            if hasattr(self, 'target_port_property') and hasattr(self, 'target_ip_property'):
                port = any_to_int(self.target_port_property())
                ip = self.target_ip_property()
                if port != self.target_port or ip != self.ip:
                    self.destroy_client()
                    self.target_port = port
                    self.ip = ip
                    self.create_client()

    def update_target_name_state(self, new_target_name: str):
        print('OSCTarget update_target_name_state')
        """Called by OSCManager when the source this node is listening to has been renamed."""
        self.osc_manager.rename_target(self, new_target_name)
        if isinstance(self, Node):
            self.unparsed_args = [str(self.name), str(self.ip), str(self.target_port)]
            print('target', self.unparsed_args)


    def send_message(self, address, args_=None):
        if self.client is not None:
            if args_ is not None:
                t = type(args_)
                if t not in [str]:
                    args_ = any_to_list(args_)
            try:
                self.client.send_message(address, args_)
            except Exception as e:
                pass

    def cleanup(self):
        self.destroy_client()

    def set_path(self):
        if hasattr(self, 'path_option'):
            path = self.path_option()
            self.adjust_path(path)

    def adjust_path(self, path):
        path_list = self.osc_manager.registry.sanitize_path_components(path)
        final_path_string = self.osc_manager.registry.compose_path_string(path_list)
        if hasattr(self, 'path_option'):
            self.path_option.set(final_path_string)
        self.target_path = path


class OSCTargetNode(OSCTarget, OSCRegistrableMixin, Node):
    @staticmethod
    def factory(name, data, args=None):
        node = OSCTargetNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        OSCTarget.__init__(self, label, data, args)
        Node.__init__(self, label, data, args)

        self.input = self.add_input('osc to send', triggers_execution=True)

        self.target_name_property = self.add_property('name', widget_type='text_input', default_value=self.name, callback=self.target_changed)
        self.target_ip_property = self.add_property('ip', widget_type='text_input', default_value=str(self.ip), callback=self.target_changed)
        self.target_port_property = self.add_property('port', widget_type='text_input', default_value=str(self.target_port), callback=self.target_changed)
        self.node = self
        self._registerable_init()

    def custom_create(self, from_file):
        OSCTarget.custom_create(self, from_file)
        self._registerable_custom_create()

    def _get_registry_path_components(self):
        return [self.get_patcher_path(), self.name]

    def cleanup(self):
        OSCTarget.cleanup(self)
        self._registerable_cleanup()

    def execute(self):
        content = []
        message = ''
        if self.input.fresh_input:
            data = list(self.input())
            hybrid_list, homogenous, types = list_to_hybrid_list(data)
            if hybrid_list is not None:
                if len(hybrid_list) > 0:
                    message = hybrid_list[0]
                if len(hybrid_list) > 1:
                    content = hybrid_list[1:]
                if type(message) == list and len(message) == 1:
                    message = message[0]
                self.send_message(message, content)


def get_root_ip_address():
    if 'default_ip_base' in Node.app.config:
        default_ip_base = Node.app.config['default_ip_base']
        ip_comp = default_ip_base.split('.')
        for interface in netifaces.interfaces():
            for link in netifaces.ifaddresses(interface).get(netifaces.AF_INET, ()):
                address = link['addr']
                address_comp = address.split('.')
                if address_comp[0] == ip_comp[0] and address_comp[1] == ip_comp[1] and address_comp[2] == ip_comp[2]:
                    return address

    return None

def select_root_port_address():
    ip_address = get_root_ip_address()
    if ip_address is not None:
        ip_comp = ip_address.split('.')
        if len(ip_comp) == 4:
            port_base = int(ip_comp[3])
            port_base *= 100
            proposed_port = find_free_udp_port(port_base, port_base + 99)
            if proposed_port is not None:
                return proposed_port
    else:
        for interface in netifaces.interfaces():
            for link in netifaces.ifaddresses(interface).get(netifaces.AF_INET, ()):
                address = link['addr']
                if address != '127.0.0.1':
                    ip_comp = address.split('.')
                    if len(ip_comp) == 4:
                        port_base = int(ip_comp[3])
                        port_base *= 100
                        proposed_port = find_free_udp_port(port_base, port_base + 99)
                        if proposed_port is not None:
                            return proposed_port
    return 2500

def select_root_dest_port_address(ip_address):
    if ip_address is not None:
        if ip_address == '127.0.0.1':
            return select_root_port_address()
        ip_comp = ip_address.split('.')
        if len(ip_comp) == 4:
            port_base = int(ip_comp[3])
            port_base *= 100
            if port_base < 1000:
                port_base += 1000
            proposed_port = find_free_udp_port(port_base, port_base + 99)
            if proposed_port is not None:
                return proposed_port
    return 2500

def find_free_udp_port(start_port=1024, end_port=65535):
    """
    Find the first available UDP port in the given range.

    Args:
        start_port (int): The port number to start searching from (default: 1024)
        end_port (int): The port number to end searching at (default: 65535)

    Returns:
        int: First available port number, or None if no ports are available
    """
    for port in range(start_port, end_port + 1):
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.bind(('', port))
            sock.close()
            return port
        except OSError:
            continue
    return None


class OSCSource(OSCBase):
    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)

        self.server = None
        self.server_thread = None
        self.dispatcher = None
        self.node = None
        self.receive_nodes = {}
        self.source_path = None
        self.source_name_property = None
        self.source_port_property = None

        self.name = ''
        self.source_port = select_root_port_address()

        if args is not None:
            for i in range(len(args)):
                arg, t = decode_arg(args, i)
                if t == int:
                    self.source_port = arg
                elif t == str:
                    is_name = False
                    for c in arg:
                        if c not in ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '.']:
                            self.name = arg
                            is_name = True
                            break
                    if not is_name:
                        pass

        if self.name == '':
            patcher = Node.app.get_current_editor()
            name = patcher.patch_name
            name = name.replace(' ', '_')
            self.name = name

        self.osc_manager.register_source(self)
        self.lock = threading.Lock()

        self.handle_in_loop = False

    def register(self):
        if self.node is not None:
            patcher_path = self.node.get_patcher_path()
            _, self.source_path = self.osc_manager.registry.add_path_to_registry([patcher_path, self.name])
            self.osc_manager.registry.set_host_info([patcher_path, self.name], source_port=self.source_port)
            self.node.path_option.set(self.source_path)

    def unregister(self):
        if self.node is not None:
            patcher_path = self.node.get_patcher_path()
            self.osc_manager.registry.remove_path_from_registry([patcher_path, self.name])

    def get_registry_container(self):
        if self.node is not None:
            patcher_path = self.node.get_patcher_path()
            return self.osc_manager.registry.get_param_registry_container_for_path([patcher_path, self.name])
        return None

    def osc_handler(self, address, *args):
        # if self.lock.acquire(blocking=True):
        if type(args) == tuple:
            args = list(args)
        if self.handle_in_loop:
            self.osc_manager.receive_pending_message(self, address, args)
            return
        if self.lock.acquire(blocking=True):
            if address in self.receive_nodes:
                for rn in self.receive_nodes[address]:
                    rn.receive(args)
                self.lock.release()
                return
            self.relay_osc(address, args)
            self.lock.release()

    def create_dispatcher(self):
        self.dispatcher = Dispatcher()
        self.dispatcher.set_default_handler(self.osc_handler)

    def stop_serving(self):
        for address in self.receive_nodes:
            for receive_node in self.receive_nodes[address]:
                receive_node.source_going_away(self)
        if self.dispatcher:
            self.dispatcher = None

    def custom_create(self, from_file):
        pass

    def output_message_directly(self, address, args):
        if hasattr(self, 'output'):
            out_list = [address]
            if args is not None and len(args) > 0:
                out_list.append(list(args))
            self.output.send(out_list)

    def relay_osc(self, address, args):
        if address in self.receive_nodes:
            nodes = self.receive_nodes[address]
            for rn in nodes:
                rn.receive(args, address)
            return
        if '/' in address:
            sub_addresses = address.split('/')
            length = len(sub_addresses)
            for i in range(1, length):
                temp = '/'.join(sub_addresses[:-i])
                if temp in self.receive_nodes:
                    sub = ['/' + '/'.join(sub_addresses[-i:])] + list(args)
                    for rn in self.receive_nodes[temp]:
                        rn.receive(sub)
                    return
        self.output_message_directly(address, args)

    # def output_message_directly(self, address, args):
    #     pass
    #
    def register_receive_node(self, receive_node):
        addresses = receive_node.get_addresses()
        if type(addresses) == str:
            addresses = [addresses]
        if type(addresses) == list:
            for address in addresses:
                if address not in self.receive_nodes:
                    self.receive_nodes[address] = []
                if receive_node not in self.receive_nodes[address]:
                    self.receive_nodes[address].append(receive_node)
        receive_node.set_source(self)

    def unregister_receive_node(self, receive_node):
        addresses = receive_node.get_addresses()
        if type(addresses) == str:
            addresses = [addresses]
        if type(addresses) == list:
            for address in addresses:
                if address in self.receive_nodes:
                    if receive_node in self.receive_nodes[address]:
                        self.receive_nodes[address].remove(receive_node)
                    if not self.receive_nodes[address]:
                        del self.receive_nodes[address]

    def disconnect_from_receive_nodes(self):
        for address, node_list in list(self.receive_nodes.items()):
            for receive_node in node_list:
                if receive_node is not None:
                    receive_node.source_going_away(self)
        self.receive_nodes.clear()

    def handle_name_change(self, name, force=False):
        if name != self.name:
            self.osc_manager.rename_source(self, name)

    def set_path(self):
        if hasattr(self, 'path_option'):
            path = self.path_option()
            self.adjust_path(path)

    def adjust_path(self, path):
            path_list = self.osc_manager.registry.sanitize_path_components(path)
            final_path_string = self.osc_manager.registry.compose_path_string(path_list)
            if hasattr(self, 'path_option'):
                self.path_option.set(final_path_string)
            self.source_path = path

    def update_source_name_state(self, new_source_name: str):
        """Called by OSCManager when the source this node is listening to has been renamed."""
        self.osc_manager.rename_source(self, new_source_name)
        if isinstance(self, Node):
            self.unparsed_args = [str(self.name), str(self.source_port)]
            print('source', self.unparsed_args)

    def update_output_label(self):
        pass

    def cleanup(self):
        self.osc_manager.remove_source(self)
        global server_to_stop
        server_to_stop = self
        stop_thread = threading.Thread(target=stop_server)
        stop_thread.start()
        i = 0
        while self.server is not None:
            i += 1

    def source_changed(self):
        name = None
        if hasattr(self, 'source_name_property'):
            name = any_to_string(self.source_name_property())
        if name is not None:
            if name != self.name:
                print('source_changed')
                self.update_source_name_state(name)
            if hasattr(self, 'source_port_property'):
                port = any_to_int(self.source_port_property())
                if port != self.source_port:
                    self.destroy_server()
                    self.source_port = port
                    self.start_serving()


class OSCThreadingSource(OSCSource):
    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)

    def start_serving(self):
        try:
            self.create_dispatcher()
            self.server = osc_server.ThreadingOSCUDPServer(('0.0.0.0', self.source_port), self.dispatcher)
            self.server_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
            self.server_thread.start()

        except Exception as e:
            if self.dispatcher:
                self.dispatcher = None
            if self.server:
                self.server.shutdown()
            if self.server_thread:
                self.server_thread.join()
                self.server_thread = None
            self.server = None

    def destroy_server(self):
        self.stop_serving()

        if self.server is not None:
            self.server.shutdown()
        if self.server_thread is not None:
            self.server_thread.join()
        self.server = None


server_to_stop = None


def stop_server():
    global server_to_stop
    if server_to_stop is not None:
        server_to_stop.destroy_server()
    else:
        print('no server to stop')


def start_async():
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    return loop


def submit_async(awaitable, looper):
    return asyncio.run_coroutine_threadsafe(awaitable, looper)


def stop_async(looper):
    looper.call_soon_threadsafe(looper.stop)


class OSCAsyncIOSource(OSCSource):
    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)
        self.transport = None
        self.protocol = None
        self.pending_dead_loop = []
        self.handle_in_loop = True
        self.async_loop = None

        self.start_serving()

    def start_serving(self):
        try:
            self.create_dispatcher()
            self.async_loop = start_async()
            submit_async(self.server_coroutine(), self.async_loop)

        except Exception as e:
            print('start_serving', e)
            if self.dispatcher:
                self.dispatcher = None

    def destroy_server(self):
        self.stop_serving()
        if self.transport is not None:
            self.transport.close()
        if self.async_loop:
            self.pending_dead_loop.append(self.async_loop)
            stop_async(self.async_loop)
            self.async_loop = None
        self.server = None

    async def server_coroutine(self):
        self.server = osc_server.AsyncIOOSCUDPServer(('0.0.0.0', self.source_port), self.dispatcher,
                                                     asyncio.get_event_loop())
        self.transport, self.protocol = await self.server.create_serve_endpoint()
        try:
            while True:
                await asyncio.sleep(1)
        except asyncio.CancelledError:
            for i in range(len(self.pending_dead_loop)):
                self.pending_dead_loop[i] = None
            self.pending_dead_loop = []


class OSCSourceNode(OSCThreadingSource, OSCRegistrableMixin, Node):
    @staticmethod
    def factory(name, data, args=None):
        node = OSCSourceNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        OSCThreadingSource.__init__(self, label, data, args)
        Node.__init__(self, label, data, args)

        self.source_name_property = self.add_property('name', widget_type='text_input', default_value=self.name, callback=self.source_changed)
        self.source_port_property = self.add_property('port', widget_type='text_input', default_value=str(self.source_port), callback=self.source_changed)
        self.use_queue = self.add_option('use_queue', widget_type='checkbox', default_value=False, callback=self.use_queue_changed)
        self.output = self.add_output('osc received')
        self.start_serving()
        self.node = self
        self._registerable_init()

    def custom_create(self, from_file):
        OSCSource.custom_create(self, from_file)
        self._registerable_custom_create()

    def use_queue_changed(self):
        # Hand incoming messages to the main loop instead of the network
        # thread (same mechanism as 'handle in main loop' on osc_source_async).
        self.handle_in_loop = bool(self.use_queue())

    def _get_registry_path_components(self):
        return [self.get_patcher_path(), self.name]

    def cleanup(self):
        OSCSource.cleanup(self)
        self._registerable_cleanup()


def pipo_host(sensor):
    """'motion1' -> 'pipo-motion1.local'; 'pipo-motion1' -> 'pipo-motion1.local';
    anything with a dot (an IP, a full .local name) is used as given."""
    sensor = (sensor or '').strip()
    if sensor.startswith('http://'):
        sensor = sensor[7:]
    sensor = sensor.rstrip('/')
    if sensor == '' or '.' in sensor:
        return sensor
    if not sensor.startswith('pipo-'):
        sensor = 'pipo-' + sensor
    return sensor + '.local'


def local_ip_toward(address):
    """This machine's address on the interface that reaches 'address'
    (a UDP connect sends nothing; it only picks the route)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((address, 80))
        return s.getsockname()[0]
    finally:
        s.close()


def pipo_sensor_kind(address):
    """'motion', 'range' or '' from the sensor's own config (its inputs)."""
    import requests
    base = f'http://{address}'
    name = requests.get(base + '/config-active', timeout=2).text.strip().strip('"')
    inputs = requests.get(base + '/configs', params={'name': name}, timeout=3).json().get('inputs', {})
    if 'yaw' in inputs:
        return 'motion'
    if 'dist' in inputs:
        return 'range'
    return ''


class PipoScanner:
    """One network scan shared by every pipo node: a patch with four nodes
    asks four times at load, the network is searched once. A result younger
    than max_age is handed out again without searching.

    Sensors advertise their config page as pipo-<name>._http._tcp; the
    advertisement carries no type, so each one is asked for its config."""

    lock = threading.Lock()
    results = None          # [(name, kind, ip), ...]
    results_time = 0.0
    max_age = 10.0

    @classmethod
    def scan(cls, force=False):
        with cls.lock:      # a second caller waits for the scan in flight
            if (not force and cls.results is not None
                    and time.time() - cls.results_time < cls.max_age):
                return cls.results
            cls.results = cls.search()
            cls.results_time = time.time()
            return cls.results

    @staticmethod
    def search(duration=2.5):
        from zeroconf import Zeroconf, ServiceBrowser
        from concurrent.futures import ThreadPoolExecutor
        found = {}

        class Listener:
            def add_service(self, zc, service_type, name):
                instance = name.split('.')[0]
                if not instance.startswith('pipo-'):
                    return
                info = zc.get_service_info(service_type, name, 2000)
                if info is None:
                    return
                addresses = info.parsed_addresses()
                if addresses:
                    found[instance[5:]] = addresses[0]

            def update_service(self, *args):
                pass

            def remove_service(self, *args):
                pass

        zc = Zeroconf()
        try:
            ServiceBrowser(zc, '_http._tcp.local.', Listener())
            time.sleep(duration)
        finally:
            zc.close()

        def probe(item):
            name, ip = item
            try:
                return (name, pipo_sensor_kind(ip), ip)
            except Exception:
                return (name, '', ip)

        with ThreadPoolExecutor(max_workers=8) as pool:
            sensors = list(pool.map(probe, found.items()))
        return sorted(sensors)


# Channel groups a node can switch on the sensor: option label ->
# [(engine section, channel), ...]. A group reads as on when all of its
# channels are on.
PIPO_MOTION_CHANNELS = [
    ('send yaw', [('engine-osc', 'yaw')]),
    ('send pitch', [('engine-osc', 'pitch')]),
    ('send roll', [('engine-osc', 'roll')]),
    ('send acc', [('engine-osc', 'accX'), ('engine-osc', 'accY'), ('engine-osc', 'accZ')]),
    ('send quaternion', [('engine-special', 'quat')]),
    ('send gyro', [('engine-osc', 'gyroX'), ('engine-osc', 'gyroY'), ('engine-osc', 'gyroZ')]),
    ('send mag', [('engine-osc', 'magX'), ('engine-osc', 'magY'), ('engine-osc', 'magZ')]),
    ('send acc magnitude', [('engine-osc', 'AccComb')]),
]
PIPO_MOTION_CHANNEL_DEFAULTS = {'send yaw': True, 'send pitch': True, 'send roll': True,
                                'send acc': True, 'send quaternion': True}


def pipo_read_channels(config, groups):
    """{label: bool} from a sensor config; groups the sensor lacks are left out."""
    engine = config.get('engine', {})
    state = {}
    for label, channels in groups:
        entries = [engine.get(section, {}).get(channel) for section, channel in channels]
        if all(isinstance(entry, dict) for entry in entries):
            state[label] = all(bool(entry.get('enabled')) for entry in entries)
    return state


def pipo_apply_channels(config, groups, wanted):
    """Switch the groups in 'wanted' ({label: bool}) on or off in place.
    A channel switched on is also set to raw (mode_raw): scaled channels are
    mapped into osc_min..osc_max, and a mix of the two made the acc vector
    carry two different units."""
    engine = config.get('engine', {})
    for label, channels in groups:
        if label not in wanted:
            continue
        for section, channel in channels:
            entry = engine.get(section, {}).get(channel)
            if not isinstance(entry, dict):
                continue
            entry['enabled'] = bool(wanted[label])
            if wanted[label] and 'mode_raw' in entry:
                entry['mode_raw'] = True


class PipoConfigMixin:
    """Points a Pipo sensor's OSC output at this node, through the same HTTP
    endpoints its own config page uses:

        GET  /config-active           -> name of the active config ('Config-1')
        GET  /configs?name=<name>     -> the whole config as JSON
        POST /save  (multipart, field 'file', filename <name>, the JSON)

    Only general.OSC_IP / general.OSC_PORT are changed; everything else is
    written back exactly as read. The page reboots the sensor only for
    MIDI/OSC mode, name or BLE changes, so a new destination applies at once.
    Writes go to the sensor's flash, so nothing is written when the
    destination is already right.

    The 'sensor' combo lists the sensors of this node's kind found on the
    network (PipoScanner); 'sensor <name or ip>' sets one that is not listed.

    Network work runs on short-lived threads; results come back through
    config_events and are applied from frame_task (main thread)."""

    sensor_kind = ''

    def add_pipo_sensor_input(self, default_sensor):
        # The sensor combo is also the node's inlet: 'claim', 'query' and
        # 'scan' messages are handled there; a bare name ('motion2') or
        # 'sensor <name or ip>' picks a sensor.
        self.sensor_option = self.add_input('sensor', widget_type='combo', widget_width=120,
                                            default_value=default_sensor, callback=self.sensor_chosen)
        self.sensor_option.widget.combo_items = [default_sensor] if default_sensor else []

    channel_groups = []

    def add_pipo_config_options(self, channel_defaults=None):
        # Added after the outputs: drawn in creation order, so the options
        # (and the status line, which hides with them) sit at the bottom.
        # One checkbox per channel group: ticking one writes it to the sensor
        # (gathered: written once the ticking stops), choosing a sensor or
        # 'query' sets them from what the sensor sends, 'claim' applies them.
        channel_defaults = channel_defaults or {}
        self.channel_options = {}
        for label, channels in self.channel_groups:
            self.channel_options[label] = self.add_option(label, widget_type='checkbox',
                                                          default_value=channel_defaults.get(label, False),
                                                          callback=self.channel_toggled)
        self.channels_dirty = False
        self.channels_touched = 0.0
        self.target_ip_option = self.add_option('target ip', widget_type='text_input', width=120,
                                                default_value='auto')
        self.claim_button = self.add_option('claim', widget_type='button', callback=self.claim_pressed)
        self.scan_button = self.add_option('scan', widget_type='button', callback=self.scan_pressed)
        self.claim_on_load_option = self.add_option('claim on load', widget_type='checkbox', default_value=False)
        self.config_status = self.add_label('')
        self.message_handlers['claim'] = self.claim_message
        self.message_handlers['query'] = self.query_message
        self.message_handlers['scan'] = self.scan_message
        self.config_events = queue.SimpleQueue()
        self.config_busy = False
        self.scanning = False
        self.start_scan(force=False)

    def block_options(self):
        # the status line shows and hides with the options
        return super().block_options() + [self.config_status]

    # --- triggers ---------------------------------------------------------

    def claim_pressed(self):
        self.start_config_job(claim=True)

    def claim_message(self, message, data):
        # claim               -> target ip option, this node's port
        # claim <ip>          -> that ip, this node's port
        # claim <ip> <port>   -> both given
        ip = None
        port = None
        if len(data) > 0:
            ip = any_to_string(data[0]).strip()
        if len(data) > 1:
            port = any_to_int(data[1])
        self.start_config_job(claim=True, ip=ip, port=port)

    def query_message(self, message, data):
        self.start_config_job(claim=False)

    def scan_pressed(self):
        self.start_scan(force=True)

    def scan_message(self, message, data):
        self.start_scan(force=True)

    def sensor_chosen(self):
        # Picking a sensor shows where it sends now; claiming is separate.
        # On load the saved choice is only restored.
        if self.in_loading_process:
            return
        self.start_config_job(claim=False)

    def channel_toggled(self):
        # restored from a patch: that is the patch's wish, applied by claim
        if self.in_loading_process:
            return
        self.channels_dirty = True
        self.channels_touched = time.time()

    def wanted_channels(self):
        return {label: bool(option()) for label, option in self.channel_options.items()}

    def write_channels_if_due(self):
        # main thread, every frame: half a second after the last tick, once
        # nothing else is talking to the sensor
        if (self.channels_dirty and not self.config_busy
                and time.time() - self.channels_touched > 0.5):
            self.channels_dirty = False
            self.start_config_job(claim=False, channels=self.wanted_channels())

    def show_channels(self, state):
        for label, on in state.items():
            option = self.channel_options.get(label)
            if option is not None:
                option.set(on)

    def pipo_post_load(self):
        if self.claim_on_load_option():
            self.start_config_job(claim=True)

    # --- scan -----------------------------------------------------------------

    def start_scan(self, force):
        if self.scanning:
            return
        self.scanning = True
        if force:
            self.show_config_status('scanning...')

        def run():
            try:
                sensors = PipoScanner.scan(force=force)
                self.config_events.put(('sensors', (sensors, force)))
            except Exception as e:
                self.config_events.put(('status', f'scan: {type(e).__name__}: {e}'))
            finally:
                self.scanning = False
        threading.Thread(target=run, daemon=True).start()

    def show_sensors(self, sensors, report):
        """Main thread. Lists this node's kind (and sensors of unknown kind),
        keeping the current choice in the list even when it was not heard."""
        names = [name for name, kind, ip in sensors if kind in (self.sensor_kind, '')]
        current = any_to_string(self.sensor_option()).strip()
        if current and current not in names:
            names.insert(0, current)
        widget = self.sensor_option.widget
        widget.combo_items = names
        if widget is not None and dpg.does_item_exist(widget.uuid):
            dpg.configure_item(widget.uuid, items=names)
        if report:
            found = [name for name, kind, ip in sensors if kind == self.sensor_kind]
            self.show_config_status(f'found: {", ".join(found)}' if found else f'no {self.sensor_kind} sensors found')

    # --- claim / query ------------------------------------------------------

    def start_config_job(self, claim, ip=None, port=None, channels=None):
        if claim and channels is None and self.channel_groups:
            channels = self.wanted_channels()
        if self.config_busy:
            self.show_config_status('busy...')
            return
        host = pipo_host(any_to_string(self.sensor_option()))
        if host == '':
            self.show_config_status('no sensor chosen')
            return
        if ip is None:
            ip = any_to_string(self.target_ip_option()).strip()
        if port is None:
            port = self.source_port
        self.config_busy = True
        verb = 'claiming ' if claim else ('setting channels on ' if channels is not None else 'reading ')
        self.show_config_status(verb + host + '...')
        threading.Thread(target=self.config_job, args=(host, claim, ip, port, channels), daemon=True).start()

    def config_job(self, host, claim, ip, port, channels=None):
        """Read the sensor's config; with claim, set its destination; with
        channels ({label: bool}), set those channel groups. Writes only when
        something changed, then reads back to check. Always reports the
        sensor's channel state so the checkboxes follow the sensor."""
        import requests
        try:
            address = socket.gethostbyname(host)
            base = f'http://{address}'
            name = requests.get(base + '/config-active', timeout=5).text.strip().strip('"')
            config = requests.get(base + '/configs', params={'name': name}, timeout=5).json()
            before = json.dumps(config, sort_keys=True)
            general = config['general']
            current = (general.get('OSC_IP'), any_to_int(general.get('OSC_PORT')))
            note = '' if general.get('OSC_ENA') else ' (OSC is OFF on the sensor)'
            if claim and ip in ('', 'auto'):
                ip = local_ip_toward(address)
            if claim:
                general['OSC_IP'] = ip
                general['OSC_PORT'] = port
            if channels is not None:
                pipo_apply_channels(config, self.channel_groups, channels)

            if json.dumps(config, sort_keys=True) == before:
                if self.channel_groups:
                    self.config_events.put(('channels', pipo_read_channels(config, self.channel_groups)))
                if claim:
                    text = f'{host} already -> {ip}:{port}'
                elif channels is not None:
                    text = f'{host}: channels already set'
                else:
                    text = f'{host} -> {current[0]}:{current[1]}'
                self.config_events.put(('status', text + note))
                return

            reply = requests.post(base + '/save',
                                  files={'file': (name, json.dumps(config), 'application/json')},
                                  timeout=10)
            reply.raise_for_status()
            check = requests.get(base + '/configs', params={'name': name}, timeout=5).json()
            if self.channel_groups:
                self.config_events.put(('channels', pipo_read_channels(check, self.channel_groups)))
            now = (check['general'].get('OSC_IP'), any_to_int(check['general'].get('OSC_PORT')))
            if claim and now != (ip, port):
                self.config_events.put(('status', f'{host}: save did not take (now {now[0]}:{now[1]})'))
                return
            if channels is not None and pipo_read_channels(check, self.channel_groups) != pipo_read_channels(config, self.channel_groups):
                self.config_events.put(('status', f'{host}: channel change did not take'))
                return
            if claim and now != current:
                text = f'{host} -> {ip}:{port} (was {current[0]}:{current[1]})'
            elif claim:
                text = f'{host} -> {ip}:{port}, channels set'
            else:
                text = f'{host}: channels set'
            self.config_events.put(('status', text + note))
        except Exception as e:
            self.config_events.put(('status', f'{host}: {type(e).__name__}: {e}'))
        finally:
            self.config_busy = False

    # --- main thread --------------------------------------------------------

    def drain_config_events(self):
        self.write_channels_if_due()
        while True:
            try:
                kind, payload = self.config_events.get_nowait()
            except queue.Empty:
                return
            if kind == 'sensors':
                self.show_sensors(*payload)
            elif kind == 'channels':
                self.show_channels(payload)
            else:
                print(f'{self.label}: {payload}')
                self.show_config_status(payload)

    def show_config_status(self, text):
        widget = getattr(self.config_status, 'widget', None)
        if widget is not None and dpg.does_item_exist(widget.uuid):
            dpg.set_value(widget.uuid, text)


class PipoMotionSourceNode(PipoConfigMixin, Node):
    """Receives OSC from a PiPo-Motion sensor and outputs yaw, pitch, roll as separate floats, acceleration as an np.array,
    and (when the sensor is set to send /motion/quat{w,x,y,z}) the orientation as a scalar-first quaternion.

    Messages are received on the server thread but sent on the main thread,
    every one of them, in order, at the next frame. Sending from the server
    thread ran the whole downstream patch beside the main loop: a sampler's
    fade input could start a voice while its frame_task was rebuilding the
    voice list, losing the voice (left sounding, later stolen mid-grain).
    """

    sensor_kind = 'motion'
    channel_groups = PIPO_MOTION_CHANNELS

    @staticmethod
    def factory(name, data, args=None):
        node = PipoMotionSourceNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)

        self.server = None
        self.server_thread = None
        self.dispatcher = None

        # default port; a word argument names the sensor (pipo_motion 8001 motion1)
        self.source_port = 8000
        sensor = ''
        if args is not None:
            for i in range(len(args)):
                arg, t = decode_arg(args, i)
                if t == int:
                    self.source_port = arg
                elif t == str:
                    sensor = arg

        self.add_pipo_sensor_input(sensor)
        self.port_property = self.add_property('port', widget_type='input_int', default_value=self.source_port, callback=self.port_changed)
        self.yaw_output = self.add_output('yaw')
        self.pitch_output = self.add_output('pitch')
        self.roll_output = self.add_output('roll')
        self.acc_output = self.add_output('acc')
        self.quat_output = self.add_output('quaternion')
        self.gyro_output = self.add_output('gyro')
        self.mag_output = self.add_output('mag')
        self.acc_magnitude_output = self.add_output('acc magnitude')
        self.add_pipo_config_options(PIPO_MOTION_CHANNEL_DEFAULTS)

        self.acc = np.zeros(3, dtype=np.float32)
        self.gyro = np.zeros(3, dtype=np.float32)
        self.mag = np.zeros(3, dtype=np.float32)
        # scalar-first [w, x, y, z]; the sensor sends the four components as
        # separate messages, so gather all four before sending, whatever order
        # they arrive in
        self.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.quat_seen = 0
        self.quat_index = {'/motion/quatw': 0, '/motion/quatx': 1, '/motion/quaty': 2, '/motion/quatz': 3}

        # (address, value) from the server thread, drained by frame_task
        self.received = queue.SimpleQueue()
        self.add_frame_task()
        # The first server starts on the first frame, not here: a patch load
        # builds the node with the default port and only then restores the
        # saved one, so starting now grabbed the default port (four nodes ->
        # three 'Address already in use' errors) before moving.
        self.start_pending = True

    def port_changed(self):
        port = any_to_int(self.port_property())
        if port != self.source_port:
            self.destroy_server()
            self.source_port = port
            self.start_serving()
        self.start_pending = False

    def start_if_pending(self):
        if self.start_pending:
            self.start_pending = False
            if self.server is None:
                self.source_port = any_to_int(self.port_property())
                self.start_serving()

    def osc_handler(self, address, *args):
        # Server thread: only hand the message over. The sensor prefixes
        # every address with its own name (/motion3/yaw once renamed
        # 'motion3'), so match on the last part only.
        address = '/motion/' + address.rsplit('/', 1)[-1]
        if len(args) > 0:
            try:
                value = float(args[0])
            except (ValueError, TypeError):
                return
        else:
            value = 0.0
        self.received.put((address, value))

    def post_load_callback(self):
        self.pipo_post_load()

    def frame_task(self):
        self.start_if_pending()
        self.drain_config_events()
        while True:
            try:
                address, value = self.received.get_nowait()
            except queue.Empty:
                return
            self.dispatch(address, value)

    def dispatch(self, address, value):
        if address == '/motion/yaw':
            self.yaw_output.send(value)
        elif address == '/motion/pitch':
            self.pitch_output.send(value)
        elif address == '/motion/roll':
            self.roll_output.send(value)
        elif address == '/motion/accX':
            self.acc[0] = value
        elif address == '/motion/accY':
            self.acc[1] = value
        elif address == '/motion/accZ':
            self.acc[2] = value
            self.acc_output.send(self.acc.copy())
        elif address == '/motion/gyroX':
            self.gyro[0] = value
        elif address == '/motion/gyroY':
            self.gyro[1] = value
        elif address == '/motion/gyroZ':
            self.gyro[2] = value
            self.gyro_output.send(self.gyro.copy())
        elif address == '/motion/magX':
            self.mag[0] = value
        elif address == '/motion/magY':
            self.mag[1] = value
        elif address == '/motion/magZ':
            self.mag[2] = value
            self.mag_output.send(self.mag.copy())
        elif address == '/motion/AccComb':
            self.acc_magnitude_output.send(value)
        elif address in self.quat_index:
            index = self.quat_index[address]
            self.quat[index] = value
            self.quat_seen |= (1 << index)
            if self.quat_seen == 0b1111:
                self.quat_seen = 0
                self.quat_output.send(self.quat.copy())

    def start_serving(self):
        try:
            self.dispatcher = Dispatcher()
            # any address: the prefix is the sensor's name (see osc_handler)
            self.dispatcher.set_default_handler(self.osc_handler)
            # One thread, messages in arrival order. The threading server
            # started a thread per packet: Wi-Fi delivers this sensor's
            # stream in bursts of ~80 packets, and each burst spawned ~80
            # threads at once, out of order, competing with the audio thread.
            self.server = osc_server.BlockingOSCUDPServer(('0.0.0.0', self.source_port), self.dispatcher)
            self.server_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
            self.server_thread.start()
        except Exception as e:
            print(f'PipoMotionSourceNode: failed to start server on port {self.source_port}: {e}')
            if self.server:
                self.server.shutdown()
            if self.server_thread:
                self.server_thread.join(timeout=2.0)
                self.server_thread = None
            self.server = None
            self.dispatcher = None

    def destroy_server(self):
        if self.dispatcher:
            self.dispatcher = None
        server = self.server
        thread = self.server_thread
        self.server = None
        self.server_thread = None
        if server is not None:
            server.shutdown()
        if thread is not None:
            thread.join(timeout=2.0)

    def custom_cleanup(self):
        # Called from Node.cleanup, which also removes the frame task and
        # this node's links and widgets (overriding cleanup itself skipped
        # all of that).
        def _stop():
            self.destroy_server()
        stop_thread = threading.Thread(target=_stop, daemon=True)
        stop_thread.start()


class PipoRangeSourceNode(PipoConfigMixin, Node):
    """Receives OSC from a PiPo range sensor and outputs distance as a float.

    Received on the server thread, sent on the main thread at the next frame
    (see PipoMotionSourceNode)."""

    sensor_kind = 'range'

    @staticmethod
    def factory(name, data, args=None):
        node = PipoRangeSourceNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)

        self.server = None
        self.server_thread = None
        self.dispatcher = None

        self.source_port = 8001
        sensor = ''
        if args is not None:
            for i in range(len(args)):
                arg, t = decode_arg(args, i)
                if t == int:
                    self.source_port = arg
                elif t == str:
                    sensor = arg

        self.add_pipo_sensor_input(sensor)
        self.port_property = self.add_property('port', widget_type='input_int', default_value=self.source_port, callback=self.port_changed)
        self.dist_output = self.add_output('dist')
        self.add_pipo_config_options()

        self.received = queue.SimpleQueue()
        self.add_frame_task()
        # The first server starts on the first frame, not here: a patch load
        # builds the node with the default port and only then restores the
        # saved one, so starting now grabbed the default port (four nodes ->
        # three 'Address already in use' errors) before moving.
        self.start_pending = True

    def port_changed(self):
        port = any_to_int(self.port_property())
        if port != self.source_port:
            self.destroy_server()
            self.source_port = port
            self.start_serving()
        self.start_pending = False

    def start_if_pending(self):
        if self.start_pending:
            self.start_pending = False
            if self.server is None:
                self.source_port = any_to_int(self.port_property())
                self.start_serving()

    def osc_handler(self, address, *args):
        # Server thread: only hand the value over.
        value = 0.0
        if len(args) > 0:
            try:
                value = float(args[0])
            except (ValueError, TypeError):
                return
        # The prefix is the sensor's name (/range/dist, /range2/dist, ...).
        if address.rsplit('/', 1)[-1] == 'dist':
            self.received.put(value)

    def post_load_callback(self):
        self.pipo_post_load()

    def frame_task(self):
        self.start_if_pending()
        self.drain_config_events()
        while True:
            try:
                value = self.received.get_nowait()
            except queue.Empty:
                return
            self.dist_output.send(value)

    def start_serving(self):
        try:
            self.dispatcher = Dispatcher()
            self.dispatcher.set_default_handler(self.osc_handler)
            # One thread, messages in arrival order. The threading server
            # started a thread per packet: Wi-Fi delivers this sensor's
            # stream in bursts of ~80 packets, and each burst spawned ~80
            # threads at once, out of order, competing with the audio thread.
            self.server = osc_server.BlockingOSCUDPServer(('0.0.0.0', self.source_port), self.dispatcher)
            self.server_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
            self.server_thread.start()
        except Exception as e:
            print(f'PipoRangeSourceNode: failed to start server on port {self.source_port}: {e}')
            if self.server:
                self.server.shutdown()
            if self.server_thread:
                self.server_thread.join(timeout=2.0)
                self.server_thread = None
            self.server = None
            self.dispatcher = None

    def destroy_server(self):
        if self.dispatcher:
            self.dispatcher = None
        server = self.server
        thread = self.server_thread
        self.server = None
        self.server_thread = None
        if server is not None:
            server.shutdown()
        if thread is not None:
            thread.join(timeout=2.0)

    def custom_cleanup(self):
        # Called from Node.cleanup, which also removes the frame task and
        # this node's links and widgets.
        def _stop():
            self.destroy_server()
        stop_thread = threading.Thread(target=_stop, daemon=True)
        stop_thread.start()


class OSCAsyncIOSourceNode(OSCAsyncIOSource, OSCRegistrableMixin, Node):
    @staticmethod
    def factory(name, data, args=None):
        node = OSCAsyncIOSourceNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        OSCAsyncIOSource.__init__(self, label, data, args)
        Node.__init__(self, label, data, args)

        self.source_name_property = self.add_input('name', widget_type='text_input', default_value=self.name, callback=self.source_changed)
        self.source_port_property = self.add_input('port', widget_type='text_input', default_value=str(self.source_port), callback=self.source_changed)
        self.output = self.add_output('osc received')
        self.handle_in_loop_option = self.add_option('handle in main loop', widget_type='checkbox', default_value=self.handle_in_loop, callback=self.handle_in_loop_changed)
        self.node = self
        self._registerable_init()

    def custom_create(self, from_file):
        OSCSource.custom_create(self, from_file)
        self._registerable_custom_create()

    def _get_registry_path_components(self):
        return [self.get_patcher_path(), self.name]

    def handle_in_loop_changed(self):
        self.handle_in_loop = self.handle_in_loop_option()

    def cleanup(self):
        OSCSource.cleanup(self)
        self._registerable_cleanup()


class OSCDeviceNode(OSCAsyncIOSource, OSCTarget, OSCRegistrableMixin, Node):
    @staticmethod
    def factory(name, data, args=None):
        node = OSCDeviceNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        port_count = 0
        source_port_index = -1
        target_port_index = -1

        if args is not None:
            for i in range(len(args)):
                arg, t = decode_arg(args, i)
                if t == int:
                    port_count += 1
                    if port_count == 1:
                        target_port_index = i
                    elif port_count == 2:
                        source_port_index = i
                elif t == str:
                    is_name = False
                    for c in arg:
                        if c not in ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '.']:
                            self.name = arg
                            is_name = True
                            break
                    if not is_name:
                        pass

        if target_port_index != -1:
            source_args = args[:target_port_index] + args[target_port_index + 1:]
        else:
            source_args = args

        OSCAsyncIOSource.__init__(self, label, data, source_args)

        if source_port_index != -1:
            target_args = args[:source_port_index] + args[source_port_index + 1:]
        else:
            target_args = args

        OSCTarget.__init__(self, label, data, target_args)
        Node.__init__(self, label, data, args)

        self.input = self.add_input('osc to send', triggers_execution=True)

        self.source_name_property = self.add_input('name', widget_type='text_input', default_value=self.name, callback=self.name_changed)
        self.target_name_property = self.source_name_property
        self.target_ip_property = self.add_input('ip', widget_type='text_input', default_value=str(self.ip), callback=self.target_changed)
        self.target_port_property = self.add_input('target port', widget_type='text_input', default_value=str(self.target_port), callback=self.target_changed)
        self.source_port_property = self.add_input('source port', widget_type='text_input', default_value=str(self.source_port), callback=self.source_changed)
        self.output = self.add_output('osc received')
        self.handle_in_loop_option = self.add_option('handle in main loop', widget_type='checkbox', default_value=self.handle_in_loop, callback=self.handle_in_loop_changed)
        OSCAsyncIOSource.node = self
        OSCTarget.node = self
        self.node = self
        self._registerable_init()

    def name_changed(self):
        # This does not work because self.target_changed() changes the path, etc, so self.source_change fails

        #  target_changed
        name = self.target_name_property()
        self.osc_manager.rename_device(self, name)

        port = any_to_int(self.target_port_property())
        ip = self.target_ip_property()
        if port != self.target_port or ip != self.ip:
            self.destroy_client()
            self.target_port = port
            self.ip = ip
            self.create_client()

        #  source_changed
        # name = any_to_string(self.source_name_property())
        # if name != self.name:
        #     self.update_source_name_state(name)
        port = any_to_int(self.source_port_property())
        if port != self.source_port:
            self.destroy_server()
            self.source_port = port
            self.start_serving()

        self.unparsed_args = [str(self.name), str(self.ip), str(self.target_port), str(self.source_port)]
        print('device set_path', self.unparsed_args)

    def custom_create(self, from_file):
        OSCTarget.custom_create(self, from_file)
        OSCSource.custom_create(self, from_file)
        self._registerable_custom_create()

    # def target_changed(self):
    #     name = self.name_property()
    #     port = any_to_int(self.target_port_property())
    #     ip = self.target_ip_property()
    #     self.handle_target_change(name, port, ip)
        # self.handle_source_change(name, self.source_port)

    # def source_changed(self, force=False):
    #     name = any_to_string(self.name_property())
    #     port = any_to_int(self.source_port_property())
    #     self.handle_source_change(name, port)

    def set_path(self):
        OSCSource.set_path(self)
        OSCTarget.set_path(self)

        # path = self.path_option()
        # path_list = self.osc_manager.registry.sanitize_path_components(path)
        # path_text = '/'.join(path_list)
        # self.path_option.set(path_text)
        # self.source_path = path
        # self.target_path = path
        # self.unregister()
        # self.register()

    def _get_registry_path_components(self):
        return [self.get_patcher_path(), self.name]

    def _create_registry_entry(self, path_components: list) -> str:
        return self.osc_manager.registry.add_path_to_registry(path_components)

    def register(self):
        if self.osc_manager is None:
            return

        if self.node is not None:
            # Devices always register in the global registry (not per-service)
            _, self.source_path = self.osc_manager.registry.add_path_to_registry(self._get_registry_path_components())
            self.osc_manager.registry.set_host_info(path=self._get_registry_path_components(), target_port=self.target_port, source_port=self.source_port, ip=self.ip)

            self.node.path_option.set(self.source_path)
            self.target_path = self.source_path

        # if self.osc_manager is None:
        #     return
        #
        # raw_path_components = self._get_registry_path_components()
        # final_path_string = self.osc_manager.registry.compose_path_string(raw_path_components)
        #
        # _, registered_path_string = self._create_registry_entry(raw_path_components)
        # if registered_path_string:
        #     self.source_path = final_path_string
        #     # This is the key fix for the UI widget.
        #     self.path_option.set(self.source_path)
        # else:
        #     self.path = ''
        #     self.path_option.set('Registration Failed')
        #
        # self.target_path = self.source_path

    def unregister(self):
        if self.osc_manager and self.source_path:
            OSCSource.unregister(self)
            # path_components = self._get_registry_path_components()
            # self.osc_manager.registry.remove_path_from_registry(path_components)
            # self.source_path = None
            # self.target_path = None
            # self.path_option.set('Unregistered')

    def get_registry_container(self):
        return self.osc_manager.registry.get_param_registry_container_for_path(self._get_registry_path_components())

    def cleanup(self):
        OSCTarget.cleanup(self)
        OSCAsyncIOSource.cleanup(self)
        self._registerable_cleanup()

    def handle_in_loop_changed(self):
        self.handle_in_loop = self.handle_in_loop_option()

    def execute(self):
        content = []
        message = ''
        if self.input.fresh_input:
            data = list(self.input())
            hybrid_list, homogenous, types = list_to_hybrid_list(data)
            if hybrid_list is not None:
                if len(hybrid_list) > 0:
                    message = hybrid_list[0]
                if len(hybrid_list) > 1:
                    content = hybrid_list[1:]
                if type(message) == list and len(message) == 1:
                    message = message[0]
                self.send_message(message, content)


class OSCReceiver:
    def __init__(self, label: str, data, args):

        # default source name is root_patcher source node
        # how do we manage am OSCQuery search for address?

        self.source = None
        self.name = ''
        self.address = ''
        self.source_name_property = None
        self.source_address_property = None
        self.path = None

        if args is not None:
            if len(args) == 1: # assuming default source
                a0 = any_to_string(args[0])
                self.address = a0 if a0.startswith('/') else '/' + a0
                # Check if we're inside an oscq_host scope first
                host_name = None
                editor = Node.app.get_current_editor()
                if editor is not None and self.osc_manager:
                    host_name = self.osc_manager.get_service_name_for_editor(editor)
                if host_name:
                    self.name = host_name
                    self.find_source_node(self.name)
                else:
                    # Legacy fallback: use root patcher name and create source if needed
                    self.name = Node.app.get_current_root_patch().patch_name.replace(' ', '_')
                    if not self.find_source_node(self.name):
                        self.osc_manager.create_source(self.name)
            elif len(args) == 2:
                self.name = any_to_string(args[0])
                a1 = any_to_string(args[1])
                self.address = a1 if a1.startswith('/') else '/' + a1

    def name_changed(self, force=False):
        if self.source_name_property is not None:
            new_name = any_to_string(self.source_name_property())
            if new_name != self.name or force:
                if self.source is not None:
                    self.osc_manager.unregister_receive_node(self)
                # self.name = new_name
                self.find_source_node(new_name)
                self._check_remote_service()
                # self.find_source_node(self.name)
                # self.osc_manager.connect_receive_node_to_source(self, self.source)

    def update_source_name_state(self, new_source_name: str):
        """Called by OSCManager when the source this node is listening to has been renamed."""
        print('OSC_Receiver update_source_name_state')
        # 1. Capture the old path of THIS node before changing its state.
        old_path_components = self._get_registry_path_components()

        # 2. Update internal state and UI widget.
        self.name = new_source_name
        if self.source_name_property:
            self.source_name_property.set(new_source_name, propagate=False)

        # 3. Re-register THIS node under its new path.
        if isinstance(self, OSCRegistrableMixin):
            self._update_registration(old_path_components=old_path_components)
        self.update_output_label()
        if isinstance(self, Node):
            self.unparsed_args = [str(self.name), str(self.address)]
            print('receiver', self.unparsed_args)

    def update_output_label(self):
        pass

    def get_addresses(self):
        if self.source_address_property is not None:
            return self.source_address_property()
        return self.address

    def set_source(self, source):
        self.source = source
        if self.source_name_property is not None:
            self.source_name_property.set(source.name)
        self.name = source.name
    #     self.adjust_path()
    #
    # def adjust_path(self):
    #     pass

    def find_source_node(self, name):
        if self.osc_manager is not None:
            self.source = self.osc_manager.find_source(name)
            if self.source is not None:
                self.osc_manager.connect_receive_node_to_source(self, self.source)
                self.name = self.source.name
                return True
        return False

    def source_going_away(self, old_source):
        if self.source == old_source:
            self.source = None

    def cleanup(self):
        self.osc_manager.unregister_receive_node(self)


class OSCReceiveNode(Node, OSCBase, OSCReceiver, OSCRegistrableMixin):
    # Class-level subscription reference counting.
    # Key: (service_ip, service_http_port, local_ip, local_port)
    # Value: number of OSCReceiveNode instances sharing that subscription.
    _subscription_refcounts = {}

    @staticmethod
    def factory(name, data, args=None):
        node = OSCReceiveNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        Node.__init__(self, label, data, args)
        OSCReceiver.__init__(self, label, data, args)

        self.source_name_property = self.add_input('source name', widget_type='text_input', default_value=self.name, callback=self.name_changed)
        self.source_address_property = self.add_input('address', widget_type='text_input', default_value=self.address, callback=self.address_changed)
        self.output = self.add_output('osc received')
        self.throttle = self.add_option('throttle (ms)', widget_type='drag_int', default_value=0)
        self._registerable_init()
        self.last = time.time()

        # --- HTTP Polling (for cross-machine receive) ---
        self._poll_running = False
        self._poll_thread = None
        self._poll_service = None
        self._poll_address = ''        # OSCQuery path to poll (e.g. '/phrase')
        self._poll_value = None
        self._poll_has_new = False
        self._poll_last_value = None   # track changes to avoid re-sending identical data
        self._subscribed_service = None # tracks active subscription for cleanup

    # --- Simplified Change Handlers ---
    def name_changed(self, force=False):
        """
        Called when the user edits the name property on THIS node.
        It disconnects from the old source and tries to connect to the new one.
        """
        # This logic comes from the original OSCReceiver.name_changed
        if self.source_name_property is not None:
            new_name = any_to_string(self.source_name_property())
            if new_name != self.name or force:
                # Capture the old path BEFORE updating self.name
                old_path_components = None
                if isinstance(self, OSCRegistrableMixin):
                    old_path_components = self._get_registry_path_components()

                # Disconnect from the current source if there is one
                if self.source is not None:
                    self.osc_manager.unregister_receive_node(self)

                # Update internal name and try to find the new source
                self.name = new_name
                self.find_source_node(self.name)  # This will re-register with the manager under the new source

                # Update the registry path
                if isinstance(self, OSCRegistrableMixin):
                    self._update_registration(old_path_components=old_path_components)

    def address_changed(self):
        """
        Handles changes to the node's OSC address, ensuring the registry is
        updated correctly.
        """
        address_property = None
        if hasattr(self, 'source_address_property'):
            address_property = self.source_address_property
        # elif hasattr(self, 'target_address_property'):
        #     address_property = self.target_address_property

        if address_property is None:
            return

        new_address = any_to_string(address_property())

        if new_address != self.address:
            # 1. CAPTURE the old path components BEFORE changing the state.
            old_path_components = self._get_registry_path_components()

            # 2. CHANGE the internal state.
            # This is the logic that was in the base OSCReceiver/OSCSender.
            if self.source is not None:
                self.source.unregister_receive_node(self)  # For receivers
            # elif self.target is not None:
            #     self.target.unregister_send_node(self)  # For senders

            self.address = new_address if new_address.startswith('/') else '/' + new_address

            # Re-register with the source/target under the new address
            if self.source is not None:
                self.source.register_receive_node(self)
            # elif self.target is not None:
            #     self.target.register_send_node(self)

            # 3. UPDATE the registry, passing in the captured old path.
            self._update_registration(old_path_components=old_path_components)

     # --- Implement required methods from OSCRegistrableNode ---
    def _get_registry_path_components(self) -> list:
        return [self.get_patcher_path(), self.name, self.address]

    def _create_registry_entry(self, path_components: list) -> str:
        return self._get_registry()[0].add_generic_receiver_to_registry(path_components)

    def custom_create(self, from_file):
        self._needs_deferred_connect = False
        if self.name != '':
            source_found = self.find_source_node(self.name)
            if from_file and not source_found:
                self._needs_deferred_connect = True
        self._registerable_custom_create()

    def receive(self, data, address=None):
        if self.throttle() > 0:
            throttle = self.throttle()
            now = time.time()
            diff = now - self.last
            if diff * 1000 < throttle:
                return
        if self.output:
            self.output.send(list(data))
        self.last = time.time()
        # Mark that we got real-time push — suppress poll duplicates
        self._last_push_time = time.time()

    def post_load_callback(self):
        if not getattr(self, '_needs_deferred_connect', False):
            pass
        self._needs_deferred_connect = False
        if self.name != '' and self.source is None:
            self.find_source_node(self.name)
        if not self.path:
            self._registerable_custom_create()
        self._check_remote_service()

    def _check_remote_service(self):
        """Check if self.name might be a remote service and start the polling thread.
        The thread will passively wait for discovery and connect/subscribe when ready."""
        if getattr(self, '_poll_running', False):
            return  # Already polling

        if not self.osc_manager:
            return

        # If it's a known local host spawned by this process, it's not remote
        if self.name in getattr(self.osc_manager, 'oscquery_servers', {}):
            return

        if self.address:
            self.start_polling(self.address)

    def _update_device_for_service(self):
        """Called by frame_task when the background thread flags that the service is discovered."""
        svc = getattr(self, '_poll_service', None)
        if svc is None:
            return

        # Ensure local device exists
        target = self.osc_manager.targets.get(self.name)
        if target is None:
            args = [self.name, str(svc.ip), str(svc.osc_port)]
            try:
                device_node = Node.app.create_node_by_name('osc_device', None, args)
                if device_node:
                    device_node._is_browse_device = True
                    device_node.set_visibility('hidden')
                    try:
                        import dearpygui.dearpygui as dpg
                        dpg.set_item_pos(device_node.uuid, [-10000, -10000])
                    except Exception:
                        pass
            except Exception as e:
                pass
        elif target.target_port != svc.osc_port or target.ip != svc.ip:
            target.destroy_client()
            target.target_port = svc.osc_port
            target.ip = svc.ip
            target.create_client()

        if self.source is None:
            self.find_source_node(self.name)

        # Now that we have a source, we can subscribe
        self._subscribe_to_service(svc)

    # --- Remote receive (subscription + polling fallback) ---

    def start_polling(self, poll_address):
        """Start remote receive: subscribe for real-time push + poll as fallback.

        Args:
            poll_address: The OSCQuery path to fetch (e.g. '/phrase')
        """
        self._poll_address = poll_address
        self._poll_running = True
        self._poll_thread = threading.Thread(
            target=self._poll_loop, daemon=True
        )
        self._poll_thread.start()
        self.add_frame_task()

    def _subscribe_to_service(self, svc):
        """Subscribe to the remote service so it pushes OSC to our local device.
        Uses reference counting so multiple osc_receive nodes sharing the
        same device only create one subscription."""
        if self._subscribed_service is svc:
            return  # already subscribed

        source = self.osc_manager.sources.get(self.name) if self.osc_manager else None
        if source is None:
            return

        local_port = getattr(source, 'source_port', None)
        if local_port is None:
            return

        try:
            import socket as _socket
            s = _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM)
            s.connect(("10.255.255.255", 1))
            local_ip = s.getsockname()[0]
            s.close()
        except Exception:
            local_ip = "127.0.0.1"

        sub_key = (svc.ip, svc.http_port, local_ip, local_port)
        refcounts = OSCReceiveNode._subscription_refcounts

        if sub_key not in refcounts or refcounts[sub_key] == 0:
            # First subscriber for this endpoint — actually send HTTP /subscribe
            try:
                from urllib.request import urlopen
                url = f"http://{svc.ip}:{svc.http_port}/subscribe?ip={local_ip}&port={local_port}"
                urlopen(url, timeout=3)
                print(f"osc_receive: subscribed to '{self.name}' — push to {local_ip}:{local_port}")
            except Exception:
                # Remote doesn't support /subscribe — polling will be the data path
                pass
            refcounts[sub_key] = 0

        refcounts[sub_key] = refcounts.get(sub_key, 0) + 1
        self._subscribed_service = svc
        self._subscribed_port = local_port
        self._subscribed_ip = local_ip
        self._sub_key = sub_key

    def _unsubscribe(self):
        """Decrement subscription refcount; only actually unsubscribe when last."""
        svc = getattr(self, '_subscribed_service', None)
        if svc is None:
            return

        sub_key = getattr(self, '_sub_key', None)
        refcounts = OSCReceiveNode._subscription_refcounts

        if sub_key and sub_key in refcounts:
            refcounts[sub_key] -= 1
            if refcounts[sub_key] <= 0:
                # Last subscriber — actually send HTTP /unsubscribe
                del refcounts[sub_key]
                try:
                    from urllib.request import urlopen
                    ip = getattr(self, '_subscribed_ip', '')
                    port = getattr(self, '_subscribed_port', '')
                    url = f"http://{svc.ip}:{svc.http_port}/unsubscribe?ip={ip}&port={port}"
                    urlopen(url, timeout=2)
                except Exception:
                    pass

        self._subscribed_service = None
        self._sub_key = None

    def _stop_polling(self):
        """Stop the background polling thread and unsubscribe."""
        self._poll_running = False
        self._poll_thread = None
        self._unsubscribe()
        if hasattr(self, 'has_frame_task') and self.has_frame_task:
            self.remove_frame_tasks()

    def _poll_loop(self):
        """Background thread: subscribe for push, then poll as fallback."""
        import time as _time
        import threading
        current_thread = threading.current_thread()
        while self._poll_running and getattr(self, '_poll_thread', None) is current_thread:
            svc = self._poll_service

            # Phase 1: Discover or re-discover the service
            browser = getattr(self.osc_manager, 'oscquery_browser', None)
            if browser:
                current_svc = browser.get_service(self.name)
                if current_svc is None:
                    if svc is not None:
                        self._poll_service = None
                        svc = None
                    _time.sleep(2.0)
                    continue
                elif current_svc is not svc or (svc and current_svc.osc_port != svc.osc_port):
                    self._poll_service = current_svc
                    svc = current_svc
                    self._poll_device_needs_update = True
                    print(f"osc_receive: discovered remote '{self.name}' at {svc.ip}:{svc.http_port}")
            elif svc is None:
                _time.sleep(2.0)
                continue

            # Phase 2: Poll value
            try:
                if self._poll_address:
                    param = svc.fetch_param(self._poll_address)
                    if param and 'VALUE' in param:
                        raw = param['VALUE']
                        # Unwrap single-element arrays
                        if isinstance(raw, list) and len(raw) == 1:
                            raw = raw[0]
                        # Only flag new data if value actually changed
                        if raw != self._poll_last_value:
                            self._poll_value = raw
                            self._poll_has_new = True
                            self._poll_last_value = raw
            except Exception:
                self._poll_service = None
            _time.sleep(0.1)  # ~10 Hz

    def frame_task(self):
        """Main-thread: deliver polled data via the output.
        Suppressed when real-time push is active (to avoid duplicates)."""
        if getattr(self, '_poll_device_needs_update', False):
            self._poll_device_needs_update = False
            self._update_device_for_service()

        if self._poll_has_new:
            self._poll_has_new = False
            # If we received real-time push data recently, skip poll output
            last_push = getattr(self, '_last_push_time', 0)
            if (time.time() - last_push) < 0.5:
                return
            value = self._poll_value
            if value is not None and self.output:
                # Wrap in list to match OSC receive convention
                if isinstance(value, list):
                    self.output.send(value)
                else:
                    self.output.send([value])

    def cleanup(self):
        self._stop_polling()
        OSCReceiver.cleanup(self)
        self._registerable_cleanup()


class OSCSender:
    def __init__(self, label: str, data, args):
        self.target = None
        self.address = ''
        self.name = ''
        self.path = None

        if args is not None:
            if len(args) == 1:
                # Auto-assign to a target only if there's exactly one LOCAL target
                # (skip devices created by oscq_browse for remote services)
                local_targets = [name for name, t in self.osc_manager.targets.items()
                                 if not getattr(t, '_is_browse_device', False)]
                if len(local_targets) == 1:
                    self.name = local_targets[0]
                a0 = any_to_string(args[0])
                self.address = a0 if a0.startswith('/') else '/' + a0
            if len(args) >= 2:
                if not is_number(args[0]):
                    self.name = any_to_string(args[0])
                if len(args) > 1:
                    a1 = any_to_string(args[1])
                    self.address = a1 if a1.startswith('/') else '/' + a1

        self.osc_path = ''
        self.target_name_property = None
        self.target_address_property = None

    def name_changed(self, force=False):
        if self.target_name_property is not None:
            new_name = any_to_string(self.target_name_property())
            if new_name != self.name or force:
                if self.target is not None:
                    self.osc_manager.unregister_send_node(self)
                self.name = new_name
                self.find_target_node(self.name)

    def find_target_node(self, name):
        if self.osc_manager is not None:
            self.target = self.osc_manager.find_target(name)
            if self.target is not None:
                self.osc_manager.connect_send_node_to_target(self, self.target)
                return True
            else:
                self.osc_manager.connect_send_node_to_target(self, None)
        return False

    def set_target(self, target):
        self.target = target
        self.target_name_property.set(target.name)
        self.name = self.target.name

    def target_going_away(self, old_target):
        if self.target == old_target:
             self.target = None

    def cleanup(self):
        self.osc_manager.unregister_send_node(self)

    def update_target_name_state(self, new_target_name: str):
        """Called by OSCManager when the target this node is sending to has been renamed."""
        # 1. Capture the old path of THIS node.
        old_path_components = self._get_registry_path_components()

        # 2. Update internal state and UI widget.
        self.name = new_target_name
        if hasattr(self, 'target_name_property'):
            self.target_name_property.set(new_target_name, propagate=False)

        # 3. Re-register THIS node under its new path.
        if isinstance(self, OSCRegistrableMixin):
            self._update_registration(old_path_components=old_path_components)
        if isinstance(self, Node):
            self.unparsed_args = [str(self.name), str(self.address)]
            print('sender', self.unparsed_args)


class OSCSendNode(Node, OSCBase, OSCSender, OSCRegistrableMixin):
    """Headless OSC sender that also registers as a typed, discoverable parameter
    in the OSCQuery registry.  Use this instead of an osc_* widget when the value
    is generated programmatically and no UI widget is needed.

    Usage:
        osc_send target_name /address          — type auto-detected from first value
        osc_send target_name /address type=s   — force string type
        osc_send target_name /address type=f   — force float type
        osc_send target_name /address type=i   — force int type
    """

    # Map user-facing type hints to OSCQuery TYPE codes
    _TYPE_HINTS = {
        's': 's', 'string': 's',
        'f': 'f', 'float': 'f',
        'i': 'i', 'int': 'i',
        'b': 'F', 'bool': 'F',
    }

    @staticmethod
    def factory(name, data, args=None):
        node = OSCSendNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        Node.__init__(self, label, data, args)
        # Pass ordered_args (key=value pairs already stripped by parse_args)
        # so that e.g. 'type=s' isn't misinterpreted as a positional arg.
        OSCSender.__init__(self, label, data, self.ordered_args)

        self._last_value = None       # cached for registry VALUE
        self._osc_type = None         # resolved OSCQuery TYPE code (e.g. 's', 'f', 'ff')
        self._type_locked = False     # once set, don't re-infer

        # Parse type= from parsed_args (key=value pairs)
        type_hint = self.parsed_args.get('type', 'auto')
        if type_hint != 'auto' and type_hint in self._TYPE_HINTS:
            self._osc_type = self._TYPE_HINTS[type_hint]
            self._type_locked = True

        self.input = self.add_input('osc to send', triggers_execution=True)

        self.target_name_property = self.add_input('target name', widget_type='text_input', default_value=self.name, callback=self.name_changed)
        self.target_address_property = self.add_input('address', widget_type='text_input', default_value=self.address, callback=self.address_changed)
        self.type_option = self.add_option('type', widget_type='combo', default_value=type_hint, callback=self._type_option_changed)
        self.type_option.widget.combo_items = ['auto', 'string', 'float', 'int', 'bool']
        self._registerable_init()

    # --- Type inference ---

    def _infer_type_from_value(self, value):
        """Infer the OSCQuery TYPE code from a Python value."""
        if isinstance(value, str):
            return 's'
        elif isinstance(value, bool):
            return 'F'
        elif isinstance(value, float) or (hasattr(value, 'dtype') and 'float' in str(value.dtype)):
            return 'f'
        elif isinstance(value, int) or (hasattr(value, 'dtype') and 'int' in str(value.dtype)):
            return 'i'
        elif isinstance(value, (list, tuple)):
            if len(value) == 0:
                return 's'
            first = value[0]
            if isinstance(first, str):
                return 's'
            elif isinstance(first, float) or (hasattr(first, 'dtype') and 'float' in str(first.dtype)):
                return 'f' * len(value)
            elif isinstance(first, int) or (hasattr(first, 'dtype') and 'int' in str(first.dtype)):
                return 'i' * len(value)
            return 'f' * len(value)
        return 's'  # fallback

    def _type_option_changed(self):
        """User changed the type combo."""
        hint = self.type_option()
        if hint == 'auto':
            self._type_locked = False
            # Re-infer from cached value if we have one
            if self._last_value is not None:
                self._osc_type = self._infer_type_from_value(self._last_value)
        elif hint in self._TYPE_HINTS:
            self._osc_type = self._TYPE_HINTS[hint]
            self._type_locked = True
        # Re-register with the new type
        self._update_registration()

    # --- Change handlers ---

    def name_changed(self, force=False):
        if self.target_name_property is not None:
            new_name = any_to_string(self.target_name_property())
            if new_name != self.name or force:
                old_path_components = self._get_registry_path_components()

                if self.target is not None:
                    self.osc_manager.unregister_send_node(self)

                self.name = new_name
                self.find_target_node(self.name)
                self._update_registration(old_path_components=old_path_components)

    def address_changed(self):
        """Handles changes to the node's OSC address, ensuring the registry is
        updated correctly."""
        address_property = self.target_address_property
        if address_property is None:
            return

        new_address = any_to_string(address_property())

        if new_address != self.address:
            old_path_components = self._get_registry_path_components()

            if self.target is not None:
                self.target.unregister_send_node(self)

            self.address = new_address if new_address.startswith('/') else '/' + new_address

            if self.target is not None:
                self.target.register_send_node(self)

            self._update_registration(old_path_components=old_path_components)

    # --- Registry ---

    def _get_registry_path_components(self) -> list:
        return [self.get_patcher_path(), self.name, self.address]

    def _create_registry_entry(self, path_components: list) -> str:
        """Register as a typed, valued parameter instead of a generic sender."""
        registry, _ = self._get_registry()
        if registry is None:
            return None
        osc_type = self._osc_type or 's'  # default to string until first value arrives

        if osc_type == 's':
            value = any_to_string(self._last_value) if self._last_value is not None else ''
            return registry.add_string_to_registry(path_components, value=value)
        elif osc_type == 'f':
            value = any_to_float(self._last_value) if self._last_value is not None else 0.0
            return registry.add_float_to_registry(path_components, value=value)
        elif osc_type == 'i':
            value = any_to_int(self._last_value) if self._last_value is not None else 0
            return registry.add_int_to_registry(path_components, value=value)
        elif osc_type == 'F':
            value = any_to_bool(self._last_value) if self._last_value is not None else False
            return registry.add_bool_to_registry(path_components, value=value)
        elif len(osc_type) > 1 and osc_type[0] == 'f':
            values = any_to_list(self._last_value) if self._last_value is not None else [0.0] * len(osc_type)
            return registry.add_multi_float_to_registry(path_components, count=len(osc_type), values=values)
        elif len(osc_type) > 1 and osc_type[0] == 'i':
            values = any_to_list(self._last_value) if self._last_value is not None else [0] * len(osc_type)
            return registry.add_multi_int_to_registry(path_components, count=len(osc_type), values=values)
        else:
            return registry.add_generic_sender_to_registry(path_components)

    def _get_registry_value(self):
        return self._last_value

    def get_registry_container(self):
        """Look up the registry dict for this node's path."""
        if not self.path:
            return None
        registry, _ = self._get_registry()
        if registry is None:
            return None
        # Use self.path (the stored, already-stripped path from register())
        # rather than reconstructing path components, which would include
        # patcher/service prefixes that were stripped during registration.
        return registry.get_param_registry_container_for_path(self.path)

    def update_value_in_registry(self):
        """Push the cached value to the OSCQuery registry and notify subscribers."""
        if self._last_value is None:
            return
        registration = self.get_registry_container()
        if registration is not None:
            value = self._last_value
            # OSCQuery VALUE is always an array — wrap scalars directly.
            # Do NOT use any_to_list() here: it splits strings into tokens.
            if not isinstance(value, list):
                value = [value]
            registration['VALUE'] = value
            # Push to subscribed remote peers (cross-machine streaming)
            self._notify_subscribers(self.address, value)

    def _notify_subscribers(self, osc_address, value):
        """Push value change to all subscribed peer clients via the host's OSCQueryServer."""
        if not self.osc_manager or not osc_address:
            return
        svc_name = self.osc_manager.get_service_name_for_editor(self.my_editor) if hasattr(self, 'my_editor') and self.my_editor else None
        if svc_name and svc_name in self.osc_manager.service_registries:
            _, srv = self.osc_manager.service_registries[svc_name]
            if srv and hasattr(srv, 'notify_subscribers'):
                srv.notify_subscribers(osc_address, value)

    # --- Lifecycle ---

    def custom_create(self, from_file):
        # Auto-assign service name from oscq_host scope (like widgets do)
        if self.name == '' and hasattr(self, 'my_editor') and self.my_editor and self.osc_manager:
            svc_name = self.osc_manager.get_service_name_for_editor(self.my_editor)
            if svc_name:
                self.name = svc_name
                if self.target_name_property is not None:
                    self.target_name_property.set(self.name)

        self._needs_deferred_connect = False
        if self.name != '':
            target_found = self.find_target_node(self.name)
            if from_file and not target_found:
                self._needs_deferred_connect = True
        self._registerable_custom_create()

    def post_load_callback(self):
        if not getattr(self, '_needs_deferred_connect', False):
            return
        self._needs_deferred_connect = False
        if self.name != '' and self.target is None:
            self.find_target_node(self.name)
        if not self.path:
            self._registerable_custom_create()

    def cleanup(self):
        OSCSender.cleanup(self)
        self._registerable_cleanup()

    # --- Execution ---

    def execute(self):
        if self.input.fresh_input:
            data = self.input()
            t = type(data)
            if t not in [str, int, float, bool, np.int64, np.double]:
                data = list(data)
                data, homogenous, types = list_to_hybrid_list(data)

            if data is not None:
                # Auto-detect type on first value (or type change)
                if not self._type_locked and self._osc_type is None:
                    self._osc_type = self._infer_type_from_value(data)
                    # Re-register with proper type now that we know it
                    self._update_registration()

                self._last_value = data
                self.update_value_in_registry()

                if self.target and self.address != '':
                    self.target.send_message(self.address, data)


class OSCCueNode(Node, OSCBase, OSCSender, OSCRegistrableMixin):
    @staticmethod
    def factory(name, data, args=None):
        node = OSCCueNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        Node.__init__(self, label, data, args)
        OSCSender.__init__(self, label, data, args)
        # The address is fixed (/cue), so a lone argument is the target name --
        # OSCSender would have taken it as the address.
        if args is not None and len(args) == 1 and not is_number(args[0]):
            self.name = any_to_string(args[0])

        self.input = self.add_int_input('cue # to send', triggers_execution=True)
        self.target_name_property = self.add_input('target name', widget_type='text_input', default_value=self.name, callback=self.name_changed)
        # self.target_address_property = self.add_input('address', widget_type='text_input', default_value=self.address)
        self.address = '/cue'
        self._registerable_init()

    def name_changed(self, force=False):
        if self.target_name_property is not None:
            new_name = any_to_string(self.target_name_property())
            if new_name != self.name or force:
                old_path_components = None
                if isinstance(self, OSCRegistrableMixin):
                    old_path_components = self._get_registry_path_components()

                if self.target is not None:
                    self.osc_manager.unregister_send_node(self)

                self.name = new_name
                self.find_target_node(self.name)
                if isinstance(self, OSCRegistrableMixin):
                    self._update_registration(old_path_components=old_path_components)


        # The base OSCReceiver logic to find the new source
        super().name_changed(force)
        # The registration logic is now just one call
        self._update_registration()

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

            self.address = new_address if new_address.startswith('/') else '/' + new_address

            # Re-register with the source/target under the new address
            if self.target is not None:
                self.target.register_send_node(self)

            # 3. UPDATE the registry, passing in the captured old path.
            self._update_registration(old_path_components=old_path_components)

    # --- Implement required methods from OSCRegistrableNode ---
    def _get_registry_path_components(self) -> list:
        return [self.get_patcher_path(), self.name, self.address]

    def _create_registry_entry(self, path_components: list) -> str:
        return self._get_registry()[0].add_generic_sender_to_registry(path_components)

    def custom_create(self, from_file):
        if self.name != '':
            self.find_target_node(self.name)
        self._registerable_custom_create()

    def cleanup(self):
        OSCSender.cleanup(self)
        self._registerable_cleanup()

    def execute(self):
        cue = self.input()
        if self.target:
            self.target.send_message('/cue/' + str(cue) + '/go')


class OSCRouteNode(OSCBase, Node):
    @staticmethod
    def factory(name, data, args=None):
        node = OSCRouteNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):

        super().__init__(label, data, args)

        self.router_count = 0

        if len(args) > 0:
            self.router_count = len(args)

        self.out_mode = 0
        self.routers = []
        self.router_options = []
        self.last_states = []
        self.current_states = []

        self.input = self.add_input('in', triggers_execution=True)

        for i in range(self.router_count):
            self.add_output(any_to_string(args[i]))
        self.miss_out = self.add_output('unmatched')
        for i in range(self.router_count):
            val, t = decode_arg(args, i)
            self.routers.append(any_to_string(val))
        for i in range(self.router_count):
            an_option = self.add_option('route address ' + str(i), widget_type='text_input', default_value=args[i], callback=self.routers_changed)
            self.router_options.append(an_option)

        self.new_routers = False

    def routers_changed(self):
        self.new_routers = True

    def update_routers(self):
        new_routers = []
        for i in range(self.router_count):
            new_routers.append(self.router_options[i]())
        for i in range(self.router_count):
            # this does not update the label
            dpg.set_item_label(self.outputs[i].uuid, label=new_routers[i])
            sel, t = decode_arg(new_routers, i)
            self.routers[i] = any_to_string(sel)

    def execute(self):
        if self.new_routers:
            self.update_routers()
            self.new_routers = False
        data = self.input()
        t = type(data)
        if t == str:
            data = data.split(' ')
        address_list = self.parse_osc_address(data)

        router = address_list[0]
        if router in self.routers:
            index = self.routers.index(router)
            if len(address_list) > 1:
                remaining_address = self.construct_osc_address(address_list[1:])
                message = [remaining_address] + data[1:]
            else:
                message = data[1:]
            if index < len(self.outputs):
                self.outputs[index].send(message)
                return
        else:
            if router[0] != '/':
                router = '/' + router
                if router in self.routers:
                    index = self.routers.index(router)
                    if len(address_list) > 1:
                        remaining_address = self.construct_osc_address(address_list[1:])
                        message = [remaining_address] + data[1:]
                    else:
                        message = data[1:]
                    if index < len(self.outputs):
                        self.outputs[index].send(message)
                        return
        self.miss_out.send(self.input())


# OSCWidget
# Sender is remote-machine specific (Target / address usually constructed by OSCQuery)
# receiver is by default the generic receiver for this root patch
# if Receiver is specified, it can be either Source / address or just address
# normally a widget will have the same terminal name for sending and receiving

class OSCWidget(OSCBase, OSCReceiver, OSCSender, OSCRegistrableMixin):
    def __init__(self, label: str, data, args):
        # HOW TO HANDLE VARIABLE NUMBER OF SOURCE / TARGET / ADDRESS ARGS before the non-osc version args?
        # ASSESS FIRST 4 ARGS, IF ARGS ARE ACTUAL SOURCE OR TARGET NAMES, WE KNOW WHAT TO DO WITH THEM

        OSCReceiver.__init__(self, label, data, args)
        OSCSender.__init__(self, label, data, args)

    # --- Life-cycle Methods ---
    # These will be called by the final Node class's own life-cycle methods.

    """
    Template method for node creation. It orchestrates the setup process
    and calls a hook for subclass-specific logic.
    """
    def custom_create(self, from_file):
        """Handles initial setup. Delegates mode-specific logic to _apply_mode."""
        self._setup_mode_combo()

        # Auto-assign service name if in a service-scoped editor
        if self.name == '' and hasattr(self, 'my_editor') and self.my_editor and self.osc_manager:
            svc_name = self.osc_manager.get_service_name_for_editor(self.my_editor)
            if svc_name:
                self.name = svc_name
                if hasattr(self, 'target_name_property') and self.target_name_property is not None:
                    self.target_name_property.set(self.name)
                if hasattr(self, 'source_name_property') and self.source_name_property is not None:
                    self.source_name_property.set(self.name)

        # Apply the current mode (always 'local' for fresh creation).
        # For from_file loads, post_load_callback will re-apply with the restored mode.
        self._apply_mode()

    # --- Core Lifecycle: Mode State Machine ---

    def _apply_mode(self, mode=None):
        """Single entry point for ALL mode transitions. Idempotent: safe to call at any time.

        Called from:
          - custom_create()          (initial setup, always 'local')
          - post_load_callback()     (re-apply with restored mode after all nodes loaded)
          - mode_changed()           (user switches combo)
          - browser creation         (after setting mode to 'proxy')
        """
        if mode is None:
            mode = self.mode_option() if hasattr(self, 'mode_option') else 'local'

        # --- Full teardown of previous state ---
        self._teardown()

        # --- Setup based on mode ---
        if mode == 'local':
            self._setup_local()
        else:
            self._setup_remote(mode)

        # --- Common: ensure target/source connections ---
        if self.name:
            if self.target is None:
                self.find_target_node(self.name)
            if self.source is None:
                self.find_source_node(self.name)

    def _teardown(self):
        """Tear down all mode-specific state: polling, subscription, registration."""
        self._stop_proxy_polling()
        self._stop_peer_subscription()
        # Unregister from the registry if we have a path
        if self.path:
            self.unregister()

    def _setup_local(self):
        """Set up this widget as a local parameter: register in the service registry."""
        self.register()
        if self.path:
            # Only sync value/range if we actually created the entry (not adopted)
            if getattr(self, '_is_path_owner', True):
                self._on_registration_complete()
            self.update_output_label()

    def _setup_remote(self, mode):
        """Set up this widget for remote operation (proxy or peer)."""
        # Ensure the osc_device exists and has the correct port
        self._ensure_device_for_service()
        # Start polling (handles discovery + reconnection)
        self._start_proxy_polling()
        if mode == 'peer':
            self._start_peer_subscription()

    def _ensure_device_for_service(self):
        """Ensure an osc_device exists for our target service with the correct port.

        This makes the widget self-healing: after a reload or service restart,
        the device is created or updated automatically.
        """
        if not self.osc_manager or not hasattr(self.osc_manager, 'oscquery_browser'):
            return
        browser = self.osc_manager.oscquery_browser
        if browser is None:
            return
        svc = browser.get_service(self.name)
        if svc is None:
            return  # polling thread will handle later via _update_device_port

        target = self.osc_manager.targets.get(self.name)
        if target is None:
            # Create the device
            args = [self.name, str(svc.ip), str(svc.osc_port)]
            try:
                device_node = Node.app.create_node_by_name('osc_device', None, args)
                if device_node:
                    device_node._is_browse_device = True  # mark as remote service device
                    device_node.set_visibility('hidden')
                    try:
                        dpg.set_item_pos(device_node.uuid, [-10000, -10000])
                    except Exception:
                        pass
            except Exception as e:
                print(f"OSCWidget._ensure_device_for_service: failed to create device for {self.name}: {e}")
        elif target.target_port != svc.osc_port or target.ip != svc.ip:
            # Update stale device
            print(f"OSCWidget: updating device '{self.name}' port {target.target_port}→{svc.osc_port}, ip {target.ip}→{svc.ip}")
            target.destroy_client()
            target.target_port = svc.osc_port
            target.ip = svc.ip
            target.create_client()

    # --- Hook Method ---
    def _on_registration_complete(self):
        """
        Hook method for subclasses to implement. Called after the node has been
        successfully registered. This is the place to sync initial state like
        value, range, etc., to the registry.
        """
        pass # Default implementation does nothing.

    def cleanup(self):
        """Handles full teardown: stop polling/subscription, OSC cleanup, unregistration."""
        self._teardown()
        OSCSender.cleanup(self)
        OSCReceiver.cleanup(self)

    def post_load_callback(self):
        """Called after ALL nodes and links in all patchers are loaded.
        Re-applies the mode now that all nodes (devices, sources, services) exist."""
        # Backward compat: migrate old boolean proxy values to mode strings
        if hasattr(self, 'mode_option'):
            current = self.mode_option()
            if current is True:
                self.mode_option.widget.set('proxy')
            elif current is False:
                self.mode_option.widget.set('local')

        # Re-apply mode now that all nodes are loaded.
        # This tears down any incorrect state from custom_create (which always
        # registered as 'local') and sets up the correct state.
        self._apply_mode()

    # --- Proxy Polling ---

    def _start_proxy_polling(self):
        """Start background HTTP polling for remote value changes."""
        self._stop_proxy_polling()  # Stop any existing polling
        
        if not self.osc_manager or not self.osc_manager.oscquery_browser:
            return
        if not self.name:
            return

        self._proxy_poll_service = None
        self._proxy_poll_value = None
        self._proxy_poll_has_new = False
        self._proxy_poll_running = True
        self._proxy_poll_thread = threading.Thread(
            target=self._proxy_poll_loop, daemon=True
        )
        self._proxy_poll_thread.start()
        self.add_frame_task()

    def _stop_proxy_polling(self):
        """Stop background HTTP polling."""
        self._proxy_poll_running = False
        if hasattr(self, '_proxy_poll_thread') and self._proxy_poll_thread is not None:
            self._proxy_poll_thread = None
        if hasattr(self, 'has_frame_task') and self.has_frame_task:
            self.remove_frame_tasks()

    def _proxy_poll_loop(self):
        """Background thread: discover service, then fetch remote VALUE periodically."""
        import time
        current_thread = threading.current_thread()
        while getattr(self, '_proxy_poll_running', False) and self._proxy_poll_thread is current_thread:
            svc = getattr(self, '_proxy_poll_service', None)

            # Phase 1: Discover or re-discover the service
            browser = getattr(self.osc_manager, 'oscquery_browser', None)
            if browser:
                current_svc = browser.get_service(self.name)
                if current_svc is None:
                    # Service was removed — clear cache and wait
                    if svc is not None:
                        self._proxy_poll_service = None
                        svc = None
                    time.sleep(2.0)
                    continue
                elif current_svc is not svc or (svc and current_svc.osc_port != svc.osc_port):
                    # Service was (re)discovered or port changed — update
                    self._proxy_poll_service = current_svc
                    svc = current_svc
                    self._proxy_device_needs_update = True
                    print(f"OSCWidget: proxy poll connected to '{self.name}' at {svc.ip}:{svc.http_port} (OSC:{svc.osc_port})")
            elif svc is None:
                time.sleep(2.0)
                continue

            # Phase 2: Poll value
            try:
                if self.address:
                    param = svc.fetch_param(self.address)
                    if param and 'VALUE' in param:
                        raw = param['VALUE']
                        if isinstance(raw, list) and len(raw) == 1:
                            raw = raw[0]
                        self._proxy_poll_value = raw
                        self._proxy_poll_has_new = True
            except Exception:
                # Service may have gone away — reset and retry discovery
                self._proxy_poll_service = None
            time.sleep(0.1)  # ~10 Hz

    def frame_task(self):
        """Main-thread: apply polled value and update device port if needed."""
        import time as _time
        # Update device target port when service (re)connects
        if getattr(self, '_proxy_device_needs_update', False):
            self._proxy_device_needs_update = False
            self._update_device_port()

        if getattr(self, '_proxy_poll_has_new', False):
            self._proxy_poll_has_new = False
            # Suppress poll overwrites briefly after the user moves the proxy,
            # so the OSC send has time to reach the remote and be reflected back.
            last_interact = getattr(self, '_proxy_user_interacted_at', 0)
            if (_time.time() - last_interact) < 0.5:
                return
            value = self._proxy_poll_value
            if value is not None and hasattr(self, 'input'):
                try:
                    current = self.input()
                    if current != value:
                        self.input.widget.set(value, propagate=False)
                        # Output downstream, but only if we haven't received
                        # real-time push data recently (avoids double output)
                        last_push = getattr(self, '_last_push_time', 0)
                        if (time.time() - last_push) > 0.5:
                            self.do_send(value)
                except Exception:
                    pass

    def _update_device_port(self):
        """Update the osc_device's target port to match the current service port."""
        svc = getattr(self, '_proxy_poll_service', None)
        if svc is None:
            return
        target = self.osc_manager.targets.get(self.name)
        if target is None:
            return
        if target.target_port != svc.osc_port or target.ip != svc.ip:
            print(f"OSCWidget: updating device '{self.name}' port {target.target_port}→{svc.osc_port}, ip {target.ip}→{svc.ip}")
            target.destroy_client()
            target.target_port = svc.osc_port
            target.ip = svc.ip
            target.create_client()

    # --- Peer Subscription ---

    def _start_peer_subscription(self):
        """Subscribe to the remote service for OSC push updates.
        Uses the shared refcount registry so osc_receive nodes are not
        disrupted when this widget unsubscribes.
        If the remote server doesn't support /subscribe (e.g. TouchDesigner),
        peer mode still works via direct OSC receiver registration on the
        local osc_device source."""
        self._stop_peer_subscription()

        if not self.osc_manager or not hasattr(self.osc_manager, 'oscquery_browser'):
            return
        svc = self.osc_manager.oscquery_browser.get_service(self.name)
        if svc is None:
            return

        # Ensure the osc_device has a source (listening) port
        source = self.osc_manager.sources.get(self.name)
        if source is None:
            return

        local_port = getattr(source, 'source_port', None)
        if local_port is None:
            return

        local_ip = self._get_local_ip()
        sub_key = (svc.ip, svc.http_port, local_ip, local_port)
        refcounts = OSCReceiveNode._subscription_refcounts

        if sub_key not in refcounts or refcounts[sub_key] == 0:
            # First subscriber for this endpoint — actually send HTTP /subscribe
            try:
                from urllib.request import urlopen
                url = f"http://{svc.ip}:{svc.http_port}/subscribe?ip={local_ip}&port={local_port}"
                urlopen(url, timeout=3)
            except Exception:
                # Server doesn't support /subscribe — peer mode still works via
                # direct OSC if the remote is configured to send to our port.
                pass
            refcounts[sub_key] = 0

        refcounts[sub_key] = refcounts.get(sub_key, 0) + 1
        self._peer_subscribed_service = svc
        self._peer_local_port = local_port
        self._peer_sub_key = sub_key

    def _stop_peer_subscription(self):
        """Decrement subscription refcount; only unsubscribe when last."""
        svc = getattr(self, '_peer_subscribed_service', None)
        if svc is None:
            return

        sub_key = getattr(self, '_peer_sub_key', None)
        refcounts = OSCReceiveNode._subscription_refcounts

        if sub_key and sub_key in refcounts:
            refcounts[sub_key] -= 1
            if refcounts[sub_key] <= 0:
                # Last subscriber — actually send HTTP /unsubscribe
                del refcounts[sub_key]
                local_port = getattr(self, '_peer_local_port', None)
                if local_port is not None:
                    try:
                        local_ip = self._get_local_ip()
                        from urllib.request import urlopen
                        url = f"http://{svc.ip}:{svc.http_port}/unsubscribe?ip={local_ip}&port={local_port}"
                        urlopen(url, timeout=2)
                    except Exception:
                        pass

        self._peer_subscribed_service = None
        self._peer_local_port = None
        self._peer_sub_key = None

    @staticmethod
    def _get_local_ip():
        """Get the local IP address of this machine."""
        import socket as _socket
        try:
            s = _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM)
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except Exception:
            return "127.0.0.1"

    def _notify_peers(self, osc_address, value):
        """Push a value change to all subscribed peer clients via the host's OSCQueryServer."""
        if not self.osc_manager or not osc_address:
            return
        # Only local widgets should push to peers
        if hasattr(self, 'mode_option') and self.mode_option() != 'local':
            return
        # Find the OSCQueryServer for the service this widget belongs to
        svc_name = self.osc_manager.get_service_name_for_editor(self.my_editor) if hasattr(self, 'my_editor') and self.my_editor else None
        if svc_name and svc_name in self.osc_manager.service_registries:
            _, srv = self.osc_manager.service_registries[svc_name]
            if srv and hasattr(srv, 'notify_subscribers'):
                srv.notify_subscribers(osc_address, value)

    # --- Mode Combo Setup ---

    def _setup_mode_combo(self):
        """Configure backward compat for the mode combo (combo_items set in __init__)."""
        if hasattr(self, 'mode_option'):
            # Backward compat: old saved patches stored this as 'proxy' (checkbox, bool)
            self.mode_option.name_archive = ['proxy']

    def patcher_name_changed(self, old_name, new_name):
        """Called by the editor when the patcher is saved under a new name."""
        if hasattr(self, 'mode_option') and hasattr(self, 'target_name_property'):
            if self.mode_option() != 'local':
                # If we are a proxy, and we were specifically tracking the old patcher's service name,
                # auto-update to the new patcher's service name so we don't disconnect.
                if self.target_name_property() == old_name:
                    self.target_name_property.set(new_name)

    # --- Change Handlers ---

    def name_changed(self, force=False):
        """
        Called when the user edits the name property on THIS node.
        It disconnects from the old source and tries to connect to the new one.
        """
        # This logic comes from the original OSCReceiver.name_changed
        if self.source_name_property is not None:
            new_name = any_to_string(self.source_name_property())
            if new_name != self.name or force:
                # Capture the old path BEFORE updating self.name
                old_path_components = None
                if isinstance(self, OSCRegistrableMixin):
                    old_path_components = self._get_registry_path_components()

                # Disconnect from the current source if there is one
                if self.source is not None:
                    self.osc_manager.unregister_receive_node(self)

                # Update internal name and try to find the new source
                self.name = new_name
                self.find_source_node(self.name)  # This will re-register with the manager under the new source

                # Update the registry path
                if isinstance(self, OSCRegistrableMixin):
                    self._update_registration(old_path_components=old_path_components)
            self.update_output_label()
            if isinstance(self, Node):
                self.unparsed_args = [str(self.name), str(self.address)]

    def update_output_label(self):
        if hasattr(self, 'output'):
            # Build the full path for reference
            if len(self.address) > 0 and self.address[0] == '/':
                full_label = self.name + self.address
            else:
                full_label = self.name + '/' + self.address

            # Check OSCQuery registry for custom SHORT_NAME first
            short_name = None
            if hasattr(self, 'osc_manager') and self.osc_manager and hasattr(self.osc_manager, 'registry'):
                try:
                    if hasattr(self, '_get_registry_path_components'):
                        path_comps = self._get_registry_path_components()
                        param_container = self.osc_manager.registry.get_registry_container_for_path(path_comps)
                        if param_container and 'SHORT_NAME' in param_container:
                            short_name = param_container['SHORT_NAME']
                except Exception:
                    pass

            if short_name is not None:
                self.output.set_label(short_name)
                return

            # Extract a sensible shortened label
            segments = [s for s in full_label.split('/') if s]
            
            if not segments:
                self.output.set_label(full_label)
                return

            leaf = segments[-1]
            
            # Look for the right-most integer in the preceding segments
            int_idx = -1
            for i in range(len(segments) - 2, -1, -1):
                if segments[i].lstrip('-').isdigit():
                    int_idx = i
                    break
                    
            if int_idx != -1:
                # We found an integer index. Include the context right before it if it exists.
                # e.g., ['eos', 'chan', '1', 'param', 'intensity'] -> 'chan/1/intensity'
                if int_idx > 0:
                    short_label = f"{segments[int_idx-1]}/{segments[int_idx]}/{leaf}"
                else:
                    short_label = f"{segments[int_idx]}/{leaf}"
            else:
                # No integer found, default to last two segments: e.g., 'reverb/wet'
                if len(segments) > 2:
                    short_label = '/'.join(segments[-2:])
                else:
                    short_label = '/'.join(segments)
                    
            self.output.set_label(short_label)

    def address_changed(self):
        """
        Handles changes to the node's OSC address, ensuring the registry is
        updated correctly.
        """
        address_property = None
        if hasattr(self, 'source_address_property'):
            address_property = self.source_address_property
        elif hasattr(self, 'target_address_property'):
            address_property = self.target_address_property

        if address_property is None:
            return

        new_address = any_to_string(address_property())

        if new_address != self.address:
            # 1. CAPTURE the old path components BEFORE changing the state.
            old_path_components = self._get_registry_path_components()

            # 2. CHANGE the internal state.
            # This is the logic that was in the base OSCReceiver/OSCSender.
            if self.source is not None:
                self.source.unregister_receive_node(self)  # For receivers
            elif self.target is not None:
                self.target.unregister_send_node(self)  # For senders

            self.address = new_address if new_address.startswith('/') else '/' + new_address

            # Re-register with the source/target under the new address
            if self.source is not None:
                self.source.register_receive_node(self)
            elif self.target is not None:
                self.target.register_send_node(self)

            # 3. UPDATE the registry, passing in the captured old path.
            self._update_registration(old_path_components=old_path_components)

        self.update_output_label()

    # --- Implement one of the abstract methods from the mixin ---

    def _get_registry_path_components(self) -> list:
        # # Assumes `self.get_patcher_path` exists because self is a Node instance.
        return [self.get_patcher_path(), self.name, self.address]


    # The second abstract method, _create_registry_entry, is intentionally
    # left for the final concrete classes (OSCValueNode, etc.) to implement.

    def preprocess_args(self, args):
        # if this widget is a virtual control for a remote parameter, then it should have a target name and address
        # this can be either selected from an OSCQuery Json based menu or explicitly
        # if explicitly, then the OSCTarget must already exist, and name will be supplied as an argument
        # so if an argument corresponds to an existing OSCTarget, then it is a target name
        # if target name is supplied, then the address must be supplied as well (but could be resolved by OSCQuery also
        # if an argument corresponds to an existing OSCSource, then it is a source name
        # if source name is supplied, then the address must be supplied as well
        # default source name is root_patcher source node (create if it doesn't exist?)

        # where a Widget is bidirectional,
        # what is the relationship between send path and receive path?


        target_name = None
        receive_name = None
        target_path = None
        send_path = None
        for index in range(len(args)):
            arg, t = decode_arg(args, index)
            if t == str:
                if arg in self.osc_manager.targets:
                    target_name = arg
                elif arg in self.osc_manager.sources:
                    source_name = arg
                else:
                    if target_name is not None:
                        target_path = arg

    def get_registry_container(self):
        registry, _ = self._get_registry()
        if registry is None:
            return
        if hasattr(self, 'get_patcher_path'):
            patcher_path = self.get_patcher_path()
            return registry.get_param_registry_container_for_path([patcher_path, self.name, self.address])
        return None

    def mode_changed(self):
        """Called when the user switches the mode combo. Delegates to _apply_mode."""
        self._apply_mode()

    def update_value_in_registry(self):
        """
        Updates the value for this widget's path in the OSCQueryRegistry.
        It calls the abstract _get_registry_value to get the current value.
        Also notifies any subscribed peers via the host's OSCQueryServer.
        """
        if self.osc_manager and self.path:
            registry, _ = self._get_registry()
            if registry is None:
                return
            current_value = self._get_registry_value()
            if current_value is not None:
                registry.set_value_for_path(self.path, current_value)
                # Notify subscribed peers via OSCQueryServer
                self._notify_peers(self.address, current_value)

    def _update_registry_value_only(self):
        """Update the registry value WITHOUT notifying peers.
        Used by receive() to avoid feedback loops — the value already
        came from the network, so re-notifying would create a cycle."""
        if self.osc_manager and self.path:
            registry, _ = self._get_registry()
            if registry is None:
                return
            current_value = self._get_registry_value()
            if current_value is not None:
                registry.set_value_for_path(self.path, current_value)

    def _get_registry_value(self):
        """
        Abstract method. Concrete widget nodes (OSCValueNode, OSCToggleNode, etc.)
        must implement this to return their current value for the registry.
        """
        raise NotImplementedError("Concrete widget class must implement _get_registry_value")

    # def update_source_name_state(self, new_source_name: str):
    #     print('OSCWidget update_source_name_state')
    #     OSCSource.update_source_name_state(self, new_source_name)
    #     self.update_output_label()


class OSCValueNode(ValueNode, OSCWidget):
    @staticmethod
    def factory(name, data, args=None):
        node = OSCValueNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        # Pre-initialize NumericValueNode attributes for numeric types
        base_name = label.split('_')[-1] if label else ''
        if base_name in ('slider', 'float', 'int', 'knob'):
            self.min = None
            self.max = None
            self.start_value = None
            self.format = '%.3f'
            self.min_property = None
            self.max_property = None
            self.speed_property = None
            self.format_property = None
        ValueNode.__init__(self, label, data, args)
        OSCWidget.__init__(self, label, data, args)

        self.target_name_property = self.add_option('target name', widget_type='text_input', default_value=self.name, callback=self.name_changed)
        self.target_address_property = self.add_option('address', widget_type='text_input', default_value=self.address, callback=self.address_changed)
        self.source_name_property = self.target_name_property
        self.source_address_property = self.target_address_property
        if label == 'osc_string':
            self.space_replacement = self.add_option('replace spaces in osc messages', widget_type='checkbox',
                                                   default_value=True)
        self.mode_option = self.add_option('mode', widget_type='combo', default_value='local', callback=self.mode_changed)
        self.mode_option.widget.combo_items = ['local', 'proxy', 'peer']
        self._registerable_init()

    def setup_specific_ui(self, args):
        """Dispatch to the correct concrete ValueNode subclass's setup."""
        base_name = self.label.split('_')[-1] if self.label else ''
        if base_name == 'slider':
            SliderNode.setup_specific_ui(self, args)
        elif base_name == 'float':
            FloatNode.setup_specific_ui(self, args)
        elif base_name == 'int':
            IntNode.setup_specific_ui(self, args)
        elif base_name == 'knob':
            KnobNode.setup_specific_ui(self, args)
        elif base_name in ('string', 'message', 'list'):
            StringNode.setup_specific_ui(self, args)
        elif base_name == 'text':
            TextEditorNode.setup_specific_ui(self, args)
        else:
            StringNode.setup_specific_ui(self, args)

    def create_numeric_options(self):
        """Delegate to NumericValueNode for slider/float/int/knob types."""
        NumericValueNode.create_numeric_options(self)

    def options_changed(self):
        """Delegate to the appropriate parent class for options handling."""
        base_name = self.label.split('_')[-1] if self.label else ''
        if base_name in ('string', 'message', 'list', 'text'):
            ValueNode.options_changed(self)
            if hasattr(self, 'grow_option') and self.grow_option:
                self.grow_mode = self.grow_option()
        else:
            NumericValueNode.options_changed(self)

    def _create_registry_entry(self, path_components: list) -> str:
        """
        This is the only piece of registration logic specific to this node class.
        """
        registry, _ = self._get_registry()
        widget_type = self.input.widget.widget
        if widget_type in ['drag_float', 'slider_float', 'knob_float', 'input_float']:
            return registry.add_float_to_registry(path_components)
        elif widget_type in ['drag_int', 'slider_int', 'input_int']:
            return registry.add_int_to_registry(path_components)
        elif widget_type in ['text_input', 'text_editor']:
            result = registry.add_string_to_registry(path_components)
            # Tag osc_message so the browser creates the right node type
            if self.label == 'osc_message':
                param = registry.get_param_registry_container_for_path(path_components)
                if param is not None:
                    param['WIDGET'] = 'message'
            return result
        elif widget_type in ['checkbox']:
            return registry.add_bool_to_registry(path_components)
        return None, ''  # Return None on failure

    def _on_registration_complete(self):
        """
               This hook is called automatically by OSCWidget.custom_create.
               We use it to sync our initial widget state to the registry.
               """
        if self.osc_manager and self.path:
            # Update the initial value in the registry
            self.update_value_in_registry()

            # Additionally, sync metadata like range
            registry, _ = self._get_registry()
            if registry:
                param_container = registry.get_param_registry_container_for_path(self.path)
                if param_container and 'RANGE' in param_container:
                    # Assuming input.widget has min/max attributes
                    if hasattr(self.input.widget, 'min') and hasattr(self.input.widget, 'max'):
                        param_container['RANGE'] = [{'MIN': self.input.widget.min, 'MAX': self.input.widget.max}]

    def update_registry_range(self):
        registration = self.get_registry_container()
        if registration is not None:
            if 'RANGE' in registration:
                registration['RANGE'] = [{'MIN': self.input.widget.min, 'MAX': self.input.widget.max}]

    def _get_registry_value(self):
        """Returns the current value from the DPG widget."""
        return self.input()

    def receive(self, data, address=None):
        # Suppress echo from our own send
        if getattr(self, '_suppress_next_receive', False):
            self._suppress_next_receive = False
            return
        data = any_to_list(data)

        if self.label not in ['osc_string', 'osc_message']:
            if len(data) > 0 and isinstance(data[0], str) and data[0].startswith('/'):
                return
        if self.label == 'osc_string':
            data = any_to_string(data)
            if self.space_replacement():
                data = data.replace('_', ' ')
        self.inputs[0].receive_data(data)
        ValueNode.execute(self)
        # Update registry directly — do NOT call _notify_peers() since
        # this value arrived from the network (re-notifying creates a loop)
        self._update_registry_value_only()
        # Mark push arrival time to suppress duplicate poll output
        self._last_push_time = time.time()

    def variable_update(self):
        if self.variable is not None:
            data = self.variable.get_value()
            self.input.set(data, propagate=False)
            t = type(data)
            if t not in [str, int, float, bool, np.int64, np.double]:
                data = list(data)
                data, homogenous, types = list_to_hybrid_list(data)
            if self.label == 'osc_message' and t == str:
                data = data.split(' ')
                data, homogenous, types = list_to_hybrid_list(data)
            elif self.label == 'osc_string':
                data = any_to_string(data)
                if self.space_replacement():
                    data = data.replace(' ', '_')
            if data is not None:
                if self.target and self.address != '':
                    self.target.send_message(self.address, data)
        self.update(propagate=False)

    def custom_create(self, from_file):
        ValueNode.custom_create(self, from_file)
        OSCWidget.custom_create(self, from_file)

    def post_load_callback(self):
        OSCWidget.post_load_callback(self)

    def cleanup(self):
        OSCWidget.cleanup(self)

    def execute(self):
        import time as _time
        ValueNode.execute(self)
        data = dpg.get_value(self.value)
        t = type(data)
        if t not in [str, int, float, bool, np.int64, np.double]:
            data = list(data)
            data, homogenous, types = list_to_hybrid_list(data)
        if self.label == 'osc_message' and t == str:
            data = data.split(' ')
            data, homogenous, types = list_to_hybrid_list(data)
        elif self.label == 'osc_string':
            data = any_to_string(data)
            if hasattr(self, 'space_replacement') and self.space_replacement():
                data = data.replace(' ', '_')
        if data is not None:
            # Mark interaction time so proxy polling doesn't immediately overwrite
            self._proxy_user_interacted_at = _time.time()
            self.update_value_in_registry()
            # Ensure we have a target to send to
            if self.target is None and hasattr(self, 'name') and self.name:
                self.find_target_node(self.name)
            if self.target and self.address != '':
                self._suppress_next_receive = True
                self.target.send_message(self.address, data)

class OSCButtonNode(ButtonNode, OSCWidget):
    @staticmethod
    def factory(name, data, args=None):
        node = OSCButtonNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        ButtonNode.__init__(self, label, data, args)
        OSCWidget.__init__(self, label, data, args)

        self.target_name_property = self.add_option('target name', widget_type='text_input', default_value=self.name, callback=self.name_changed)
        self.target_address_property = self.add_option('address', widget_type='text_input', default_value=self.address, callback=self.address_changed)
        self.source_name_property = self.target_name_property
        self.source_address_property = self.target_address_property
        self.mode_option = self.add_option('mode', widget_type='combo', default_value='local', callback=self.mode_changed)
        self.mode_option.widget.combo_items = ['local', 'proxy', 'peer']
        self._registerable_init()

    def _create_registry_entry(self, path_components: list) -> str:
        return self._get_registry()[0].add_button_to_registry(path_components)

    def _get_registry_value(self):
        """TYPE N (null/impulse) has no value."""
        return None

    def update_value_in_registry(self):
        """No-op for stateless buttons."""
        pass

    def _setup_remote(self, mode):
        """Buttons have no VALUE to poll. Just ensure the device exists and
        optionally subscribe for peer (push) updates."""
        self._ensure_device_for_service()
        # No proxy polling — TYPE N parameters are stateless impulses.
        if mode == 'peer':
            self._start_peer_subscription()

    def receive(self, data, address=None):
        # Suppress echo from our own send
        if getattr(self, '_suppress_next_receive', False):
            self._suppress_next_receive = False
            return
        data = any_to_list(data)
        # TYPE N (null/impulse) — any message triggers the button
        if len(data) == 0:
            ButtonNode.execute(self)
            return
        if type(data[0]) == str:
            if data[0][0] == '/':
                return
        ButtonNode.execute(self)

    def custom_create(self, from_file):
        ButtonNode.custom_create(self, from_file)
        OSCWidget.custom_create(self, from_file)

    def post_load_callback(self):
        OSCWidget.post_load_callback(self)

    def cleanup(self):
        OSCWidget.cleanup(self)

    def frame_task(self):
        """Buttons have no polled value — only run ButtonNode's frame_task."""
        ButtonNode.frame_task(self)
        # Update device port if service reconnected (from proxy polling infra)
        if getattr(self, '_proxy_device_needs_update', False):
            self._proxy_device_needs_update = False
            self._update_device_port()

    def execute(self):
        ButtonNode.execute(self)
        self.update_value_in_registry()
        if self.target and self.address != '':
            # Suppress the echo that will come back from the relay
            self._suppress_next_receive = True
            # TYPE N (null/impulse) — send address with no arguments
            self.target.send_message(self.address, None)


class OSCToggleNode(ToggleNode, OSCWidget):
    @staticmethod
    def factory(name, data, args=None):
        node = OSCToggleNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        ToggleNode.__init__(self, label, data, args)
        OSCWidget.__init__(self, label, data, args)
        self.target_name_property = self.add_option('target name', widget_type='text_input', default_value=self.name, callback=self.name_changed)
        self.target_address_property = self.add_option('address', widget_type='text_input', default_value=self.address, callback=self.address_changed)
        self.source_name_property = self.target_name_property
        self.source_address_property = self.target_address_property
        self.mode_option = self.add_option('mode', widget_type='combo', default_value='local', callback=self.mode_changed)
        self.mode_option.widget.combo_items = ['local', 'proxy', 'peer']
        self._registerable_init()

    def _get_registry_value(self):
        """Returns the current boolean state of the toggle."""
        return self.input()

    def _create_registry_entry(self, path_components: list) -> str:
        return self._get_registry()[0].add_bool_to_registry(path_components)

    def _on_registration_complete(self):
        """
               This hook is called automatically by OSCWidget.custom_create.
               We use it to sync our initial widget state to the registry.
               """
        if self.osc_manager and self.path:
            # Update the initial value in the registry
            self.update_value_in_registry()

            # Additionally, sync metadata like range
            registry, _ = self._get_registry()
            if registry:
                param_container = registry.get_param_registry_container_for_path(self.path)


    def receive(self, data, address):
        # Suppress echo from our own send
        if getattr(self, '_suppress_next_receive', False):
            self._suppress_next_receive = False
            return
        data = any_to_list(data)
        if len(data) > 0 and isinstance(data[0], str) and data[0].startswith('/'):
            return
        self.value = any_to_bool(data)
        # Set widget without triggering the checkbox callback
        self.input.set(self.value, propagate=False)
        # Output the value directly — do NOT call execute() to avoid re-sending OSC
        self.output.send(self.value)
        self._update_registry_value_only()

    def custom_create(self, from_file):
        ToggleNode.custom_create(self, from_file)
        OSCWidget.custom_create(self, from_file)

    def post_load_callback(self):
        OSCWidget.post_load_callback(self)

    def cleanup(self):
        OSCWidget.cleanup(self)

    def execute(self):
        ToggleNode.execute(self)
        self.update_value_in_registry()
        if self.target and self.address != '':
            self._suppress_next_receive = True
            self.target.send_message(self.address, self.value)


class OSCMenuNode(MenuNode, OSCWidget):
    @staticmethod
    def factory(name, data, args=None):
        node = OSCMenuNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        # HOW TO HANDLE VARIABLE NUMBER OF SOURCE / TARGET / ADDRESS ARGS before the non-osc version args?
        # ASSESS FIRST 4 ARGS, IF ARGS ARE ACTUAL SOURCE OR TARGET NAMES, WE KNOW WHAT TO DO WITH THEM
        MenuNode.__init__(self, label, data, args)
        OSCWidget.__init__(self, label, data, args)
        # n.b. if we do not explicitly list a source, then this fails
        # because MenuNode removes the first 2 arguments if osc_menu
        self.target_name_property = self.add_option('target name', widget_type='text_input', default_value=self.name, callback=self.name_changed)
        self.target_address_property = self.add_option('address', widget_type='text_input', default_value=self.address, callback=self.address_changed)
        self.source_name_property = self.target_name_property
        self.source_address_property = self.target_address_property
        self.mode_option = self.add_option('mode', widget_type='combo', default_value='local', callback=self.mode_changed)
        self.mode_option.widget.combo_items = ['local', 'proxy', 'peer']
        self._registerable_init()

    def _get_registry_value(self):
        """Returns the currently selected choice from the menu."""
        return self.choice()

    def _create_registry_entry(self, path_components: list) -> str:
        return self._get_registry()[0].add_string_menu_to_registry(path_components)

    def _on_registration_complete(self):
        """Syncs the initial menu state to the registry."""
        if self.osc_manager and self.path:
            # Update the initial selected value
            self.update_value_in_registry()

            # Update the list of available choices
            registry, _ = self._get_registry()
            if registry:
                param_container = registry.get_param_registry_container_for_path(self.path)
                if param_container:
                    param_container['VALS'] = self.choices

    def receive(self, data, address):
        # Suppress echo from our own send
        if getattr(self, '_suppress_next_receive', False):
            self._suppress_next_receive = False
            return
        data = any_to_list(data)
        if len(data) > 0 and isinstance(data[0], str) and data[0].startswith('/'):
            return
        self.choice.set(data)
        self.set_choice_internal()

    def custom_create(self, from_file):
        MenuNode.custom_create(self, from_file)
        OSCWidget.custom_create(self, from_file)

    def post_load_callback(self):
        OSCWidget.post_load_callback(self)

    def cleanup(self):
        OSCWidget.cleanup(self)

    def execute(self):
        import time as _time
        MenuNode.execute(self)
        self.update_value_in_registry()
        self._proxy_user_interacted_at = _time.time()
        if self.target and self.address != '':
            self._suppress_next_receive = True
            self.target.send_message(self.address, self.choice())

    def frame_task(self):
        """Apply polled remote value to the choice combo (not self.input)."""
        import time as _time
        # Update device target port when service (re)connects
        if getattr(self, '_proxy_device_needs_update', False):
            self._proxy_device_needs_update = False
            self._update_device_port()

        if getattr(self, '_proxy_poll_has_new', False):
            self._proxy_poll_has_new = False
            # Suppress poll overwrites briefly after the user changes the menu,
            # so the OSC send has time to reach the remote and be reflected back.
            last_interact = getattr(self, '_proxy_user_interacted_at', 0)
            if (_time.time() - last_interact) < 0.5:
                return
            value = self._proxy_poll_value
            if value is not None:
                try:
                    current = self.choice()
                    str_value = any_to_string(value)
                    if current != str_value:
                        self.choice.set(str_value)
                        self.set_choice_internal()
                except Exception:
                    pass


class OSCRadioButtonsNode(RadioButtonsNode, OSCWidget):
    @staticmethod
    def factory(name, data, args=None):
        node = OSCRadioButtonsNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        RadioButtonsNode.__init__(self, label, data, args)
        OSCWidget.__init__(self, label, data, args)
        self.target_name_property = self.add_option('target name', widget_type='text_input', default_value=self.name, callback=self.name_changed)
        self.target_address_property = self.add_option('address', widget_type='text_input', default_value=self.address, callback=self.address_changed)
        self.source_name_property = self.target_name_property
        self.source_address_property = self.target_address_property
        self.mode_option = self.add_option('mode', widget_type='combo', default_value='local', callback=self.mode_changed)
        self.mode_option.widget.combo_items = ['local', 'proxy', 'peer']
        self._registerable_init()

    def _get_registry_value(self):
        """Returns the currently selected choice from the menu."""
        return self.radio_group()

    def _create_registry_entry(self, path_components: list) -> str:
        return self._get_registry()[0].add_string_menu_to_registry(path_components)

    def custom_create(self, from_file):
        RadioButtonsNode.custom_create(self, from_file)
        OSCWidget.custom_create(self, from_file)
        registration = self.get_registry_container()
        if registration is not None:
            registration['VALUE'] = [self.radio_group.widget.value]

    def post_load_callback(self):
        OSCWidget.post_load_callback(self)

    def cleanup(self):
        OSCWidget.cleanup(self)

    def receive(self, data, address):
        # Suppress echo from our own send
        if getattr(self, '_suppress_next_receive', False):
            self._suppress_next_receive = False
            return
        data = any_to_list(data)
        if len(data) > 0 and isinstance(data[0], str) and data[0].startswith('/'):
            return
        value = any_to_int(data)
        self.radio_group.set(value)
        RadioButtonsNode.execute(self)

    def execute(self):
        RadioButtonsNode.execute(self)
        self.update_value_in_registry()
        if self.target and self.address != '':
            self._suppress_next_receive = True
            self.target.send_message(self.address, self.radio_group())


# ---------------------------------------------------------------------------
# OSCVectorNode — multi-value OSC widget (ff, fff, ffff, ii, etc.)
# ---------------------------------------------------------------------------

class OSCVectorNode(Node, OSCWidget):
    """
    Grid of drag-float/int widgets bound to a single OSC address.
    Sends all component values as a flat list when any component changes.
    Receives multi-value OSC messages and distributes to the grid.

    Usage:
        osc_vector service /address rows cols
        osc_vector td /my_effect/Controls/Myxy 1 2
        osc_vector td /my_effect/Controls/My3d 1 3
        osc_vector td /data 4 3        ← 4 rows × 3 columns = 12 values
    """

    MAX_ROWS = 64

    @staticmethod
    def factory(name, data, args=None):
        node = OSCVectorNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)

        # --- Parse args: [service_name, address, rows, cols] ---
        self.rows = 1
        self.cols = 1
        self.component_widget_width = 50
        self.format = '%.3f'

        # OSC args are consumed by OSCWidget.__init__, but we need to extract
        # rows/cols from remaining args BEFORE calling it.
        # Args layout: [name, address, rows, cols] or [address, rows, cols] etc.
        remaining_args = list(args) if args else []

        # Strip OSC-relevant args (name/address) — they start with '/' or are strings
        osc_args = []
        dim_args = []
        for a in remaining_args:
            if isinstance(a, str) and (a.startswith('/') or not a.isdigit()):
                osc_args.append(a)
            else:
                dim_args.append(a)

        if len(dim_args) >= 1:
            try:
                self.rows = int(dim_args[0])
            except (ValueError, TypeError):
                pass
        if len(dim_args) >= 2:
            try:
                self.cols = int(dim_args[1])
            except (ValueError, TypeError):
                pass

        self.cols = max(1, min(self.cols, 16))
        self.rows = max(1, min(self.rows, self.MAX_ROWS))

        OSCWidget.__init__(self, label, data, osc_args)

        # --- OSC options ---
        self.target_name_property = self.add_option('target name', widget_type='text_input', default_value=self.name, callback=self.name_changed)
        self.target_address_property = self.add_option('address', widget_type='text_input', default_value=self.address, callback=self.address_changed)
        self.source_name_property = self.target_name_property
        self.source_address_property = self.target_address_property
        self.mode_option = self.add_option('mode', widget_type='combo', default_value='local', callback=self.mode_changed)
        self.mode_option.widget.combo_items = ['local', 'proxy', 'peer']
        self._registerable_init()

        # --- Grid UI ---
        self.input = self.add_input('in', triggers_execution=True, trigger_button=True)
        self.input.bang_repeats_previous = False

        self.component_properties = []
        kwargs = {'columns': self.cols}
        for i in range(self.MAX_ROWS):
            cp = self.add_input('[' + str(i) + ']', widget_type='drag_float_n',
                               widget_width=self.component_widget_width,
                               callback=self.component_changed, **kwargs)
            self.component_properties.append(cp)

        self.output = self.add_output('out')

        # --- Options ---
        self.rows_option = self.add_option('rows', widget_type='drag_int', default_value=self.rows, callback=self.rows_changed)
        self.cols_option = self.add_option('columns', widget_type='drag_int', default_value=self.cols, callback=self.cols_changed)
        self.format_option = self.add_option('number format', widget_type='text_input', default_value=self.format, callback=self.format_changed)
        self.width_option = self.add_option('width', widget_type='drag_int', default_value=self.component_widget_width, callback=self.width_changed)

        self.first_component_input_index = -1

    # --- Custom create / lifecycle ---

    def custom_create(self, from_file):
        self._update_row_visibility()
        self.first_component_input_index = self.component_properties[0].input_index
        OSCWidget.custom_create(self, from_file)

    def post_load_callback(self):
        OSCWidget.post_load_callback(self)

    def cleanup(self):
        OSCWidget.cleanup(self)

    # --- Save / Load overrides ---

    def store_properties(self, node_container):
        """Save only the active rows (not all 64) plus properties and options."""
        properties_container = {}
        property_number = 0

        # Save only active row inputs (the first self.rows component properties)
        for i in range(self.rows):
            cp = self.component_properties[i]
            input_container = {}
            if cp.save(input_container):
                properties_container[property_number] = input_container
                property_number += 1

        # Save the 'in' input if it has a widget
        if self.input.widget is not None:
            input_container = {}
            if self.input.save(input_container):
                properties_container[property_number] = input_container
                property_number += 1

        # Save properties (non-input, non-option)
        for _property in self.properties:
            property_container = {}
            _property.save(property_container)
            properties_container[property_number] = property_container
            property_number += 1

        # Save options
        for _option in self.options:
            option_container = {}
            _option.save(option_container)
            properties_container[property_number] = option_container
            property_number += 1

        if property_number > 0:
            node_container['properties'] = properties_container
        self.save_custom(node_container)

    def save_custom(self, container):
        """Keep the init string in sync with current rows/cols."""
        # Rebuild unparsed_args so the init string reflects the current dimensions.
        # Original args: [service_name, /address, rows, cols]
        # The OSC args (name, address) are non-digit strings; dims are digit strings.
        osc_args = []
        if self.unparsed_args:
            for a in self.unparsed_args:
                if isinstance(a, str) and (a.startswith('/') or not a.isdigit()):
                    osc_args.append(a)
        self.unparsed_args = osc_args + [str(self.rows), str(self.cols)]

    def load_custom(self, container):
        """Ensure row visibility is updated after properties are restored."""
        # restore_properties already fired rows_changed/cols_changed via callbacks,
        # but just in case, re-sync visibility from the current self.rows.
        self._update_row_visibility()

    # --- Row/column management ---

    def _update_row_visibility(self):
        for i in range(self.MAX_ROWS):
            if i < self.rows:
                dpg.show_item(self.component_properties[i].uuid)
                for uuid in self.component_properties[i].widget.uuids:
                    dpg.show_item(uuid)
            else:
                dpg.hide_item(self.component_properties[i].uuid)
                for uuid in self.component_properties[i].widget.uuids:
                    dpg.hide_item(uuid)

    def rows_changed(self):
        self.rows = max(1, min(int(self.rows_option()), self.MAX_ROWS))
        self._update_row_visibility()

    def cols_changed(self):
        new_cols = max(1, min(int(self.cols_option()), 16))
        if new_cols != self.cols:
            self.cols = new_cols
            # Column count changes require recreating the widgets — display a note
            print(f"osc_vector: Column count changed to {self.cols}. Restart the node to apply.")

    def format_changed(self):
        self.format = self.format_option()
        for i in range(self.MAX_ROWS):
            for uuid in self.component_properties[i].widget.uuids:
                dpg.configure_item(uuid, format=self.format)

    def width_changed(self):
        width = self.width_option()
        for i in range(self.MAX_ROWS):
            for uuid in self.component_properties[i].widget.uuids:
                dpg.configure_item(uuid, width=width)

    # --- Data flow ---

    def component_changed(self):
        """Called when any drag widget is edited by the user."""
        import time as _time
        self._proxy_user_interacted_at = _time.time()

        values = self._collect_values()
        self.output.send(values)

        # Send via OSC
        if self.target and self.address != '':
            self._suppress_next_receive = True
            self.target.send_message(self.address, values)

    def _collect_values(self):
        """Gather all component values into a flat list."""
        values = []
        for i in range(self.rows):
            row_val = self.component_properties[i]()
            if isinstance(row_val, (list, tuple)):
                values.extend(row_val)
            else:
                values.append(row_val)
        return values

    def _distribute_values(self, flat_values):
        """Set the grid widgets from a flat list of values."""
        idx = 0
        for i in range(self.rows):
            row_data = []
            for j in range(self.cols):
                if idx < len(flat_values):
                    row_data.append(any_to_float(flat_values[idx]))
                else:
                    row_data.append(0.0)
                idx += 1
            self.component_properties[i].widget.set(row_data, propagate=False)

    def receive(self, data, address=None):
        """Receive multi-value OSC message and distribute to grid."""
        # Suppress echo from our own send
        if getattr(self, '_suppress_next_receive', False):
            self._suppress_next_receive = False
            return
        data = any_to_list(data)
        if len(data) > 0 and isinstance(data[0], str) and data[0].startswith('/'):
            return
        self._distribute_values(data)
        values = self._collect_values()
        self.output.send(values)

    def execute(self):
        """Handle input from the 'in' port."""
        if self.input.fresh_input:
            data = self.input()
            data = any_to_list(data)
            if isinstance(data, str) and data == 'bang':
                values = self._collect_values()
                self.output.send(values)
                return
            self._distribute_values(data)
            values = self._collect_values()
            self.output.send(values)

            # Send via OSC
            if self.target and self.address != '':
                self._suppress_next_receive = True
                self.target.send_message(self.address, values)

    # --- Registry ---

    def _create_registry_entry(self, path_components: list) -> str:
        registry, _ = self._get_registry()
        if registry is None:
            return None
        total = self.rows * self.cols
        values = self._collect_values()
        # Pad values if needed
        while len(values) < total:
            values.append(0.0)
        return registry.add_multi_float_to_registry(
            path_components,
            count=total,
            values=values,
            dimensions=[self.rows, self.cols],
        )

    def _on_registration_complete(self):
        """Sync initial widget values to the registry."""
        self.update_value_in_registry()

    def _get_registry_value(self):
        return self._collect_values()

    def update_value_in_registry(self):
        registration = self.get_registry_container()
        if registration is not None:
            registration['VALUE'] = self._collect_values()


class ValueRouterNode(Node, OSCBase):
    """Route each entry of a list of values - pc_regions' 'region values',
    say - to its own OSC address or to the outlet, scaled and thresholded
    channel by channel.

    'values' takes a list or array, or pc_regions' 'cloud' frame (whose
    region names then appear in the editor and in the default addresses).
    Each index is a channel. 'index' picks the channel the editor shows;
    every editor field below it belongs to that channel, and changing
    'index' loads that channel's settings into them.

    Per channel:
      destination  off / osc / outlet / osc + outlet
      target       an osc_target's name (as osc_send takes it)
      address      the OSC address, and the name it goes out under on 'out'
      in min / in max -> out min / out max
                   linear scaling; 'clamp' keeps the result inside out min..max
      threshold    with 'threshold mode' gate, an input value below it is
                   sent as out min; with subtract, it is taken off the
                   input first and anything below zero becomes zero, so
                   in min / in max are measured above the threshold
    The processing is, gate:     raw < threshold ? out min : scale(raw)
                       subtract: scale(max(raw - threshold, 0))

    'out' sends 'address value' for every channel whose destination includes
    the outlet, so route can split them by address. 'processed' sends the
    whole array, every channel processed (destination aside), each time a
    list arrives. With 'send on change' (option) a channel is only sent when
    its processed value has changed.

    The channel settings are saved in the patch."""

    DESTINATIONS = ['off', 'osc', 'outlet', 'osc + outlet']
    THRESHOLD_MODES = ['gate', 'subtract']
    FIELDS = ('destination', 'target', 'address', 'in min', 'in max',
              'out min', 'out max', 'clamp', 'threshold', 'threshold mode')
    SUMMARY_LIMIT = 16
    LIVE_INTERVAL = 0.1      # seconds between updates of the live readout

    @staticmethod
    def factory(name, data, args=None):
        return ValueRouterNode(name, data, args)

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)
        self.channels = {}           # index -> settings dict
        self._last_sent = {}         # index -> last value sent (send on change)
        self._names = []
        self._raw = None
        self._live_time = 0.0
        self._quiet = False          # True while the editor is being filled in

        self.values_input = self.add_input('values', triggers_execution=True)
        self.index_input = self.add_input('index', widget_type='drag_int', default_value=0,
                                          min=0, callback=self._index_changed)
        self.name_label = self.add_label('')
        self.live_label = self.add_label('')
        self.editor = {}
        self.editor['destination'] = self.add_property('destination', widget_type='combo',
                                                       default_value='off',
                                                       callback=self._field_changed)
        self.editor['destination'].widget.combo_items = self.DESTINATIONS
        self.editor['target'] = self.add_property('target', widget_type='text_input',
                                                  default_value='', callback=self._field_changed)
        self.editor['address'] = self.add_property('address', widget_type='text_input',
                                                   default_value='', callback=self._field_changed)
        for field, default in (('in min', 0.0), ('in max', 1.0), ('out min', 0.0), ('out max', 1.0)):
            self.editor[field] = self.add_property(field, widget_type='drag_float',
                                                   default_value=default,
                                                   callback=self._field_changed)
        self.editor['clamp'] = self.add_property('clamp', widget_type='checkbox',
                                                 default_value=False, callback=self._field_changed)
        self.editor['threshold'] = self.add_property('threshold', widget_type='drag_float',
                                                     default_value=0.0,
                                                     callback=self._field_changed)
        self.editor['threshold mode'] = self.add_property('threshold mode', widget_type='combo',
                                                          default_value='gate',
                                                          callback=self._field_changed)
        self.editor['threshold mode'].widget.combo_items = self.THRESHOLD_MODES
        self.clear_button = self.add_property('clear channel', widget_type='button',
                                              callback=self._clear_channel)
        self.add_spacer()
        self.summary_label = self.add_label('no channels set')

        self.out_output = self.add_output('out')
        self.processed_output = self.add_output('processed')
        self.on_change_option = self.add_option('send on change', widget_type='checkbox',
                                                default_value=True)

    def custom_create(self, from_file):
        if not from_file:
            self._fill_editor()

    # -- channels -------------------------------------------------------------

    def _default_channel(self, index):
        name = self._names[index] if index < len(self._names) and self._names[index] else ''
        address = '/region/' + name.replace(' ', '_') if name else f'/value/{index}'
        target = ''
        manager = self.osc_manager
        if manager is not None:
            local = [n for n, t in manager.targets.items()
                     if not getattr(t, '_is_browse_device', False)]
            if len(local) == 1:
                target = local[0]
        return {'destination': 'off', 'target': target, 'address': address,
                'in min': 0.0, 'in max': 1.0, 'out min': 0.0, 'out max': 1.0,
                'clamp': False, 'threshold': 0.0, 'threshold mode': 'gate'}

    def _channel(self, index):
        return self.channels.get(index) or self._default_channel(index)

    def _index(self):
        try:
            return max(0, int(self.index_input()))
        except (TypeError, ValueError):
            return 0

    def _index_changed(self):
        self._fill_editor()

    def _fill_editor(self):
        """Show the selected channel's settings, without writing them back."""
        index = self._index()
        channel = self._channel(index)
        self._quiet = True
        try:
            for field in self.FIELDS:
                self.editor[field].set(channel[field], propagate=False)
        finally:
            self._quiet = False
        name = self._names[index] if index < len(self._names) else ''
        self.name_label.set(f'channel {index}' + (f": '{name}'" if name else ''))
        self._show_live(force=True)

    def _field_changed(self):
        if self._quiet:
            return
        index = self._index()
        channel = dict(self._channel(index))
        for field in self.FIELDS:
            value = self.editor[field]()
            if field == 'address':
                value = str(value).strip()
                if value and not value.startswith('/'):
                    value = '/' + value
            elif field in ('target', 'destination', 'threshold mode'):
                value = str(value).strip()
            elif field == 'clamp':
                value = bool(value)
            else:
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    value = channel[field]
            channel[field] = value
        self.channels[index] = channel
        self._last_sent.pop(index, None)
        self._update_summary()

    def _clear_channel(self):
        index = self._index()
        self.channels.pop(index, None)
        self._last_sent.pop(index, None)
        self._fill_editor()
        self._update_summary()

    def _update_summary(self):
        active = [(i, c) for i, c in sorted(self.channels.items()) if c['destination'] != 'off']
        if not active:
            self.summary_label.set('no channels set')
            return
        lines = []
        for i, c in active[:self.SUMMARY_LIMIT]:
            where = c['address']
            if 'osc' in c['destination']:
                where = f"{c['target'] or '?'} {where}"
            if 'outlet' in c['destination']:
                where += ' (out)' if 'osc' in c['destination'] else ' -> out'
            lines.append(f'{i}: {where}')
        if len(active) > self.SUMMARY_LIMIT:
            lines.append(f'... and {len(active) - self.SUMMARY_LIMIT} more')
        self.summary_label.set('\n'.join(lines))

    # -- processing -----------------------------------------------------------

    @staticmethod
    def _process(raw, c):
        if c.get('threshold mode') == 'subtract':
            raw = max(raw - c['threshold'], 0.0)
        elif raw < c['threshold']:
            return float(c['out min'])
        span = c['in max'] - c['in min']
        t = (raw - c['in min']) / span if span != 0.0 else 0.0
        value = c['out min'] + t * (c['out max'] - c['out min'])
        if c['clamp']:
            lo, hi = sorted((c['out min'], c['out max']))
            value = min(max(value, lo), hi)
        return float(value)

    def _show_live(self, force=False):
        now = time.monotonic()
        if not force and now - self._live_time < self.LIVE_INTERVAL:
            return
        self._live_time = now
        index = self._index()
        raw = self._raw
        if raw is None or index >= len(raw):
            self.live_label.set('no value yet' if raw is None else 'no such index in the list')
            return
        value = self._process(float(raw[index]), self._channel(index))
        self.live_label.set(f'now {float(raw[index]):.4g} -> {value:.4g}')

    def execute(self):
        data = self.values_input()
        if isinstance(data, dict):
            clusters = data.get('clusters')
            if not isinstance(clusters, dict) or clusters.get('values') is None:
                return
            names = clusters.get('names')
            if names is not None and list(names) != self._names:
                self._names = [str(n) for n in names]
                self.name_label.set('')      # refreshed below
                self._fill_editor()
            data = clusters['values']
        raw = any_to_array(data)
        if raw is None:
            return
        raw = np.asarray(raw, dtype=np.float64).reshape(-1)
        self._raw = raw
        on_change = bool(self.on_change_option())
        processed = np.empty_like(raw)
        manager = self.osc_manager
        for i in range(raw.size):
            channel = self.channels.get(i)
            if channel is None:
                processed[i] = raw[i]
                continue
            value = self._process(float(raw[i]), channel)
            processed[i] = value
            destination = channel['destination']
            if destination == 'off':
                continue
            if on_change and self._last_sent.get(i) == value:
                continue
            self._last_sent[i] = value
            if 'osc' in destination and manager is not None and channel['address']:
                target = manager.find_target(channel['target'])
                if target is not None:
                    target.send_message(channel['address'], value)
            if 'outlet' in destination:
                self.out_output.send([channel['address'], value])
        self.processed_output.send(processed)
        self._show_live()

    # -- the patch ------------------------------------------------------------

    def save_custom(self, container):
        container['value_router_channels'] = {str(i): c for i, c in self.channels.items()}

    def load_custom(self, container):
        saved = container.get('value_router_channels') or {}
        self.channels = {}
        for key, channel in saved.items():
            try:
                merged = self._default_channel(int(key))
                merged.update(channel)
                self.channels[int(key)] = merged
            except (TypeError, ValueError):
                continue
        self._last_sent = {}
        self._fill_editor()
        self._update_summary()
