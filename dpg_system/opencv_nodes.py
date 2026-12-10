import numpy as np
from dpg_system.node import Node
from dpg_system.conversion_utils import *
import time
import cv2
import dearpygui.dearpygui as dpg
from dpg_system import camera_input
from dpg_system.cv_motion_nodes import register_cv_motion_nodes

# can create command parsers for various types of GLObjects?


def register_opencv_nodes():
    Node.app.register_node('cv_image', CVImageNode.factory)
    Node.app.register_node('cv_capture', CVVideoCaptureNode.factory)
    Node.app.register_node('cv_camera', CVVideoCaptureNode.factory)

    register_cv_motion_nodes()

class CVImageNode(Node):
    @staticmethod
    def factory(name, data, args=None):
        node = CVImageNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)

        image_path = ''
        if len(args) > 0:
            image_path = any_to_string(args[0])

        self.image = None
        self.input = self.add_input('show image', triggers_execution=True)
        self.path_input = self.add_input('path in', widget_type='text_input', default_value=image_path, callback=self.path_changed)
        self.output = self.add_output('')

    def custom_create(self, from_file):
        self.path_changed()

    def path_changed(self):
        path = self.path_input()
        if type(path) == list:
            path = list_to_string(path)
        if type(path) == str and path != '':
            image = cv2.imread(path, cv2.IMREAD_COLOR)
            if image is None:
                print(f"CVImageNode: failed to read image: {path}")
                return
            # RGB, like cv_camera and movie_player (OpenCV reads BGR)
            self.image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            self.execute()

    def execute(self):
        if self.image is not None:
            self.output.send(self.image)


class CVVideoCaptureNode(Node):
    """A live camera. Capture runs on a thread (camera_input.CameraStream);
    the frame task only passes on a frame when a new one has arrived."""

    SETTLE_TIME = 0.5   # seconds an option must hold still before the camera is reopened

    @staticmethod
    def factory(name, data, args=None):
        node = CVVideoCaptureNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)
        self.stream = None
        self.last_stream = None     # the one before, which may still be letting go
        self.stream_config = None   # what the running stream was opened with
        self.restart_time = None
        self.sync_queued = False

        self.on_off = self.add_input('on/off', widget_type='checkbox', callback=self.on_off_changed)
        self.source_selector = self.add_input('source', widget_type='combo', widget_width=200, default_value='', callback=self.source_changed)
        self.refresh_button = self.add_input('refresh', widget_type='button', callback=self.refresh_pressed)
        self.output = self.add_output('')

        self.width_option = self.add_option('width', widget_type='drag_int', default_value=0, min=0, callback=self.option_changed)
        self.height_option = self.add_option('height', widget_type='drag_int', default_value=0, min=0, callback=self.option_changed)
        self.fps_option = self.add_option('fps', widget_type='drag_int', default_value=0, min=0, callback=self.option_changed)
        self.format_option = self.add_option('format', widget_type='combo', default_value='default', callback=self.option_changed)
        self.format_option.widget.combo_items = list(camera_input.FORMATS)

    def custom_create(self, from_file):
        # Listing by name does not open any camera, so it is done every time.
        # Probing does, so without the listing package a loaded patch waits
        # for 'refresh', as it always has.
        if camera_input.can_list_by_name() or not from_file:
            self.refresh_sources()

    def refresh_sources(self):
        cameras = camera_input.list_cameras()
        names = [name for name, index in cameras]
        self.source_selector.widget.combo_items = names
        if dpg.does_item_exist(self.source_selector.widget.uuid):
            dpg.configure_item(self.source_selector.widget.uuid, items=names)
        # Nothing chosen yet: show the camera an empty source would open. A
        # chosen camera that is missing keeps its name, to be found again later.
        if names and self.source_selector() in (None, ''):
            self.source_selector.set(names[0])
        return cameras

    def refresh_pressed(self):
        self.refresh_sources()
        self.sync()

    def on_off_changed(self):
        self.changed(at_once=True)

    def source_changed(self):
        self.changed(at_once=True)

    def option_changed(self):
        self.changed(at_once=False)

    def changed(self, at_once):
        if self.in_loading_process:
            # Restored values arrive one widget at a time, in no useful order.
            # Act once on the whole restored state, after the load.
            if not self.sync_queued:
                self.sync_queued = True
                Node.app.queue_main_thread_call(self.deferred_sync)
        elif at_once:
            self.sync()
        elif self.stream is not None:
            # A dragged number changes many times; reopen once it holds still.
            self.restart_time = time.time() + self.SETTLE_TIME

    def deferred_sync(self):
        self.sync_queued = False
        self.sync()

    def wanted_config(self):
        """What the widgets ask for, or None when switched off."""
        if not any_to_bool(self.on_off()):
            return None
        return (any_to_string(self.source_selector() or ''),
                max(0, any_to_int(self.width_option() or 0)),
                max(0, any_to_int(self.height_option() or 0)),
                max(0, any_to_int(self.fps_option() or 0)),
                any_to_string(self.format_option() or 'default'))

    def sync(self):
        """Bring the camera into line with the widgets: open, reopen or let go."""
        self.restart_time = None
        want = self.wanted_config()
        running = self.stream is not None and not self.stream.failed
        if want == self.stream_config and (running or want is None):
            return
        self.release_camera()
        self.stream_config = want
        if want is None:
            self.remove_frame_tasks()
            return
        source, width, height, fps, pixel_format = want
        found = camera_input.find_camera(source)
        if found is None:
            print(f"cv_camera: no camera named '{source}' (press refresh to list the cameras present)")
            return
        name, index = found
        self.stream = camera_input.CameraStream(index, name, width, height, fps, pixel_format,
                                                after=self.last_stream)
        self.last_stream = None
        self.stream.start()
        self.add_frame_task()

    def release_camera(self):
        # The camera is only held while on: its light goes off and other
        # applications can have it. The stream's own thread lets go of it, so
        # this does not wait.
        if self.stream is not None:
            self.stream.stop()
            self.last_stream = self.stream
            self.stream = None

    def custom_cleanup(self):
        self.release_camera()

    def frame_task(self):
        if self.restart_time is not None and time.time() >= self.restart_time:
            self.sync()
        if self.stream is None:
            return
        frame = self.stream.latest()
        if frame is not None:
            self.output.send(frame)

    def execute(self):
        self.sync()
