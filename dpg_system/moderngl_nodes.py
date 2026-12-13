
import numpy as np
import dearpygui.dearpygui as dpg
from dpg_system.node import Node
from dpg_system.conversion_utils import *
from dpg_system.moderngl_base import MGLContext, _char_code_with_shift
from dpg_system import mac_gestures
import moderngl
import threading
import math
from ctypes import c_void_p
from dpg_system.matrix_utils import *
from dpg_system.body_base import BodyData, t_PelvisAnchor, t_ActiveJointCount, quaternion_to_R3_rotation, rotation_matrix_from_vectors
from dpg_system.colormaps import _viridis_data
try:
    from pyquaternion import Quaternion
except ImportError:
    Quaternion = None
from dpg_system.body_defs import *

def register_moderngl_nodes():
    Node.app.register_node('mgl_context', MGLContextNode.factory)
    Node.app.register_node('mgl_box', MGLBoxNode.factory)
    Node.app.register_node('mgl_transform', MGLTransformationNode.factory)
    Node.app.register_node('mgl_translate', MGLTransformSingleNode.factory)
    Node.app.register_node('mgl_rotate', MGLRotationNode.factory)
    Node.app.register_node('mgl_scale', MGLScaleNode.factory)
    Node.app.register_node('mgl_camera', MGLCameraNode.factory)
    Node.app.register_node('mgl_orbit_camera', MGLOrbitCameraNode.factory)
    Node.app.register_node('mgl_sphere', MGLSphereNode.factory)
    Node.app.register_node('mgl_geo_sphere', MGLGeodesicSphereNode.factory)
    Node.app.register_node('mgl_point_cloud', MGLPointCloudNode.factory)
    Node.app.register_node('mgl_model', MGLModelNode.factory)
    Node.app.register_node('mgl_mesh', MGLMeshNode.factory)
    Node.app.register_node('mgl_cylinder', MGLCylinderNode.factory)
    Node.app.register_node('mgl_color', MGLColorNode.factory)
    Node.app.register_node('mgl_light', MGLLightNode.factory)
    Node.app.register_node('mgl_material', MGLMaterialNode.factory)
    Node.app.register_node('mgl_texture', MGLTextureNode.factory)
    Node.app.register_node('mgl_image', MGLImageNode.factory)
    Node.app.register_node('mgl_plane', MGLPlaneNode.factory)
    Node.app.register_node('mgl_disk', MGLDiskNode.factory)
    Node.app.register_node('mgl_contact_disks', MGLContactDisksNode.factory)
    Node.app.register_node('mgl_body', MGLBodyNode.factory)
    Node.app.register_node('body_proportions', BodyProportionsNode.factory)
    Node.app.register_node('mgl_surface', MGLSurfaceNode.factory)
    Node.app.register_node('mgl_line', MGLLineNode.factory)
    Node.app.register_node('mgl_text', MGLTextNode.factory)
    Node.app.register_node('mgl_line_array', MGLLineArrayNode.factory)
    Node.app.register_node('mgl_quaternion_rotate', MGLQuaternionRotateNode.factory)
    Node.app.register_node('mgl_axis_angle_rotate', MGLAxisAngleRotateNode.factory)
    Node.app.register_node('mgl_billboard', MGLBillboardNode.factory)
    Node.app.register_node('mgl_partial_disk', MGLPartialDiskNode.factory)
    Node.app.register_node('mgl_torque_arc', MGLTorqueArcNode.factory)
    Node.app.register_node('mgl_smpl_mesh', MGLSMPLMeshNode.factory)
    Node.app.register_node('mgl_smpl_heatmap', MGLSMPLHeatmapNode.factory)
    Node.app.register_node('mgl_orientation_disks', MGLOrientationDisksNode.factory)
    Node.app.register_node('mgl_body_orientation', MGLBodyOrientationNode.factory)
    Node.app.register_node('mgl_enable', MGLEnableNode.factory)
    Node.app.register_node('mgl_shader', MGLShaderNode.factory)
    register_mgl_cluster_nodes()


class MGLNode(Node):
    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)
        self.mgl_input = None
        self.mgl_output = None
        self.initialize(args)

    def initialize(self, args):
        self.mgl_input = self.add_input('mgl chain in', triggers_execution=True)
        self.mgl_output = self.add_output('mgl chain out')

    def execute(self):
        # GL work must stay on the main thread. A data input (points, pose,
        # contacts...) can trigger execute() on a streaming thread just as the
        # main-thread gl chain sets mgl_input.fresh_input; consuming the
        # 'draw' here would run draw() off-thread with no GL context current
        # and segfault in libGL. Leave the message unconsumed - the gl chain's
        # own main-thread trigger processes it immediately after.
        if threading.current_thread() is not threading.main_thread():
            return
        if self.mgl_input.fresh_input:
            input_list = self.mgl_input()
            do_draw = False
            t = type(input_list)
            if t == list:
                if type(input_list[0]) == str:
                    if input_list[0] == 'draw':
                        do_draw = True
            elif t == str:
                if input_list == 'draw':
                    do_draw = True
            if do_draw:
                self.ctx = MGLContext.get_instance()
                self.remember_state()
                self.draw()
                self.mgl_output.send('draw')
                self.restore_state()
                self.ctx = None
            else:
                self.handle_other_messages(input_list)

    def remember_state(self):
        pass

    def restore_state(self):
        pass

    def draw(self):
        pass

    def handle_other_messages(self, message):
        pass


class MGLImageNode(MGLNode):
    """Renders a texture (or numpy/torch array) as a fullscreen quad filling the context."""

    _image_vert_src = '''
        #version 330
        in vec2 in_position;
        in vec2 in_texcoord;
        out vec2 v_texcoord;
        void main() {
            gl_Position = vec4(in_position, 0.0, 1.0);
            v_texcoord = in_texcoord;
        }
    '''
    _image_frag_src = '''
        #version 330
        uniform sampler2D image;
        uniform bool premultiply;
        in vec2 v_texcoord;
        out vec4 fragColor;
        void main() {
            vec4 c = texture(image, v_texcoord);
            // the context blends (ONE, ONE_MINUS_SRC_ALPHA): colour must
            // already be scaled by alpha, or a see-through pixel adds its
            // full colour on top of what shows through it
            fragColor = premultiply ? vec4(c.rgb * c.a, c.a) : c;
        }
    '''

    @staticmethod
    def factory(name, data, args=None):
        return MGLImageNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)
        self._prog = None
        self._vao = None
        self._internal_texture = None
        self._int_tex_w = 0
        self._int_tex_h = 0
        self._int_tex_c = 0

    def initialize(self, args):
        super().initialize(args)
        self.texture_input = self.add_input('texture', triggers_execution=True)

    def _ensure_quad(self):
        """Lazily create the fullscreen quad shader + VAO."""
        if self._prog is not None:
            return
        ctx = MGLContext.get_instance().ctx
        self._prog = ctx.program(
            vertex_shader=self._image_vert_src,
            fragment_shader=self._image_frag_src,
        )
        # Fullscreen quad: two triangles, positions in NDC [-1,1], texcoords [0,1]
        # Flip V so top-left of image maps to top-left of screen
        vertices = np.array([
            # x,    y,   u,   v
            -1.0, -1.0, 0.0, 1.0,
            +1.0, -1.0, 1.0, 1.0,
            -1.0, +1.0, 0.0, 0.0,
            +1.0, +1.0, 1.0, 0.0,
        ], dtype='f4')
        vbo = ctx.buffer(vertices.tobytes())
        self._vao = ctx.simple_vertex_array(self._prog, vbo, 'in_position', 'in_texcoord')

    def _update_internal_texture(self, data):
        """Convert a numpy array (or torch tensor) to an internal moderngl.Texture."""
        if self.app.torch_available and isinstance(data, torch.Tensor):
            data = data.detach().cpu().numpy()
        if isinstance(data, list):
            data = np.array(data, dtype=np.uint8)
        if not isinstance(data, np.ndarray):
            return None
        if data.dtype == np.float32 or data.dtype == np.float64:
            data = np.clip(data * 255, 0, 255).astype(np.uint8)
        else:
            data = data.astype(np.uint8)
        if data.ndim == 2:
            h, w = data.shape
            c = 1
        elif data.ndim == 3:
            h, w, c = data.shape
        else:
            return None
        if c not in (1, 3, 4):
            return None
        ctx = MGLContext.get_instance().ctx
        if (self._internal_texture is None or
                w != self._int_tex_w or h != self._int_tex_h or c != self._int_tex_c):
            if self._internal_texture is not None:
                self._internal_texture.release()
            self._internal_texture = ctx.texture((w, h), c)
            self._internal_texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._int_tex_w = w
            self._int_tex_h = h
            self._int_tex_c = c
        self._internal_texture.write(data.tobytes())
        return self._internal_texture

    def draw(self):
        if self.ctx is None:
            return
        inner_ctx = self.ctx.ctx

        # Resolve texture input
        tex = self.texture_input()
        if tex is None:
            return
        # An array's alpha is straight (colour not scaled by it). A texture
        # from another mgl node was rendered with this context's blending,
        # so it is premultiplied already and must not be scaled twice.
        premultiply = not isinstance(tex, moderngl.Texture)
        if premultiply:
            tex = self._update_internal_texture(tex)
        if tex is None:
            return

        self._ensure_quad()
        if self._vao is None or self._prog is None:
            return

        # Disable depth test so the quad always renders
        inner_ctx.disable(moderngl.DEPTH_TEST)
        tex.use(location=0)
        if 'image' in self._prog:
            self._prog['image'].value = 0
        if 'premultiply' in self._prog:
            self._prog['premultiply'].value = premultiply
        self._vao.render(moderngl.TRIANGLE_STRIP)
        # Re-enable depth test for subsequent 3D nodes
        inner_ctx.enable(moderngl.DEPTH_TEST)

# --- DPG key → ui 'key' code translation, for the readback display path ---
# DPG 2.x handlers deliver ImGuiKey codes; convert them to the GLFW-style
# codes the ui output uses so patches behave the same on every display path.
_DPG_UI_KEY_MAPS = None


def _dpg_ui_mods():
    """The modifier keys held now, as GLFW's bits (1 shift, 2 ctrl, 4 alt,
    8 super), for mouse events from the DPG-embedded view: the native
    windows' events carry the same."""
    def down(*names):
        return any(dpg.is_key_down(getattr(dpg, n)) for n in names if hasattr(dpg, n))
    # The ImGui Mod_ keys as well as the left/right ones: which of them
    # reports reliably has varied between DPG versions.
    return ((1 if down('mvKey_ModShift', 'mvKey_LShift', 'mvKey_RShift', 'mvKey_Shift') else 0)
            | (2 if down('mvKey_ModCtrl', 'mvKey_LControl', 'mvKey_RControl', 'mvKey_Control') else 0)
            | (4 if down('mvKey_ModAlt', 'mvKey_LAlt', 'mvKey_RAlt', 'mvKey_Alt') else 0)
            | (8 if down('mvKey_ModSuper', 'mvKey_LWin', 'mvKey_RWin') else 0))


def _dpg_ui_key_maps():
    global _DPG_UI_KEY_MAPS
    if _DPG_UI_KEY_MAPS is None:
        char_map = {}
        for i in range(26):
            char_map[dpg.mvKey_A + i] = chr(ord('a') + i)
        for i in range(10):
            char_map[dpg.mvKey_0 + i] = chr(ord('0') + i)
        char_map[dpg.mvKey_Spacebar] = ' '
        # ImGuiKey punctuation block (Apostrophe..GraveAccent). Several of
        # DPG's named aliases for these are stale legacy values (mvKey_Quote,
        # mvKey_Plus, mvKey_Tilde), so anchor on mvKey_Comma (which matches
        # ImGuiKey_Comma) and fill the block by enum position.
        base = dpg.mvKey_Comma
        char_map.update({
            base - 1: "'", base: ',', base + 1: '-', base + 2: '.',
            base + 3: '/', base + 4: ';', base + 5: '=', base + 6: '[',
            base + 7: '\\', base + 8: ']', base + 9: '`',
        })
        special = {
            dpg.mvKey_Escape: 256, dpg.mvKey_Return: 257, dpg.mvKey_Tab: 258,
            dpg.mvKey_Back: 259, dpg.mvKey_Insert: 260, dpg.mvKey_Delete: 261,
            dpg.mvKey_Right: 262, dpg.mvKey_Left: 263, dpg.mvKey_Down: 264,
            dpg.mvKey_Up: 265,
            dpg.mvKey_Tab + 5: 266,   # ImGuiKey_PageUp (mvKey_Prior is stale)
            dpg.mvKey_Tab + 6: 267,   # ImGuiKey_PageDown
            dpg.mvKey_Home: 268, dpg.mvKey_End: 269,
        }
        for i in range(12):
            special[dpg.mvKey_F1 + i] = 290 + i
        _DPG_UI_KEY_MAPS = (char_map, special)
    return _DPG_UI_KEY_MAPS


_NODE_IMAGE_BUTTON_THEME = None


def _get_node_image_button_theme():
    # image_button styled to look exactly like a plain image: no padding,
    # no hover/active tint
    global _NODE_IMAGE_BUTTON_THEME
    if _NODE_IMAGE_BUTTON_THEME is None:
        with dpg.theme() as theme:
            with dpg.theme_component(dpg.mvImageButton):
                dpg.add_theme_color(dpg.mvThemeCol_Button, [0, 0, 0, 0])
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, [0, 0, 0, 0])
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, [0, 0, 0, 0])
                dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 0, 0)
        _NODE_IMAGE_BUTTON_THEME = theme
    return _NODE_IMAGE_BUTTON_THEME


# Lit by these until an mgl_light appears in the chain
DEFAULT_LIGHT_POSITIONS = ((5.0, 5.0, -5.0), (-5.0, 5.0, 5.0))
DEFAULT_LIGHT_INTENSITY = 0.5

ORBIT_VIEW_DEFAULTS = {'target': [0.0, 0.0, 0.0], 'distance': 3.0, 'yaw': 0.0, 'elevation': 20.0,
                       'fov': 60.0, 'near': 0.1, 'far': 100.0}
ORBIT_DRAG_SPEED = 0.3
ORBIT_ZOOM_SPEED = 1.0


def orbit_eye_and_up(target, distance, yaw_deg, elevation_deg):
    """The eye position and up vector for a view orbiting target."""
    yaw_rad = math.radians(yaw_deg)
    elev_rad = math.radians(elevation_deg)
    cos_elev = math.cos(elev_rad)
    sin_elev = math.sin(elev_rad)
    eye = [target[0] + distance * cos_elev * math.sin(yaw_rad),
           target[1] + distance * sin_elev,
           target[2] + distance * cos_elev * math.cos(yaw_rad)]
    # The orthonormalized up for a [0,1,0] hint, in closed form. Identical
    # view to the plain hint away from the poles, but stays defined at
    # elevation +/-90 so the 'top' view message can be an exact 90.
    up = [-sin_elev * math.sin(yaw_rad), cos_elev, -sin_elev * math.cos(yaw_rad)]
    return eye, up


def orbit_pan(target, distance, yaw_deg, elevation_deg, fov_deg, aspect, du, dv):
    """Move the orbit target so the point under the cursor stays under it:
    du, dv are the cursor's move as fractions of the image (v down). The
    image spans 2 * distance * tan(fov / 2) at the target's depth, in
    perspective and in orthographic alike (see MGLOrbitCameraNode.draw)."""
    eye, up = orbit_eye_and_up(target, distance, yaw_deg, elevation_deg)
    forward = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    forward /= max(np.linalg.norm(forward), 1e-12)
    up = np.asarray(up, dtype=np.float64)
    right = np.cross(forward, up)
    right /= max(np.linalg.norm(right), 1e-12)
    half_h = distance * math.tan(math.radians(max(1.0, min(179.0, fov_deg))) * 0.5)
    half_w = half_h * aspect
    # grab: the scene follows the cursor, so the target moves against it
    moved = (np.asarray(target, dtype=np.float64)
             - right * du * 2.0 * half_w + up * dv * 2.0 * half_h)
    return [float(c) for c in moved]


def orbit_ui_event(event, yaw, elevation, distance, drag_last, drag_speed, zoom_speed,
                   target=None, fov=60.0, aspect=1.0):
    """Apply one ui event (mouse_down/drag/up/move, scroll) to an orbit view.

    Left-drag orbits (yaw/elevation follow the mouse), scroll wheel zooms the
    distance (as does a 'magnify' pinch), and a middle-button drag - or a
    shift + left drag, or a trackpad two-finger 'pan' - pans: the target moves so the scene follows the cursor
    (needs the drag's u, v and a target). Deltas are computed between
    consecutive events, so a missed mouse_up (possible on the DPG readback
    path) can't cause a jump. Returns the new (yaw, elevation, distance,
    drag_last, target).
    """
    if not isinstance(event, (list, tuple)) or len(event) == 0:
        return yaw, elevation, distance, drag_last, target
    kind = event[0]

    def uv(e):
        if len(e) >= 6:
            u, v = float(e[4]), float(e[5])
            if u >= 0.0 and v >= 0.0:
                return u, v
        return None

    if kind == 'mouse_drag' and len(event) >= 4:
        button = int(event[3])
        x, y = float(event[1]), float(event[2])
        mode = drag_last[2] if drag_last is not None else ('orbit' if button == 0 else
                                                           'pan' if button == 2 else None)
        if mode == 'orbit':
            if button != 0:  # left button only
                return yaw, elevation, distance, None, target
            if drag_last is not None:
                # turntable grab: the scene follows the cursor, so the eye
                # orbits against it. Dragging right swings the subject right
                # (camera left, yaw down); dragging down tips its top toward
                # the viewer (camera up, elevation up).
                yaw = yaw - (x - drag_last[0]) * drag_speed
                elevation = max(-89.0, min(89.0, elevation + (y - drag_last[1]) * drag_speed))
            drag_last = (x, y, 'orbit', None)
        elif mode == 'pan':
            here = uv(event)
            if here is None or target is None:
                return yaw, elevation, distance, None, target
            if drag_last is not None and drag_last[3] is not None:
                du, dv = here[0] - drag_last[3][0], here[1] - drag_last[3][1]
                target = orbit_pan(target, distance, yaw, elevation, fov, aspect, du, dv)
            drag_last = (x, y, 'pan', here)
        else:
            drag_last = None
    elif kind == 'mouse_down' and len(event) >= 4:
        button = int(event[3])
        shift = len(event) > 6 and (int(event[6]) & 1)
        if button == 2 or (button == 0 and shift):
            drag_last = (float(event[1]), float(event[2]), 'pan', uv(event))
        elif button == 0:
            drag_last = (float(event[1]), float(event[2]), 'orbit', None)
        else:
            drag_last = None
    elif kind in ('mouse_up', 'mouse_move'):
        drag_last = None
    elif kind == 'scroll' and len(event) >= 3:
        distance = max(0.01, distance * (0.9 ** (float(event[2]) * zoom_speed)))
    elif kind == 'pan' and len(event) >= 3 and target is not None:
        # a trackpad two-finger move, as a fraction of the image (see
        # MGLContextNode._take_gestures): the scene follows the fingers
        target = orbit_pan(target, distance, yaw, elevation, fov, aspect,
                           float(event[1]), float(event[2]))
    elif kind == 'magnify' and len(event) >= 2:
        # a pinch: spreading the fingers (positive) brings the scene closer
        amount = float(event[1])
        if amount > -1.0:
            distance = max(0.01, distance * math.exp(-math.log1p(amount) * zoom_speed))
    return yaw, elevation, distance, drag_last, target


def _new_orbit_view():
    return {**ORBIT_VIEW_DEFAULTS, 'target': list(ORBIT_VIEW_DEFAULTS['target'])}


class MGLContextNode(Node):
    @staticmethod
    def factory(name, data, args=None):
        node = MGLContextNode(name, data, args)
        return node
    
    
    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)
        self.width = 960
        self.height = 960
        self.context = MGLContext.get_instance()
        self.texture_tag = None
        self.image_item = None
        self.external_window = None
        self._dpg_window_size = None
        self.fullscreen_window = None
        self.render_target = None

        # Per-node native window for direct-to-screen display on Linux
        self._native_win = None

        # UI event capture for the DPG-window (readback) display path
        self._dpg_ui_events = []
        self._dpg_ui_registry = None
        self._dpg_mouse_captured = False
        # Trackpad gestures from mac_gestures (see _gesture_scroll), summed
        # until the next frame: [pan dx, pan dy, wheel lines, magnify].
        self._gesture_lock = threading.Lock()
        self._gesture_pending = [0.0, 0.0, 0.0, 0.0]

        # PBO double-buffer state for async readback
        self._pbo = [None, None]   # two Buffer objects
        self._pbo_index = 0        # which PBO to read INTO this frame
        self._pbo_ready = False    # first frame has no previous data
        self._pbo_width = 0
        self._pbo_height = 0

        # Pre-allocated pixel buffer for zero-allocation readback
        self._pixel_buf = None

        # Set when execute() is triggered off the main thread (e.g. a mocap
        # receive/playback thread banging 'render'); the frame task performs
        # the actual render on the main thread on the next tick.
        self._render_requested = False

        # The built-in camera: what is seen until a camera node in the chain
        # says otherwise. Dragging and scrolling the display move it.
        self._orbit_view = _new_orbit_view()
        self._orbit_drag_last = None
        self.message_handlers['reset_view'] = self._reset_view_message

        self.auto_render_input = self.add_input('auto_render', widget_type='checkbox', default_value=False, callback=self.toggle_auto_render)
        self.render_trigger = self.add_input('render', triggers_execution=True)
        self.reset_view_button = self.add_input('reset view', widget_type='button', callback=self._reset_view_message)
        self.mgl_chain_output = self.add_output('mgl_chain')
        self.ui_output = self.add_output('ui')

        self.width_option = self.add_option('width', widget_type='drag_int', default_value=self.width, callback=self.resize)
        self.height_option = self.add_option('height', widget_type='drag_int', default_value=self.height, callback=self.resize)
        # The size the picture is shown at, in the node or as a window. The
        # render size above is separate: a picture can be drawn at one size and
        # shown at another.
        self.display_width_option = self.add_option('display_width', widget_type='drag_int',
                                                    default_value=self.width, callback=self._on_display_size_changed)
        self.display_height_option = self.add_option('display_height', widget_type='drag_int',
                                                     default_value=self.height, callback=self._on_display_size_changed)
        self.match_texture_to_window_option = self.add_option('match_texture_to_window', widget_type='checkbox',
                                                              default_value=False)
        self.node_resize_handle = None
        self.display_mode_option = self.add_option('display_mode', widget_type='combo', default_value='window')
        self.display_mode_option.widget.combo_items = ['off', 'node', 'window', 'fullscreen']
        # When on, the in-node display captures mouse events (down/drag/up/scroll)
        # and sends them out the ui output — e.g. to drive mgl_orbit_camera. The
        # image becomes an image_button so dragging on it doesn't move the node.
        # Window mode only: off gives a bare window with no title bar (place
        # it with win_pos; it can no longer be dragged by its title).
        self.title_bar_option = self.add_option('title_bar', widget_type='checkbox', default_value=True,
                                                callback=self._on_title_bar_changed)
        self.node_mouse_events_option = self.add_option('node_mouse_events', widget_type='checkbox', default_value=False)
        
        self.samples_option = self.add_option('samples', widget_type='combo', default_value='4')
        self.samples_option.widget.combo_items = ['0', '2', '4', '6', '8', '16']

        self.clear_color_option = self.add_option('clear_color', widget_type='drag_float_n', default_value=[0.0, 0.0, 0.0, 1.0], columns=4)

        self.win_pos_option = self.add_option('win_pos', widget_type='drag_float_n', default_value=[100, 100], columns=2)


    def restore_properties(self, node_container, custom=True):
        node_container = self._with_merged_display_size(node_container)
        super().restore_properties(self._with_orbit_view_from_camera_options(node_container), custom)

    def save_custom(self, container):
        container['orbit_view'] = {**self._orbit_view, 'target': list(self._orbit_view['target'])}

    def load_custom(self, container):
        saved = container.get('orbit_view')
        if isinstance(saved, dict):
            self._orbit_view = {**_new_orbit_view(), **saved}

    def _reset_view_message(self, message='', args=None):
        self._orbit_view = _new_orbit_view()
        self._orbit_drag_last = None
        self._render_requested = True  # show it even with auto_render off

    @staticmethod
    def _with_orbit_view_from_camera_options(node_container):
        # Patches saved before the built-in orbit camera had camera_* options.
        # Any eye and target is expressible as an orbit, so they keep their view.
        properties = node_container.get('properties')
        if not properties or 'orbit_view' in node_container:
            return node_container
        saved = {p.get('name'): p.get('value') for p in properties.values()}
        if not any(k.startswith('camera_') for k in saved if k):
            return node_container
        def vec3(name, default):
            value = saved.get(name, default)
            return [float(v) for v in value[:3]] if isinstance(value, (list, tuple)) and len(value) >= 3 else list(default)
        eye = vec3('camera_pos', [0.0, 0.0, 3.0])
        target = vec3('camera_target', [0.0, 0.0, 0.0])
        offset = [e - t for e, t in zip(eye, target)]
        distance = max(1e-6, math.sqrt(sum(o * o for o in offset)))
        view = {'target': target, 'distance': distance,
                'yaw': math.degrees(math.atan2(offset[0], offset[2])),
                'elevation': math.degrees(math.asin(max(-1.0, min(1.0, offset[1] / distance)))),
                'fov': float(saved.get('camera_fov', ORBIT_VIEW_DEFAULTS['fov'])),
                'near': float(saved.get('camera_near', ORBIT_VIEW_DEFAULTS['near'])),
                'far': float(saved.get('camera_far', ORBIT_VIEW_DEFAULTS['far']))}
        return {**node_container, 'orbit_view': view}

    @staticmethod
    def _with_merged_display_size(node_container):
        # Patches saved before display_width/height kept one size for the node
        # (node_display_width/height) and another for the window (win_size).
        # Take the one the saved mode was showing. A patch older than both
        # showed 640 x 480, whatever its render size.
        properties = node_container.get('properties')
        if not properties:
            return node_container
        saved = {p.get('name'): p.get('value') for p in properties.values()}
        if 'display_width' in saved:
            return node_container
        node_size = None
        if 'node_display_width' in saved and 'node_display_height' in saved:
            node_size = (saved['node_display_width'], saved['node_display_height'])
        win_size = saved.get('win_size')
        win_size = tuple(win_size[:2]) if isinstance(win_size, (list, tuple)) and len(win_size) >= 2 else None
        if node_size is None and win_size is None and 'display_mode' not in saved:
            return node_container  # only ever saved other settings: new defaults apply
        if saved.get('display_mode', 'window') == 'node':
            size = node_size or (640, 480)
        else:
            size = win_size or node_size or (640, 480)
        merged = dict(properties)
        for i, (name, value) in enumerate(zip(('display_width', 'display_height'), size)):
            merged[f'merged_display_size_{i}'] = {'name': name, 'value': int(value), 'value_type': 'int'}
        return {**node_container, 'properties': merged}

    def toggle_auto_render(self):
        # The frame task is always registered (it also services renders
        # deferred from off-main-thread triggers); frame_task reads
        # auto_render directly, so there is nothing to toggle here.
        pass

    # --- UI event capture for the DPG-window (readback) display path ---
    # DPG handlers are global, so each callback gates on this node's display
    # window being focused (keys) or hovered (mouse) before queueing.

    def _dpg_ui_window(self):
        mode = self.display_mode_option()
        if mode == 'window':
            win = self.external_window
        elif mode == 'fullscreen':
            win = self.fullscreen_window
        elif mode == 'node' and self.node_mouse_events_option():
            win = self.image_item
        else:
            win = None
        if win is not None and dpg.does_item_exist(win):
            return win
        return None

    # --- trackpad gestures (macOS), from mac_gestures ---
    # dpg rounds trackpad scrolling to whole wheel steps and never reports a
    # pinch; mac_gestures hooks the window for both. Over this node's
    # picture a two-finger move pans the camera, a pinch zooms it, and a
    # mouse wheel zooms it as before. Cmd-scroll stays the patcher's zoom.
    # The listeners run inside dpg's event polling, so they only add up the
    # numbers; _take_gestures turns them into ui events once a frame.

    def _gesture_scroll(self, dx, dy, precise, flags, momentum):
        if self._dpg_ui_registry is None:
            return      # no display taking mouse events
        if flags & (mac_gestures.COMMAND | mac_gestures.OPTION | mac_gestures.CONTROL):
            return
        with self._gesture_lock:
            if precise:
                self._gesture_pending[0] += dx
                self._gesture_pending[1] += dy
            elif not momentum:
                self._gesture_pending[2] += dy

    def _gesture_magnify(self, amount, flags):
        if self._dpg_ui_registry is None:
            return
        with self._gesture_lock:
            # summed in log terms, so many small steps compose exactly
            if amount > -1.0:
                self._gesture_pending[3] += math.log1p(amount)

    def _take_gestures(self):
        """Main thread, once a frame: the gestures since the last frame, as
        ui events, if the pointer is over the picture."""
        with self._gesture_lock:
            pan_x, pan_y, lines, magnify = self._gesture_pending
            self._gesture_pending = [0.0, 0.0, 0.0, 0.0]
        if not (pan_x or pan_y or lines or magnify):
            return
        win = self._dpg_ui_window()
        if win is None or not dpg.is_item_hovered(win):
            return
        if pan_x or pan_y:
            # points -> a fraction of the image as shown, which is what the
            # camera needs to keep the scene under the fingers
            w, h = self._dpg_ui_mouse_uv(win, 1.0, 1.0)
            self._push_dpg_ui_event(['pan', pan_x * w, pan_y * h])
        if lines:
            self._push_dpg_ui_event(['scroll', 0.0, lines])
        if magnify:
            self._push_dpg_ui_event(['magnify', math.expm1(magnify)])

    def _push_dpg_ui_event(self, event):
        if len(self._dpg_ui_events) < 256:
            self._dpg_ui_events.append(event)

    def _dpg_ui_mouse_xy(self, win):
        # report positions relative to the displayed image's top-left, so
        # coordinates land in the same space as the native-window path
        x, y = dpg.get_mouse_pos(local=False)
        origin = None
        children = dpg.get_item_children(win, slot=1)
        if children:
            for child in children:
                if dpg.get_item_type(child) == "mvAppItemType::mvImage":
                    origin = dpg.get_item_rect_min(child)
                    break
        if origin is None:
            origin = dpg.get_item_rect_min(win)
        return int(x - origin[0]), int(y - origin[1])

    def _dpg_ui_mouse_uv(self, win, x, y):
        # The click as a 0..1 fraction of the displayed image, top-left
        # origin. Pixel positions are in whatever size the image happens to be
        # shown at, which nothing downstream can know; anything that has to
        # turn a click into a ray through the scene (mgl_regions' picking)
        # needs it in these terms.
        size = None
        children = dpg.get_item_children(win, slot=1)
        if children:
            for child in children:
                if dpg.get_item_type(child) == "mvAppItemType::mvImage":
                    size = dpg.get_item_rect_size(child)
                    break
        if size is None:
            size = dpg.get_item_rect_size(win)
        return x / max(1.0, float(size[0])), y / max(1.0, float(size[1]))

    def _dpg_ui_key(self, sender, key):
        win = self._dpg_ui_window()
        if win is None or not dpg.is_item_focused(win):
            return
        char_map, special = _dpg_ui_key_maps()
        if key in char_map:
            shift = (dpg.is_key_down(dpg.mvKey_LShift)
                     or dpg.is_key_down(dpg.mvKey_RShift))
            code = _char_code_with_shift(char_map[key], shift)
        else:
            code = special.get(key)
        if code is not None:
            self._push_dpg_ui_event(['key', code])

    def _dpg_ui_mouse_click(self, sender, button):
        win = self._dpg_ui_window()
        if win is None or not dpg.is_item_hovered(win):
            return
        self._dpg_mouse_captured = True
        x, y = self._dpg_ui_mouse_xy(win)
        u, v = self._dpg_ui_mouse_uv(win, x, y)
        self._push_dpg_ui_event(['mouse_down', x, y, int(button), u, v, _dpg_ui_mods()])

    def _dpg_ui_mouse_release(self, sender, button):
        # gate on capture or focus, not hover, so the release that ends a
        # drag outside the window is still reported
        captured = self._dpg_mouse_captured
        self._dpg_mouse_captured = False
        win = self._dpg_ui_window()
        if win is None or not (captured or dpg.is_item_focused(win)):
            return
        x, y = self._dpg_ui_mouse_xy(win)
        u, v = self._dpg_ui_mouse_uv(win, x, y)
        self._push_dpg_ui_event(['mouse_up', x, y, int(button), u, v, _dpg_ui_mods()])

    def _dpg_ui_mouse_move(self, sender, app_data):
        win = self._dpg_ui_window()
        if win is None or not dpg.is_item_hovered(win):
            return
        x, y = self._dpg_ui_mouse_xy(win)
        for button in (0, 1, 2):
            if dpg.is_mouse_button_down(button):
                # only report drags whose press landed on this display, so a
                # drag that began elsewhere (e.g. moving another node across
                # the image) doesn't register as a drag here
                if self._dpg_mouse_captured:
                    # u, v as on mouse_down: a pan needs the move as a
                    # fraction of the image, which pixels alone cannot give
                    u, v = self._dpg_ui_mouse_uv(win, x, y)
                    self._push_dpg_ui_event(['mouse_drag', x, y, button, u, v])
                return
        self._push_dpg_ui_event(['mouse_move', x, y])

    def scroll_items(self):
        if self.display_mode_option() == 'node' and self.node_mouse_events_option():
            return [self.image_item]
        return []

    def _dpg_ui_mouse_wheel(self, sender, delta):
        if mac_gestures.installed():
            return      # the exact path, _gesture_scroll, has it
        win = self._dpg_ui_window()
        if win is None or not dpg.is_item_hovered(win):
            return
        self._push_dpg_ui_event(['scroll', 0.0, float(delta)])

    def _ensure_dpg_ui_handlers(self, enable):
        if enable and self._dpg_ui_registry is None:
            with dpg.handler_registry() as registry:
                dpg.add_key_press_handler(callback=self._dpg_ui_key)
                dpg.add_mouse_click_handler(callback=self._dpg_ui_mouse_click)
                dpg.add_mouse_release_handler(callback=self._dpg_ui_mouse_release)
                dpg.add_mouse_move_handler(callback=self._dpg_ui_mouse_move)
                dpg.add_mouse_wheel_handler(callback=self._dpg_ui_mouse_wheel)
            self._dpg_ui_registry = registry
        elif not enable and self._dpg_ui_registry is not None:
            if dpg.does_item_exist(self._dpg_ui_registry):
                dpg.delete_item(self._dpg_ui_registry)
            self._dpg_ui_registry = None
            self._dpg_ui_events = []

    def _ensure_texture(self):
        # Pre-create a zero-filled raw texture so Metal has time to upload it before
        # any dpg.add_image widget samples it. Without this, the texture is created
        # and first sampled in the same DPG frame (during the first execute()), racing
        # the Metal upload and producing one 'GLD_TEXTURE_INDEX_2D is unloadable' log
        # at startup. After pre-warm, the existing execute() path takes the
        # set_value() branch on its first run instead of add_raw_texture().
        if self.texture_tag is not None and dpg.does_item_exist(self.texture_tag):
            return
        n_pixels = self.width * self.height * 4
        if self._pixel_buf is None or self._pixel_buf.size != n_pixels:
            self._pixel_buf = np.zeros(n_pixels, dtype=np.float32)
        with dpg.texture_registry(show=False):
            self.texture_tag = dpg.add_raw_texture(
                self.width, self.height, self._pixel_buf,
                format=dpg.mvFormat_Float_rgba
            )

    def _listen_for_gestures(self):
        if mac_gestures.installed():
            mac_gestures.add_scroll_listener(self._gesture_scroll)
            mac_gestures.add_magnify_listener(self._gesture_magnify)

    def custom_create(self, from_file):
        # Always registered: renders auto_render frames and replays renders
        # requested from off-main threads (GL work must stay on this thread).
        self.add_frame_task()
        self._ensure_texture()
        self._listen_for_gestures()

    def frame_task(self):
        if self._render_requested or self.auto_render_input():
            self._render_requested = False
            self.execute()

    def custom_cleanup(self):
        self.remove_frame_tasks()
        mac_gestures.remove_scroll_listener(self._gesture_scroll)
        mac_gestures.remove_magnify_listener(self._gesture_magnify)
        if self._dpg_ui_registry is not None and dpg.does_item_exist(self._dpg_ui_registry):
            dpg.delete_item(self._dpg_ui_registry)
        if self.texture_tag:
            dpg.delete_item(self.texture_tag)
        if self.external_window:
            dpg.delete_item(self.external_window)
        if self.fullscreen_window:
            dpg.delete_item(self.fullscreen_window)
        # Hide/destroy native window if this node owns one
        if self._native_win:
            self._native_win.destroy()
            self._native_win = None
        # Hide pyglet window if it was shown (macOS/Windows)
        self.context.hide_window()
        if hasattr(self, 'render_target') and self.render_target:
            self.render_target.release()
        for pbo in self._pbo:
            if pbo is not None:
                pbo.release()

    def resize(self):
        self.width = max(1, self.width_option())
        self.height = max(1, self.height_option())

    def _on_title_bar_changed(self):
        self._render_requested = True  # apply it now even with auto_render off

    def _on_display_size_changed(self):
        # The options are the size at 100%; what is drawn in the node follows
        # the zoom. A window picks its size up from the options every frame.
        w = max(1, self.display_width_option())
        h = max(1, self.display_height_option())
        if self.image_item and dpg.does_item_exist(self.image_item):
            dpg.set_item_width(self.image_item, self.zoomed(w))
            dpg.set_item_height(self.image_item, self.zoomed(h))
        rh = self.node_resize_handle
        if rh is not None and dpg.does_item_exist(rh.uuid):
            dpg.set_item_width(rh.uuid, self.zoomed(w))

    def custom_zoom(self, ratio, exact):
        # Sized from the options rather than scaled, so every zoom is exact.
        self._on_display_size_changed()

    def _on_node_resize_drag(self, new_w, new_h):
        # Default drag updates display size only (via width_option=display_*).
        # Shift held also resizes the render texture for crisp high-res output.
        if Node.app.shift_down():
            self.width_option.set(int(new_w))
            self.height_option.set(int(new_h))
            self.resize()

    def _create_node_image(self, w, h, before=None):
        kwargs = {}
        if before is not None:
            kwargs['before'] = before
        # w and h are the size at 100%: the picture is drawn at the zoom.
        if self.node_mouse_events_option():
            item = dpg.add_image_button(
                self.texture_tag, parent=self.image_attribute,
                width=self.zoomed(w), height=self.zoomed(h), **kwargs,
            )
            dpg.bind_item_theme(item, _get_node_image_button_theme())
        else:
            item = dpg.add_image(
                self.texture_tag, parent=self.image_attribute,
                width=self.zoomed(w), height=self.zoomed(h), **kwargs,
            )
        return item

    def _install_node_resize_handle(self, bar_width):
        from dpg_system.node import ResizeHandle, _get_resize_handle_theme
        btn = dpg.add_button(parent=self.image_attribute, label='',
                             width=self.zoomed(int(bar_width)), height=self.zoomed(4))
        handle = ResizeHandle(
            btn, self.image_item, axis='xy',
            width_option=self.display_width_option,
            height_option=self.display_height_option,
            sync_width=True, sync_height=False,
            on_resize=self._on_node_resize_drag, zoom_aware=True,
        )
        dpg.set_item_user_data(btn, handle)
        dpg.bind_item_theme(btn, _get_resize_handle_theme())
        self.node_resize_handle = handle

    def _sync_window_size_from_native(self, get_size_fn):
        """If the native window size drifts between frames and Shift is held,
        bump width_option/height_option so the render texture matches.

        Drift-based (not option-based) on purpose: comparing actual to option
        triggers a feedback runaway on Retina macOS where pyglet's get_size()
        and set_size() use different pixel units, so any sync-back would push
        the option larger, which then re-enters show_window and grows again."""
        try:
            actual_size = get_size_fn()
        except Exception:
            return
        if actual_size is None:
            return
        aw, ah = int(actual_size[0]), int(actual_size[1])
        if aw <= 0 or ah <= 0 or aw > 16384 or ah > 16384:
            return
        last = getattr(self, '_last_actual_win_size', None)
        self._last_actual_win_size = (aw, ah)
        if last is None or (aw == last[0] and ah == last[1]):
            return
        if self.match_texture_to_window_option():
            cur_w = self.width_option()
            cur_h = self.height_option()
            if aw != cur_w or ah != cur_h:
                self.width_option.set(aw)
                self.height_option.set(ah)
                self.resize()

    def update_display(self, mode):
        # ... (Node display logic omitted for brevity if unchanged, but I need to include context to replace correctly)
        # Handle Node Display
        if mode == 'node':
            # Interactive display uses an image_button (captures the mouse, so
            # dragging on it orbits/interacts instead of moving the node).
            desired_type = ("mvAppItemType::mvImageButton"
                            if self.node_mouse_events_option()
                            else "mvAppItemType::mvImage")
            # Check if we need to recreate image (missing, wrong texture or wrong type)
            recreate = False
            if self.image_item is None:
                recreate = True
            elif not dpg.does_item_exist(self.image_item):
                recreate = True
            elif dpg.get_item_type(self.image_item) != desired_type:
                recreate = True
            else:
                # Check if texture matches
                current_conf = dpg.get_item_configuration(self.image_item)
                if current_conf.get('texture_tag') != self.texture_tag:
                    recreate = True

            if recreate:
                if self.image_item and dpg.does_item_exist(self.image_item):
                    dpg.delete_item(self.image_item)
                self.image_item = None

                # We need a parent. Use static attribute.
                if not hasattr(self, 'image_attribute') or self.image_attribute is None:
                     self.image_attribute = dpg.add_node_attribute(attribute_type=dpg.mvNode_Attr_Static, parent=self.uuid)

                # Check if attribute exists
                if not dpg.does_item_exist(self.image_attribute):
                    self.image_attribute = dpg.add_node_attribute(attribute_type=dpg.mvNode_Attr_Static, parent=self.uuid)

                disp_w = max(1, self.display_width_option())
                disp_h = max(1, self.display_height_option())

                # Preserve the resize bar across texture swaps: insert the
                # new image before it and re-point its ResizeHandle target.
                # Otherwise an in-flight Shift+drag (which references the bar
                # and the old image UUIDs) goes stale the moment the texture
                # is reallocated.
                rh = self.node_resize_handle
                if rh is not None and dpg.does_item_exist(rh.uuid):
                    self.image_item = self._create_node_image(disp_w, disp_h, before=rh.uuid)
                    rh.target_uuid = self.image_item
                else:
                    self.node_resize_handle = None
                    self.image_item = self._create_node_image(disp_w, disp_h)
                    self._install_node_resize_handle(disp_w)
        else:
            if self.image_item:
                dpg.delete_item(self.image_item)
                self.image_item = None
            if self.node_resize_handle is not None and dpg.does_item_exist(self.node_resize_handle.uuid):
                dpg.delete_item(self.node_resize_handle.uuid)
            self.node_resize_handle = None
            if hasattr(self, 'image_attribute') and self.image_attribute:
                 dpg.delete_item(self.image_attribute)
                 self.image_attribute = None

        # Handle Window Display
        if mode == 'window':
            if self.external_window is None or not dpg.does_item_exist(self.external_window):
                disp_w = max(1, self.display_width_option())
                disp_h = max(1, self.display_height_option())
                self._dpg_window_size = (disp_w, disp_h)
                with dpg.window(label="MGL Output", width=disp_w, height=disp_h,
                                no_title_bar=not self.title_bar_option()) as win:
                    self.external_window = win
                    dpg.add_image(self.texture_tag, parent=win)
            else:
                # Sync Window Size
                disp_w = max(1, self.display_width_option())
                disp_h = max(1, self.display_height_option())
                # As with the native window: a changed setting resizes the
                # window, and otherwise a window dragged to a new size keeps it.
                current = (dpg.get_item_width(self.external_window), dpg.get_item_height(self.external_window))
                if (disp_w, disp_h) != self._dpg_window_size:
                    dpg.configure_item(self.external_window, width=disp_w, height=disp_h)
                elif current != self._dpg_window_size:
                    disp_w, disp_h = current
                    self.display_width_option.set(disp_w)
                    self.display_height_option.set(disp_h)
                self._dpg_window_size = (disp_w, disp_h)
                dpg.configure_item(self.external_window, show=True,
                                   no_title_bar=not self.title_bar_option())
                
                # Check image inside window
                children = dpg.get_item_children(self.external_window, slot=1)
                image_found = False
                if children:
                    for child in children:
                        if dpg.get_item_type(child) == "mvAppItemType::mvImage":
                             if dpg.get_item_configuration(child).get('texture_tag') != self.texture_tag:
                                 dpg.delete_item(child)
                             else:
                                 image_found = True
                                 # Image should fill window?
                                 # If we just let it be, it stays texture size.
                                 # We want it to match render size, which matches window size.
                                 dpg.configure_item(child, width=disp_w, height=disp_h)
                
                if not image_found:
                    dpg.add_image(self.texture_tag, parent=self.external_window, width=disp_w, height=disp_h)
        else:
            if self.external_window:
                dpg.delete_item(self.external_window)
                self.external_window = None

        # Handle Fullscreen Display
        if mode == 'fullscreen':
            vp_width = dpg.get_viewport_width()
            vp_height = dpg.get_viewport_height()
            
            if self.fullscreen_window is None or not dpg.does_item_exist(self.fullscreen_window):
                with dpg.window(label="MGL Fullscreen", no_title_bar=True, no_resize=True, no_move=True, no_scrollbar=True, no_collapse=True, no_background=True, show=True) as win:
                    self.fullscreen_window = win
                    dpg.set_item_pos(win, [0, 0])
                    dpg.set_item_width(win, vp_width)
                    dpg.set_item_height(win, vp_height)
                    dpg.add_image(self.texture_tag, parent=win, width=vp_width, height=vp_height)
            else:
                dpg.configure_item(self.fullscreen_window, show=True)
                dpg.set_item_width(self.fullscreen_window, vp_width)
                dpg.set_item_height(self.fullscreen_window, vp_height)
                
                # Check image
                children = dpg.get_item_children(self.fullscreen_window, slot=1)
                image_found = False
                if children:
                    for child in children:
                         if dpg.get_item_type(child) == "mvAppItemType::mvImage":
                             if dpg.get_item_configuration(child).get('texture_tag') != self.texture_tag:
                                 dpg.delete_item(child)
                             else:
                                 image_found = True
                                 dpg.configure_item(child, width=vp_width, height=vp_height)
                if not image_found:
                     dpg.add_image(self.texture_tag, parent=self.fullscreen_window, width=vp_width, height=vp_height)
        else:
            if self.fullscreen_window:
                dpg.delete_item(self.fullscreen_window)
                self.fullscreen_window = None

    def _read_back_render_target(self):
        # Resolve MSAA if needed
        rt = self.render_target
        if rt.samples > 0 and rt.msaa_fbo:
            self.context.ctx.copy_framebuffer(rt.fbo, rt.msaa_fbo)

        buf_size = self.width * self.height * 4  # RGBA uint8

        # Recreate PBOs if resolution changed
        if self._pbo_width != self.width or self._pbo_height != self.height:
            for i in range(2):
                if self._pbo[i] is not None:
                    self._pbo[i].release()
                self._pbo[i] = self.context.ctx.buffer(reserve=buf_size)
            self._pbo_width = self.width
            self._pbo_height = self.height
            self._pbo_ready = False
            self._pbo_index = 0

        # Determine which PBO to write into (current) and which to read from (previous)
        write_pbo = self._pbo[self._pbo_index]
        read_pbo = self._pbo[1 - self._pbo_index]

        # Initiate async DMA transfer: FBO -> write_pbo
        rt.fbo.read_into(write_pbo, components=4)

        # Read from the OTHER PBO (filled last frame)
        if self._pbo_ready:
            data = read_pbo.read()
        else:
            # First frame: fall back to synchronous read
            data = write_pbo.read()
            self._pbo_ready = True

        # Swap PBO index for next frame
        self._pbo_index = 1 - self._pbo_index
        return data

    def execute(self):
        # GL calls are only valid on the main thread (the GL context is
        # current there; moderngl is not thread-safe). A trigger arriving on
        # any other thread - e.g. a mocap streaming chain banging 'render' -
        # latches a request that frame_task replays on the main thread next
        # tick. Rendering off-thread segfaults in libGL (glUseProgram /
        # glDeleteBuffers) at unpredictable moments.
        if threading.current_thread() is not threading.main_thread():
            self._render_requested = True
            return
        # GL context creation is deferred when the node was created off the
        # main thread (Cocoa constraint); skip rendering until the main loop's
        # frame task can create it.
        if not self.context.ensure_ready():
            return
        mode = self.display_mode_option()

        # Forward mouse/keyboard events captured by this node's display window
        # (native window or DPG fallback window) out the ui output.
        ui_events = None
        if self._native_win is not None:
            # pyglet path only: Cocoa never delivers key repeats to pyglet's
            # handlers, so the window synthesizes them at the OS repeat rate
            poll_repeats = getattr(self._native_win, 'poll_repeats', None)
            if poll_repeats is not None:
                poll_repeats()
            ui_events = getattr(self._native_win, 'ui_events', None)
            if ui_events:
                self._native_win.ui_events = []
        self._take_gestures()
        if self._dpg_ui_events:
            ui_events = (ui_events or []) + self._dpg_ui_events
            self._dpg_ui_events = []
        if ui_events:
            view = self._orbit_view
            aspect = self.width / self.height if self.height else 1.0
            for event in ui_events:
                (view['yaw'], view['elevation'], view['distance'], self._orbit_drag_last,
                 view['target']) = orbit_ui_event(
                    event, view['yaw'], view['elevation'], view['distance'], self._orbit_drag_last,
                    ORBIT_DRAG_SPEED, ORBIT_ZOOM_SPEED,
                    target=list(view['target']), fov=view.get('fov', 60.0), aspect=aspect)
                self.ui_output.send(event)

        # Escape Exits Fullscreen. When the native window has focus, DPG never
        # sees the key, so also check the events captured from that window.
        escape_pressed = dpg.is_key_pressed(dpg.mvKey_Escape)
        if not escape_pressed and ui_events:
            escape_pressed = any(e[0] == 'key' and e[1] == 256 for e in ui_events)
        if mode == 'fullscreen' and escape_pressed:
            mode = 'window'
            self.display_mode_option.set('window')
            dpg.set_value(self.display_mode_option.widget.uuid, 'window')

        # Determine if we can use direct-to-screen for this mode.
        # On Linux, native windows are created lazily inside `with self.context`,
        # so we don't need to pre-check has_direct_window.
        import sys as _sys
        if _sys.platform.startswith('linux'):
            use_direct = mode in ('window', 'fullscreen')
        else:
            use_direct = (mode in ('window', 'fullscreen') and
                          self.context.has_direct_window)

        # DPG fallback windows need global DPG handlers to capture ui events;
        # only keep them installed while that display path is active. Node-mode
        # display also uses them when node_mouse_events is on.
        self._ensure_dpg_ui_handlers(
            (not use_direct and mode in ('window', 'fullscreen'))
            or (mode == 'node' and self.node_mouse_events_option()))

        # 0. Sync DPG Window Image Size (only when using readback path)
        if not use_direct:
            if self.external_window and dpg.does_item_exist(self.external_window) and mode == 'window':
                 win_w = dpg.get_item_width(self.external_window)
                 win_h = dpg.get_item_height(self.external_window)
                 children = dpg.get_item_children(self.external_window, slot=1)
                 if children:
                     for child in children:
                         if dpg.get_item_type(child) == "mvAppItemType::mvImage":
                             if dpg.get_item_width(child) != win_w or dpg.get_item_height(child) != win_h:
                                 dpg.configure_item(child, width=win_w, height=win_h)

                 # If 'match_texture_to_window' is on, any window resize also
                 # bumps the render texture so the texture follows. We can't
                 # rely on a Shift modifier here because the OS swallows
                 # modifier keys during native window resize, so a per-node
                 # toggle is the only signal we can trust.
                 last = getattr(self, '_last_dpg_win_size', None)
                 self._last_dpg_win_size = (win_w, win_h)
                 if last is not None and (win_w != last[0] or win_h != last[1]):
                     if self.match_texture_to_window_option():
                         if win_w != self.width_option() or win_h != self.height_option():
                             self.width_option.set(int(win_w))
                             self.height_option.set(int(win_h))
                             self.resize()

        # Update FBO size/Check
        try:
            samples = int(self.samples_option())
        except:
            samples = 4

        # --- Render Scene ---
        # Scope the GL context: during DPG's frame, DPG's own context is current.
        # We must make OUR context (pyglet's) current for all GL operations,
        # then restore DPG's context on exit.
        with self.context:
            # Create/update render target
            if self.render_target is None or self.render_target.width != self.width or self.render_target.height != self.height or self.render_target.samples != samples:
                if self.render_target:
                    self.render_target.release()
                self.render_target = self.context.create_render_target(self.width, self.height, samples)

            # Activate Local Target
            self.context.use_render_target(self.render_target)

            # Reset Context State
            self.context.current_color = (1.0, 1.0, 1.0, 1.0)
            self.context.lights = []
            self.context.default_light_count = 0
            self.context.current_material = {
                'ambient': [0.1, 0.1, 0.1],
                'diffuse': [1.0, 1.0, 1.0],
                'specular': [0.5, 0.5, 0.5],
                'shininess': 32.0
            }

            # The default lights (the first mgl_light in the chain removes them)
            for pos in DEFAULT_LIGHT_POSITIONS:
                self.context.lights.append({
                    'pos': list(pos),
                    'ambient': [0.5, 0.5, 0.5],
                    'diffuse': [1.0, 1.0, 1.0],
                    'specular': [0.6, 0.6, 0.6],
                    'intensity': DEFAULT_LIGHT_INTENSITY
                })
            self.context.default_light_count = len(DEFAULT_LIGHT_POSITIONS)

            # The built-in camera (a camera node in the chain replaces it for
            # whatever is drawn after that node)
            view = self._orbit_view
            eye, up = orbit_eye_and_up(view['target'], view['distance'], view['yaw'], view['elevation'])
            aspect = self.width / self.height if self.height > 0 else 1.0
            self.context.set_projection_matrix(perspective(view['fov'], aspect, view['near'], view['far']))
            self.context.set_view_matrix(look_at(eye, view['target'], up))
            if 'view_pos' in self.context.default_shader:
                self.context.default_shader['view_pos'].value = tuple(eye)

            # Sync back actual samples if fallback occurred
            if self.render_target.samples != samples:
                self.samples_option.set(str(self.render_target.samples))

            # Clear
            cc = self.clear_color_option()
            if np.isscalar(cc):
                cc = [float(cc), 0.0, 0.0, 1.0]
            else:
                cc = list(cc)
                while len(cc) < 4:
                    cc.append(1.0 if len(cc) == 3 else 0.0)
            self.context.clear(*cc[:4])

            # Signal Downstream to Draw
            self.mgl_chain_output.send('draw')

            # --- Display Path ---
            if use_direct:
                # === DIRECT-TO-SCREEN: blit FBO to per-node native window (zero readback) ===
                self._was_use_direct = True
                import sys as _sys

                # Lazily create this node's own native window (Linux: GLFW
                # wrapping DPG's handle; macOS/Windows: pyglet window sharing
                # the master moderngl context).
                if self._native_win is None:
                    if _sys.platform.startswith('linux'):
                        from dpg_system.moderngl_base import MGLNativeWindow
                        dpg_handle = getattr(self.context, '_dpg_glfw_win', None)
                        if dpg_handle:
                            self._native_win = MGLNativeWindow(dpg_handle)
                            if not self._native_win.available:
                                print('[MGLContextNode] per-node native window unavailable')
                    else:
                        from dpg_system.moderngl_base import MGLDisplayWindow
                        self._native_win = MGLDisplayWindow(self.context)
                        if not self._native_win.available:
                            print('[MGLContextNode] per-node display window unavailable')

                if self._native_win and self._native_win.available:
                    win_w = int(self.display_width_option())
                    win_h = int(self.display_height_option())
                    if win_w <= 0: win_w = self.width
                    if win_h <= 0: win_h = self.height

                    # A window dragged to a new size keeps it. A changed setting
                    # wins over a drag: it is what show() is about to apply.
                    if mode != 'fullscreen' and self._native_win.applied_size == (win_w, win_h):
                        dragged = self._native_win.poll_user_resize()
                        if dragged is not None:
                            win_w, win_h = dragged
                            self.display_width_option.set(win_w)
                            self.display_height_option.set(win_h)

                    self._native_win.show(win_w, win_h,
                                          title=f'MGL Output ({self.label})',
                                          fullscreen=(mode == 'fullscreen'),
                                          title_bar=bool(self.title_bar_option()))

                    if mode != 'fullscreen':
                        # Size sync: user-drag of native window
                        self._sync_window_size_from_native(self._native_win.get_size)

                        # Position sync
                        actual_pos = self._native_win.get_pos()
                        if actual_pos is not None:
                            widget_pos = self.win_pos_option()
                            if np.isscalar(widget_pos):
                                widget_pos = [widget_pos, widget_pos]
                            wx, wy = int(widget_pos[0]), int(widget_pos[1])
                            ax, ay = actual_pos
                            if wx != ax or wy != ay:
                                last = getattr(self, '_last_win_pos', None)
                                if last is not None and wx == last[0] and wy == last[1]:
                                    self.win_pos_option.widget.set([float(ax), float(ay)])
                                    self._last_win_pos = (ax, ay)
                                else:
                                    self._native_win.set_pos(wx, wy)
                                    self._last_win_pos = (wx, wy)
                            else:
                                self._last_win_pos = (ax, ay)

                    # MSAA resolve on master context, then blit on the
                    # per-node window's own context.
                    if self.render_target.samples > 0 and self.render_target.msaa_fbo:
                        self.context.ctx.copy_framebuffer(
                            self.render_target.fbo, self.render_target.msaa_fbo)
                    self._native_win.blit(self.render_target)

                # Clean up ALL DPG display elements (node image, external window, fullscreen)
                if self.image_item and dpg.does_item_exist(self.image_item):
                    dpg.delete_item(self.image_item)
                    self.image_item = None
                if hasattr(self, 'image_attribute') and self.image_attribute and dpg.does_item_exist(self.image_attribute):
                    dpg.delete_item(self.image_attribute)
                    self.image_attribute = None
                if self.external_window and dpg.does_item_exist(self.external_window):
                    dpg.delete_item(self.external_window)
                    self.external_window = None
                if self.fullscreen_window and dpg.does_item_exist(self.fullscreen_window):
                    dpg.delete_item(self.fullscreen_window)
                    self.fullscreen_window = None

            else:
                # === READBACK PATH: PBO → CPU → DPG texture ===

                # Hide native windows ONLY on the transition from direct mode.
                # The shared pyglet window must not be hidden every frame —
                # another mgl_context node may still need it, and every show()
                # makes the pyglet window steal focus from the editor.
                if getattr(self, '_was_use_direct', False):
                    if self._native_win:
                        self._native_win.hide()
                    if not _sys.platform.startswith('linux'):
                        self.context.hide_window()
                self._was_use_direct = False

                # Off shows nothing, so there is nothing to read back
                if mode == 'off':
                    self._pbo_ready = False
                else:
                    data = self._read_back_render_target()

        # --- CPU-side pixel processing (outside GL context scope) ---
        if not use_direct and mode != 'off':
            raw = np.frombuffer(data, dtype=np.uint8).reshape(self.height, self.width, 4)[::-1]

            n_pixels = self.height * self.width * 4
            if self._pixel_buf is None or self._pixel_buf.size != n_pixels:
                self._pixel_buf = np.empty(n_pixels, dtype=np.float32)

            np.copyto(self._pixel_buf.reshape(self.height, self.width, 4),
                      raw, casting='unsafe')
            self._pixel_buf *= (1.0 / 255.0)
            pixels = self._pixel_buf

            if self.texture_tag is None or not dpg.does_item_exist(self.texture_tag):
                 with dpg.texture_registry(show=False):
                    self.texture_tag = dpg.add_raw_texture(self.width, self.height, pixels,
                                                           format=dpg.mvFormat_Float_rgba)
            else:
                tex_w = dpg.get_item_width(self.texture_tag)
                tex_h = dpg.get_item_height(self.texture_tag)

                if tex_w != self.width or tex_h != self.height:
                     dpg.delete_item(self.texture_tag)
                     self._pixel_buf = np.empty(self.width * self.height * 4, dtype=np.float32)
                     pixels = self._pixel_buf
                     np.copyto(pixels.reshape(self.height, self.width, 4), raw, casting='unsafe')
                     pixels *= (1.0 / 255.0)
                     with dpg.texture_registry(show=False):
                        self.texture_tag = dpg.add_raw_texture(self.width, self.height, pixels,
                                                               format=dpg.mvFormat_Float_rgba)
                else:
                    dpg.set_value(self.texture_tag, pixels)

        # Update DPG display widgets
        if not use_direct:
            self.update_display(mode)


class MGLTransformNode(MGLNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLTransformNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)
        self.ctx = None

    def get_translation_matrix(self, t):
        m = np.identity(4, dtype=np.float32)
        m[:3, 3] = t
        return m
    
    def get_scale_matrix(self, s):
        return np.diag([s[0], s[1], s[2], 1.0]).astype(np.float32)
    
    def get_rotation_matrix(self, r):
        # Euler XYZ
        # Use helper from matrix_utils or build it
        rx = rotation_matrix(r[0], [1, 0, 0])
        ry = rotation_matrix(r[1], [0, 1, 0])
        rz = rotation_matrix(r[2], [0, 0, 1])
        # Order implies T * R * S usually, or T * Rz * Ry * Rx * S
        # matrix multiplication is associative but not commutative.
        # we want R = Rz * Ry * Rx
        return np.dot(rz, np.dot(ry, rx))

    def remember_state(self):
        if self.ctx is not None:
            self.ctx.push_matrix()

    def restore_state(self):
        if self.ctx is not None:
            self.ctx.pop_matrix()

    def draw(self):
        if self.ctx is not None:
            self.perform_transformation()

    def perform_transformation(self):
        pass


class MGLTransformationNode(MGLTransformNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLTransformationNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)
        self.translate_input = self.add_input(label='translate', widget_type='drag_float_n', default_value=[0, 0, 0], speed=1.0, columns=3)
        self.rotate_input = self.add_input(label='rotate', widget_type='drag_float_n', default_value=[0, 0, 0], speed=1.0, columns=3)
        self.scale_input = self.add_input(label='scale', widget_type='drag_float_n', default_value=[1, 1, 1], speed=1.0, columns=3)

    def custom_create(self, from_file):
        dpg.configure_item(self.translate_input.widget.uuids[2], label='translate')
        dpg.configure_item(self.translate_input.widget.uuids[0], width=45)
        dpg.configure_item(self.translate_input.widget.uuids[1], width=45)
        dpg.configure_item(self.translate_input.widget.uuids[2], width=45)
        dpg.configure_item(self.rotate_input.widget.uuids[2], label='rotate')
        dpg.configure_item(self.rotate_input.widget.uuids[0], width=45)
        dpg.configure_item(self.rotate_input.widget.uuids[1], width=45)
        dpg.configure_item(self.rotate_input.widget.uuids[2], width=45)
        dpg.configure_item(self.rotate_input.widget.uuids[0], speed=1.0)
        dpg.configure_item(self.rotate_input.widget.uuids[1], speed=1.0)
        dpg.configure_item(self.rotate_input.widget.uuids[2], speed=1.0)
        dpg.configure_item(self.scale_input.widget.uuids[2], label='scale')
        dpg.configure_item(self.scale_input.widget.uuids[0], width=45)
        dpg.configure_item(self.scale_input.widget.uuids[1], width=45)
        dpg.configure_item(self.scale_input.widget.uuids[2], width=45)

    def perform_transformation(self):
        if self.ctx is not None:
            t = self.translate_input()
            self.ctx.multiply_matrix(self.get_translation_matrix(t))

            # Rotation
            r = self.rotate_input()
            self.ctx.multiply_matrix(self.get_rotation_matrix(r))

            # Scale
            s = self.scale_input()
            self.ctx.multiply_matrix(self.get_scale_matrix(s))


class MGLTransformSingleNode(MGLTransformNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLTransformSingleNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)
        self.values = [0.0, 0.0, 0.0]
        self.values[0] = self.arg_as_float(default_value=0.0)
        self.values[1] = self.arg_as_float(index=1, default_value=0.0)
        self.values[2] = self.arg_as_float(index=2, default_value=0.0)

        self.x = self.add_input('x', widget_type='drag_float', widget_width=50, default_value=self.values[0], callback=self.receive_value)
        self.y = self.add_input('y', widget_type='drag_float', widget_width=50, default_value=self.values[1])
        self.z = self.add_input('z', widget_type='drag_float', widget_width=50, default_value=self.values[2])

        self.reset_button = self.add_property('reset', widget_type='button', callback=self.reset)

    def receive_value(self):
        value = self.x()
        if not np.isscalar(value):
            if isinstance(value, np.ndarray):
                if value.size > 1:
                    value = value.flatten()
                    if value.shape[0] == 3:
                        self.x.set(value[0])
                        self.y.set(value[1])
                        self.z.set(value[2])
            elif isinstance(value, list):
                if len(value) == 3:
                    self.x.set(value[0])
                    self.y.set(value[1])
                    self.z.set(value[2])
            elif self.app.torch_available and isinstance(value, torch.Tensor):
                value = value.flatten().cpu()
                if value.shape[0] == 3:
                    self.x.set(float(value[0]))
                    self.y.set(float(value[1]))
                    self.z.set(float(value[2]))

    def reset(self):
        self.x.set(0.0)
        self.y.set(0.0)
        self.z.set(0.0)

    def perform_transformation(self):
        self.values[0] = self.x()
        self.values[1] = self.y()
        self.values[2] = self.z()
        if self.ctx is not None:
            self.ctx.multiply_matrix(self.get_translation_matrix(self.values))


class MGLRotationNode(MGLTransformSingleNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLRotationNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def custom_create(self, from_file):
        dpg.configure_item(self.x.widget.uuids[0], speed=1.0)
        dpg.configure_item(self.y.widget.uuids[0], speed=1.0)
        dpg.configure_item(self.z.widget.uuids[0], speed=1.0)

    def perform_transformation(self):
        self.values[0] = self.x()
        self.values[1] = self.y()
        self.values[2] = self.z()
        if self.ctx is not None:
            self.ctx.multiply_matrix(self.get_rotation_matrix(self.values))


class MGLScaleNode(MGLTransformSingleNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLScaleNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def reset(self):
        self.x.set(1.0)
        self.y.set(1.0)
        self.z.set(1.0)

    def perform_transformation(self):
        self.values[0] = self.x()
        self.values[1] = self.y()
        self.values[2] = self.z()
        if self.ctx is not None:
            self.ctx.multiply_matrix(self.get_scale_matrix(self.values))


class MGLColorNode(MGLNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLColorNode(name, data, args)

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)
        self.color_input = self.add_input('color', widget_type='color_picker', default_value=[1.0, 1.0, 1.0, 1.0])
        self.prev_color = [1.0, 1.0, 1.0, 1.0]

    def remember_state(self):
        self.prev_color = self.ctx.current_color

    def restore_state(self):
        self.ctx.current_color = self.prev_color

    @staticmethod
    def normalize_rgba(c):
        """A colour as 0-1 [r, g, b, a].

        The scale is decided by r, g, b alone: the colour picker pads a
        3-number colour with alpha 255 even when the colour is 0-1, so an
        alpha above 1 says nothing about the colour's scale. A 0-255 colour is
        scaled to 0-1 (alpha too); an alpha above 1 on a 0-1 colour is read
        as 0-255. A missing alpha is opaque.
        """
        c = [float(v) for v in list(c)[:4]]
        if len(c) < 3:
            return c
        is_255 = max(c[:3]) > 1.0
        rgb = [v / 255.0 for v in c[:3]] if is_255 else c[:3]
        if len(c) == 4:
            a = c[3] / 255.0 if (is_255 or c[3] > 1.0) else c[3]
        else:
            a = 1.0
        return [*rgb, a]

    def draw(self):
        self.ctx.current_color = tuple(self.normalize_rgba(self.color_input()))


class MGLLightNode(MGLNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLLightNode(name, data, args)

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)
        self.pos_input = self.add_input('position', widget_type='drag_float_n', default_value=[0.0, 5.0, 5.0], columns=3)
        self.ambient_input = self.add_input('ambient', widget_type='color_picker', default_value=[0.1, 0.1, 0.1])
        self.diffuse_input = self.add_input('diffuse', widget_type='color_picker', default_value=[1.0, 1.0, 1.0])
        self.specular_input = self.add_input('specular', widget_type='color_picker', default_value=[1.0, 1.0, 1.0])
        self.intensity_input = self.add_input('intensity', widget_type='drag_float', default_value=1.0)
        # Inherits mgl_input/output

    def custom_create(self, from_file):
        dpg.configure_item(self.ambient_input.widget.uuids[0], label='ambient')
        dpg.configure_item(self.diffuse_input.widget.uuids[0], label='diffuse')
        dpg.configure_item(self.specular_input.widget.uuids[0], label='specular')
        dpg.configure_item(self.pos_input.widget.uuids[0], width=45)
        dpg.configure_item(self.pos_input.widget.uuids[1], width=45)
        dpg.configure_item(self.pos_input.widget.uuids[2], width=45)

    def draw(self):
        pos = self.pos_input()
        if len(pos) == 3: pos = [*pos, 1.0]

        if self.ctx is not None:
            # Clear default lights on first user-placed light
            if hasattr(self.ctx, 'default_light_count') and self.ctx.default_light_count > 0:
                self.ctx.lights = self.ctx.lights[self.ctx.default_light_count:]
                self.ctx.default_light_count = 0

            model = self.ctx.get_model_matrix()
            # p_world = M * p_local
            world_pos = np.dot(model, pos)

            # Normalize Colors
            def norm(c):
                if len(c) > 3: c = c[:3]
                if max(c) > 1.0:
                    return [val / 255.0 for val in c]
                return c

            # Register Light
            light_data = {
                'pos': world_pos[:3],
                'ambient': norm(self.ambient_input()),
                'diffuse': norm(self.diffuse_input()),
                'specular': norm(self.specular_input()),
                'intensity': self.intensity_input()
            }
            self.ctx.lights.append(light_data)


class MGLMaterialNode(MGLNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLMaterialNode(name, data, args)

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)
        self.ambient_input = self.add_input('ambient', widget_type='color_picker', default_value=[0.1, 0.1, 0.1])
        self.diffuse_input = self.add_input('diffuse', widget_type='color_picker', default_value=[1.0, 1.0, 1.0])
        self.specular_input = self.add_input('specular', widget_type='color_picker', default_value=[0.5, 0.5, 0.5])
        self.shininess_input = self.add_input('shininess', widget_type='drag_float', default_value=32.0, min_value=1.0, max_value=256.0)
        self.prev_material = None

    def custom_create(self, from_file):
        dpg.configure_item(self.ambient_input.widget.uuids[0], label='ambient')
        dpg.configure_item(self.diffuse_input.widget.uuids[0], label='diffuse')
        dpg.configure_item(self.specular_input.widget.uuids[0], label='specular')

    def remember_state(self):
        self.prev_material = self.ctx.current_material.copy()

    def restore_state(self):
        self.ctx.current_material = self.prev_material

    def draw(self):
        if self.ctx is not None:

            # 0-1 rgba; the scale comes from r, g, b only (see mgl_color)
            norm = MGLColorNode.normalize_rgba

            self.ctx.current_material = {
                'ambient': norm(self.ambient_input()),
                'diffuse': norm(self.diffuse_input()),
                'specular': norm(self.specular_input()),
                'shininess': self.shininess_input()
            }


class MGLTextureNode(MGLNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLTextureNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)
        self.texture = None
        self.width = 0
        self.height = 0
        self.channels = 0
        self.pending_data = None

    def initialize(self, args):
        super().initialize(args)
        # Input: Numpy/Torch array
        self.source_input = self.add_input('source', triggers_execution=True)
        # Output: Texture Object
        self.texture_output = self.add_output('texture')

    def execute(self):
        # The array is only stored here: it may arrive outside the render (a
        # load_bang, a streaming thread), where no GL context is current. It is
        # uploaded when 'draw' passes through.
        if self.source_input.fresh_input:
            data = self.source_input()
            if data is not None:
                self.pending_data = data

        # Handle Chain Propagation (main thread only - a racing consume here
        # would forward 'draw' onto a streaming thread; see MGLNode.execute)
        msg = None
        if self.mgl_input.fresh_input and threading.current_thread() is threading.main_thread():
            msg = self.mgl_input()
            is_draw = msg == 'draw' or (isinstance(msg, list) and len(msg) > 0 and msg[0] == 'draw')
            if is_draw and self.pending_data is not None:
                data = self.pending_data
                self.pending_data = None
                self.update_texture(data)

        # Output Texture
        if self.texture:
            self.texture_output.send(self.texture)

        if msg is not None:
            self.mgl_output.send(msg)

    def update_texture(self, data):
        # Handle formats - the same conversion as mgl_image and the shapes'
        # texture inlets: floats 0..1 are scaled to bytes
        if self.app.torch_available and isinstance(data, torch.Tensor):
            data = data.detach().cpu().numpy()
        if isinstance(data, list):
            data = np.array(data, dtype=np.uint8)

        if not isinstance(data, np.ndarray):
            return
        if data.dtype == np.float32 or data.dtype == np.float64:
            data = np.clip(data * 255, 0, 255).astype(np.uint8)
        else:
            data = data.astype(np.uint8)

        # data shape: [H, W, C], or [H, W] for one channel
        if data.ndim == 2:
            data = data[:, :, np.newaxis]
        if data.ndim != 3:
            print(f"MGLTextureNode: Expected 3D array [H, W, C], got {data.shape}")
            return

        h, w, c = data.shape
        if c not in [1, 3, 4]:
            print(f"MGLTextureNode: Expected 1, 3 or 4 channels, got {c}")
            return

        # Check if recreate needed
        if self.texture is None or w != self.width or h != self.height or c != self.channels:
            if self.texture:
                self.texture.release()
            
            self.width = w
            self.height = h
            self.channels = c
            
            ctx = MGLContext.get_instance().ctx
            self.texture = ctx.texture((w, h), c)
            self.texture.filter = (moderngl.LINEAR, moderngl.LINEAR) # Smooth scaling
            # Flipping? Often textures are upside down relative to GL.
            # Usually images are top-down, GL is bottom-up.
            # Standard is data should be right for GL, or use build_mipmaps
        
        # Write data
        # Note: moderngl expects bytes
        # Provide contiguous bytes
        self.texture.write(data.tobytes())


class MGLShapeNode(MGLNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLShapeNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)

    def end_initialization(self):
        self.mode_input = self.add_input('mode', widget_type='combo', default_value='solid')
        self.mode_input.widget.combo_items = ['solid', 'wireframe', 'points']
        self.cull_input = self.add_input('cull', widget_type='checkbox', default_value=True)
        self.point_size_input = self.add_input('point_size', widget_type='drag_float', widget_width=50, default_value=4.0, min_value=1.0)
        self.point_size_input.widget.speed = 0.1
        self.round_input = self.add_input('round', widget_type='checkbox', default_value=True)
        self.texture_input = self.add_input('texture')
        self.vbo = None
        self.ibo = None
        self.cbo = None     # optional per-vertex colour buffer (render_geometry)
        self.vao = None
        self.prog = None
        # Internal texture for numpy/torch array input
        self._internal_texture = None
        self._int_tex_w = 0
        self._int_tex_h = 0
        self._int_tex_c = 0

    def geometry_changed(self):
        self.vao = None
        self.vbo = None

    def create_geometry(self):
        return None, None

    def render_geometry(self, vertices, indices=None, colors=None):
        """colors: optional (N, 3) float32 per-vertex RGB, bound to the
        default shader's in_color from a second buffer."""
        if self.ctx is not None and vertices is not None and len(vertices) > 0:
            inner_ctx = self.ctx.ctx

            # moderngl's default gc_mode is None: GPU objects are NOT freed on
            # Python GC, so rebinding self.vbo/ibo/vao without releasing the
            # previous ones leaks GPU memory every call. For streaming geometry
            # (e.g. a live point cloud updated per frame) that leak grows
            # unbounded and eventually crashes the process. Release the old
            # objects first — vao before the buffers it references.
            if self.vao is not None:
                self.vao.release()
                self.vao = None
            if self.vbo is not None:
                self.vbo.release()
                self.vbo = None
            if self.ibo is not None:
                self.ibo.release()
                self.ibo = None

            data = np.array(vertices, dtype='f4')
            self.vbo = inner_ctx.buffer(data.tobytes())

            if indices is not None:
                ind_data = np.array(indices, dtype='i4')
                self.ibo = inner_ctx.buffer(ind_data.tobytes())
            else:
                self.ibo = None
                
            self.prog = self.ctx.default_shader

            if getattr(self, 'cbo', None) is not None:
                self.cbo.release()
                self.cbo = None
            content = [(self.vbo, '3f 3f 2f', 'in_position', 'in_normal', 'in_texcoord')]
            if colors is not None:
                self.cbo = inner_ctx.buffer(np.ascontiguousarray(colors, dtype='f4').tobytes())
                content.append((self.cbo, '3f', 'in_color'))

            if self.ibo is not None:
                self.vao = inner_ctx.vertex_array(self.prog, content, self.ibo)
            else:
                self.vao = inner_ctx.vertex_array(self.prog, content)

    def handle_shape_params(self):
        pass

    def render_mode(self):
        """'solid', 'wireframe' or 'points'. Subclasses may override."""
        return self.mode_input()

    def get_point_size(self):
        """Point-sprite size in pixels (pre perspective divide — the shader
        divides by gl_Position.w). Subclasses may derive it from world-space
        data instead of the widget."""
        return self.point_size_input()

    def _update_internal_texture(self, data):
        """Convert a numpy array (or torch tensor) to an internal moderngl.Texture."""
        if self.ctx is None:
            return None
        if self.app.torch_available and isinstance(data, torch.Tensor):
            data = data.detach().cpu().numpy()
        if isinstance(data, list):
            data = np.array(data, dtype=np.uint8)
        if not isinstance(data, np.ndarray):
            return None
        if data.dtype == np.float32 or data.dtype == np.float64:
            data = np.clip(data * 255, 0, 255).astype(np.uint8)
        else:
            data = data.astype(np.uint8)
        if data.ndim == 2:
            # Grayscale H×W → treat as single channel
            h, w = data.shape
            c = 1
        elif data.ndim == 3:
            h, w, c = data.shape
        else:
            return None
        if c not in (1, 3, 4):
            return None
        inner_ctx = self.ctx.ctx
        if (self._internal_texture is None or
                w != self._int_tex_w or h != self._int_tex_h or c != self._int_tex_c):
            if self._internal_texture is not None:
                self._internal_texture.release()
            self._internal_texture = inner_ctx.texture((w, h), c)
            self._internal_texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._int_tex_w = w
            self._int_tex_h = h
            self._int_tex_c = c
        self._internal_texture.write(data.tobytes())
        return self._internal_texture

    def draw(self):
        if self.ctx is not None:
            inner_ctx = self.ctx.ctx
            if self.vao is None:
                vertices, indices = self.create_geometry()
                self.render_geometry(vertices, indices)
            
            if self.prog is None:
                return

            self.handle_shape_params()
            if 'V' in self.prog:
                self.prog['V'].write(self.ctx.view_matrix.tobytes())
            if 'P' in self.prog:
                self.prog['P'].write(self.ctx.projection_matrix.tobytes())
            if 'color' in self.prog:
                c = self.ctx.current_color
                self.prog['color'].value = tuple(c)

            # Update Lights and Material
            # DEBUG: Check Context State
            if hasattr(self, 'debug_light_count') and self.debug_light_count < 20:
                # print(f"MGLBodyNode: Lights={len(self.ctx.lights)}, Mat={self.ctx.current_material['diffuse']}")
                # print(f"Shader has num_lights? {'num_lights' in self.prog}")
                self.debug_light_count += 1
            if not hasattr(self, 'debug_light_count'):
                self.debug_light_count = 0

            self.ctx.update_lights(self.prog)
            self.ctx.update_material(self.prog)

            # Render Mode
            mode = self.render_mode()
            cull = self.cull_input()

            # Shader Point Culling
            if 'point_culling' in self.prog:
                self.prog['point_culling'].value = (mode == 'points' and cull)
            if 'round_points' in self.prog:
                self.prog['round_points'].value = (mode == 'points' and self.round_input())
            if 'point_weight_mode' in self.prog:
                flags = getattr(self, '_point_weight_flags', 0)
                self.prog['point_weight_mode'].value = flags if mode == 'points' else 0
            if 'point_weight_scale' in self.prog:
                # GL zero-initialises uniforms, so every shape node must set it
                self.prog['point_weight_scale'].value = float(getattr(self, '_point_weight_scale', 1.0))
            if 'vertex_colors' in self.prog:
                # shared program: uniforms persist between nodes, so every
                # shape node sets it (only a coloured point cloud turns it on)
                self.prog['vertex_colors'].value = bool(getattr(self, '_vertex_colors', False))

            # Texturing
            tex = self.texture_input()
            if tex is not None:
                # Convert numpy/torch array to internal texture if needed
                if not isinstance(tex, moderngl.Texture):
                    tex = self._update_internal_texture(tex)
                if isinstance(tex, moderngl.Texture):
                    tex.use(location=0)
                    if 'diffuse_map' in self.prog:
                        self.prog['diffuse_map'].value = 0
                    if 'has_texture' in self.prog:
                        self.prog['has_texture'].value = True
                else:
                    if 'has_texture' in self.prog:
                        self.prog['has_texture'].value = False
            else:
                if 'has_texture' in self.prog:
                    self.prog['has_texture'].value = False

            if cull:
                inner_ctx.enable(moderngl.CULL_FACE)
            else:
                inner_ctx.disable(moderngl.CULL_FACE)

            if mode == 'wireframe':
                inner_ctx.wireframe = True
                self.vao.render()
                inner_ctx.wireframe = False
            elif mode == 'points':
                if 'point_size' in self.prog:
                    self.prog['point_size'].value = self.get_point_size()
                if getattr(self, '_points_additive', False):
                    # Order-independent additive accumulation: depth writes off
                    # (test stays on, so solid geometry still occludes) and
                    # contributions sum, so a sparse near point no longer hides
                    # a brighter one behind it.
                    inner_ctx.blend_func = (moderngl.ONE, moderngl.ONE)
                    fbo = inner_ctx.fbo
                    fbo.depth_mask = False
                    self.vao.render(mode=moderngl.POINTS)
                    fbo.depth_mask = True
                    inner_ctx.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
                else:
                    self.vao.render(mode=moderngl.POINTS)
            else:
                self.vao.render()


class MGLBoxNode(MGLShapeNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLBoxNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)
        self.size_input = self.add_input('size', widget_type='drag_float_n', default_value=[1.0, 1.0, 1.0], columns=3,
                                         speed=0.01)
        self.end_initialization()

    def custom_create(self, from_file):
        dpg.configure_item(self.size_input.widget.uuids[2], label='size')
        dpg.configure_item(self.size_input.widget.uuids[0], width=45)
        dpg.configure_item(self.size_input.widget.uuids[1], width=45)
        dpg.configure_item(self.size_input.widget.uuids[2], width=45)

    def create_geometry(self):
        # Front face
        # ...
        vertices = [
            # Front face
            -0.5, -0.5, 0.5, 0.0, 0.0, 1.0, 0.0, 0.0,
            0.5, -0.5, 0.5, 0.0, 0.0, 1.0, 1.0, 0.0,
            0.5, 0.5, 0.5, 0.0, 0.0, 1.0, 1.0, 1.0,
            -0.5, 0.5, 0.5, 0.0, 0.0, 1.0, 0.0, 1.0,

            # Back face
            -0.5, -0.5, -0.5, 0.0, 0.0, -1.0, 0.0, 0.0,
            -0.5, 0.5, -0.5, 0.0, 0.0, -1.0, 0.0, 1.0,
            0.5, 0.5, -0.5, 0.0, 0.0, -1.0, 1.0, 1.0,
            0.5, -0.5, -0.5, 0.0, 0.0, -1.0, 1.0, 0.0,

            # Top face
            -0.5, 0.5, -0.5, 0.0, 1.0, 0.0, 0.0, 1.0,
            -0.5, 0.5, 0.5, 0.0, 1.0, 0.0, 0.0, 0.0,
            0.5, 0.5, 0.5, 0.0, 1.0, 0.0, 1.0, 0.0,
            0.5, 0.5, -0.5, 0.0, 1.0, 0.0, 1.0, 1.0,

            # Bottom face
            -0.5, -0.5, -0.5, 0.0, -1.0, 0.0, 0.0, 1.0,
            0.5, -0.5, -0.5, 0.0, -1.0, 0.0, 1.0, 1.0,
            0.5, -0.5, 0.5, 0.0, -1.0, 0.0, 1.0, 0.0,
            -0.5, -0.5, 0.5, 0.0, -1.0, 0.0, 0.0, 0.0,

            # Right face
            0.5, -0.5, -0.5, 1.0, 0.0, 0.0, 1.0, 0.0,
            0.5, 0.5, -0.5, 1.0, 0.0, 0.0, 1.0, 1.0,
            0.5, 0.5, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0,
            0.5, -0.5, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0,

            # Left face
            -0.5, -0.5, -0.5, -1.0, 0.0, 0.0, 0.0, 0.0,
            -0.5, -0.5, 0.5, -1.0, 0.0, 0.0, 1.0, 0.0,
            -0.5, 0.5, 0.5, -1.0, 0.0, 0.0, 1.0, 1.0,
            -0.5, 0.5, -0.5, -1.0, 0.0, 0.0, 0.0, 1.0,
        ]

        indices = [
            0, 1, 2, 2, 3, 0,
            4, 5, 6, 6, 7, 4,
            8, 9, 10, 10, 11, 8,
            12, 13, 14, 14, 15, 12,
            16, 17, 18, 18, 19, 16,
            20, 21, 22, 22, 23, 20
        ]

        return vertices, indices

    def handle_shape_params(self):
        if self.ctx is not None:
            if 'M' in self.prog:
                model = self.ctx.get_model_matrix()
                s = self.size_input()
                scale_mat = np.diag([s[0], s[1], s[2], 1.0]).astype('f4')
                # Pre-multiply scale for local transformation
                # Post-multiply scale for local transformation
                model = np.dot(model, scale_mat)
                self.prog['M'].write(model.astype('f4').T.tobytes())

class MGLSphereNode(MGLShapeNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLSphereNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)
        self.radius_input = self.add_input('radius', widget_type='drag_float', default_value=0.5, widget_width=50, speed=0.01)
        self.stacks_input = self.add_input('stacks', widget_type='drag_int', default_value=16, widget_width=50, min_value=3, callback=self.geometry_changed)
        self.sectors_input = self.add_input('sectors', widget_type='drag_int', default_value=32, widget_width=50, min_value=3, callback=self.geometry_changed)
        self.end_initialization()

    # def custom_create(self, from_file):
    #     dpg.configure_item(self.stacks_input.widget.uuids[0], width=100)
    #     dpg.configure_item(self.sectors_input.widget.uuids[0], width=100)

    def create_geometry(self):
        import math
        vertices = []
        indices = []

        stacks = max(3, self.stacks_input())
        sectors = max(3, self.sectors_input())

        # Generate Vertices
        for i in range(stacks + 1):
            lat = math.pi * (-0.5 + float(i) / stacks)
            y = math.sin(lat)
            zr = math.cos(lat)
            
            for j in range(sectors + 1):
                lng = 2 * math.pi * float(j) / sectors
                x = zr * math.cos(lng)
                z = zr * math.sin(lng)
                
                # Pos (3f) + Normal (3f) + UV (2f)
                u = float(j) / sectors
                v = float(i) / stacks
                vertices.extend([x, y, z, x, y, z, u, v])
                
        # Generate Indices
        # k1--k1+1
        # |  / |
        # | /  |
        # k2--k2+1
        for i in range(stacks):
            k1 = i * (sectors + 1)
            k2 = k1 + sectors + 1
            
            for j in range(sectors):
                indices.extend([k1, k2, k1 + 1])
                indices.extend([k1 + 1, k2, k2 + 1])
                k1 += 1
                k2 += 1

        return vertices, indices

    def handle_shape_params(self):
        if self.ctx is not None:
            if 'M' in self.prog:
                model = self.ctx.get_model_matrix()
                r = self.radius_input()
                scale_mat = np.diag([r, r, r, 1.0]).astype('f4')
                # Post-multiply scale for local transformation
                model = np.dot(model, scale_mat)
                self.prog['M'].write(model.astype('f4').T.tobytes())


class MGLCylinderNode(MGLShapeNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLCylinderNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)
        self.radius_input = self.add_input('radius', widget_type='drag_float', default_value=0.5, speed=0.01)
        self.height_input = self.add_input('height', widget_type='drag_float', default_value=1.0, speed=0.01)
        self.slices_input = self.add_input('slices', widget_type='drag_int', default_value=32, min_value=3, callback=self.geometry_changed)
        self.end_initialization()

    def custom_create(self, from_file):
        dpg.configure_item(self.slices_input.widget.uuids[0], width=100)

    def create_geometry(self):
        import math
        vertices = []
        indices = []
        
        slices = max(3, self.slices_input())
        
        # --- Top Cap ---
        # Center Top (UV 0.5, 0.5)
        base_top_center = len(vertices) // 8
        vertices.extend([0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 0.5, 0.5])
        
        # Circle Top
        base_top_circle = len(vertices) // 8
        for i in range(slices + 1):
            theta = 2 * math.pi * float(i) / slices
            x = math.cos(theta)
            z = math.sin(theta)
            u = 0.5 + 0.5 * x
            v = 0.5 + 0.5 * z
            vertices.extend([x, 0.5, z, 0.0, 1.0, 0.0, u, v])
            
        # Indices Top (Fan)
        # Center -> i+1 -> i (Standard CCW for Up Normal)
        for i in range(slices):
            indices.extend([base_top_center, base_top_circle + i + 1, base_top_circle + i])


        # --- Bottom Cap ---
        # Center Bottom (UV 0.5, 0.5)
        base_bot_center = len(vertices) // 8
        vertices.extend([0.0, -0.5, 0.0, 0.0, -1.0, 0.0, 0.5, 0.5])
        
        # Circle Bottom
        base_bot_circle = len(vertices) // 8
        for i in range(slices + 1):
            theta = 2 * math.pi * float(i) / slices
            x = math.cos(theta)
            z = math.sin(theta)
            u = 0.5 + 0.5 * x
            v = 0.5 + 0.5 * z
            vertices.extend([x, -0.5, z, 0.0, -1.0, 0.0, u, v])
            
        # Indices Bottom (Fan)
        # Center -> i -> i+1 (Standard CCW for Down Normal)
        for i in range(slices):
            indices.extend([base_bot_center, base_bot_circle + i, base_bot_circle + i + 1])


        # --- Side ---
        base_side = len(vertices) // 8
        # Top Row (v=1)
        for i in range(slices + 1):
            theta = 2 * math.pi * float(i) / slices
            x = math.cos(theta)
            z = math.sin(theta)
            u = float(i) / slices
            vertices.extend([x, 0.5, z, x, 0.0, z, u, 1.0])

        # Bottom Row (v=0)
        for i in range(slices + 1):
            theta = 2 * math.pi * float(i) / slices
            x = math.cos(theta)
            z = math.sin(theta)
            u = float(i) / slices
            vertices.extend([x, -0.5, z, x, 0.0, z, u, 0.0])

        # Indices Side
        # k (Top) -- k+1
        # |          |
        # k+N (Bot) -- k+N+1
        offset = slices + 1
        for i in range(slices):
            k = base_side + i
            # Tri 1: Top-Right, Top-Left, Bot-Right (CCW)
            indices.extend([k, k + 1, k + offset])
            # Tri 2: Top-Left, Bot-Left, Bot-Right (CCW)
            indices.extend([k + 1, k + offset + 1, k + offset])
            
        return vertices, indices

    def handle_shape_params(self):
        if self.ctx is not None:
            if 'M' in self.prog:
                model = self.ctx.get_model_matrix()
                r = self.radius_input()
                h = self.height_input()
                scale_mat = np.diag([r, h, r, 1.0]).astype('f4')
                # Post-multiply scale for local transformation
                model = np.dot(model, scale_mat)
                self.prog['M'].write(model.astype('f4').T.tobytes())


class MGLGeodesicSphereNode(MGLShapeNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLGeodesicSphereNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)
        self.radius_input = self.add_input('radius', widget_type='drag_float', default_value=0.5, speed=0.01)
        self.subdivisions_input = self.add_input('subdivisions', widget_type='drag_int', default_value=2, min_value=0, max_value=5, callback=self.geometry_changed)
        self.end_initialization()

    def create_geometry(self):
        import math
        
        radius = 1.0 # Base radius, scaled by model matrix later
        t = (1.0 + math.sqrt(5.0)) / 2.0

        # Base Icosahedron Vertices
        verts = [
            [-1,  t,  0], [ 1,  t,  0], [-1, -t,  0], [ 1, -t,  0],
            [ 0, -1,  t], [ 0,  1,  t], [ 0, -1, -t], [ 0,  1, -t],
            [ t,  0, -1], [ t,  0,  1], [-t,  0, -1], [-t,  0,  1]
        ]
        
        # Normalize to radius 1
        def normalize(v):
            l = math.sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])
            return [v[0]/l, v[1]/l, v[2]/l]
            
        verts = [normalize(v) for v in verts]

        # Base Icosahedron Indices (Triangles)
        faces = [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]
        ]

        # Subdivision Cache to avoid duplicate vertices
        midpoint_cache = {}

        def get_midpoint(i1, i2):
            # Key is sorted tuple ensuring 1-2 is same as 2-1
            key = tuple(sorted((i1, i2)))
            if key in midpoint_cache:
                return midpoint_cache[key]
            
            v1 = verts[i1]
            v2 = verts[i2]
            mid = [v1[0] + v2[0], v1[1] + v2[1], v1[2] + v2[2]]
            verts.append(normalize(mid))
            
            idx = len(verts) - 1
            midpoint_cache[key] = idx
            return idx

        # Subdivide
        subs = self.subdivisions_input()
        for _ in range(subs):
            new_faces = []
            for tri in faces:
                v1, v2, v3 = tri
                a = get_midpoint(v1, v2)
                b = get_midpoint(v2, v3)
                c = get_midpoint(v3, v1)
                
                new_faces.append([v1, a, c])
                new_faces.append([v2, b, a])
                new_faces.append([v3, c, b])
                new_faces.append([a, b, c])
            faces = new_faces

        # Prepare Buffers
        final_vertices = []
        final_indices = []

        # For smooth shading, we need normals per vertex.
        # For a sphere, Normal == Position (normalized).
        # We can just reuse the vertex list since it's already unique and normalized.
        
        # MGLShapeNode expects interleaved [x, y, z, nx, ny, nz, u, v]
        for v in verts:
            final_vertices.extend(v) # Pos
            final_vertices.extend(v) # Normal (Same as Pos)
            
            # UV (Spherical Projection)
            # v is normalized
            u = 0.5 + math.atan2(v[2], v[0]) / (2 * math.pi)
            v_coord = 0.5 - math.asin(v[1]) / math.pi
            final_vertices.extend([u, v_coord])
            
        # Flatten indices
        for tri in faces:
            final_indices.extend(tri)

        return final_vertices, final_indices

    def handle_shape_params(self):
        if self.ctx is not None:
            if 'M' in self.prog:
                model = self.ctx.get_model_matrix()
                r = self.radius_input()
                scale_mat = np.diag([r, r, r, 1.0]).astype('f4')
                model = np.dot(model, scale_mat)
                self.prog['M'].write(model.astype('f4').T.tobytes())


class MGLPlaneNode(MGLShapeNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLPlaneNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)
        self.width_input = self.add_input('width', widget_type='drag_float', widget_width=50, default_value=1.0, speed=0.01)
        self.depth_input = self.add_input('depth', widget_type='drag_float', widget_width=50, default_value=1.0, speed=0.01)
        self.subdivisions_input = self.add_input('subdivisions', widget_type='drag_int', widget_width=50, default_value=1, min_value=1, max_value=256, callback=self.geometry_changed)
        self.end_initialization()

    def custom_create(self, from_file):
        dpg.configure_item(self.subdivisions_input.widget.uuids[0], width=100)

    def create_geometry(self):
        vertices = []
        indices = []

        subs = max(1, self.subdivisions_input())
        verts_per_side = (subs + 1) * (subs + 1)

        # --- Top face (normal = +Y) ---
        for iz in range(subs + 1):
            for ix in range(subs + 1):
                x = -0.5 + float(ix) / subs
                z = -0.5 + float(iz) / subs
                u = float(ix) / subs
                v = float(iz) / subs
                vertices.extend([x, 0.0, z, 0.0, 1.0, 0.0, u, v])

        for iz in range(subs):
            for ix in range(subs):
                bl = iz * (subs + 1) + ix
                br = bl + 1
                tl = (iz + 1) * (subs + 1) + ix
                tr = tl + 1
                indices.extend([bl, tl, br])
                indices.extend([br, tl, tr])

        # --- Bottom face (normal = -Y, reversed winding) ---
        for iz in range(subs + 1):
            for ix in range(subs + 1):
                x = -0.5 + float(ix) / subs
                z = -0.5 + float(iz) / subs
                u = float(ix) / subs
                v = float(iz) / subs
                vertices.extend([x, 0.0, z, 0.0, -1.0, 0.0, u, v])

        for iz in range(subs):
            for ix in range(subs):
                bl = verts_per_side + iz * (subs + 1) + ix
                br = bl + 1
                tl = verts_per_side + (iz + 1) * (subs + 1) + ix
                tr = tl + 1
                # Reversed winding for -Y face
                indices.extend([bl, br, tl])
                indices.extend([br, tr, tl])

        return vertices, indices

    def handle_shape_params(self):
        if self.ctx is not None:
            if 'M' in self.prog:
                model = self.ctx.get_model_matrix()
                w = self.width_input()
                d = self.depth_input()
                scale_mat = np.diag([w, 1.0, d, 1.0]).astype('f4')
                model = np.dot(model, scale_mat)
                self.prog['M'].write(model.astype('f4').T.tobytes())


class MGLDiskNode(MGLShapeNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLDiskNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)
        self.radius_input = self.add_input('radius', widget_type='drag_float', widget_width=50, default_value=0.5, speed=0.01)
        self.hole_ratio_input = self.add_input('hole_ratio', widget_type='drag_float', widget_width=50, default_value=0.0, speed=0.01, min_value=0.0, max_value=0.99, callback=self.geometry_changed)
        self.segments_input = self.add_input('segments', widget_type='drag_int', widget_width=50, default_value=32, min_value=3, max_value=256, callback=self.geometry_changed)
        self.rings_input = self.add_input('rings', widget_type='drag_int', widget_width=50, default_value=1, min_value=1, max_value=64, callback=self.geometry_changed)
        self.end_initialization()

    def create_geometry(self):
        import math
        vertices = []
        indices = []

        segments = max(3, self.segments_input())
        rings = max(1, self.rings_input())
        inner_frac = max(0.0, min(self.hole_ratio_input(), 0.99))
        has_hole = inner_frac > 0.0

        def build_side(normal_y):
            base = len(vertices) // 8
            ny = normal_y

            if not has_hole:
                # Center vertex
                vertices.extend([0.0, 0.0, 0.0, 0.0, ny, 0.0, 0.5, 0.5])

                # Concentric rings from inner to outer
                for r in range(1, rings + 1):
                    frac = float(r) / rings
                    for s in range(segments):
                        theta = 2.0 * math.pi * float(s) / segments
                        x = frac * math.cos(theta)
                        z = frac * math.sin(theta)
                        u = 0.5 + 0.5 * x
                        v = 0.5 + 0.5 * z
                        vertices.extend([x, 0.0, z, 0.0, ny, 0.0, u, v])

                # Inner fan
                if ny > 0:
                    for s in range(segments):
                        s_next = (s + 1) % segments
                        indices.extend([base, base + 1 + s_next, base + 1 + s])
                else:
                    for s in range(segments):
                        s_next = (s + 1) % segments
                        indices.extend([base, base + 1 + s, base + 1 + s_next])

                # Ring quads
                for r in range(1, rings):
                    inner_base = base + 1 + (r - 1) * segments
                    outer_base = base + 1 + r * segments
                    for s in range(segments):
                        s_next = (s + 1) % segments
                        i0 = inner_base + s
                        i1 = inner_base + s_next
                        i2 = outer_base + s
                        i3 = outer_base + s_next
                        if ny > 0:
                            indices.extend([i0, i1, i2])
                            indices.extend([i1, i3, i2])
                        else:
                            indices.extend([i0, i2, i1])
                            indices.extend([i1, i2, i3])
            else:
                # Annular disk: rings+1 concentric rings from inner_frac to 1.0
                for r in range(rings + 1):
                    frac = inner_frac + (1.0 - inner_frac) * float(r) / rings
                    for s in range(segments):
                        theta = 2.0 * math.pi * float(s) / segments
                        x = frac * math.cos(theta)
                        z = frac * math.sin(theta)
                        u = 0.5 + 0.5 * x
                        v = 0.5 + 0.5 * z
                        vertices.extend([x, 0.0, z, 0.0, ny, 0.0, u, v])

                # Ring quads between concentric rings
                for r in range(rings):
                    inner_base = base + r * segments
                    outer_base = base + (r + 1) * segments
                    for s in range(segments):
                        s_next = (s + 1) % segments
                        i0 = inner_base + s
                        i1 = inner_base + s_next
                        i2 = outer_base + s
                        i3 = outer_base + s_next
                        if ny > 0:
                            indices.extend([i0, i1, i2])
                            indices.extend([i1, i3, i2])
                        else:
                            indices.extend([i0, i2, i1])
                            indices.extend([i1, i2, i3])

        # Top face (+Y)
        build_side(1.0)
        # Bottom face (-Y)
        build_side(-1.0)

        return vertices, indices

    def handle_shape_params(self):
        if self.ctx is not None:
            if 'M' in self.prog:
                model = self.ctx.get_model_matrix()
                r = self.radius_input()
                scale_mat = np.diag([r, 1.0, r, 1.0]).astype('f4')
                model = np.dot(model, scale_mat)
                self.prog['M'].write(model.astype('f4').T.tobytes())


class MGLContactDisksNode(MGLShapeNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLContactDisksNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)
        self.contacts_input = self.add_input('contacts', triggers_execution=True)
        self.area_scale_input = self.add_input('area_scale', widget_type='drag_float', widget_width=60, default_value=0.001, speed=0.0001)
        self.min_radius_input = self.add_input('min_radius', widget_type='drag_float', widget_width=60, default_value=0.0, speed=0.001)
        self.max_radius_input = self.add_input('max_radius', widget_type='drag_float', widget_width=60, default_value=0.5, speed=0.01)
        self.height_offset_input = self.add_input('height_offset', widget_type='drag_float', widget_width=60, default_value=0.001, speed=0.001)
        self.segments_input = self.add_input('segments', widget_type='drag_int', widget_width=60, default_value=24, min_value=3, max_value=128)
        self.end_initialization()
        self.contacts_data = None
        self.dirty = False

    def execute(self):
        if self.contacts_input.fresh_input:
            data = self.contacts_input()
            if data is not None:
                if isinstance(data, list):
                    data = np.array(data, dtype=np.float32)
                elif isinstance(data, np.ndarray):
                    data = data.astype(np.float32)
                elif self.app.torch_available and isinstance(data, torch.Tensor):
                    data = data.detach().cpu().numpy().astype(np.float32)

                if data.ndim == 1 and data.size % 4 == 0:
                    data = data.reshape(-1, 4)

                if data.ndim == 2 and data.shape[1] == 4:
                    self.contacts_data = data
                    self.dirty = True
                elif data.ndim == 2 and data.shape[0] == 0:
                    self.contacts_data = data.reshape(0, 4)
                    self.dirty = True

        super().execute()

    def _build_geometry(self):
        contacts = self.contacts_data
        if contacts is None or contacts.shape[0] == 0:
            return [], []

        segments = max(3, int(self.segments_input()))
        area_scale = float(self.area_scale_input())
        min_r = max(0.0, float(self.min_radius_input()))
        max_r = float(self.max_radius_input())
        if max_r <= 0.0:
            max_r = 1e6
        h_off = float(self.height_offset_input())

        cos_t = np.cos(2.0 * np.pi * np.arange(segments) / segments).astype(np.float32)
        sin_t = np.sin(2.0 * np.pi * np.arange(segments) / segments).astype(np.float32)

        vertices = []
        indices = []
        verts_per_disk = 2 * (1 + segments)

        for d in range(contacts.shape[0]):
            cx, cy, cz, force = contacts[d]
            if force <= 0.0:
                continue
            r = math.sqrt(max(0.0, force) * area_scale / math.pi)
            r = max(min_r, min(r, max_r))
            if r <= 0.0:
                continue

            base = len(vertices) // 8
            y = float(cy) + h_off

            # Top face (+Y normal): center + ring
            vertices.extend([float(cx), y, float(cz), 0.0, 1.0, 0.0, 0.5, 0.5])
            for s in range(segments):
                x = float(cx) + r * cos_t[s]
                z = float(cz) + r * sin_t[s]
                u = 0.5 + 0.5 * cos_t[s]
                v = 0.5 + 0.5 * sin_t[s]
                vertices.extend([x, y, z, 0.0, 1.0, 0.0, u, v])
            for s in range(segments):
                s_next = (s + 1) % segments
                indices.extend([base, base + 1 + s_next, base + 1 + s])

            # Bottom face (-Y normal): center + ring (reversed winding)
            base_b = base + 1 + segments
            vertices.extend([float(cx), y, float(cz), 0.0, -1.0, 0.0, 0.5, 0.5])
            for s in range(segments):
                x = float(cx) + r * cos_t[s]
                z = float(cz) + r * sin_t[s]
                u = 0.5 + 0.5 * cos_t[s]
                v = 0.5 + 0.5 * sin_t[s]
                vertices.extend([x, y, z, 0.0, -1.0, 0.0, u, v])
            for s in range(segments):
                s_next = (s + 1) % segments
                indices.extend([base_b, base_b + 1 + s, base_b + 1 + s_next])

        return vertices, indices

    def draw(self):
        if self.ctx and self.dirty:
            vertices, indices = self._build_geometry()
            if len(vertices) > 0:
                self.render_geometry(vertices, indices)
            else:
                # No active contacts — clear VAO so nothing draws
                self.vao = None
                self.vbo = None
                self.ibo = None
            self.dirty = False
        if self.vao is not None:
            super().draw()

    def create_geometry(self):
        return [], None

    def handle_shape_params(self):
        if self.ctx is not None and self.prog is not None and 'M' in self.prog:
            model = self.ctx.get_model_matrix()
            self.prog['M'].write(model.astype('f4').T.tobytes())


class MGLPointCloudNode(MGLShapeNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLPointCloudNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    WEIGHT_MODE_FLAGS = {'off': 0, 'size': 1, 'brightness': 2, 'size + brightness': 3}

    def initialize(self, args):
        super().initialize(args)
        self.points_input = self.add_input('points', triggers_execution=True)
        self.weights_input = self.add_input('weights', widget_type='combo',
                                            default_value='size + brightness')
        self.weights_input.widget.combo_items = list(self.WEIGHT_MODE_FLAGS.keys())
        self.blend_input = self.add_input('blend', widget_type='combo',
                                          default_value='additive')
        self.blend_input.widget.combo_items = ['normal', 'additive']
        # Display sensitivity: weights are multiplied by this in the shader
        # before the 0..1 clamp, so it applies live to any weights mode
        # without rebuilding the geometry.
        self.weight_scale_input = self.add_input('weight scale', widget_type='drag_float',
                                                 default_value=1.0, min=0.0)
        # When the frame carries a voxel size (attached by pc_voxel), draw
        # each point at that world size instead of the point_size widget.
        self.voxel_size_draw_input = self.add_input('draw at voxel size', widget_type='checkbox',
                                                    default_value=True)
        self.end_initialization()
        # Points, weights and voxel size travel as ONE immutable tuple. The
        # cloud arrives on the sensor thread while draw() runs on the main one,
        # and holding them in three attributes let draw() pair this frame's
        # points with the last frame's weights: where the counts happened to
        # match, a near point inherited a far point's weight and rendered at
        # full size, and because the build then cleared self.dirty the bad
        # geometry stayed on screen until the next update. Publishing one
        # reference makes the swap atomic - the same thing MGLLineArrayNode
        # does with its own frame.
        self.frame = None
        self.built_frame = None
        self.weights_data = None    # what the last build actually used
        self.voxel_size_m = None
        self._reported_non_finite = 0

    def custom_create(self, from_file):
        if not from_file:
            self.mode_input.set('points')
            self.mode_input.widget.set('points')
            # Points carry a dummy (0, 1, 0) normal, so the shader's manual
            # point culling would discard every point above the camera --
            # never what you want on a cloud.
            self.cull_input.set(False)
            self.cull_input.widget.set(False)

    def execute(self):
        if self.points_input.fresh_input:
            data = self.points_input()
            weights = None
            voxel_size = None
            colors = None
            if isinstance(data, dict):
                # cloud-frame convention (point_cloud_nodes): per-point 0..1
                # weights (e.g. pc_voxel occupancy) and the voxel size (metres,
                # float or (x, y, z)) ride alongside the points
                weights = data.get('weights')
                voxel_size = data.get('voxel_size')
                # per-point RGB 0..1 (e.g. from depth_colorize)
                colors = data.get('colors')
                data = data.get('point_cloud')
            if data is not None:
                # Convert to numpy float32
                if isinstance(data, list):
                    data = np.array(data, dtype=np.float32)
                elif isinstance(data, np.ndarray):
                    data = data.astype(np.float32)
                elif self.app.torch_available and isinstance(data, torch.Tensor):
                    data = data.detach().cpu().numpy().astype(np.float32)

                # Reshape if flat [N*3] -> [N, 3]
                if data.ndim == 1 and data.size % 3 == 0:
                    data = data.reshape(-1, 3)

                if data.ndim == 2 and data.shape[1] == 3:
                    c = None
                    if colors is not None:
                        try:
                            c = np.asarray(colors, dtype=np.float32).reshape(-1, 3)
                        except (TypeError, ValueError):
                            c = None
                        # one colour per point or none: a node between the
                        # colorizer and here that drops points leaves the
                        # colours stale, and they would land on the wrong points
                        if c is not None and c.shape[0] != data.shape[0]:
                            c = None
                    data, weights, c = self._drop_non_finite(data, weights, c)
                    w = None
                    if weights is not None:
                        w = np.asarray(weights, dtype=np.float32).reshape(-1)
                        # A weight per point or none at all: a partial array
                        # would silently mis-size the points it did not cover.
                        # Kept unclamped: the shader applies 'weight scale'
                        # and then clamps to 0..1.
                        w = w if w.size == data.shape[0] else None
                    vs = None
                    if voxel_size is not None:
                        try:
                            v = np.asarray(voxel_size, dtype=np.float32).reshape(-1)
                            if v.size in (1, 3) and np.all(v > 0):
                                # sprites are square, so anisotropic voxels
                                # draw at the mean of their axes
                                vs = float(v.mean())
                        except (TypeError, ValueError):
                            pass
                    # Single assignment, last: draw() either sees the whole of
                    # the previous frame or the whole of this one.
                    self.frame = (data, w, vs, c)

        super().execute()

    def _drop_non_finite(self, points, weights, colors=None):
        """Remove points (and their weights) that are not finite.

        A NaN or inf coordinate produces a NaN gl_Position, and a NaN weight a
        NaN gl_PointSize; either way the driver rounds the sprite to the top of
        GL_POINT_SIZE_RANGE and puts it whereever x/w lands, which reads as a
        full-size dot at a random place that owes nothing to the data. The
        all-finite case is the one that matters for speed and costs one pass
        with no copy."""
        finite = np.isfinite(points).all(axis=1)
        if weights is not None:
            w = np.asarray(weights, dtype=np.float32).reshape(-1)
            if w.size == points.shape[0]:
                finite &= np.isfinite(w)
                weights = w
        if finite.all():
            return points, weights, colors
        dropped = int(finite.size - finite.sum())
        if dropped != self._reported_non_finite:
            # Reported on a change rather than every frame: a sensor that emits
            # a few of these emits them continuously.
            print(f'{self.label}: dropped {dropped} of {finite.size} points '
                  f'with non-finite position or weight')
            self._reported_non_finite = dropped
        points = np.compress(finite, points, axis=0)
        if weights is not None:
            weights = np.compress(finite, weights, axis=0)
        if colors is not None:
            colors = np.compress(finite, colors, axis=0)
        return points, weights, colors

    def draw(self):
        # Taken once. Everything below works off these locals, so a cloud
        # arriving mid-draw cannot change the geometry out from under it.
        frame = self.frame
        if self.ctx and frame is not None and frame is not self.built_frame:
            points, weights, voxel_size, colors = frame
            count = points.shape[0]

            if count == 0:
                # An empty cloud has to clear the view, not leave the last one
                # on the GPU. render_geometry() declines to build 0 vertices,
                # so without this the previous frame's points keep being drawn
                # — and drawn under THIS frame's uniforms. Dropping the program
                # as well is what stops them: MGLShapeNode.draw returns on a
                # null prog, and calls vao.render() unguarded otherwise.
                if self.vao is not None:
                    self.vao.release()
                if self.vbo is not None:
                    self.vbo.release()
                if self.ibo is not None:
                    self.ibo.release()
                if self.cbo is not None:
                    self.cbo.release()
                self.vao = self.vbo = self.ibo = self.cbo = self.prog = None
                self.colors_data = None
                self.weights_data = weights
                self.voxel_size_m = voxel_size
                self.built_frame = frame
                return

            # Dummy Normals (0, 1, 0)
            normals = np.tile([0.0, 1.0, 0.0], (count, 1)).astype(np.float32)

            # UVs: u carries the per-point weight for the shader (v unused)
            uvs = np.zeros((count, 2), dtype=np.float32)
            if weights is not None:
                uvs[:, 0] = weights

            # [N, 8] interleaved [x,y,z, nx,ny,nz, u,v]
            vertices = np.hstack([points, normals, uvs]).flatten().astype(np.float32)

            self.render_geometry(vertices, indices=None, colors=colors)
            self.colors_data = colors
            # Both describe the geometry now on the GPU, so the point size and
            # the weight mode can never be read off a different frame than the
            # buffer they are applied to.
            self.weights_data = weights
            self.voxel_size_m = voxel_size
            self.built_frame = frame

        self._point_weight_flags = (self.WEIGHT_MODE_FLAGS.get(self.weights_input(), 0)
                                    if self.weights_data is not None else 0)
        self._points_additive = self.blend_input() == 'additive'
        self._vertex_colors = getattr(self, 'colors_data', None) is not None
        try:
            self._point_weight_scale = max(0.0, float(self.weight_scale_input()))
        except (TypeError, ValueError):
            self._point_weight_scale = 1.0
        super().draw()
        # The default shader is shared, and some of its users draw without
        # going through MGLShapeNode.draw, so don't leave colours switched on.
        if self._vertex_colors and self.prog is not None and 'vertex_colors' in self.prog:
            self.prog['vertex_colors'].value = False

    def get_point_size(self):
        if (self.voxel_size_m is not None and self.voxel_size_draw_input()
                and self.ctx is not None):
            target = self.ctx.active_target or self.ctx.default_target
            height = getattr(target, 'height', 0)
            if height:
                # world size -> pixels before the shader's divide by
                # gl_Position.w: P[1,1] is the vertical focal scale
                # (1/tan(fov/2)), height/2 maps NDC to pixels.
                return float(self.voxel_size_m
                             * self.ctx.projection_matrix[1, 1] * height * 0.5)
        return self.point_size_input()

    def create_geometry(self):
        # Fallback if draw called without data
        return [], None

    def handle_shape_params(self):
        if self.ctx is not None and 'M' in self.prog:
            model = self.ctx.get_model_matrix()
            # Debug: Check translation
            # print(f"PC Model Trans: {model[3, :3]}")
            self.prog['M'].write(model.astype('f4').T.tobytes())


class MGLSurfaceNode(MGLShapeNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLSurfaceNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)
        self.points_input = self.add_input('points', triggers_execution=True)
        self.end_initialization()
        self.points_data = None
        self.dirty = False

    def execute(self):
        if self.points_input.fresh_input:
            data = self.points_input()
            if isinstance(data, dict):
                data = data.get('point_cloud')   # cloud-frame convention (point_cloud_nodes)
            if data is not None:
                # Convert to numpy float32
                if isinstance(data, list):
                    data = np.array(data, dtype=np.float32)
                elif isinstance(data, np.ndarray):
                    data = data.astype(np.float32)
                elif self.app.torch_available and isinstance(data, torch.Tensor):
                    data = data.detach().cpu().numpy().astype(np.float32)

                # Expect (rows, cols, 3)
                if data.ndim == 3 and data.shape[2] == 3:
                    self.points_data = data
                    self.dirty = True
                elif data.ndim == 2 and data.shape[1] == 3:
                    # Flat (N, 3) — treat as single row
                    self.points_data = data.reshape(1, -1, 3)
                    self.dirty = True

        super().execute()

    def compute_vertex_normals(self, grid):
        """Compute per-vertex normals by averaging adjacent face normals.
        grid: (rows, cols, 3)
        Returns: (rows, cols, 3) normals
        """
        rows, cols, _ = grid.shape
        normals = np.zeros_like(grid)

        # Compute face normals for each quad (two triangles per quad)
        # For each quad at (iy, ix), vertices are:
        #   bl = grid[iy, ix], br = grid[iy, ix+1]
        #   tl = grid[iy+1, ix], tr = grid[iy+1, ix+1]
        # Triangle 1: bl, tl, br  -> edges: tl-bl, br-bl
        # Triangle 2: br, tl, tr  -> edges: tl-br, tr-br

        for iy in range(rows - 1):
            for ix in range(cols - 1):
                bl = grid[iy, ix]
                br = grid[iy, ix + 1]
                tl = grid[iy + 1, ix]
                tr = grid[iy + 1, ix + 1]

                # Triangle 1: bl, tl, br
                n1 = np.cross(tl - bl, br - bl)
                len1 = np.linalg.norm(n1)
                if len1 > 1e-10:
                    n1 /= len1

                # Triangle 2: br, tl, tr
                n2 = np.cross(tl - br, tr - br)
                len2 = np.linalg.norm(n2)
                if len2 > 1e-10:
                    n2 /= len2

                # Accumulate to each vertex
                normals[iy, ix] += n1
                normals[iy + 1, ix] += n1 + n2
                normals[iy, ix + 1] += n1 + n2
                normals[iy + 1, ix + 1] += n2

        # Normalize
        lengths = np.linalg.norm(normals, axis=-1, keepdims=True)
        lengths = np.maximum(lengths, 1e-10)
        normals /= lengths

        return normals

    def draw(self):
        if self.ctx and self.dirty and self.points_data is not None:
            grid = self.points_data
            rows, cols, _ = grid.shape

            if rows < 2 or cols < 2:
                self.dirty = False
                super().draw()
                return

            # Compute per-vertex normals
            normals = self.compute_vertex_normals(grid)

            # Generate UVs
            us = np.linspace(0.0, 1.0, cols, dtype=np.float32)
            vs = np.linspace(0.0, 1.0, rows, dtype=np.float32)
            uu, vv = np.meshgrid(us, vs)
            uvs = np.stack([uu, vv], axis=-1)  # (rows, cols, 2)

            # --- Top face ---
            # Interleave: [x,y,z, nx,ny,nz, u,v] per vertex
            top_verts = np.concatenate([grid, normals, uvs], axis=-1)  # (rows, cols, 8)
            top_verts_flat = top_verts.reshape(-1, 8)

            # Triangle indices for top face
            top_indices = []
            for iy in range(rows - 1):
                for ix in range(cols - 1):
                    bl = iy * cols + ix
                    br = bl + 1
                    tl = (iy + 1) * cols + ix
                    tr = tl + 1
                    top_indices.extend([bl, tl, br])
                    top_indices.extend([br, tl, tr])

            # --- Bottom face (reversed winding, negated normals) ---
            neg_normals = -normals
            bot_verts = np.concatenate([grid, neg_normals, uvs], axis=-1)
            bot_verts_flat = bot_verts.reshape(-1, 8)

            bot_indices = []
            offset = rows * cols
            for iy in range(rows - 1):
                for ix in range(cols - 1):
                    bl = offset + iy * cols + ix
                    br = bl + 1
                    tl = offset + (iy + 1) * cols + ix
                    tr = tl + 1
                    # Reversed winding
                    bot_indices.extend([bl, br, tl])
                    bot_indices.extend([br, tr, tl])

            # Combine
            all_verts = np.vstack([top_verts_flat, bot_verts_flat]).flatten().astype(np.float32)
            all_indices = top_indices + bot_indices

            self.render_geometry(all_verts, all_indices)
            self.dirty = False

        super().draw()

    def create_geometry(self):
        # Fallback if draw called without data
        return [], None

    def handle_shape_params(self):
        if self.ctx is not None and 'M' in self.prog:
            model = self.ctx.get_model_matrix()
            self.prog['M'].write(model.astype('f4').T.tobytes())


class MGLLineNode(MGLNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLLineNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)
        self.vector_input = self.add_input('vector', triggers_execution=True)
        self.vector_data = None
        self.vbo = None
        self.vao = None
        self.prog = None

    def execute(self):
        if self.vector_input.fresh_input:
            data = self.vector_input()
            if data is not None:
                if isinstance(data, list):
                    data = np.array(data, dtype=np.float32)
                elif isinstance(data, np.ndarray):
                    data = data.astype(np.float32).flatten()
                elif self.app.torch_available and isinstance(data, torch.Tensor):
                    data = data.detach().cpu().numpy().astype(np.float32).flatten()

                if data.size == 3:
                    self.vector_data = data
                elif data.size == 6:
                    # start + end packed as 6 values
                    self.vector_data = data

        super().execute()

    def draw(self):
        if self.ctx is not None and self.vector_data is not None:
            inner_ctx = self.ctx.ctx

            if self.vector_data.size == 3:
                # Line from origin to vector
                start = np.array([0.0, 0.0, 0.0], dtype=np.float32)
                end = self.vector_data
            else:
                # 6 values: start xyz, end xyz
                start = self.vector_data[:3]
                end = self.vector_data[3:6]

            # Direction for dummy normal
            direction = end - start
            length = np.linalg.norm(direction)
            if length > 1e-10:
                normal = direction / length
            else:
                normal = np.array([0.0, 1.0, 0.0], dtype=np.float32)

            # Build two vertices: [x,y,z, nx,ny,nz, u,v]
            vertices = np.array([
                *start, *normal, 0.0, 0.0,
                *end,   *normal, 1.0, 0.0,
            ], dtype='f4')

            self.vbo = inner_ctx.buffer(vertices.tobytes())
            self.prog = self.ctx.default_shader
            self.vao = inner_ctx.vertex_array(self.prog, [(self.vbo, '3f 3f 2f', 'in_position', 'in_normal', 'in_texcoord')])

            # Set uniforms
            if 'M' in self.prog:
                model = self.ctx.get_model_matrix()
                self.prog['M'].write(model.astype('f4').T.tobytes())
            if 'V' in self.prog:
                self.prog['V'].write(self.ctx.view_matrix.tobytes())
            if 'P' in self.prog:
                self.prog['P'].write(self.ctx.projection_matrix.tobytes())
            if 'color' in self.prog:
                c = self.ctx.current_color
                self.prog['color'].value = tuple(c)

            self.ctx.update_lights(self.prog)
            self.ctx.update_material(self.prog)

            if 'has_texture' in self.prog:
                self.prog['has_texture'].value = False

            inner_ctx.disable(moderngl.CULL_FACE)
            self.vao.render(mode=moderngl.LINES)


class MGLTextNode(MGLNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLTextNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)
        self.font_size = 48
        self.font_path = 'Inconsolata-g.otf'
        for i in range(len(args)):
            v, t = decode_arg(args, i)
            if t in [float, int]:
                self.font_size = int(v)
            elif t == str:
                self.font_path = v

        self.text_input = self.add_input('text', triggers_execution=True)
        self.scale_input = self.add_input('scale', widget_type='drag_float', widget_width=50, default_value=1.0, speed=0.01)
        self.text_font = self.add_option('font', widget_type='text_input', widget_width=50, default_value=self.font_path, callback=self.font_changed)
        self.text_size = self.add_option('size', widget_type='drag_int', widget_width=50, default_value=self.font_size, callback=self.size_changed)

        self.face = None
        self.characters = {}
        self.glyph_shape = [0, 0]
        self.atlas_texture = None
        self.initialized = False
        self.text_data = None
        self.dirty = False
        self.vbo = None
        self.vao = None
        self.prog = None
        self.text_shader = None

    def font_changed(self):
        path = self.text_font()
        if path != self.font_path:
            self.font_path = path
            self.initialized = False
            self.dirty = True

    def size_changed(self):
        size = self.text_size()
        if size != self.font_size:
            self.font_size = size
            self.initialized = False
            self.dirty = True

    def build_atlas(self):
        """Build a glyph atlas texture using FreeType and moderngl."""
        try:
            import freetype
        except ImportError:
            print('mgl_text: freetype-py not installed')
            return False

        try:
            if self.face is not None:
                del self.face
            self.face = freetype.Face(self.font_path)
            self.face.set_char_size(int(self.font_size * 64))
        except Exception as e:
            print(f'mgl_text: failed to load font {self.font_path}: {e}')
            return False

        self.characters = {}

        # Measure glyph extents
        bottom = 1000
        top = 0
        left = 1000
        right = 0

        for i in range(32, 128):
            c = chr(i)
            if c.isprintable() or c == ' ':
                self.face.load_char(c)
                glyph = self.face.glyph
                if glyph.bitmap_top > top:
                    top = glyph.bitmap_top
                if glyph.bitmap_left < left:
                    left = glyph.bitmap_left
                bw = glyph.bitmap.width + glyph.bitmap_left
                if bw > right:
                    right = bw
                bb = glyph.bitmap_top - glyph.bitmap.rows
                if bb < bottom:
                    bottom = bb

        self.glyph_shape = [max(1, right - left), max(1, top - bottom)]
        gw, gh = self.glyph_shape
        atlas_w = gw * 16
        atlas_h = gh * 8  # 128 - 32 = 96 chars, fits in 16 x 6, use 16 x 8
        atlas = np.zeros((atlas_h, atlas_w, 4), dtype=np.float32)

        for i in range(32, 128):
            c = chr(i)
            if c.isprintable() or c == ' ':
                self.face.load_char(c)
                glyph = self.face.glyph
                bm = glyph.bitmap

                cell_x = (i - 32) % 16
                cell_y = (i - 32) // 16
                ox = cell_x * gw + glyph.bitmap_left
                oy = cell_y * gh + (gh - glyph.bitmap_top + bottom)

                for row in range(bm.rows):
                    for col in range(bm.width):
                        py = oy + row
                        px = ox + col
                        if 0 <= py < atlas_h and 0 <= px < atlas_w:
                            alpha = bm.buffer[row * bm.width + col] / 255.0
                            atlas[py, px] = [1.0, 1.0, 1.0, alpha]

                # Store texture coords and metrics
                tc_left = (cell_x * gw) / atlas_w
                tc_right = ((cell_x + 1) * gw) / atlas_w
                tc_top = (cell_y * gh) / atlas_h
                tc_bottom = ((cell_y + 1) * gh) / atlas_h

                self.characters[c] = {
                    'tc': [tc_left, tc_top, tc_right, tc_bottom],
                    'bearing': (glyph.bitmap_left, glyph.bitmap_top),
                    'advance': glyph.advance.x >> 6,
                }

        # Upload to moderngl texture
        if self.atlas_texture is not None:
            self.atlas_texture.release()

        ctx = MGLContext.get_instance().ctx
        # Flip vertically for OpenGL convention
        atlas_flipped = np.flipud(atlas).copy()
        self.atlas_texture = ctx.texture((atlas_w, atlas_h), 4, atlas_flipped.tobytes(), dtype='f4')
        self.atlas_texture.filter = (moderngl.LINEAR, moderngl.LINEAR)

        self.initialized = True
        return True

    def execute(self):
        if self.text_input.fresh_input:
            data = self.text_input()
            if data is not None:
                if not isinstance(data, str):
                    data = str(data)
                self.text_data = data
                self.dirty = True

        super().execute()

    def get_text_shader(self):
        """Create a simple text shader that discards transparent fragments."""
        if self.text_shader is None:
            ctx = MGLContext.get_instance().ctx
            self.text_shader = ctx.program(
                vertex_shader='''
                    #version 330
                    uniform mat4 M;
                    uniform mat4 V;
                    uniform mat4 P;
                    in vec3 in_position;
                    in vec3 in_normal;
                    in vec2 in_texcoord;
                    out vec2 v_texcoord;
                    void main() {
                        gl_Position = P * V * M * vec4(in_position, 1.0);
                        v_texcoord = in_texcoord;
                    }
                ''',
                fragment_shader='''
                    #version 330
                    uniform vec4 color;
                    uniform sampler2D diffuse_map;
                    in vec2 v_texcoord;
                    out vec4 f_color;
                    void main() {
                        vec4 texColor = texture(diffuse_map, v_texcoord);
                        if (texColor.a < 0.01) discard;
                        f_color = vec4(color.rgb * texColor.a, texColor.a * color.a);
                    }
                '''
            )
        return self.text_shader

    def draw(self):
        if self.ctx is None:
            return
        if not self.initialized:
            if not self.build_atlas():
                return
            self.dirty = True

        if self.text_data is None or len(self.text_data) == 0:
            return

        inner_ctx = self.ctx.ctx
        scale = self.scale_input() / 100.0

        # Rebuild the quads only when the text, font or scale has changed:
        # building fresh GPU buffers every frame without releasing the old
        # ones leaked memory for as long as the text was drawn.
        if self.dirty or self.vao is None or scale != getattr(self, '_built_scale', None):
            if not self.build_geometry(inner_ctx, scale):
                return
        self.render_text(inner_ctx)

    def release_geometry(self):
        # vao before the buffer it reads from; only with a GL context current
        if self.vao is not None:
            self.vao.release()
            self.vao = None
        if self.vbo is not None:
            self.vbo.release()
            self.vbo = None

    def custom_cleanup(self):
        # No GL context is current during node deletion; the context releases
        # these at the start of its next render.
        ctx = MGLContext._instance
        if ctx is not None:
            ctx.defer_release(self.vao, self.vbo, getattr(self, 'atlas_texture', None))
        self.vao = None
        self.vbo = None

    def build_geometry(self, inner_ctx, scale):
        gw, gh = self.glyph_shape

        # Build quad vertices for each character
        vertices = []
        x_cursor = 0.0

        for c in self.text_data:
            if c not in self.characters:
                continue
            ch = self.characters[c]
            tc = ch['tc']  # [left, top, right, bottom]
            width = gw * scale
            height = gh * scale

            # Quad as two triangles in XY plane (z=0)
            x0 = x_cursor
            x1 = x_cursor + width
            y0 = 0.0
            y1 = height

            # tc: [left, top, right, bottom]
            u0, v0_top, u1, v1_bot = tc
            v0 = 1.0 - v1_bot
            v1 = 1.0 - v0_top

            nx, ny, nz = 0.0, 0.0, 1.0

            # Triangle 1: bottom-left, top-left, top-right
            vertices.extend([x0, y0, 0.0, nx, ny, nz, u0, v0])
            vertices.extend([x0, y1, 0.0, nx, ny, nz, u0, v1])
            vertices.extend([x1, y1, 0.0, nx, ny, nz, u1, v1])
            # Triangle 2: bottom-left, top-right, bottom-right
            vertices.extend([x0, y0, 0.0, nx, ny, nz, u0, v0])
            vertices.extend([x1, y1, 0.0, nx, ny, nz, u1, v1])
            vertices.extend([x1, y0, 0.0, nx, ny, nz, u1, v0])

            x_cursor += ch['advance'] * scale

        self.release_geometry()
        if len(vertices) == 0:
            return False

        prog = self.get_text_shader()

        vert_data = np.array(vertices, dtype='f4')
        self.vbo = inner_ctx.buffer(vert_data.tobytes())
        self.vao = inner_ctx.vertex_array(prog, [(self.vbo, '3f 12x 2f', 'in_position', 'in_texcoord')])
        self.dirty = False
        self._built_scale = scale
        return True

    def render_text(self, inner_ctx):
        prog = self.get_text_shader()
        # Set uniforms
        if 'M' in prog:
            model = self.ctx.get_model_matrix()
            prog['M'].write(model.astype('f4').T.tobytes())
        if 'V' in prog:
            prog['V'].write(self.ctx.view_matrix.tobytes())
        if 'P' in prog:
            prog['P'].write(self.ctx.projection_matrix.tobytes())
        if 'color' in prog:
            c = self.ctx.current_color
            prog['color'].value = tuple(c)

        # Enable texturing with the atlas
        self.atlas_texture.use(location=0)
        if 'diffuse_map' in prog:
            prog['diffuse_map'].value = 0

        # Disable culling and depth for text overlay
        inner_ctx.disable(moderngl.CULL_FACE)
        inner_ctx.disable(moderngl.DEPTH_TEST)
        self.vao.render()
        inner_ctx.enable(moderngl.DEPTH_TEST)


class MGLLineArrayNode(MGLNode):
    # Width is added in pixels while motion is a per-frame distance in whatever
    # units the source uses — typically a few thousandths per frame. Without a
    # unit factor the scale widget would only be useful in the thousands, so it
    # is calibrated to keep accent_width_scale in the same order as the other
    # accent scales.
    width_scale_unit = 1000.0

    @staticmethod
    def factory(name, data, args=None):
        return MGLLineArrayNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)
        self.array_input = self.add_input('array', triggers_execution=True)
        self.line_width_input = self.add_input('line_width', widget_type='drag_float', widget_width=50, default_value=1.0, min_value=1.0)
        # Trails are stored newest-first, so fading by index makes the tail decay.
        self.alpha_fade_input = self.add_input('alpha_fade', widget_type='checkbox', default_value=False)
        # Exponent on the fade ramp: 1 is linear, >1 drops off near the head
        # leaving a long faint tail, <1 holds the trail bright then cuts away.
        self.fade_rate_input = self.add_input('fade_rate', widget_type='drag_float', widget_width=50,
                                              default_value=1.0, min_value=0.01)
        self.perspective_width_input = self.add_input('perspective_width', widget_type='checkbox', default_value=False)
        self.motion_accent_input = self.add_input('accent_motion', widget_type='checkbox', default_value=False)
        # Each accent target has its own enable and its own scale on the raw
        # motion, so none of them silently switches another one off.
        self.accent_brightness_input = self.add_input('accent_brightness', widget_type='checkbox', default_value=True)
        self.accent_scale_input = self.add_input('accent_scale', widget_type='drag_float', widget_width=50, default_value=50.0)
        self.accent_color_input = self.add_input('accent_colour', widget_type='checkbox', default_value=False)
        self.accent_colour_scale_input = self.add_input('accent_colour_scale', widget_type='drag_float',
                                                        widget_width=50, default_value=50.0)
        # Fraction of the top of the ramp that pushes on past viridis' yellow
        # into white. 0 leaves the colormap untouched.
        self.white_hot_input = self.add_input('white_hot', widget_type='drag_float', widget_width=50,
                                              default_value=0.0, min_value=0.0, max_value=0.95)
        self.accent_width_input = self.add_input('accent_width', widget_type='checkbox', default_value=False)
        self.accent_width_scale_input = self.add_input('accent_width_scale', widget_type='drag_float',
                                                       widget_width=50, default_value=50.0)
        # Exponent on the width response: 2 spreads the range out, so slow
        # stretches stay near the base width and fast ones swell hard.
        self.accent_width_curve_input = self.add_input('accent_width_curve', widget_type='drag_float',
                                                       widget_width=50, default_value=1.0, min_value=0.01)
        # A ceiling on the accented width, not a rescale of it.
        self.accent_width_max_input = self.add_input('accent_width_max', widget_type='drag_float', widget_width=50,
                                                     default_value=8.0, min_value=0.0)
        self.selected_lines_input = self.add_input('selected_lines', widget_type='text_input', default_value='')
        self.use_line_colors_input = self.add_input('use_line_colors', widget_type='checkbox', default_value=False)
        self.color_index_input = self.add_input('color index', widget_type='input_int', default_value=0)
        self.color_control = self.add_input('color_control', widget_type='color_picker',
                                            default_value=[1.0, 1.0, 1.0, 1.0], callback=self.color_changed)

        self.line_array = None
        self.previous_array = None
        self.motion_array = None
        # (positions, motion) published as one value for the render thread.
        self.frame = None
        self.default_line_color = [1.0, 1.0, 1.0]
        self.colors = []
        self.viridis_lut = np.array(_viridis_data, dtype=np.float32)
        self.accent_lut = self.viridis_lut
        self.accent_lut_white_hot = 0.0
        self.vbo = None
        self.vao = None
        self.prog = None
        self.line_shader = None
        self.thick_line_shader = None

    def custom_create(self, from_file):
        dpg.configure_item(self.color_control.widget.uuid, no_alpha=True)
        dpg.configure_item(self.color_control.widget.uuid, alpha_preview=dpg.mvColorEdit_AlphaPreviewNone)

    def ensure_color_count(self, count):
        while len(self.colors) < count:
            self.colors.append(list(self.default_line_color))

    def color_changed(self):
        c = self.color_control()
        if max(c) > 1.0:
            c = [v / 255.0 for v in c]
        rgb = [float(c[0]), float(c[1]), float(c[2])]
        index = any_to_int(self.color_index_input())
        if index < 0:
            # -1 recolours every line, including ones not allocated yet.
            self.default_line_color = rgb
            for i in range(len(self.colors)):
                self.colors[i] = list(rgb)
            return
        self.ensure_color_count(index + 1)
        self.colors[index] = rgb

    def save_custom(self, container):
        container['default_line_color'] = list(self.default_line_color)
        container['line_colors'] = [list(c) for c in self.colors]

    def load_custom(self, container):
        if 'default_line_color' in container:
            self.default_line_color = list(container['default_line_color'])
        if 'line_colors' in container:
            self.colors = [list(c) for c in container['line_colors']]

    def get_line_shader(self):
        """Simple unlit shader for colored lines."""
        if self.line_shader is None:
            ctx = MGLContext.get_instance().ctx
            self.line_shader = ctx.program(
                vertex_shader='''
                    #version 330
                    uniform mat4 M;
                    uniform mat4 V;
                    uniform mat4 P;
                    in vec3 in_position;
                    in vec4 in_color;
                    out vec4 v_color;
                    void main() {
                        gl_Position = P * V * M * vec4(in_position, 1.0);
                        v_color = in_color;
                    }
                ''',
                fragment_shader='''
                    #version 330
                    in vec4 v_color;
                    out vec4 f_color;
                    void main() {
                        f_color = vec4(v_color.rgb * v_color.a, v_color.a);
                    }
                '''
            )
        return self.line_shader

    def get_thick_line_shader(self):
        """Expands each line segment into a screen-space quad.

        glLineWidth is capped at 1.0 in an OpenGL core profile (which is all
        macOS offers), so wide lines have to be built as geometry.
        """
        if self.thick_line_shader is None:
            ctx = MGLContext.get_instance().ctx
            self.thick_line_shader = ctx.program(
                vertex_shader='''
                    #version 330
                    uniform mat4 M;
                    uniform mat4 V;
                    uniform mat4 P;
                    in vec3 in_position;
                    in vec4 in_color;
                    in float in_width;
                    out vec4 v_color;
                    out float v_width;
                    void main() {
                        gl_Position = P * V * M * vec4(in_position, 1.0);
                        v_color = in_color;
                        v_width = in_width;
                    }
                ''',
                geometry_shader='''
                    #version 330
                    layout(lines_adjacency) in;
                    layout(triangle_strip, max_vertices = 4) out;
                    uniform vec2 viewport;
                    uniform bool perspective_width;
                    in vec4 v_color[];
                    in float v_width[];
                    out vec4 g_color;

                    // Clip w is the view-space depth, so dividing by it makes a
                    // width behave like a physical thickness that recedes.
                    // line_width then reads as pixels at unit distance. Capped
                    // so a point grazing the camera can't emit a vast quad.
                    float depth_scale(float w) {
                        if (!perspective_width) return 1.0;
                        return min(1.0 / max(w, 1e-4), 100.0);
                    }

                    // Normal of the bisector between two segment directions,
                    // scaled so the joint keeps a constant width. Falls back to
                    // the segment normal on a near-reversal, where the true
                    // miter would shoot off to infinity.
                    vec2 joint_offset(vec2 d_in, vec2 d_out, vec2 nrm, float half_width) {
                        vec2 t = d_in + d_out;
                        if (length(t) < 1e-6) return nrm * half_width;
                        t = normalize(t);
                        vec2 m = vec2(-t.y, t.x);
                        float k = dot(m, nrm);
                        if (abs(k) < 0.25) return nrm * half_width;
                        return m * (half_width / k);
                    }

                    void main() {
                        vec4 cp = gl_in[0].gl_Position;   // point before the segment
                        vec4 c0 = gl_in[1].gl_Position;
                        vec4 c1 = gl_in[2].gl_Position;
                        vec4 cn = gl_in[3].gl_Position;   // point after the segment
                        // Segments crossing the near plane can't be divided safely.
                        if (c0.w <= 0.0 || c1.w <= 0.0) return;

                        // Pixel space, so widths are in pixels at any depth.
                        vec2 half_vp = viewport * 0.5;
                        vec2 s0 = (c0.xy / c0.w) * half_vp;
                        vec2 s1 = (c1.xy / c1.w) * half_vp;
                        vec2 seg = s1 - s0;
                        float seg_len = length(seg);
                        if (seg_len < 1e-6) return;
                        vec2 d = seg / seg_len;
                        vec2 nrm = vec2(-d.y, d.x);
                        // Per-vertex, so the ribbon can taper along its length.
                        // Both segments at a joint read the same vertex width,
                        // so their shared edge still matches exactly.
                        float half_width0 = max(v_width[1], 0.0) * 0.5 * depth_scale(c0.w);
                        float half_width1 = max(v_width[2], 0.0) * 0.5 * depth_scale(c1.w);

                        // Neighbour directions; at the ends of the strip the
                        // adjacency vertex is a duplicate, giving a butt cap.
                        vec2 d_prev = d;
                        if (cp.w > 0.0) {
                            vec2 v = s0 - (cp.xy / cp.w) * half_vp;
                            if (length(v) > 1e-6) d_prev = normalize(v);
                        }
                        vec2 d_next = d;
                        if (cn.w > 0.0) {
                            vec2 v = (cn.xy / cn.w) * half_vp - s1;
                            if (length(v) > 1e-6) d_next = normalize(v);
                        }

                        // Both segments meeting at a joint derive the same offset
                        // here, so their quads share that edge exactly — no gap to
                        // show through and no overlap to double-blend.
                        vec2 off0 = joint_offset(d_prev, d, nrm, half_width0);
                        vec2 off1 = joint_offset(d, d_next, nrm, half_width1);

                        g_color = v_color[1];
                        gl_Position = vec4((s0 + off0) / half_vp * c0.w, c0.z, c0.w); EmitVertex();
                        gl_Position = vec4((s0 - off0) / half_vp * c0.w, c0.z, c0.w); EmitVertex();
                        g_color = v_color[2];
                        gl_Position = vec4((s1 + off1) / half_vp * c1.w, c1.z, c1.w); EmitVertex();
                        gl_Position = vec4((s1 - off1) / half_vp * c1.w, c1.z, c1.w); EmitVertex();
                        EndPrimitive();
                    }
                ''',
                fragment_shader='''
                    #version 330
                    in vec4 g_color;
                    out vec4 f_color;
                    void main() {
                        f_color = vec4(g_color.rgb * g_color.a, g_color.a);
                    }
                '''
            )
        return self.thick_line_shader

    def execute(self):
        if self.array_input.fresh_input:
            incoming = self.array_input()
            if incoming is None:
                self.clear()
            else:
                if isinstance(incoming, list):
                    incoming = np.array(incoming, dtype=np.float32)
                elif isinstance(incoming, np.ndarray):
                    incoming = incoming.astype(np.float32)
                elif self.app.torch_available and isinstance(incoming, torch.Tensor):
                    incoming = incoming.detach().cpu().numpy().astype(np.float32)

                if incoming.size == 0:
                    # An emptied source (e.g. a reset rolling buffer) must take
                    # the old trail down with it, not leave it frozen on screen.
                    self.clear()
                else:
                    if incoming.ndim == 2 and incoming.shape[1] == 3:
                        # Single line strip: (N, 3) -> (N, 1, 3)
                        incoming = incoming[:, np.newaxis, :]
                    if incoming.ndim == 3 and incoming.shape[2] == 3:
                        self.line_array = incoming
                        self.motion_array = self.update_motion()
                        # Publish both halves in one assignment. draw() runs on
                        # the render thread and would otherwise be able to pair
                        # this frame's positions with the next frame's motion —
                        # their lengths differ while a rolling buffer refills.
                        self.frame = (incoming, self.motion_array)

        super().execute()

    def clear(self):
        self.line_array = None
        self.previous_array = None
        self.motion_array = None
        self.frame = None

    def update_motion(self):
        """Per-vertex distance moved since the previous frame, used to accent
        the moving parts of a trail."""
        if not self.motion_accent_input():
            self.previous_array = None
            return None
        previous = self.previous_array
        self.previous_array = self.line_array.copy()
        # Only a change in the number of lines breaks the correspondence. The
        # window itself grows sample by sample while a rolling buffer refills,
        # and those frames still differ meaningfully over their shared prefix —
        # requiring equal lengths would drop the accent for the whole refill.
        if previous is None or previous.shape[1:] != self.line_array.shape[1:]:
            return None
        overlap = min(previous.shape[0], self.line_array.shape[0])
        motion = np.zeros(self.line_array.shape[:2], dtype=np.float32)
        # Raw distance moved — each accent applies its own scale later.
        motion[:overlap] = np.linalg.norm(
            self.line_array[:overlap] - previous[:overlap], axis=2)
        return motion

    def selection_mask(self, num_lines):
        """Line indices listed in 'selected_lines'; empty means draw them all."""
        select_list = any_to_list(self.selected_lines_input())
        if len(select_list) == 0:
            return None
        selected = np.zeros(num_lines, dtype=bool)
        for select in select_list:
            index = any_to_int(select)
            if 0 <= index < num_lines:
                selected[index] = True
        return selected

    def colour_lut(self):
        """Viridis, optionally with its top fraction pushed on into white.

        The result stays 256 entries, so the colours below the white tail are
        the same viridis ramp just compressed into the space left for them.
        """
        amount = min(max(any_to_float(self.white_hot_input()), 0.0), 0.95)
        if amount == self.accent_lut_white_hot and self.accent_lut is not None:
            return self.accent_lut

        if amount <= 0.0:
            lut = self.viridis_lut
        else:
            base = self.viridis_lut
            n = len(base)
            position = np.linspace(0.0, 1.0, n, dtype=np.float32)
            lut = np.empty((n, 3), dtype=np.float32)
            knee = 1.0 - amount

            head = position <= knee
            source = (position[head] / knee) * (n - 1)
            lut[head] = base[np.clip(source, 0, n - 1).astype(np.int32)]

            tail = ~head
            t = ((position[tail] - knee) / amount)[:, np.newaxis]
            lut[tail] = base[-1] * (1.0 - t) + t

        self.accent_lut = lut
        self.accent_lut_white_hot = amount
        return lut

    def line_motion(self, motion_array, index, num_points):
        """Raw motion magnitude per point for one line, or None when not accenting."""
        if not self.motion_accent_input() or motion_array is None:
            return None
        if motion_array.shape[0] != num_points:
            # Should not happen now that the pair is published atomically; drop
            # the accent rather than throw out of the render loop if it does.
            return None
        return motion_array[:, index].astype(np.float32)

    def line_colors(self, motion_array, index, num_points, base_color):
        """Build the (num_points, 4) RGBA for one line."""
        base_alpha = base_color[3] if len(base_color) > 3 else 1.0
        if self.use_line_colors_input():
            rgb = np.array(self.colors[index], dtype=np.float32)
        else:
            rgb = np.array(base_color[:3], dtype=np.float32)

        alpha = np.full(num_points, base_alpha, dtype=np.float32)
        motion = self.line_motion(motion_array, index, num_points)
        if motion is not None:
            if self.accent_color_input():
                # Colour indexes a fixed ramp, so it has to normalise to 0..1.
                lut = self.colour_lut()
                level = np.clip(motion * any_to_float(self.accent_colour_scale_input()), 0.0, 1.0)
                rgb = lut[(level * (len(lut) - 1)).astype(np.int32)]
            if self.accent_brightness_input():
                alpha = alpha * np.clip(motion * any_to_float(self.accent_scale_input()), 0.0, 1.0)
        rgb = np.broadcast_to(rgb, (num_points, 3))

        if self.alpha_fade_input():
            # Point 0 is the newest sample, so the tail fades out. The exponent
            # bends the ramp without moving its ends: still 1 at the head, 0 at
            # the tail, whatever the rate.
            ramp = (num_points - np.arange(num_points, dtype=np.float32)) / num_points
            rate = any_to_float(self.fade_rate_input())
            if rate != 1.0:
                ramp = np.power(ramp, max(rate, 0.01), dtype=np.float32)
            alpha = alpha * ramp
        return np.hstack([rgb, alpha[:, np.newaxis]]).astype(np.float32)

    def line_widths(self, motion_array, index, num_points, base_width):
        """Build the (num_points,) per-point width for one line."""
        motion = self.line_motion(motion_array, index, num_points)
        if motion is None or not self.accent_width_input():
            return np.full(num_points, base_width, dtype=np.float32)
        # Motion adds width on top of the base rather than interpolating toward
        # a target, so it is not pinned to 0..1 and keeps its full range.
        # The curve shapes the raw motion and the scale then sets the gain —
        # applying the exponent after the scale would instead pivot around
        # whatever motion happens to land at gain 1.0. Raising the curve
        # usually means raising the scale to compensate.
        gain = np.maximum(motion, 0.0)
        curve = any_to_float(self.accent_width_curve_input())
        if curve != 1.0:
            gain = np.power(gain, max(curve, 0.01), dtype=np.float32)
        gain = gain * any_to_float(self.accent_width_scale_input()) * self.width_scale_unit
        # A ceiling, so raising it lets the fastest points grow without
        # rescaling everything below it. Never below the unaccented width.
        ceiling = max(any_to_float(self.accent_width_max_input()), base_width)
        return np.minimum(base_width + gain, ceiling).astype(np.float32)

    def draw(self):
        # One read of the published pair: execute() runs on the data thread and
        # can replace it at any point, so everything below works off this
        # snapshot rather than re-reading and mixing two frames together.
        frame = self.frame
        if self.ctx is None or frame is None:
            return
        line_array, motion_array = frame

        inner_ctx = self.ctx.ctx
        color = self.ctx.current_color
        num_points, num_lines, _ = line_array.shape
        if num_points < 2:
            return
        self.ensure_color_count(num_lines)

        line_width = any_to_float(self.line_width_input())
        # Accented widths can swell past 1 even when the base width is 1, and
        # perspective can do the same up close, so the geometry path has to
        # handle both cases too.
        accent_width = self.motion_accent_input() and self.accent_width_input()
        perspective_width = self.perspective_width_input()
        thick = (line_width > 1.0
                 or perspective_width
                 or (accent_width and any_to_float(self.accent_width_max_input()) > 1.0))
        prog = self.get_thick_line_shader() if thick else self.get_line_shader()

        if 'M' in prog:
            model = self.ctx.get_model_matrix()
            prog['M'].write(model.astype('f4').T.tobytes())
        if 'V' in prog:
            prog['V'].write(self.ctx.view_matrix.tobytes())
        if 'P' in prog:
            prog['P'].write(self.ctx.projection_matrix.tobytes())
        if thick:
            vp = inner_ctx.viewport
            width, height = max(vp[2], 1), max(vp[3], 1)
            prog['viewport'].value = (float(width), float(height))
            prog['perspective_width'].value = bool(perspective_width)

        inner_ctx.disable(moderngl.CULL_FACE)
        # Earlier nodes in the chain leave the blend func wherever they set it,
        # so pin it here — faded trails blend visibly wrong otherwise. This is
        # the context's own default (premultiplied), matched by both fragment
        # shaders, so nothing downstream sees an unexpected state.
        inner_ctx.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)

        selected = self.selection_mask(num_lines)
        mode = moderngl.LINE_STRIP_ADJACENCY if thick else moderngl.LINE_STRIP

        for i in range(num_lines):
            if selected is not None and not selected[i]:
                continue
            line = line_array[:, i, :]  # (N, 3)
            colors = self.line_colors(motion_array, i, num_points, color)
            widths = self.line_widths(motion_array, i, num_points, line_width)[:, np.newaxis]

            # Duplicate the end points so the geometry shader always has the
            # adjacency it needs; the thin path just skips them.
            positions = np.vstack([line[:1], line, line[-1:]])
            colors = np.vstack([colors[:1], colors, colors[-1:]])
            widths = np.vstack([widths[:1], widths, widths[-1:]])
            verts = np.hstack([positions, colors, widths]).flatten().astype(np.float32)

            vbo = inner_ctx.buffer(verts.tobytes())
            if thick:
                vao = inner_ctx.vertex_array(
                    prog, [(vbo, '3f 4f 1f', 'in_position', 'in_color', 'in_width')])
                vao.render(mode=mode)
            else:
                # The thin shader has no width attribute; pad past that column.
                vao = inner_ctx.vertex_array(
                    prog, [(vbo, '3f 4f 4x', 'in_position', 'in_color')])
                vao.render(mode=mode, vertices=num_points, first=1)
            vbo.release()
            vao.release()

    def custom_cleanup(self):
        # No GL context is current during node deletion; hand the programs to
        # the context to release at the start of its next render block.
        ctx = MGLContext._instance
        if ctx is not None:
            ctx.defer_release(self.line_shader, self.thick_line_shader)
        self.line_shader = None
        self.thick_line_shader = None


class MGLQuaternionRotateNode(MGLTransformNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLQuaternionRotateNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)
        self.quat_input = self.add_input('quaternion')

    def perform_transformation(self):
        if self.ctx is None:
            return
        input_ = self.quat_input()
        if input_ is None:
            return

        if isinstance(input_, list):
            input_ = np.array(input_, dtype=np.float32)
        if isinstance(input_, np.ndarray):
            input_ = input_.flatten()
            if input_.size == 4:
                # Build 4x4 rotation matrix from quaternion
                transform = quaternion_to_R3_rotation(input_)
                # quaternion_to_R3_rotation returns a flat 16-element list (row-major for legacy GL)
                mat = np.array(transform, dtype=np.float32).reshape(4, 4)  # already correct row-major R
                self.ctx.multiply_matrix(mat)


class MGLAxisAngleRotateNode(MGLTransformNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLAxisAngleRotateNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)
        self.rotvec_input = self.add_input('rotation vector')

    def perform_transformation(self):
        if self.ctx is None:
            return
        input_ = self.rotvec_input()
        if input_ is None:
            return

        if isinstance(input_, list):
            input_ = np.array(input_, dtype=np.float32)
        if isinstance(input_, np.ndarray):
            input_ = input_.flatten()
            if input_.size >= 3:
                axis = input_[:3]
                up_vector = np.array([0.0, 0.0, 1.0])
                # rotation_matrix_from_vectors returns flat 16-element array (already transposed for GL)
                alignment_flat = rotation_matrix_from_vectors(up_vector, axis)
                mat = np.array(alignment_flat, dtype=np.float32).reshape(4, 4)
                self.ctx.multiply_matrix(mat)


class MGLBillboardNode(MGLTransformNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLBillboardNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)
        # No extra inputs needed - billboard just cancels view rotation

    def perform_transformation(self):
        if self.ctx is None:
            return
        # Extract the rotation part of the view matrix and invert it
        # This makes child geometry always face the camera
        view = self.ctx.view_matrix
        # The upper-left 3x3 of the view matrix is the rotation
        rot3x3 = view[:3, :3].copy()
        # Inverse of a rotation matrix is its transpose
        inv_rot = np.identity(4, dtype=np.float32)
        inv_rot[:3, :3] = rot3x3.T
        self.ctx.multiply_matrix(inv_rot)


class MGLPartialDiskNode(MGLShapeNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLPartialDiskNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)
        inner_r = 0.0
        outer_r = 0.5
        slices = 32
        start = 0.0
        sweep = 90.0

        self.outer_radius = self.add_input('outer radius', widget_type='drag_float', widget_width=50, default_value=outer_r, callback=self.geometry_changed)
        self.inner_radius = self.add_input('inner radius', widget_type='drag_float', widget_width=50, default_value=inner_r, callback=self.geometry_changed)
        self.slices_input = self.add_input('slices', widget_type='drag_int', widget_width=50, default_value=slices, callback=self.geometry_changed)
        self.start_angle = self.add_input('start angle', widget_type='drag_float', widget_width=50, default_value=start, callback=self.geometry_changed)
        self.start_angle.widget.speed = 1
        self.sweep_angle = self.add_input('sweep angle', widget_type='drag_float', widget_width=50, default_value=sweep, callback=self.geometry_changed)
        self.sweep_angle.widget.speed = 1
        self.end_initialization()

    def create_geometry(self):
        vertices = []
        indices = []

        inner_r = max(0.0, self.inner_radius())
        outer_r = max(inner_r + 0.001, self.outer_radius())
        slices = max(3, self.slices_input())
        start_deg = self.start_angle()
        sweep_deg = self.sweep_angle()

        start_rad = math.radians(start_deg)
        sweep_rad = math.radians(sweep_deg)

        # Normal facing +Y (disk lies in XZ plane)
        nx, ny, nz = 0.0, 1.0, 0.0

        # Generate vertices: two rings (inner and outer) with slices+1 points each
        # Top face
        for i in range(slices + 1):
            angle = start_rad + sweep_rad * i / slices
            cos_a = math.cos(angle)
            sin_a = math.sin(angle)
            u = i / slices

            # Inner vertex
            x_in = inner_r * cos_a
            z_in = inner_r * sin_a
            vertices.extend([x_in, 0.0, z_in, nx, ny, nz, u, 0.0])

            # Outer vertex
            x_out = outer_r * cos_a
            z_out = outer_r * sin_a
            vertices.extend([x_out, 0.0, z_out, nx, ny, nz, u, 1.0])

        # Top face indices
        for i in range(slices):
            inner_idx = i * 2
            outer_idx = i * 2 + 1
            next_inner = (i + 1) * 2
            next_outer = (i + 1) * 2 + 1
            indices.extend([inner_idx, next_inner, outer_idx])
            indices.extend([outer_idx, next_inner, next_outer])

        # Bottom face (reversed winding, negated normals)
        offset = (slices + 1) * 2
        for i in range(slices + 1):
            angle = start_rad + sweep_rad * i / slices
            cos_a = math.cos(angle)
            sin_a = math.sin(angle)
            u = i / slices

            x_in = inner_r * cos_a
            z_in = inner_r * sin_a
            vertices.extend([x_in, 0.0, z_in, -nx, -ny, -nz, u, 0.0])

            x_out = outer_r * cos_a
            z_out = outer_r * sin_a
            vertices.extend([x_out, 0.0, z_out, -nx, -ny, -nz, u, 1.0])

        for i in range(slices):
            inner_idx = offset + i * 2
            outer_idx = offset + i * 2 + 1
            next_inner = offset + (i + 1) * 2
            next_outer = offset + (i + 1) * 2 + 1
            # Reversed winding
            indices.extend([inner_idx, outer_idx, next_inner])
            indices.extend([outer_idx, next_outer, next_inner])

        return vertices, indices

    def handle_shape_params(self):
        if self.ctx is not None and 'M' in self.prog:
            model = self.ctx.get_model_matrix()
            self.prog['M'].write(model.astype('f4').T.tobytes())


class MGLTorqueArcNode(MGLNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLTorqueArcNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)
        self.torques_input = self.add_input('torques', triggers_execution=True)
        self.positions_input = self.add_input('positions')
        self.scale_input = self.add_input('scale', widget_type='drag_float', widget_width=50, default_value=0.01, speed=0.001)
        self.threshold_input = self.add_input('threshold', widget_type='drag_float', widget_width=50, default_value=0.1, speed=0.01)
        self.sweep_input = self.add_input('sweep', widget_type='drag_float', widget_width=50, default_value=270.0, speed=1.0)
        self.segments_input = self.add_input('segments', widget_type='drag_int', widget_width=50, default_value=24, min_value=6, max_value=64)
        self.arrow_size_input = self.add_input('arrow size', widget_type='drag_float', widget_width=50, default_value=0.3, speed=0.01)

        self.torques_data = None
        self.positions_data = None
        self.arc_shader = None

    def get_arc_shader(self):
        if self.arc_shader is None:
            ctx = MGLContext.get_instance().ctx
            self.arc_shader = ctx.program(
                vertex_shader='''
                    #version 330
                    uniform mat4 M;
                    uniform mat4 V;
                    uniform mat4 P;
                    in vec3 in_position;
                    in vec4 in_color;
                    out vec4 v_color;
                    void main() {
                        gl_Position = P * V * M * vec4(in_position, 1.0);
                        v_color = in_color;
                    }
                ''',
                fragment_shader='''
                    #version 330
                    in vec4 v_color;
                    out vec4 f_color;
                    void main() {
                        f_color = v_color;
                    }
                '''
            )
        return self.arc_shader

    def execute(self):
        if self.torques_input.fresh_input:
            data = self.torques_input()
            if data is not None:
                if isinstance(data, list):
                    data = np.array(data, dtype=np.float32)
                elif isinstance(data, np.ndarray):
                    data = data.astype(np.float32)
                if data.ndim == 2 and data.shape[1] == 3:
                    self.torques_data = data

        if self.positions_input.fresh_input:
            data = self.positions_input()
            if data is not None:
                if isinstance(data, list):
                    data = np.array(data, dtype=np.float32)
                elif isinstance(data, np.ndarray):
                    data = data.astype(np.float32)
                if data.ndim == 2 and data.shape[1] == 3:
                    self.positions_data = data

        super().execute()

    def _build_arc_geometry(self, torque_vec, position, scale, threshold, sweep_deg, segments, arrow_size, color):
        """Build arc + arrowhead vertices for a single joint torque.
        Returns list of (verts, mode) tuples where mode is moderngl.LINE_STRIP or moderngl.TRIANGLES.
        """
        magnitude = np.linalg.norm(torque_vec)
        if magnitude < threshold:
            return []

        radius = magnitude * scale
        axis = torque_vec / magnitude  # Normalized torque axis

        # Build a coordinate frame perpendicular to the torque axis
        # Choose a reference vector not parallel to axis
        if abs(axis[1]) < 0.9:
            ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        else:
            ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        # Perpendicular vectors (standard right-hand rule basis)
        u = np.cross(axis, ref)
        u /= np.linalg.norm(u) + 1e-10
        v = np.cross(axis, u)
        v /= np.linalg.norm(v) + 1e-10

        # Negate sweep to reverse arc + arrowhead direction (show resistive torque)
        sweep_rad = -math.radians(sweep_deg)
        result = []

        # --- Arc line strip ---
        arc_verts = []
        for i in range(segments + 1):
            angle = sweep_rad * i / segments
            point = position + radius * (math.cos(angle) * u + math.sin(angle) * v)
            arc_verts.extend([point[0], point[1], point[2], color[0], color[1], color[2], color[3]])
        result.append((np.array(arc_verts, dtype='f4'), moderngl.LINE_STRIP))

        # --- Arrowhead triangle at the end of the arc ---
        end_angle = sweep_rad
        end_point = position + radius * (math.cos(end_angle) * u + math.sin(end_angle) * v)

        # Tangent direction at the arc endpoint (derivative of the arc parametric equation)
        tangent = radius * (-math.sin(end_angle) * u + math.cos(end_angle) * v)
        tangent_norm = tangent / (np.linalg.norm(tangent) + 1e-10)

        # Radial direction at the endpoint (outward from center)
        radial = (end_point - position)
        radial_norm = radial / (np.linalg.norm(radial) + 1e-10)

        # Arrow size proportional to radius
        arrow_len = radius * arrow_size

        # Three points of the arrowhead triangle
        tip = end_point - tangent_norm * arrow_len
        left = end_point + radial_norm * arrow_len * 0.4
        right = end_point - radial_norm * arrow_len * 0.4

        arrow_verts = []
        for p in [tip, left, right]:
            arrow_verts.extend([p[0], p[1], p[2], color[0], color[1], color[2], color[3]])
        result.append((np.array(arrow_verts, dtype='f4'), moderngl.TRIANGLES))

        return result

    def draw(self):
        if self.ctx is None or self.torques_data is None or self.positions_data is None:
            return

        inner_ctx = self.ctx.ctx
        prog = self.get_arc_shader()
        color = self.ctx.current_color

        scale = self.scale_input()
        threshold = self.threshold_input()
        sweep_deg = self.sweep_input()
        segments = self.segments_input()
        arrow_size = self.arrow_size_input()

        if 'M' in prog:
            model = self.ctx.get_model_matrix()
            prog['M'].write(model.astype('f4').T.tobytes())
        if 'V' in prog:
            prog['V'].write(self.ctx.view_matrix.tobytes())
        if 'P' in prog:
            prog['P'].write(self.ctx.projection_matrix.tobytes())

        inner_ctx.disable(moderngl.CULL_FACE)

        num_joints = min(self.torques_data.shape[0], self.positions_data.shape[0])

        for j in range(num_joints):
            pieces = self._build_arc_geometry(
                self.torques_data[j],
                self.positions_data[j],
                scale, threshold, sweep_deg, segments, arrow_size, color
            )
            for verts, mode in pieces:
                vbo = inner_ctx.buffer(verts.tobytes())
                vao = inner_ctx.vertex_array(prog, [(vbo, '3f 4f', 'in_position', 'in_color')])
                vao.render(mode=mode)
                vbo.release()
                vao.release()


class MGLMeshNode(MGLShapeNode):
    """Draws a mesh handed to it, rather than one loaded from a file.

    mgl_model reads a shape off disk; this takes one from a cord, so
    anything in the patch that WORKS OUT a shape can be looked at.
    shape_modes is the reason it exists: its mesh outlet sends the skin
    of whatever outline it just solved, and set to show a mode it sends
    that mode's own shape, so you can see which way a thing bends and
    why a strike in one place misses it.

    It accepts, on 'mesh':
      a dict of 'vertices' (n by 3), 'faces' (m by 3) and optionally
      'normals' -- what shape_modes sends;
      a pair or list of [vertices, faces];
      or a bare n-by-3 array of points, drawn as points.

    Normals are worked out from the faces if none came with it. Nothing
    here touches the GPU: the cord only puts the arrays down and marks
    the geometry stale, and the buffers are built inside draw(), on the
    thread that owns the context. Doing it the other way round is a
    segfault waiting for a busy patch.
    """

    @staticmethod
    def factory(name, data, args=None):
        return MGLMeshNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)
        self.mesh_input = self.add_input('mesh', callback=self.mesh_received)
        self.scale_input = self.add_input('scale', widget_type='drag_float',
                                          widget_width=50,
                                          default_value=1.0)
        self.center_input = self.add_input('center', widget_type='checkbox',
                                           widget_width=50,
                                           default_value=True)
        self.normalize_input = self.add_input('fit', widget_type='checkbox',
                                              widget_width=50,
                                              default_value=True)
        # What it is holding, said out loud. Without this there is no
        # telling a mesh that never arrived from one that arrived and
        # drew somewhere you are not looking, and those want completely
        # different things done about them.
        self.holding = self.add_property('holding', widget_type='label',
                                         default_value='nothing yet')
        self._mesh = None
        self._said = ''
        self._points_only = False
        self.end_initialization()

    def render_mode(self):
        # Points with no faces have no triangles to draw: rendered as
        # triangles they make a soup of whatever three points sit together.
        if self._points_only:
            return 'points'
        return super().render_mode()

    def mesh_received(self):
        """Put the arrays down and mark it stale. No GL here."""
        data = self.mesh_input()
        mesh = self._as_mesh(data)
        if mesh is None:
            return
        self._mesh = mesh
        self.geometry_changed()

    @staticmethod
    def _as_mesh(data):
        """(vertices, faces, normals) out of whatever arrived, or None."""
        verts = faces = normals = None
        if isinstance(data, dict):
            verts = data.get('vertices')
            faces = data.get('faces')
            normals = data.get('normals')
        elif isinstance(data, (list, tuple)) and len(data) in (2, 3) \
                and not np.isscalar(data[0]):
            verts = data[0]
            faces = data[1]
            if len(data) == 3:
                normals = data[2]
        else:
            verts = data
        if verts is None:
            return None
        # Whatever came down the cord may be nothing like a mesh -- a
        # word, a number, an empty list. Refusing it is right; raising
        # from a cord callback is not.
        try:
            verts = np.asarray(verts, dtype='f4')
        except (TypeError, ValueError):
            return None
        if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) == 0:
            return None
        if faces is not None:
            try:
                faces = np.asarray(faces, dtype='i4')
            except (TypeError, ValueError):
                faces = None
        if faces is not None:
            if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0 \
                    or int(faces.max()) >= len(verts) or int(faces.min()) < 0:
                # An index past the end of the corners would be read off
                # the end of a GPU buffer, which is not a thing to find
                # out about later.
                faces = None
        if normals is not None:
            try:
                normals = np.asarray(normals, dtype='f4')
            except (TypeError, ValueError):
                normals = None
            if normals is not None and normals.shape != verts.shape:
                normals = None
        return verts, faces, normals

    @staticmethod
    def _normals_from(verts, faces):
        """Averaged at each corner, so a curved skin lights as a curve."""
        normals = np.zeros_like(verts)
        e1 = verts[faces[:, 1]] - verts[faces[:, 0]]
        e2 = verts[faces[:, 2]] - verts[faces[:, 0]]
        face_n = np.cross(e1, e2)
        for column in range(3):
            np.add.at(normals, faces[:, column], face_n)
        length = np.linalg.norm(normals, axis=1)
        length[length < 1e-30] = 1.0
        return normals / length[:, None]

    def handle_shape_params(self):
        # Writing M is not optional. Every shape here does it, and a
        # shape that does not is drawn with whatever matrix the node
        # BEFORE it left in the program -- so it ignores the whole
        # transform chain and turns up wherever that happened to point,
        # which from in front of the camera looks exactly like nothing
        # being drawn at all.
        if self.ctx is not None and self.prog is not None \
                and 'M' in self.prog:
            model = self.ctx.get_model_matrix()
            scale = self.scale_input()
            if scale != 1.0:
                # On the matrix rather than on the vertices, so turning
                # the knob does not rebuild the buffer every frame.
                model = np.dot(model,
                               np.diag([scale, scale, scale,
                                        1.0]).astype(np.float32))
            self.prog['M'].write(model.astype('f4').T.tobytes())

    def create_geometry(self):
        # One read, into a local: the cord may hand over a new mesh at
        # any moment and half of one is not a mesh.
        mesh = self._mesh
        if mesh is None:
            self._say('nothing yet')
            return [], None
        verts, faces, normals = mesh
        self._points_only = faces is None
        verts = verts.copy()
        if self.center_input():
            verts -= verts.mean(axis=0)
        if self.normalize_input():
            # A solved shape may be four centimetres across or four
            # metres; the camera is neither. Scaled to about a unit so
            # something is on screen whatever units it was solved in.
            span = float(np.abs(verts).max())
            if span > 1e-12:
                verts /= span
        if faces is None:
            normals = np.tile(np.array([0.0, 0.0, 1.0], dtype='f4'),
                              (len(verts), 1))
        elif normals is None:
            normals = self._normals_from(verts, faces)
        # A flat texcoord: the default shader wants the slot filled, and
        # a solved mesh has no unwrapping to speak of.
        uv = np.zeros((len(verts), 2), dtype='f4')
        interleaved = np.hstack([verts.astype('f4'),
                                 normals.astype('f4'), uv])
        if faces is None:
            self._say('%d points' % len(verts))
            return interleaved, None
        self._say('%d corners, %d triangles' % (len(verts), len(faces)))
        return interleaved, faces.reshape(-1)

    def _say(self, text):
        # From create_geometry, which runs inside draw() and so on the
        # main thread. Setting a widget from whatever thread a cord
        # happened to arrive on is asking for trouble.
        if text != self._said:
            self._said = text
            if self.holding.widget is not None:
                self.holding.widget.set(text)


def box_uvs(points, facing, box_min, box_size):
    # Project each point onto the bounding-box side its facing direction points
    # at most, scaled to that side (0-1 across it, as the plane modes do).
    # Each side reads unmirrored seen from outside, with +y up on the four walls.
    size = np.where(box_size == 0, 1.0, box_size)
    p = (points - box_min) / size
    axis = np.argmax(np.abs(facing), axis=1)
    positive = facing[np.arange(len(facing)), axis] >= 0
    u = np.empty(len(points))
    v = np.empty(len(points))

    x_side = axis == 0
    u[x_side] = np.where(positive[x_side], 1.0 - p[x_side, 2], p[x_side, 2])
    v[x_side] = p[x_side, 1]

    y_side = axis == 1
    u[y_side] = p[y_side, 0]
    v[y_side] = np.where(positive[y_side], 1.0 - p[y_side, 2], p[y_side, 2])

    z_side = axis == 2
    u[z_side] = np.where(positive[z_side], p[z_side, 0], 1.0 - p[z_side, 0])
    v[z_side] = p[z_side, 1]
    return np.stack([u, v], axis=1)


class MGLModelNode(MGLShapeNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLModelNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)
        self.file_input = self.add_input('file_path', widget_type='text_input', default_value='', callback=self.reload_model)
        self.scale_input = self.add_input('scale', widget_type='drag_float', widget_width=50, default_value=1.0)
        self.center_input = self.add_input('center', widget_type='checkbox', widget_width=50, default_value=True)
        
        # UV Controls
        self.uv_mode_input = self.add_input('uv_mode', widget_type='combo', default_value='original')
        self.uv_mode_input.widget.combo_items = ['original', 'sphere', 'cylinder', 'plane_xy', 'plane_xz', 'box']
        self.uv_scale_input = self.add_input('uv_scale', widget_type='drag_float', widget_width=50, default_value=1.0)
        self.generate_uv_button = self.add_property('generate_uv', widget_type='button', callback=self.reload_model)
        
        self.loaded_geometry = None
        self.load_failed = False
        self.end_initialization()

    def reload_model(self):
        self.dirty = True
        self.load_failed = False
        # Widget callbacks run with no GL context current, so the old buffers
        # are released by the context at the start of its next render.
        ctx = MGLContext._instance
        if ctx is not None:
            ctx.defer_release(self.vao, self.vbo, self.ibo)
        self.vao = None # Force recreation
        self.vbo = None
        self.ibo = None
        # render_geometry sets the program again once a model loads; until then
        # draw() sees no program and draws nothing (the chain still passes on)
        self.prog = None

    def create_geometry(self):
        # draw() retries whenever there is no geometry; a load that failed is
        # not tried again (or reported again) until the path or uv changes
        if self.load_failed:
            return [], None
        vertex_data, indices = self.load_geometry()
        if len(vertex_data) == 0:
            self.load_failed = True
        return vertex_data, indices

    def load_geometry(self):
        import trimesh
        path = self.file_input()
        if not path:
            return [], None

        try:
            mesh = trimesh.load(path)
            
            # Handle Scene (multiple meshes)
            if isinstance(mesh, trimesh.Scene):
                # Concatenate all geometries in the scene
                # This works if they are compatible
                if len(mesh.geometry) > 0:
                    mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
                else:
                    print(f"MGLModelNode: Scene at {path} is empty.")
                    return [], None

            # Process Mesh
            if self.center_input():
                mesh.vertices -= mesh.center_mass
            
            # Scale is applied in handle_shape_params via Matrix
            # scale = self.scale_input()
            # if scale != 1.0:
            #    mesh.apply_scale(scale)

            # Ensure Normals
            if mesh.vertex_normals is None or mesh.vertex_normals.shape != mesh.vertices.shape:
                mesh.compute_vertex_normals()

            # Extract UVs
            uvs = None
            uv_mode = self.uv_mode_input()
            uv_scale = self.uv_scale_input()

            if uv_mode == 'original':
                # Try to get existing UVs
                if hasattr(mesh.visual, 'uv') and mesh.visual.uv is not None:
                    uvs = mesh.visual.uv
                
                # If plain ColorVisuals or None, try converting/accessing
                if uvs is None:
                    try:
                        # visual.to_texture() might create dummy UVs or simple projection
                        pass 
                    except:
                        pass
                
                if uvs is not None:
                    # Match vertex count
                    if uvs.shape[0] != mesh.vertices.shape[0]:
                        print(f"MGLModelNode: UV count mismatch ({uvs.shape[0]} != {mesh.vertices.shape[0]}). Ignoring UVs.")
                        uvs = None
                
                if uvs is None:
                     print(f"MGLModelNode: No UVs found for {path}. using zeros.")
                     uvs = np.zeros((mesh.vertices.shape[0], 2), dtype=np.float32)

            else:
                # Generate UVs based on geometry
                verts = mesh.vertices
                if uv_mode == 'sphere':
                    # Spherical Projection
                    # u = 0.5 + atan2(z, x) / 2pi
                    # v = 0.5 - asin(y / R) / pi
                    # Assume centered at 0,0,0 (already centered if center_input is True)
                    # Normalize first
                    norms = np.linalg.norm(verts, axis=1, keepdims=True)
                    norms[norms == 0] = 1.0
                    v_norm = verts / norms
                    
                    u = 0.5 + np.arctan2(v_norm[:, 2], v_norm[:, 0]) / (2 * np.pi)
                    v = 0.5 - np.arcsin(v_norm[:, 1]) / np.pi
                    uvs = np.stack([u, v], axis=1)

                elif uv_mode == 'cylinder':
                    # Cylindrical Projection
                    # u = 0.5 + atan2(z, x) / 2pi
                    # v = (y - ymin) / (ymax - ymin)
                    norms_xz = np.linalg.norm(verts[:, [0, 2]], axis=1, keepdims=True)
                    norms_xz[norms_xz == 0] = 1.0
                    
                    u = 0.5 + np.arctan2(verts[:, 2], verts[:, 0]) / (2 * np.pi)
                    
                    y = verts[:, 1]
                    ymin, ymax = y.min(), y.max()
                    h = ymax - ymin
                    if h == 0: h = 1.0
                    v = (y - ymin) / h
                    uvs = np.stack([u, v], axis=1)

                elif uv_mode == 'plane_xy':
                    # Planar XY
                    # u = (x - xmin) / w
                    # v = (y - ymin) / h
                    x = verts[:, 0]
                    y = verts[:, 1]
                    xmin, xmax = x.min(), x.max()
                    ymin, ymax = y.min(), y.max()
                    w, h = xmax - xmin, ymax - ymin
                    if w == 0: w = 1.0
                    if h == 0: h = 1.0
                    
                    u = (x - xmin) / w
                    v = (y - ymin) / h
                    uvs = np.stack([u, v], axis=1)

                elif uv_mode == 'plane_xz':
                    # Planar XZ
                    x = verts[:, 0]
                    z = verts[:, 2]
                    xmin, xmax = x.min(), x.max()
                    zmin, zmax = z.min(), z.max()
                    w, h = xmax - xmin, zmax - zmin
                    if w == 0: w = 1.0
                    if h == 0: h = 1.0
                    
                    u = (x - xmin) / w
                    v = (z - zmin) / h
                    uvs = np.stack([u, v], axis=1)
                
                elif uv_mode == 'box':
                    # Each face takes the box side its face normal points at most.
                    # A vertex shared across a box edge would need two UVs, so the
                    # faces are unwelded: every face gets its own three corners.
                    if len(mesh.faces) > 0:
                        face_points = verts[mesh.faces]
                        facing = np.repeat(mesh.face_normals, 3, axis=0)
                        uvs = box_uvs(face_points.reshape(-1, 3), facing, verts.min(axis=0), np.ptp(verts, axis=0))
                    else:
                        uvs = box_uvs(verts, mesh.vertex_normals, verts.min(axis=0), np.ptp(verts, axis=0))

            # Apply Scale
            if uvs is not None:
                uvs = uvs.astype(np.float32) * uv_scale

            # Interleave Data [Pos, Normal, UV]
            if uv_mode == 'box' and len(mesh.faces) > 0:
                # unwelded, as above: normals stay smooth, corners are not shared
                vertices = mesh.vertices[mesh.faces].reshape(-1, 3).astype(np.float32)
                normals = mesh.vertex_normals[mesh.faces].reshape(-1, 3).astype(np.float32)
                indices = np.arange(len(vertices), dtype=np.int32)
            else:
                vertices = mesh.vertices.astype(np.float32)
                normals = mesh.vertex_normals.astype(np.float32)
                indices = mesh.faces.flatten().astype(np.int32)

            # Combine [N, 8] -> Flatten
            vertex_data = np.hstack([vertices, normals, uvs]).flatten()
            
            print(f"MGLModelNode: Loaded {path} ({len(vertices)} verts, {len(mesh.faces)} faces)")
            return vertex_data, indices

        except Exception as e:
            print(f"MGLModelNode: Failed to load {path}: {e}")
            return [], None

    def handle_shape_params(self):
        if self.ctx is not None and 'M' in self.prog:
            model = self.ctx.get_model_matrix()
            
            # Apply dynamic scaling
            s = self.scale_input()
            if s != 1.0:
                scale_mat = np.diag([s, s, s, 1.0]).astype(np.float32)
                model = np.dot(model, scale_mat)
                
            self.prog['M'].write(model.astype('f4').T.tobytes())



class MGLCameraNode(MGLNode):
    @staticmethod
    def factory(name, data, args=None):
        return MGLCameraNode(name, data, args)
        
    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)
        self.fov = self.add_input('fov', widget_type='drag_float', widget_width=50, default_value=60.0)
        self.pos = self.add_input('pos', widget_type='drag_float_n', default_value=[0.0, 0.0, 3.0], speed=0.1, columns=3)
        self.target = self.add_input('target', widget_type='drag_float_n', default_value=[0.0, 0.0, 0.0], speed=0.1, columns=3)
        self.up = self.add_input('up', widget_type='drag_float_n', default_value=[0.0, 1.0, 0.0], columns=3)
        self.near = self.add_option('near', widget_type='drag_float', default_value=0.1)
        self.far = self.add_option('far', widget_type='drag_float', default_value=100.0)

    def custom_create(self, from_file):
        dpg.configure_item(self.fov.widget.uuids[0], speed=1.0)
        dpg.configure_item(self.pos.widget.uuids[2], label='pos')
        dpg.configure_item(self.pos.widget.uuids[0], width=45)
        dpg.configure_item(self.pos.widget.uuids[1], width=45)
        dpg.configure_item(self.pos.widget.uuids[2], width=45)
        dpg.configure_item(self.target.widget.uuids[2], label='target')
        dpg.configure_item(self.target.widget.uuids[0], width=45)
        dpg.configure_item(self.target.widget.uuids[1], width=45)
        dpg.configure_item(self.target.widget.uuids[2], width=45)
        dpg.configure_item(self.up.widget.uuids[2], label='up')
        dpg.configure_item(self.up.widget.uuids[0], width=45)
        dpg.configure_item(self.up.widget.uuids[1], width=45)
        dpg.configure_item(self.up.widget.uuids[2], width=45)

    def draw(self):
        # Set View and Projection
        if self.ctx is not None:

            # Projection
            aspect = self.ctx.width / self.ctx.height
            if aspect == 0: aspect = 1.0
            p = perspective(self.fov(), aspect, self.near(), self.far())
            self.ctx.set_projection_matrix(p)

            # View
            v = look_at(self.pos(), self.target(), self.up())
            self.ctx.set_view_matrix(v)

            # Update view_pos in default shader if available
            if 'view_pos' in self.ctx.default_shader:
                self.ctx.default_shader['view_pos'].value = tuple(self.pos())

            # Just pass signal? Actually Camera should usually be BEFORE transform/geometry
            # in the chain for View/Proj to be set for them.
            pass


class MGLOrbitCameraNode(MGLNode):
    """Orbit camera that revolves around a target point.

    The camera eye position is computed from spherical coordinates
    (yaw, elevation, distance) centred on the target.
    """

    @staticmethod
    def factory(name, data, args=None):
        return MGLOrbitCameraNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)
        self.fov = self.add_input('fov', widget_type='drag_float', widget_width=50, default_value=60.0)
        self.target = self.add_input('target', widget_type='drag_float_n', default_value=[0.0, 0.0, 0.0], speed=0.01, columns=3)
        self.distance = self.add_input('distance', widget_type='drag_float', default_value=3.0)
        self.yaw = self.add_input('yaw', widget_type='drag_float', widget_width=50, default_value=0.0)
        self.elevation = self.add_input('elevation', widget_type='drag_float', widget_width=50, default_value=20.0)
        # wire mgl_context's ui output here: left-drag orbits, scroll zooms,
        # middle-drag (or shift + left-drag) pans the target
        self.ui_input = self.add_input('ui', callback=self.ui_event_in)
        # back to where a new camera starts; the lens (fov, projection, near,
        # far) is left as it is. The message 'reset' does the same.
        self.reset_input = self.add_input('reset view', widget_type='button',
                                          callback=self.reset_view)
        # In orthographic mode the view volume's half-height is
        # distance * tan(fov/2), so zoom (distance) and fov keep working
        # and toggling projections preserves apparent scale at the target.
        self.projection_option = self.add_option('projection', widget_type='combo',
                                                 default_value='perspective')
        self.projection_option.widget.combo_items = ['perspective', 'orthographic']
        self.near = self.add_option('near', widget_type='drag_float', default_value=0.1)
        self.far = self.add_option('far', widget_type='drag_float', default_value=100.0)
        self.drag_speed = self.add_option('drag_speed', widget_type='drag_float', default_value=0.3)
        self.zoom_speed = self.add_option('zoom_speed', widget_type='drag_float', default_value=1.0)
        self._drag_last = None
        # canonical views: message 'top' / 'bottom' / 'front' / 'back' /
        # 'left' / 'right' into any input snaps yaw/elevation (target and
        # distance stay put). yaw 0 puts the eye on +Z, and the subject is
        # taken to face -Z (so 'front' looks at it from -Z, and its right
        # side faces +X); 'side' is kept as the old name for 'right'.
        self._view_presets = {'top': (0.0, 90.0), 'bottom': (0.0, -90.0),
                              'front': (180.0, 0.0), 'back': (0.0, 0.0),
                              'right': (90.0, 0.0), 'left': (270.0, 0.0),
                              'side': (90.0, 0.0)}
        for view in self._view_presets:
            self.message_handlers[view] = self._view_message
        self.message_handlers['reset'] = lambda message='', args=None: self.reset_view()

    def reset_view(self):
        self.target.set(list(ORBIT_VIEW_DEFAULTS['target']))
        self.distance.set(ORBIT_VIEW_DEFAULTS['distance'])
        self.yaw.set(ORBIT_VIEW_DEFAULTS['yaw'])
        self.elevation.set(ORBIT_VIEW_DEFAULTS['elevation'])
        self._drag_last = None

    def _view_message(self, message='', args=None):
        yaw, elevation = self._view_presets[message]
        self.yaw.set(yaw)
        self.elevation.set(elevation)

    def custom_create(self, from_file):
        dpg.configure_item(self.fov.widget.uuids[0], speed=1.0)
        dpg.configure_item(self.distance.widget.uuids[0], speed=0.05)
        dpg.configure_item(self.yaw.widget.uuids[0], speed=1.0)
        dpg.configure_item(self.elevation.widget.uuids[0], speed=1.0)
        dpg.configure_item(self.target.widget.uuids[2], label='target')
        dpg.configure_item(self.target.widget.uuids[0], width=45)
        dpg.configure_item(self.target.widget.uuids[1], width=45)
        dpg.configure_item(self.target.widget.uuids[2], width=45)

    def ui_event_in(self):
        """Consume ui events from mgl_context (see orbit_ui_event)."""
        yaw, elevation, distance = self.yaw(), self.elevation(), self.distance()
        target = [float(c) for c in self.target()]
        # The aspect of what the camera last drew into: a pan moves the
        # target by the image's width as well as its height.
        aspect = getattr(self, '_last_aspect', 1.0)
        new_yaw, new_elevation, new_distance, self._drag_last, new_target = orbit_ui_event(
            self.ui_input(), yaw, elevation, distance, self._drag_last,
            self.drag_speed(), self.zoom_speed(), target=target, fov=self.fov(), aspect=aspect)
        if new_target != target:
            self.target.set(new_target)
        if new_yaw != yaw:
            self.yaw.set(new_yaw)
        if new_elevation != elevation:
            self.elevation.set(new_elevation)
        if new_distance != distance:
            self.distance.set(new_distance)

    def draw(self):
        if self.ctx is None:
            return

        # Read parameters
        tgt = self.target()
        tgt = np.array(tgt, dtype=np.float32)
        dist = self.distance()
        yaw_deg = self.yaw()
        elev_deg = self.elevation()
        fov_val = self.fov()

        eye, up = orbit_eye_and_up(tgt.tolist(), dist, yaw_deg, elev_deg)

        # Projection
        aspect = self.ctx.width / self.ctx.height
        if aspect == 0:
            aspect = 1.0
        self._last_aspect = aspect
        if self.projection_option() == 'orthographic':
            half_h = dist * math.tan(math.radians(max(1.0, min(179.0, fov_val))) * 0.5)
            # The depth slab is measured from the eye, so the perspective
            # near of 0.1 would clip away everything on the camera side of
            # the eye plane - in ortho there is no reason for that (the
            # projection has no divide, so a plane behind the eye is fine).
            # Centre the slab on the target instead: far becomes its
            # half-depth, and near is unused in this mode.
            half_d = max(abs(self.far()), 1e-3)
            p = orthographic(half_h * aspect, half_h, dist - half_d, dist + half_d)
        else:
            p = perspective(fov_val, aspect, self.near(), self.far())
        self.ctx.set_projection_matrix(p)

        # View
        v = look_at(eye, tgt.tolist(), up)
        self.ctx.set_view_matrix(v)

        # Update view_pos in default shader if available
        if 'view_pos' in self.ctx.default_shader:
            self.ctx.default_shader['view_pos'].value = tuple(eye)


class MGLOrientationDisksNode(MGLNode):
    """Renders N independently-oriented annular disks with emissive (unlit) colors.

    Replicates the legacy gl_orientation_disks node using moderngl.
    Each disk is oriented by an axis-angle vector and rendered as an annular ring
    whose outer radius is proportional to the angle magnitude.

    Performance: uses instanced rendering. A unit annular ring is built once on
    the GPU; each frame only a small per-instance buffer (model matrix + color)
    is uploaded, and all disks are drawn in a single instanced draw call.
    """

    _default_colors = [
        [0.0, 0.4, 1.0, 0.5],
        [0.0, 1.0, 1.0, 0.5],
        [0.0, 1.0, 0.2, 0.5],
        [1.0, 1.0, 0.0, 0.5],
        [1.0, 0.5, 0.0, 0.5],
        [1.0, 0.0, 0.0, 0.5],
        [0.9, 0.0, 1.0, 0.5],
    ]

    @staticmethod
    def factory(name, data, args=None):
        return MGLOrientationDisksNode(name, data, args)

    def __init__(self, label, data, args):
        super().__init__(label, data, args)

    def initialize(self, args):
        super().initialize(args)

        self.count = 6
        if len(args) > 0:
            self.count = int(args[0])

        scale = 0.5
        if len(args) > 1:
            scale = float(args[1])
        slices = 32
        if len(args) > 2:
            slices = int(args[2])

        self.scale_input = self.add_input('scale', widget_type='drag_float', widget_width=50, default_value=scale, speed=0.01)
        self.slices_input = self.add_input('slices', widget_type='drag_int', widget_width=50, default_value=slices, min_value=6, max_value=128, callback=self._invalidate_ring)
        self.ring_width_input = self.add_input('ring_width', widget_type='drag_float', widget_width=50, default_value=0.1, speed=0.01, callback=self._invalidate_ring)
        self.axis_angle_input = self.add_input('axis-angle', triggers_execution=True)

        self.color_inputs = []
        self.colors = np.zeros((self.count, 4), dtype=np.float32)
        for i in range(self.count):
            default_c = self._default_colors[i % len(self._default_colors)]
            self.colors[i] = np.array(default_c, dtype=np.float32)
            self.color_inputs.append(
                self.add_input('color ' + str(i), callback=self.colors_changed)
            )

        self.axis_angles = np.zeros((self.count, 4), dtype=np.float32)

        # GPU resources (lazily created)
        self._shader = None
        self._ring_vbo = None       # unit ring geometry (stays on GPU)
        self._ring_ibo = None       # index buffer for the ring
        self._inst_vbo = None       # per-instance data (updated each frame)
        self._vao = None
        self._ring_vertex_count = 0
        self._ring_index_count = 0
        self._built_slices = 0
        self._built_width = 0.0
        self._inst_buf_capacity = 0  # current capacity of _inst_vbo in instances

    def colors_changed(self):
        for i in range(self.count):
            val = self.color_inputs[i]()
            if val is not None:
                val = any_to_array(val)
                if val.ndim == 1 and val.shape[0] == 4:
                    self.colors[i] = val.astype(np.float32)

    def _invalidate_ring(self):
        """Called when slices or ring_width change — forces ring rebuild.
        Widget callback: no GL context current here, so defer the release."""
        ctx = MGLContext._instance
        if ctx is not None:
            ctx.defer_release(self._vao, self._ring_vbo, self._ring_ibo)
        self._vao = None
        self._ring_vbo = None
        self._ring_ibo = None

    def _get_shader(self):
        """Instanced shader: per-vertex position from unit ring, per-instance
        model matrix (mat4 = 4 vec4 attribute slots) and color (vec4)."""
        if self._shader is not None:
            return self._shader
        ctx = MGLContext.get_instance().ctx
        self._shader = ctx.program(
            vertex_shader='''
                #version 330
                uniform mat4 V;
                uniform mat4 P;

                // Per-vertex (from unit ring)
                in vec3 in_position;

                // Per-instance (model matrix as 4 column vectors + color)
                in vec4 inst_m0;
                in vec4 inst_m1;
                in vec4 inst_m2;
                in vec4 inst_m3;
                in vec4 inst_color;

                out vec4 v_color;

                void main() {
                    mat4 M = mat4(inst_m0, inst_m1, inst_m2, inst_m3);
                    gl_Position = P * V * M * vec4(in_position, 1.0);
                    v_color = inst_color;
                }
            ''',
            fragment_shader='''
                #version 330
                in vec4 v_color;
                out vec4 f_color;
                void main() {
                    f_color = v_color;
                }
            '''
        )
        return self._shader

    def _build_unit_ring(self, slices, ring_width_frac):
        """Build a unit annular ring (outer_r=1, inner_r=1-width_frac) in the XY plane.
        Double-sided. Stored as indexed triangles. Only rebuilt when slices/width change."""
        inner_r = max(0.0, 1.0 - ring_width_frac)
        outer_r = 1.0

        # Pre-compute all angles with numpy
        angles = np.linspace(0, 2.0 * math.pi, slices + 1, dtype=np.float32)  # last == first
        cos_a = np.cos(angles[:slices])
        sin_a = np.sin(angles[:slices])

        # Inner ring vertices: [x, y, 0]
        inner_verts = np.stack([inner_r * cos_a, inner_r * sin_a, np.zeros(slices, dtype=np.float32)], axis=1)
        # Outer ring vertices: [x, y, 0]
        outer_verts = np.stack([outer_r * cos_a, outer_r * sin_a, np.zeros(slices, dtype=np.float32)], axis=1)

        # Interleave: [inner0, outer0, inner1, outer1, ...]
        verts = np.empty((slices * 2, 3), dtype=np.float32)
        verts[0::2] = inner_verts
        verts[1::2] = outer_verts
        self._ring_vertex_count = slices * 2

        # Indices for front face
        s = np.arange(slices, dtype=np.int32)
        s_next = (s + 1) % slices
        inner_idx = s * 2
        outer_idx = s * 2 + 1
        next_inner = s_next * 2
        next_outer = s_next * 2 + 1

        # Front face (CCW): two triangles per segment
        front = np.column_stack([inner_idx, next_inner, outer_idx,
                                  outer_idx, next_inner, next_outer]).reshape(-1)
        # Back face (reversed winding)
        back_offset = slices * 2
        back = np.column_stack([inner_idx + back_offset, outer_idx + back_offset, next_inner + back_offset,
                                 outer_idx + back_offset, next_outer + back_offset, next_inner + back_offset]).reshape(-1)

        indices = np.concatenate([front, back]).astype(np.int32)

        # Duplicate verts for back face (same positions)
        all_verts = np.vstack([verts, verts])

        self._ring_index_count = len(indices)
        self._built_slices = slices
        self._built_width = ring_width_frac

        return all_verts, indices

    def _ensure_ring(self, inner_ctx, slices, ring_width_frac):
        """Ensure the unit ring VBO/IBO exists and matches current params."""
        if (self._ring_vbo is not None and
                self._built_slices == slices and
                abs(self._built_width - ring_width_frac) < 1e-6):
            return  # already up to date

        # Release old
        if self._ring_vbo is not None:
            self._ring_vbo.release()
        if self._ring_ibo is not None:
            self._ring_ibo.release()
        self._vao = None  # must rebuild VAO

        verts, indices = self._build_unit_ring(slices, ring_width_frac)
        self._ring_vbo = inner_ctx.buffer(verts.tobytes())
        self._ring_ibo = inner_ctx.buffer(indices.tobytes())

    def _ensure_vao(self, inner_ctx, prog, num_instances):
        """Build or rebuild the VAO with instanced attributes."""
        # Per-instance data: mat4 (4×vec4 = 16 floats) + vec4 color (4 floats) = 20 floats
        inst_floats = num_instances * 20
        inst_bytes = inst_floats * 4

        if self._inst_vbo is None or self._inst_buf_capacity < num_instances:
            if self._inst_vbo is not None:
                self._inst_vbo.release()
            # Allocate with some headroom
            capacity = max(num_instances, 16)
            self._inst_vbo = inner_ctx.buffer(reserve=capacity * 20 * 4)
            self._inst_buf_capacity = capacity
            self._vao = None  # must rebuild

        if self._vao is None:
            self._vao = inner_ctx.vertex_array(prog, [
                (self._ring_vbo, '3f', 'in_position'),
                (self._inst_vbo, '4f 4f 4f 4f 4f/i', 'inst_m0', 'inst_m1', 'inst_m2', 'inst_m3', 'inst_color'),
            ], self._ring_ibo)

    def draw(self):
        if self.ctx is None:
            return

        inner_ctx = self.ctx.ctx
        prog = self._get_shader()

        # Read axis-angle data
        aa_data = self.axis_angle_input()
        if aa_data is not None:
            arr = any_to_array(aa_data)
            if arr is not None:
                arr = np.atleast_1d(arr).astype(np.float32)
                if arr.ndim == 1:
                    # a single row [x y z] or [x y z angle] is one disk
                    arr = arr.reshape(1, -1)
                self.axis_angles = arr

        scale = self.scale_input()
        slices = max(6, self.slices_input())
        ring_width_frac = max(0.01, min(self.ring_width_input(), 1.0))

        # Ensure unit ring geometry is on the GPU
        self._ensure_ring(inner_ctx, slices, ring_width_frac)

        up_vector = np.array([0.0, 0.0, 1.0])
        model_base = self.ctx.get_model_matrix()

        # Build per-instance data: [mat4 (16f) | color (4f)] per disk
        # Pre-allocate for max count
        inst_data = np.empty((self.count, 20), dtype=np.float32)
        num_visible = 0

        for i in range(self.count):
            if i >= self.axis_angles.shape[0]:
                break

            axis = self.axis_angles[i]

            if axis.shape[0] == 3:
                angle = np.linalg.norm(axis)
                if angle < 1e-6:
                    continue
                direction = axis / angle
                size = angle * scale
            elif axis.shape[0] == 4:
                direction = axis[:3]
                norm = np.linalg.norm(direction)
                if norm < 1e-6:
                    continue
                direction = direction / norm
                size = axis[3] * scale
            else:
                continue

            if size < 1e-6:
                continue

            # Orientation matrix (aligns Z to direction)
            orient_flat = rotation_matrix_from_vectors(up_vector, direction)
            orient_4x4 = np.array(orient_flat, dtype=np.float32).reshape(4, 4)

            # Scale the ring by 'size' (outer_r = size, ring is unit so multiply by size)
            scale_mat = np.diag([size, size, size, 1.0]).astype(np.float32)

            # Combined: model_base @ orient @ scale
            combined = model_base @ orient_4x4 @ scale_mat

            # Store column-major for GLSL mat4 (transpose of row-major numpy)
            inst_data[num_visible, :16] = combined.T.flatten()
            inst_data[num_visible, 16:20] = self.colors[i]
            num_visible += 1

        if num_visible == 0:
            return

        # Upload instance data
        self._ensure_vao(inner_ctx, prog, num_visible)
        self._inst_vbo.write(inst_data[:num_visible].tobytes())

        # Set uniforms
        if 'V' in prog:
            prog['V'].write(self.ctx.view_matrix.tobytes())
        if 'P' in prog:
            prog['P'].write(self.ctx.projection_matrix.tobytes())

        # Render
        inner_ctx.enable(moderngl.BLEND)
        inner_ctx.disable(moderngl.CULL_FACE)

        self._vao.render(moderngl.TRIANGLES, instances=num_visible)

        inner_ctx.enable(moderngl.CULL_FACE)

    def custom_cleanup(self):
        # Deletion runs from a DPG handler callback with no GL context current;
        # releasing here segfaults. Hand the objects to the context to release
        # at the start of its next render block. (_instance, not get_instance():
        # never create a context during teardown.)
        ctx = MGLContext._instance
        if ctx is not None:
            ctx.defer_release(self._vao, self._ring_vbo, self._ring_ibo,
                              self._inst_vbo, self._shader)
        self._vao = None
        self._ring_vbo = None
        self._ring_ibo = None
        self._inst_vbo = None
        self._shader = None

    def save_custom(self, container):
        for i in range(self.count):
            name = 'color_' + str(i)
            container[name] = list(self.colors[i].tolist())

    def load_custom(self, container):
        for i in range(self.count):
            name = 'color_' + str(i)
            if name in container:
                self.colors[i] = np.array(container[name], dtype=np.float32)
                self.color_inputs[i].set(self.colors[i])
        self.colors_changed()


class MGLEnableNode(MGLNode):
    """Toggle core-profile GL state flags (depth_test, blend, cull_face, etc.) within the MGL scene graph."""

    _flag_map = {
        'DEPTH_TEST': moderngl.DEPTH_TEST,
        'BLEND': moderngl.BLEND,
        'CULL_FACE': moderngl.CULL_FACE,
        'PROGRAM_POINT_SIZE': moderngl.PROGRAM_POINT_SIZE,
        'RASTERIZER_DISCARD': moderngl.RASTERIZER_DISCARD,
    }

    # Map moderngl flag constants to OpenGL enum values for glIsEnabled queries
    _gl_enum_map = {
        moderngl.DEPTH_TEST: 0x0B71,
        moderngl.BLEND: 0x0BE2,
        moderngl.CULL_FACE: 0x0B44,
        moderngl.PROGRAM_POINT_SIZE: 0x8642,
        moderngl.RASTERIZER_DISCARD: 0x8C89,
    }

    @staticmethod
    def factory(name, data, args=None):
        return MGLEnableNode(name, data, args)

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)
        self._was_enabled = True

    def initialize(self, args):
        super().initialize(args)

        default_flag = 'DEPTH_TEST'
        if len(args) > 0 and args[0] in self._flag_map:
            default_flag = args[0]

        self.enabled_input = self.add_input('enabled', widget_type='checkbox', default_value=True)
        self.flag_input = self.add_input('flag', widget_type='combo', default_value=default_flag, widget_width=160, callback=self.flag_changed)
        self.flag_input.widget.combo_items = list(self._flag_map.keys())

        self._current_flag = self._flag_map.get(default_flag, moderngl.DEPTH_TEST)

    def flag_changed(self):
        name = self.flag_input()
        if name in self._flag_map:
            self._current_flag = self._flag_map[name]

    _gl_lib = None

    def remember_state(self):
        if self.ctx is not None:
            gl_enum = self._gl_enum_map.get(self._current_flag)
            self._was_enabled = True  # safe default
            if gl_enum is not None:
                try:
                    if MGLEnableNode._gl_lib is None:
                        import ctypes
                        import ctypes.util
                        MGLEnableNode._gl_lib = ctypes.cdll.LoadLibrary(ctypes.util.find_library('OpenGL') or ctypes.util.find_library('GL'))
                        MGLEnableNode._gl_lib.glIsEnabled.restype = ctypes.c_ubyte
                        MGLEnableNode._gl_lib.glIsEnabled.argtypes = [ctypes.c_uint]
                    self._was_enabled = bool(MGLEnableNode._gl_lib.glIsEnabled(gl_enum))
                except Exception:
                    pass

    def restore_state(self):
        if self.ctx is not None:
            inner = self.ctx.ctx
            if self._was_enabled:
                inner.enable(self._current_flag)
            else:
                inner.disable(self._current_flag)

    def draw(self):
        if self.ctx is not None:
            inner = self.ctx.ctx
            if self.enabled_input():
                inner.enable(self._current_flag)
            else:
                inner.disable(self._current_flag)


from dpg_system.mgl_body_node import MGLBodyNode, BodyProportionsNode
from dpg_system.mgl_smpl_mesh_node import MGLSMPLMeshNode
from dpg_system.mgl_smpl_heatmap_node import MGLSMPLHeatmapNode
from dpg_system.mgl_body_orientation_node import MGLBodyOrientationNode
from dpg_system.mgl_shader_node import MGLShaderNode
from dpg_system.mgl_cluster_nodes import register_mgl_cluster_nodes
