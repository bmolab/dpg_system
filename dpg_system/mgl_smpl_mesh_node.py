import os
import numpy as np
from dpg_system.node import Node
from dpg_system.conversion_utils import *
from dpg_system.moderngl_base import MGLContext
import moderngl
from dpg_system.moderngl_nodes import MGLShapeNode
from dpg_system.limb_scale import LimbScaleSet
from dpg_system.smplh_models import smplh_gender_tag

try:
    import torch
    import smplx
    from dpg_system.smpl_limb_scale import SMPLLimbScaler
    SMPLX_AVAILABLE = True
except ImportError:
    SMPLX_AVAILABLE = False


def register_mgl_smpl_mesh_nodes():
    Node.app.register_node('mgl_smpl_mesh', MGLSMPLMeshNode.factory)


class MGLSMPLMeshNode(MGLShapeNode):
    """
    Renders the SMPL skin mesh as a deformable triangle mesh.
    
    Takes pose (axis-angle) and translation inputs, runs the SMPL forward
    pass to get deformed vertices, computes per-vertex normals, and renders
    using the standard MGL lighting/material pipeline.
    """
    
    @staticmethod
    def factory(name, data, args=None):
        return MGLSMPLMeshNode(name, data, args)
    
    def __init__(self, label, data, args):
        super().__init__(label, data, args)
        self.smpl_model = None
        self.scaler = None                 # SMPLLimbScaler: scaled rest mesh + forward pass
        self.limb_scales = LimbScaleSet()  # survives a model reload
        self.faces_np = None
        self.n_verts = 0
        self.n_faces = 0
        self.prev_vbo_data = None
        self.betas_tensor = None
        self.current_gender = None
        self.last_pose = None
        self.last_trans = None
    
    def initialize(self, args):
        super().initialize(args)
        
        # Pose input: (22*3,) or (24*3,) axis-angle, or (22,3) / (24,3)
        self.pose_input = self.add_input('pose', triggers_execution=True, cross_thread_latest=True)
        self.trans_input = self.add_input('trans', cross_thread_latest=True)

        # Properties
        self.gender_prop = self.add_property('gender', widget_type='combo', default_value='male')
        self.gender_prop.widget.combo_items = ['male', 'female', 'neutral']
        self.opacity_prop = self.add_property('opacity', widget_type='drag_float',
                                              default_value=1.0)
        self.model_path_prop = self.add_property('model_path', widget_type='text_input',
                                                  default_value='assets/')
        self.up_axis_prop = self.add_property('up_axis', widget_type='combo', default_value='Y')
        self.up_axis_prop.widget.combo_items = ['Y', 'Z']
        # Config input: dict with {gender, betas, mocap_framerate} from NPZ
        self.config_input = self.add_input('config', triggers_execution=True, cross_thread_latest=True)
        # Per-segment length/width/depth factors over the shape (see dpg_system.limb_scale)
        self.limb_scale_input = self.add_input('limb_scale', callback=self._on_limb_scale)

        self.end_initialization()

        # Off-thread producers drop into a latest-wins mailbox; drained
        # on the main thread at the dpg frame rate.
        self.enable_mailbox_pump()

    def frame_task(self):
        self._pump_mailboxes()

    def custom_create(self, from_file):
        self.trans_input._data = np.array([0.0, 0.0, 0.0])

    def _load_model(self):
        """Load the SMPL-H model."""
        if not SMPLX_AVAILABLE:
            print("MGLSMPLMeshNode: smplx/torch not available")
            return False
        
        model_path = self.model_path_prop() or 'assets/'
        g_tag = smplh_gender_tag(self.gender_prop(), model_path)
        
        try:
            self.smpl_model = smplx.create(
                model_path=model_path,
                model_type='smplh',
                gender=g_tag,
                num_betas=10,
                ext='pkl'
            )
            self.smpl_model.eval()
            
            # Extract faces (static)
            self.faces_np = np.array(self.smpl_model.faces, dtype=np.int32)
            self.n_faces = len(self.faces_np)
            
            # Get vertex count from T-pose
            with torch.no_grad():
                output = self.smpl_model()
                verts = output.vertices[0].cpu().numpy()
                self.n_verts = len(verts)

            self.scaler = SMPLLimbScaler(self.smpl_model)
            self.scaler.scales = self.limb_scales
            self.scaler.set_betas(self.betas_tensor)
            
            # print(f"MGLSMPLMeshNode: Loaded SMPL-H ({g_tag}), {self.n_verts} verts, {self.n_faces} faces")
            self.current_gender = self.gender_prop()
            return True
            
        except Exception as e:
            print(f"MGLSMPLMeshNode: Failed to load model: {e}")
            return False
    
    def _compute_normals(self, vertices, faces):
        """Compute per-vertex normals from face normals (area-weighted)."""
        normals = np.zeros_like(vertices)
        
        v0 = vertices[faces[:, 0]]
        v1 = vertices[faces[:, 1]]
        v2 = vertices[faces[:, 2]]
        
        # Face normals (not normalized — magnitude = 2× face area)
        face_normals = np.cross(v1 - v0, v2 - v0)
        
        # Accumulate face normals to vertices (area-weighted)
        np.add.at(normals, faces[:, 0], face_normals)
        np.add.at(normals, faces[:, 1], face_normals)
        np.add.at(normals, faces[:, 2], face_normals)
        
        # Normalize
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        lengths = np.maximum(lengths, 1e-8)
        normals /= lengths
        
        return normals
    
    def _run_forward(self, pose_data, trans_data):
        """Run SMPL forward pass and return deformed vertices."""
        if self.smpl_model is None:
            return None
        
        # Parse pose
        pose = any_to_array(pose_data)
        if pose is None:
            return None

        # Detect wxyz quaternion input (assumed scalar-first, matching shadow_to_smplcollar
        # and smpl_torque defaults) and convert to axis-angle. Trigger: 2-D array with
        # last dim == 4, or flat 1-D size in {88, 96, 208} (22/24/52 joints * 4).
        is_quat = False
        if pose.ndim == 2 and pose.shape[-1] == 4:
            is_quat = True
        elif pose.ndim == 1 and pose.size in (88, 96, 208):
            pose = pose.reshape(-1, 4)
            is_quat = True
        if is_quat:
            from scipy.spatial.transform import Rotation as R_quat
            quats_xyzw = np.empty_like(pose, dtype=np.float64)
            quats_xyzw[:, :3] = pose[:, 1:4]
            quats_xyzw[:, 3] = pose[:, 0]
            pose = R_quat.from_quat(quats_xyzw).as_rotvec().astype(np.float32)

        pose = pose.flatten().astype(np.float32)

        # Expect at least 22*3 = 66 values
        if pose.shape[0] < 66:
            return None
        
        # Split into global orient (3,) and body pose
        global_orient = pose[:3].copy()
        
        # SMPL-H body_pose is 21 joints × 3 = 63 (joints 1-21)
        body_pose_vals = pose[3:66]  # joints 1-21
        
        # Translation
        trans = any_to_array(trans_data)
        if trans is not None:
            trans = trans.flatten().astype(np.float32)[:3].copy()
        else:
            trans = np.zeros(3, dtype=np.float32)
        
        # Apply axis permutation matching smpl_processor:
        # Pre-rotate root orientation and permute translation BEFORE FK.
        if self.up_axis_prop() == 'Y':
            from scipy.spatial.transform import Rotation as R
            # perm_basis for 'x, z, -y': new_x=old_x, new_y=old_z, new_z=-old_y
            basis = np.array([
                [1,  0,  0],
                [0,  0,  1],
                [0, -1,  0],
            ], dtype=np.float64)
            
            # Transform translation
            trans = (basis @ trans.astype(np.float64)).astype(np.float32)
            
            # Transform root orientation
            r_perm = R.from_matrix(basis)
            r_root = R.from_rotvec(global_orient.astype(np.float64))
            r_root_new = r_perm * r_root
            global_orient = r_root_new.as_rotvec().astype(np.float32)
        
        # The scaler reproduces the model's forward pass over the limb-scaled
        # rest mesh, and already places the pelvis at trans (smpl_processor's
        # convention) rather than at the regressed template pelvis.
        vertices, _ = self.scaler.forward(global_orient, body_pose_vals, trans)
        return vertices
    
    def _z_to_y_up(self, verts):
        """Convert Z-up coords to Y-up: (x,y,z) -> (x,z,-y)"""
        out = np.empty_like(verts)
        out[:, 0] = verts[:, 0]   # X stays
        out[:, 1] = verts[:, 2]   # Y <- Z
        out[:, 2] = -verts[:, 1]  # Z <- -Y
        return out
    
    def _build_vbo_data(self, vertices, normals):
        """Build interleaved VBO data: pos(3) + normal(3) + uv(2)."""
        n = len(vertices)
        data = np.zeros((n, 8), dtype=np.float32)
        data[:, 0:3] = vertices
        data[:, 3:6] = normals
        # UV stays 0 (no texture mapping for now)
        return data
    
    def create_geometry(self):
        """Override: create initial geometry from T-pose."""
        if self.smpl_model is None:
            if not self._load_model():
                return None, None
        
        # T-pose vertices, with the limb scales applied
        vertices = self.scaler.rest_vertices()
        
        normals = self._compute_normals(vertices, self.faces_np)
        
        # Reorient T-pose if Y-up
        if self.up_axis_prop() == 'Y':
            vertices = self._z_to_y_up(vertices)
            normals = self._z_to_y_up(normals)
        
        vbo_data = self._build_vbo_data(vertices, normals)
        
        vertices_list = vbo_data.flatten().tolist()
        indices_list = self.faces_np.flatten().tolist()
        
        return vertices_list, indices_list
    
    def execute(self):
        """Handle pose/config input updates, then delegate to base for draw dispatch."""
        # Handle config dict (gender, betas, etc.)
        if self.config_input.fresh_input:
            config = self.config_input()
            if isinstance(config, dict):
                self._apply_config(config)
        
        if self.pose_input.fresh_input:
            pose = self.pose_input()
            trans = self.trans_input()
            self.last_pose = pose
            self.last_trans = trans
            
            vertices = self._run_forward(pose, trans)
            if vertices is not None:
                normals = self._compute_normals(vertices, self.faces_np)
                self.prev_vbo_data = self._build_vbo_data(vertices, normals)
        
        # Let base MGLNode.execute() handle 'draw' messages and chain propagation
        super().execute()
    
    def _apply_config(self, config):
        """Apply config dict from NPZ playback (gender, betas, mocap_framerate)."""
        needs_reload = False
        
        # Gender
        gender = config.get('gender', None)
        if gender is not None:
            if isinstance(gender, np.ndarray):
                gender = str(gender)
            gender = gender.lower().strip()
            if gender in ('male', 'female', 'neutral') and gender != self.current_gender:
                self.gender_prop.set(gender)
                needs_reload = True
        
        # Betas
        betas = config.get('betas', None)
        if betas is not None:
            betas = np.array(betas, dtype=np.float32).flatten()
            if len(betas) > 10:
                betas = betas[:10]
            bt = torch.zeros(1, 10, dtype=torch.float32)
            bt[0, :len(betas)] = torch.tensor(betas)
            # the same body again (a take reloaded) needs no rebuild
            if self.betas_tensor is None or not torch.equal(bt, self.betas_tensor):
                self.betas_tensor = bt
                needs_reload = True  # Shape changed, need to rebuild geometry
        
        if needs_reload:
            if self._load_model():
                # Force geometry rebuild on next draw
                self.vao = None
                self.vbo = None
                self._repose_last()

    def _repose_last(self):
        """Refresh the vertex data so a shape change shows at once: re-run the
        forward pass with the last pose, or show the scaled T-pose if none yet."""
        vertices = None
        if self.last_pose is not None:
            vertices = self._run_forward(self.last_pose, self.last_trans)
        if vertices is None and self.scaler is not None:
            vertices = self.scaler.rest_vertices()
            if self.up_axis_prop() == 'Y':
                vertices = self._z_to_y_up(vertices)
        if vertices is not None:
            normals = self._compute_normals(vertices, self.faces_np)
            self.prev_vbo_data = self._build_vbo_data(vertices, normals)
        else:
            self.prev_vbo_data = None

    def receive_limb_scale(self, message):
        if not self.limb_scales.apply_message(message):
            return False
        if self.scaler is not None:
            self.scaler._rest_cache = None
            self._repose_last()
        return True

    def _on_limb_scale(self):
        data = self.limb_scale_input()
        if data is not None:
            self.receive_limb_scale(data)

    def handle_other_messages(self, message):
        if LimbScaleSet.is_limb_scale_message(message):
            self.receive_limb_scale(message)
        else:
            super().handle_other_messages(message)
                # print(f"MGLSMPLMeshNode: Config applied — gender={self.current_gender}, betas={'set' if self.betas_tensor is not None else 'none'}")
    
    def draw(self):
        if self.ctx is None:
            return
        
        inner_ctx = self.ctx.ctx
        
        # Ensure geometry is initialized
        if self.vao is None:
            vertices, indices = self.create_geometry()
            if vertices is None:
                return
            self.render_geometry(vertices, indices)
            # a pose that arrived before the model loaded (first draw) gave no vertices; show it now
            if self.last_pose is not None and self.prev_vbo_data is None:
                self._repose_last()

        # Update VBO with deformed vertices if available
        if self.prev_vbo_data is not None and self.vbo is not None:
            data = self.prev_vbo_data.astype('f4')
            self.vbo.write(data.tobytes())
        
        if self.prog is None:
            return
        
        # Set uniforms
        self.handle_shape_params()
        if 'V' in self.prog:
            self.prog['V'].write(self.ctx.view_matrix.tobytes())
        if 'P' in self.prog:
            self.prog['P'].write(self.ctx.projection_matrix.tobytes())
        if 'color' in self.prog:
            c = self.ctx.current_color
            opacity = self.opacity_prop()
            self.prog['color'].value = (c[0], c[1], c[2], opacity)
        
        # Lights and material
        self.ctx.update_lights(self.prog)
        self.ctx.update_material(self.prog)
        
        # Render mode
        mode = self.mode_input()
        cull = self.cull_input()
        
        if 'point_culling' in self.prog:
            self.prog['point_culling'].value = (mode == 'points' and cull)
        if 'round_points' in self.prog:
            self.prog['round_points'].value = (mode == 'points' and self.round_input())
        
        # Texturing
        tex = self.texture_input()
        if tex is not None and isinstance(tex, moderngl.Texture):
            tex.use(location=0)
            if 'diffuse_map' in self.prog:
                self.prog['diffuse_map'].value = 0
            if 'has_texture' in self.prog:
                self.prog['has_texture'].value = True
        else:
            if 'has_texture' in self.prog:
                self.prog['has_texture'].value = False
        
        if cull:
            inner_ctx.enable(moderngl.CULL_FACE)
        else:
            inner_ctx.disable(moderngl.CULL_FACE)
        
        # Alpha blending for opacity
        opacity = self.opacity_prop()
        if opacity < 1.0:
            inner_ctx.enable(moderngl.BLEND)
            inner_ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        
        if mode == 'wireframe':
            inner_ctx.wireframe = True
            self.vao.render()
            inner_ctx.wireframe = False
        elif mode == 'points':
            if 'point_size' in self.prog:
                self.prog['point_size'].value = self.point_size_input()
            self.vao.render(mode=moderngl.POINTS)
        else:
            self.vao.render()
        
        if opacity < 1.0:
            inner_ctx.disable(moderngl.BLEND)
    
    def handle_shape_params(self):
        """Set model matrix (identity — mesh is already in world space)."""
        if self.ctx is not None and self.prog is not None:
            if 'M' in self.prog:
                model = self.ctx.get_model_matrix()
                self.prog['M'].write(model.astype('f4').T.tobytes())
