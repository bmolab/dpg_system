from dpg_system.body_base import *
import dearpygui.dearpygui as dpg
import math
import numpy as np
import random
import time
import os
import scipy
from scipy import signal
from dpg_system.node import Node, SaveDialog, LoadDialog
from dpg_system.interface_nodes import Vector2DNode
import pickle
from dpg_system.conversion_utils import *
from dpg_system.smpl_processor import SMPLProcessor, SMPLProcessingOptions, RemoteSMPLProcessor
from dpg_system.remote_worker import WorkerDied
import pickle
import chumpy as ch
from chumpy.ch import MatVecMult
import cv2
import scipy.sparse as sp
import torch.utils.data as tudata
from pathlib import Path
import hashlib
from _hashlib import HASH as Hash
import json
import argparse
import functools
import os
from shutil import unpack_archive
import joblib
from tqdm.auto import tqdm
import gzip
import scipy
from scipy.spatial.transform import Rotation
# from body_defs import JointTranslator

def register_smpl_nodes():
    Node.app.register_node("smpl_take", SMPLTakeNode.factory)
    Node.app.register_node("smpl_pose_to_joints", SMPLPoseToJointsNode.factory)
    Node.app.register_node("smpl_body", SMPLBodyNode.factory)
    Node.app.register_node("smpl_pose", SMPLPoseNode.factory)

    Node.app.register_node("smpl_quats_to_joints", SMPLPoseQuatsToJointsNode.factory)

    Node.app.register_node("smpl_to_active", SMPLToActivePoseNode.factory)
    Node.app.register_node("smpl_to_quats", SMPLToQuaternionsNode.factory)
    Node.app.register_node("active_to_smpl", ActiveToSMPLPoseNode.factory)
    Node.app.register_node("smpl_pose_adjust", SMPLPoseAdjustNode.factory)
    Node.app.register_node("smpl_mag_yaw_correct", SMPLMagYawCorrectionNode.factory)
    Node.app.register_node("quats_flip_y_z", QuatFlipYZAxesNode.factory)
    Node.app.register_node("smpl_trans_to_y_up", SMPLTransToYUpNode.factory)
    Node.app.register_node("smpl_torque", SMPLTorqueNode.factory)
    Node.app.register_node("smpl_beta_editor", SMPLBetaEditorNode.factory)
    Node.app.register_node("shadow_to_smpl", ShadowToSMPLNode.factory)
    Node.app.register_node("floor_zero", FloorZeroNode.factory)

    # Imported here rather than at module scope: smpl_ragdoll imports
    # smpl_processor, and a deferred import keeps the node file free of
    # any dependency on this module.
    from dpg_system.smpl_ragdoll import SMPLRagdollNode, RagdollBlendUINode
    Node.app.register_node("smpl_ragdoll", SMPLRagdollNode.factory)
    Node.app.register_node("ragdoll_blend_ui", RagdollBlendUINode.factory)
    from dpg_system.smpl_resist import SMPLResistNode
    Node.app.register_node("smpl_resist", SMPLResistNode.factory)
    from dpg_system.video_to_betas_node import VideoToBetasNode
    Node.app.register_node("video_to_betas", VideoToBetasNode.factory)


class SMPLNode(Node):
    joint_names = [
        'pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee',
        'spine2', 'left_ankle', 'right_ankle', 'spine3', 'left_foot', 'right_foot',
        'neck', 'left_collar', 'right_collar', 'head', 'left_shoulder',
        'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist',
        'left_index1', 'left_index2', 'left_index3', 'left_middle1', 'left_middle2',
        'left_middle3', 'left_pinky1', 'left_pinky2', 'left_pinky3', 'left_ring1',
        'left_ring2', 'left_ring3', 'left_thumb1', 'left_thumb2', 'left_thumb3',
        'right_index1', 'right_index2', 'right_index3', 'right_middle1',
        'right_middle2', 'right_middle3', 'right_pinky1', 'right_pinky2',
        'right_pinky3', 'right_ring1', 'right_ring2', 'right_ring3',
        'right_thumb1', 'right_thumb2', 'right_thumb3'
    ]

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)

    def load_smpl_take_file(self, in_path):
        try:
            data = np.load(in_path)
            # a take without 'trans' still plays: root positions are None
            trans = data['trans'] if 'trans' in data else None
            return data['poses'], trans
        except Exception as e:
            print('could not load SMPL take', in_path, '-', repr(e))
            return None, None

    def extract_joint_data(self, pose_data):
        # joint_data_size = len(self.joint_names) * 3
        joint_data = pose_data[:, :22 * 3]
        return joint_data

    def load_SMPL_R_model_file(self, in_path):
        # Returns (model, type) or (None, None). An .npz model holds the same
        # arrays as the .pkl, so both go through load_model and come back as
        # the same chumpy model.
        suffix = in_path.split('.')[-1]
        try:
            if suffix == 'npz':
                data = load_model(dict(np.load(in_path, allow_pickle=True)))
                return data, 'pkl'
            elif suffix == 'pkl':
                data = load_model(in_path)
                # data = pickle.load(open(in_path, 'rb'), encoding='latin1')
                return data, 'pkl'
            print('smpl_body: not an SMPL model file (.pkl or .npz):', in_path)
        except Exception as e:
            print('smpl_body: could not load SMPL model', in_path, '-', repr(e))
        return None, None


class SMPLPoseNode(Vector2DNode):
    @staticmethod
    def factory(name, data, args=None):
        node = SMPLPoseNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        Vector2DNode.__init__(self, label, data, ['22', '4'])

    def custom_create(self, from_file):
        Vector2DNode.custom_create(self, from_file)
        self.zero_input.set_label('reset')
        for i in range(1, 23):
            input = self.inputs[i]

            dpg.configure_item(input.widget.uuids[3], label=SMPLNode.joint_names[i - 1])
            for id in input.widget.uuids:
                dpg.configure_item(id, width=45)
            input.set([1.0, 0.0, 0.0, 0.0])
            self.output_vector[i - 1, 0] = 1.0

    def zero(self):
        # reset every joint to the identity quaternion: column 0 (w) = 1, rest 0.
        # A single-column shape is 1-D, so the whole vector is that w column.
        dims = self.current_dims
        shape = (dims[0],) if dims[1] == 1 else tuple(dims)
        identity = np.zeros(shape)
        if len(shape) == 1:
            identity[:] = 1.0
        else:
            identity[:, 0] = 1.0
        vf = self.vector_format_input()
        if vf == 'torch':
            self.output_vector = torch.from_numpy(identity).float()
        elif vf == 'list':
            self.output_vector = identity.tolist()
        else:
            self.output_vector = identity
        self.execute()



# class JointTranslator():
#     smpl_joints = {
#         'pelvis': 0, 'left_hip': 1, 'right_hip': 2, 'spine1': 3,
#         'left_knee': 4, 'right_knee': 5, 'spine2': 6, 'left_ankle': 7,
#         'right_ankle': 8, 'spine3': 9, 'left_foot': 10, 'right_foot': 11,
#         'neck': 12, 'left_collar': 13, 'right_collar': 14, 'head': 15,
#         'left_shoulder': 16, 'right_shoulder': 17, 'left_elbow': 18, 'right_elbow': 19,
#         'left_wrist': 20, 'right_wrist': 21
#     }
#
#     active_joints = {
#         'base_of_skull': 0, 'upper_vertebrae': 1, 'mid_vertebrae': 2, 'lower_vertebrae': 3,
#         'spine_pelvis': 4, 'pelvis_anchor': 5, 'left_hip': 6, 'left_knee': 7,
#         'left_ankle': 8, 'right_hip': 9, 'right_knee': 10, 'right_ankle': 11,
#         'left_shoulder_blade': 12, 'left_shoulder': 13, 'left_elbow': 14, 'left_wrist': 15,
#         'right_shoulder_blade': 16, 'right_shoulder': 17, 'right_elbow': 18, 'right_wrist': 19
#     }
#
#     smpl_to_active_joint_map = {
#         'head': 'base_of_skull',
#         'neck': 'upper_vertebrae',
#         'spine3': 'mid_vertebrae',
#         'spine2': 'lower_vertebrae',
#         'spine1': 'spine_pelvis',
#         'pelvis': 'pelvis_anchor',
#         'left_hip': 'left_hip',
#         'left_knee': 'left_knee',
#         'left_ankle': 'left_ankle',
#         'right_hip': 'right_hip',
#         'right_knee': 'right_knee',
#         'right_ankle': 'right_ankle',
#         'left_collar': 'left_shoulder_blade',
#         'left_shoulder': 'left_shoulder',
#         'left_elbow': 'left_elbow',
#         'left_wrist': 'left_wrist',
#         'right_collar': 'right_shoulder_blade',
#         'right_shoulder': 'right_shoulder',
#         'right_elbow': 'right_elbow',
#         'right_wrist': 'right_wrist'
#     }
#
#     smpl_from_active_joint_map = {
#         'head': 'base_of_skull',
#         'neck': 'upper_vertebrae',
#         'spine3': 'mid_vertebrae',
#         'spine2': 'lower_vertebrae',
#         'spine1': 'spine_pelvis',
#         'pelvis': 'pelvis_anchor',
#         'left_hip': 'left_hip',
#         'left_knee': 'left_knee',
#         'left_ankle': 'left_ankle',
#         'left_foot': 'empty',
#         'right_hip': 'right_hip',
#         'right_knee': 'right_knee',
#         'right_ankle': 'right_ankle',
#         'right_foot': 'empty',
#         'left_collar': 'left_shoulder_blade',
#         'left_shoulder': 'left_shoulder',
#         'left_elbow': 'left_elbow',
#         'left_wrist': 'left_wrist',
#         'right_collar': 'right_shoulder_blade',
#         'right_shoulder': 'right_shoulder',
#         'right_elbow': 'right_elbow',
#         'right_wrist': 'right_wrist'
#     }
#
#
#
#
#
#     @staticmethod
#     def translate_from_smpl_to_active(smpl_pose): #  expects n x 3 in, outputs 20 x 3
#         output_size = len(JointTranslator.smpl_to_active_joint_map)
#         active_pose = np.zeros((output_size, smpl_pose.shape[-1]), dtype=np.float32)
#
#         for smpl_joint in JointTranslator.smpl_to_active_joint_map:
#             smpl_index = JointTranslator.smpl_joints[smpl_joint]
#             active_joint = JointTranslator.smpl_to_active_joint_map[smpl_joint]
#             active_index = JointTranslator.active_joints[active_joint]
#             active_pose[active_index] = smpl_pose[smpl_index]
#         return active_pose
#
#     @staticmethod
#     def translate_from_active_to_smpl(active_pose): #  expects 20 x 3 in, outputs 20 x 3
#         output_size = len(JointTranslator.smpl_from_active_joint_map)
#         smpl_pose = np.zeros((output_size, active_pose.shape[-1]), dtype=np.float32)
#
#         if active_pose.shape[1] == 3:
#             empty = [0.0, 0.0, 0.0]
#         elif active_pose.shape[1] == 4:
#             empty = [1.0, 0.0, 0.0, 0.0]
#         elif active_pose.shape[1] == 2:
#             empty = [0.0, 0.0]
#         elif active_pose.shape[1] == 2:
#             empty = [0.0]
#
#         for smpl_joint in JointTranslator.smpl_from_active_joint_map:
#             smpl_index = JointTranslator.smpl_joints[smpl_joint]
#             active_joint = JointTranslator.smpl_from_active_joint_map[smpl_joint]
#             if active_joint in JointTranslator.active_joints:
#                 active_index = JointTranslator.active_joints[active_joint]
#                 smpl_pose[smpl_index] = active_pose[active_index]
#             else:
#                 smpl_pose[smpl_index] = empty
#         return smpl_pose
#
#     def __init__(self, label, data, args):
#         pass

def quaternion_multiply_scalar_first(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """
    Multiplies two quaternions in [w, x, y, z] format.
    This function is vectorized and can handle arrays of quaternions.

    Args:
        q1 (np.ndarray): The first quaternion or batch of quaternions.
                         Shape can be (4,) for a single quaternion or
                         (N, 4) for a batch of N quaternions.
        q2 (np.ndarray): The second quaternion or batch of quaternions.
                         Must be compatible for broadcasting with q1.

    Returns:
        np.ndarray: The resulting quaternion product, with the same shape as the inputs.
    """
    # Extract components using vectorized slicing for efficiency
    # The ellipsis (...) allows this to work for both single (4,) and batch (N, 4) arrays
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]

    # Apply the standard quaternion multiplication formula
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    # Stack the results back into a new array along the last axis
    return np.stack((w, x, y, z), axis=-1)


class SMPLToActivePoseNode(JointTranslator, Node):
    @staticmethod
    def factory(name, data, args=None):
        node = SMPLToActivePoseNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        JointTranslator.__init__(self, label, data, args)
        Node.__init__(self, label, data, args)

        self.input = self.add_input('smpl pose', triggers_execution=True)
        self.output_format_in = self.add_input('output_format', widget_type='combo', default_value='quaternions')
        self.output_format_in.widget.combo_items = ['quaternions', 'rotation_vectors', 'generic']
        self.y_is_up = self.add_property('y is up', widget_type='checkbox')
        self.output = self.add_output('active pose')
        self.y_up = np.array([0.7071067811865475, -0.7071067811865475, 0.0, 0.0])

    # def quaternion_multiply_scalar_first(self, q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    #     """
    #     Multiplies two quaternions in [w, x, y, z] format.
    #     This function is vectorized and can handle arrays of quaternions.
    #
    #     Args:
    #         q1 (np.ndarray): The first quaternion or batch of quaternions.
    #                          Shape can be (4,) for a single quaternion or
    #                          (N, 4) for a batch of N quaternions.
    #         q2 (np.ndarray): The second quaternion or batch of quaternions.
    #                          Must be compatible for broadcasting with q1.
    #
    #     Returns:
    #         np.ndarray: The resulting quaternion product, with the same shape as the inputs.
    #     """
    #     # Extract components using vectorized slicing for efficiency
    #     # The ellipsis (...) allows this to work for both single (4,) and batch (N, 4) arrays
    #     w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    #     w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    #
    #     # Apply the standard quaternion multiplication formula
    #     w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    #     x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    #     y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    #     z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    #
    #     # Stack the results back into a new array along the last axis
    #     return np.stack((w, x, y, z), axis=-1)

    def swap_yz_axis_angle(self, axis_angle: np.ndarray) -> np.ndarray:
        """
        Swaps the Y and Z axes of a rotation defined in axis-angle format.

        The axis-angle vector itself is transformed as a vector in the original
        coordinate space.

        Args:
            axis_angle (np.ndarray): A 3-element NumPy array representing the
                                     rotation (axis * angle).

        Returns:
            np.ndarray: The transformed 3-element axis-angle vector.
        """
        if not isinstance(axis_angle, np.ndarray):
            axis_angle = np.array(axis_angle)

        if axis_angle.shape != (3,):
            raise ValueError("Input must be a 3-element axis-angle vector.")

        x, y, z = axis_angle[0], axis_angle[1], axis_angle[2]

        return np.array([x, z, -y])

    def execute(self):
        smpl_pose = self.input()
        smpl_pose = any_to_array(smpl_pose).copy()
        if len(smpl_pose.shape) == 1:
            if smpl_pose.shape[0] <= 30:
                smpl_pose = np.expand_dims(smpl_pose, axis=1)
            else:
                smpl_pose = np.reshape(smpl_pose, (-1, 3))
        joint_count = smpl_pose.shape[0]
        if self.output_format_in() == 'quaternions':
            active_pose = np.zeros((joint_count, 4))
            active_pose[:, 0] = 1.0
        elif self.output_format_in() == 'rotation_vectors':
            active_pose = np.zeros((joint_count, 3))
        else:
            if len(smpl_pose.shape) == 1:
                smpl_pose = np.expand_dims(smpl_pose, axis=1)
            active_pose = np.zeros((joint_count, smpl_pose.shape[-1]))

        # NOTE: smpl seems to assume z is up vector which messes up axes of root rotation
        # we should force root rotation to rotate -90 around x axis

        if len(smpl_pose.shape) > 1:
            if smpl_pose.shape[1] == 3:
                # Map to body t_ indices (31 entries) with proper padding
                active_pose = JointTranslator.translate_from_smpl_to_body_joints(smpl_pose)
                if self.output_format_in() == 'quaternions':
                    rot = scipy.spatial.transform.Rotation.from_rotvec(active_pose)
                    active_pose = rot.as_quat(scalar_first=True)
                    if self.y_is_up():
                        active_pose[5] = quaternion_multiply_scalar_first(self.y_up, active_pose[5])
                else:
                    if self.y_is_up():
                        rot = scipy.spatial.transform.Rotation.from_rotvec(active_pose[5])
                        root_rot = rot.as_quat(scalar_first=True)
                        root_rot = quaternion_multiply_scalar_first(self.y_up, root_rot)
                        rot = scipy.spatial.transform.Rotation.from_quat(root_rot, scalar_first=True)
                        active_pose[5] = rot.as_rotvec()

            elif smpl_pose.shape[1] == 4:
                active_pose = JointTranslator.translate_from_smpl_to_body_joints(smpl_pose)
                if self.output_format_in() == 'rotation_vectors':
                    rot = scipy.spatial.transform.Rotation.from_quat(active_pose, scalar_first=True)
                    active_pose = rot.as_rotvec()
                elif self.y_is_up():
                    active_pose[5] = quaternion_multiply_scalar_first(self.y_up, active_pose[5])
            else:
                active_pose = JointTranslator.translate_from_smpl_to_body_joints(smpl_pose)

        self.output.send(active_pose)


class SMPLToQuaternionsNode(JointTranslator, Node):
    @staticmethod
    def factory(name, data, args=None):
        node = SMPLToQuaternionsNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        JointTranslator.__init__(self, label, data, args)
        Node.__init__(self, label, data, args)

        self.input = self.add_input('smpl pose', triggers_execution=True)
        self.y_is_up = self.add_property('y is up', widget_type='checkbox')
        self.y_up = np.array([0.7071067811865475, -0.7071067811865475, 0.0, 0.0])
        self.output = self.add_output('smpl pose as quaternions')

    def execute(self):
        smpl_pose = self.input()
        smpl_pose = any_to_array(smpl_pose)
        if len(smpl_pose.shape) == 1:
            smpl_pose = np.reshape(smpl_pose, (-1, 3))

        if len(smpl_pose.shape) > 1:
            if smpl_pose.shape[1] == 3:
                active_smpl_pose = smpl_pose[:22]
                # active_pose = JointTranslator.translate_from_smpl_to_bmolab_active(smpl_pose)
                rot = scipy.spatial.transform.Rotation.from_rotvec(active_smpl_pose)
                active_smpl_pose = rot.as_quat(scalar_first=True)
                if self.y_is_up():
                    active_smpl_pose[0] = quaternion_multiply_scalar_first(self.y_up, active_smpl_pose[0])

                self.output.send(active_smpl_pose)


def rotate_vector_rodrigues(v, k, theta):
    """
    Rotates a 3D vector 'v' around an axis 'k' by an angle 'theta' using Rodrigues' rotation formula.

    Args:
        v (np.array): The 3D vector to be rotated.
        k (np.array): The 3D axis of rotation (will be normalized).
        theta (float): The angle of rotation in radians.

    Returns:
        np.array: The rotated 3D vector.
    """
    v = np.asarray(v)
    k = np.asarray(k) / np.linalg.norm(k)  # Normalize the axis vector to a unit vector

    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)

    # Rodrigues' formula components
    term1 = v * cos_theta
    term2 = np.cross(k, v) * sin_theta
    term3 = k * np.dot(k, v) * (1 - cos_theta)

    return term1 + term2 + term3


# NOTE: Orientation of SMPL and Shadow are different
# trans also needs to reflect this different orientation

class ActiveToSMPLPoseNode(JointTranslator, Node):
    @staticmethod
    def factory(name, data, args=None):
        node = ActiveToSMPLPoseNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        JointTranslator.__init__(self, label, data, args)
        Node.__init__(self, label, data, args)

        self.input = self.add_input('smpl pose', triggers_execution=True)
        self.output_format_in = self.add_input('output_format', widget_type='combo', default_value='rotation_vectors')
        self.output_format_in.widget.combo_items = ['quaternions', 'rotation_vectors', 'generic']
        # Active poses are Y-up; 'Z' rotates the root +90 about X for SMPL's native Z-up frame
        self.up_axis = self.add_property('up axis', widget_type='combo', default_value='Y')
        self.up_axis.widget.combo_items = ['Y', 'Z']
        self.output = self.add_output('active pose')

    def execute(self):
        active_pose = self.input()
        active_pose = any_to_array(active_pose)
        if self.output_format_in() == 'quaternions':
            smpl_pose = np.zeros((20, 4))
            smpl_pose[:, 0] = 1.0
        elif self.output_format_in() == 'rotation_vectors':
            smpl_pose = np.zeros((20, 3))
        else:
            if len(active_pose.shape) == 1:
                active_pose = np.expand_dims(active_pose, axis=1)
            smpl_pose = np.zeros((20, active_pose.shape[-1]))

        if len(active_pose.shape) > 1:
            if active_pose.shape[1] == 3:
                smpl_pose = JointTranslator.translate_from_bmolab_active_to_smpl(active_pose)
                if self.output_format_in() == 'quaternions':
                    rot = scipy.spatial.transform.Rotation.from_rotvec(smpl_pose)
                    smpl_pose = rot.as_quat(scalar_first=True)
            elif active_pose.shape[1] == 4:
                smpl_pose = JointTranslator.translate_from_bmolab_active_to_smpl(active_pose)
                if self.output_format_in() != 'quaternions':
                    rot = scipy.spatial.transform.Rotation.from_quat(smpl_pose, scalar_first=True)
                    smpl_pose = rot.as_rotvec()
            else:
                smpl_pose = JointTranslator.translate_from_bmolab_active_to_smpl(active_pose)

            if self.up_axis() == 'Z' and smpl_pose.shape[1] in (3, 4):
                R_yup_to_zup = scipy.spatial.transform.Rotation.from_euler('X', 90, degrees=True)
                if smpl_pose.shape[1] == 4:
                    root_rot = scipy.spatial.transform.Rotation.from_quat(smpl_pose[0], scalar_first=True)
                    smpl_pose[0] = (R_yup_to_zup * root_rot).as_quat(scalar_first=True)
                else:
                    root_rot = scipy.spatial.transform.Rotation.from_rotvec(smpl_pose[0])
                    smpl_pose[0] = (R_yup_to_zup * root_rot).as_rotvec()
        self.output.send(smpl_pose)


class SMPLPoseAdjustNode(SMPLNode):
    """Applies per-joint axis-angle adjustments to a 22-joint SMPL pose.

    Pelvis (root, index 0) adjustments are post-multiplied so the correction is
    in the body-local frame. All other joints are pre-multiplied so the
    correction is in the parent's frame (matches PoseAdjustmentNode semantics).

    The 'child frame' checkbox switches all non-root joints to post-multiply
    instead, applying the correction in the joint's own (child bone) local frame
    -- useful for fixing a sensor mounted on the child side of the joint.
    """

    JOINT_COUNT = 22

    @staticmethod
    def factory(name, data, args=None):
        return SMPLPoseAdjustNode(name, data, args)

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)

        self.pose_input = self.add_input('pose in', triggers_execution=True)
        self.child_frame_input = self.add_input('child frame', widget_type='checkbox', default_value=False)
        self.reset_input = self.add_input('reset', widget_type='button', callback=self.reset_adjustments)

        self.adj_inputs = []
        for joint_name in self.joint_names[:self.JOINT_COUNT]:
            adj = self.add_input(joint_name, widget_type='drag_float_n',
                                 default_value=[0.0, 0.0, 0.0], columns=3,
                                 widget_width=45)
            self.adj_inputs.append(adj)

        self.pose_output = self.add_output('pose out')

    def reset_adjustments(self):
        identity = [0.0, 0.0, 0.0]
        for adj in self.adj_inputs:
            adj.set(identity)

    def get_preset_state(self):
        values = []
        for adj in self.adj_inputs:
            val = adj()
            if val is None:
                values.append([0.0, 0.0, 0.0])
            else:
                values.append(list(any_to_array(val).flatten()))
        return {'values': values}

    def set_preset_state(self, preset):
        if 'values' in preset:
            for i, val in enumerate(preset['values']):
                if i < len(self.adj_inputs):
                    self.adj_inputs[i].set(val)

    def execute(self):
        raw = self.pose_input()
        if raw is None:
            return
        pose = any_to_array(raw)
        if pose.ndim == 1:
            pose = pose.reshape(-1, 3)
        if pose.ndim != 2 or pose.shape[1] != 3 or pose.shape[0] < self.JOINT_COUNT:
            return

        adj_quats = [None] * self.JOINT_COUNT
        for i, adj in enumerate(self.adj_inputs):
            adj_val = adj()
            if adj_val is None:
                continue
            aa = any_to_array(adj_val).flatten().astype(np.float64)
            if aa.size != 3:
                continue
            mag = float(np.linalg.norm(aa))
            if mag < 1e-6:
                continue
            half = mag * 0.5
            s = np.sin(half) / mag
            adj_quats[i] = np.array([np.cos(half), aa[0] * s, aa[1] * s, aa[2] * s])

        result = pose.astype(np.float64).copy()
        adj_indices = [i for i, q in enumerate(adj_quats) if q is not None]
        if not adj_indices:
            self.pose_output.send(result.astype(np.float32))
            return

        # Round-trip only the joints we modify, so unadjusted joints keep their
        # exact input rotvec (scipy's canonical |r|<=pi would otherwise flip
        # branches once per full rotation).
        child_frame = bool(self.child_frame_input())
        in_rvecs = result[adj_indices]
        pose_quats = Rotation.from_rotvec(in_rvecs).as_quat(scalar_first=True)
        for k, i in enumerate(adj_indices):
            adj_q = adj_quats[i]
            if i == 0 or child_frame:
                # Post-multiply: adjustment is in the joint's own (child bone)
                # local frame. For the pelvis (root) this is the body-local frame;
                # for other joints it corrects a child-side sensor offset.
                pose_quats[k] = quaternion_multiply_scalar_first(pose_quats[k], adj_q)
            else:
                # Pre-multiply: adjustment is in the parent bone's frame.
                pose_quats[k] = quaternion_multiply_scalar_first(adj_q, pose_quats[k])
        out_rvecs = Rotation.from_quat(pose_quats, scalar_first=True).as_rotvec()

        # Unwrap each output rotvec to the equivalent representation closest to
        # the input. Equivalent rotvecs differ by k * 2*pi * unit_axis.
        two_pi = 2.0 * np.pi
        for k, i in enumerate(adj_indices):
            out = out_rvecs[k]
            norm = float(np.linalg.norm(out))
            if norm > 1e-9:
                unit = out / norm
                offset = round(float((in_rvecs[k] - out).dot(unit) / two_pi))
                if offset != 0:
                    out = out + offset * two_pi * unit
            result[i] = out

        self.pose_output.send(result.astype(np.float32))


class SMPLMagYawCorrectionNode(SMPLNode):
    """Corrects yaw errors in IMU-derived SMPL pose data (22-joint body).

    SMPL adaptation of MagYawCorrectionNode. Two independent corrections per
    joint, both rotations around the chosen world up-axis:
      - Global yaw (pre-multiply in world frame): ongoing magnetometer drift
      - Local yaw  (post-multiply in joint body frame): residual calibration offset

    'sync' keeps local = global (correct when hard-iron bias produces the same
    yaw error at all orientations). 'symmetric' mirrors left<->right joints.

    Note: after Shadow->SMPL conversion the "local" correction no longer
    literally corresponds to a per-sensor T-pose offset; it remains a useful
    body-frame yaw DOF but should not be interpreted as fixing sensor calibration.
    """

    JOINT_COUNT = 22

    # SMPL parent indices for the first 22 joints (-1 = root). Index order is
    # already topological in SMPL since every joint's parent index < its own.
    PARENT_INDEX = [
        -1,  # 0  pelvis
        0,   # 1  left_hip
        0,   # 2  right_hip
        0,   # 3  spine1
        1,   # 4  left_knee
        2,   # 5  right_knee
        3,   # 6  spine2
        4,   # 7  left_ankle
        5,   # 8  right_ankle
        6,   # 9  spine3
        7,   # 10 left_foot
        8,   # 11 right_foot
        9,   # 12 neck
        9,   # 13 left_collar
        9,   # 14 right_collar
        12,  # 15 head
        13,  # 16 left_shoulder
        14,  # 17 right_shoulder
        16,  # 18 left_elbow
        17,  # 19 right_elbow
        18,  # 20 left_wrist
        19,  # 21 right_wrist
    ]
    TOPO_ORDER = list(range(JOINT_COUNT))

    SYMMETRIC_PAIRS = [
        (1, 2),    # hip
        (4, 5),    # knee
        (7, 8),    # ankle
        (10, 11),  # foot
        (13, 14),  # collar
        (16, 17),  # shoulder
        (18, 19),  # elbow
        (20, 21),  # wrist
    ]

    @staticmethod
    def factory(name, data, args=None):
        return SMPLMagYawCorrectionNode(name, data, args)

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)

        self.pose_input = self.add_input('pose in', triggers_execution=True)
        self.up_axis = self.add_property('up axis', widget_type='combo', default_value='Y')
        self.up_axis.widget.combo_items = ['Y', 'Z']
        self.symmetric_input = self.add_input('symmetric', widget_type='checkbox', default_value=True)
        self.sync_input = self.add_input('sync local/global', widget_type='checkbox', default_value=True)
        self.reset_input = self.add_input('reset', widget_type='button', callback=self.reset_all)

        self._in_propagation = False

        names = self.joint_names[:self.JOINT_COUNT]
        self.global_inputs = []
        for joint_name in names:
            inp = self.add_input(joint_name, widget_type='drag_float',
                                 default_value=0.0, callback=self.on_global_changed)
            self.global_inputs.append(inp)

        self.local_inputs = []
        for joint_name in names:
            inp = self.add_input(joint_name + '_cal', widget_type='drag_float',
                                 default_value=0.0, callback=self.on_local_changed)
            self.local_inputs.append(inp)

        self.pose_output = self.add_output('pose out')

        self._world_quats = np.zeros((self.JOINT_COUNT, 4), dtype=np.float64)
        self._world_quats[:, 0] = 1.0

    def custom_create(self, from_file):
        for inp in self.global_inputs:
            inp.widget.set_speed(1.0)
            dpg.set_item_width(inp.widget.uuid, 45)
        for inp in self.local_inputs:
            inp.widget.set_speed(1.0)
            dpg.set_item_width(inp.widget.uuid, 45)

    def reset_all(self):
        self._in_propagation = True
        for inp in self.global_inputs:
            inp.set(0.0)
        for inp in self.local_inputs:
            inp.set(0.0)
        self._in_propagation = False

    def _find_input_index(self, input_list):
        for i, inp in enumerate(input_list):
            if inp is self.active_input:
                return i
        return None

    def _propagate_symmetric(self, input_list, changed_idx, value):
        for left_idx, right_idx in self.SYMMETRIC_PAIRS:
            if changed_idx == left_idx:
                input_list[right_idx].set(value)
                return
            elif changed_idx == right_idx:
                input_list[left_idx].set(value)
                return

    def on_global_changed(self):
        if self._in_propagation:
            return
        idx = self._find_input_index(self.global_inputs)
        if idx is None:
            return
        self._in_propagation = True
        value = self.global_inputs[idx]()
        if self.sync_input():
            self.local_inputs[idx].set(value)
        if self.symmetric_input():
            self._propagate_symmetric(self.global_inputs, idx, value)
            if self.sync_input():
                self._propagate_symmetric(self.local_inputs, idx, value)
        self._in_propagation = False

    def on_local_changed(self):
        if self._in_propagation:
            return
        idx = self._find_input_index(self.local_inputs)
        if idx is None:
            return
        self._in_propagation = True
        value = self.local_inputs[idx]()
        if self.sync_input():
            self.global_inputs[idx].set(value)
        if self.symmetric_input():
            self._propagate_symmetric(self.local_inputs, idx, value)
            if self.sync_input():
                self._propagate_symmetric(self.global_inputs, idx, value)
        self._in_propagation = False

    def get_preset_state(self):
        return {
            'global_yaw': [g() for g in self.global_inputs],
            'local_cal': [l() for l in self.local_inputs],
            'up_axis': self.up_axis(),
        }

    def set_preset_state(self, preset):
        self._in_propagation = True
        if 'global_yaw' in preset:
            for i, val in enumerate(preset['global_yaw']):
                if i < len(self.global_inputs):
                    self.global_inputs[i].set(float(val))
        if 'local_cal' in preset:
            for i, val in enumerate(preset['local_cal']):
                if i < len(self.local_inputs):
                    self.local_inputs[i].set(float(val))
        if 'up_axis' in preset:
            self.up_axis.set(preset['up_axis'])
        self._in_propagation = False

    def _yaw_quat(self, angle_deg):
        half = np.radians(angle_deg) * 0.5
        s = np.sin(half)
        c = np.cos(half)
        if self.up_axis() == 'Z':
            return np.array([c, 0.0, 0.0, s], dtype=np.float64)
        return np.array([c, 0.0, s, 0.0], dtype=np.float64)

    @staticmethod
    def _qinv(q):
        return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)

    def execute(self):
        raw = self.pose_input()
        if raw is None:
            return
        pose = any_to_array(raw)
        if pose.ndim == 1:
            pose = pose.reshape(-1, 3)
        if pose.ndim != 2 or pose.shape[1] != 3 or pose.shape[0] < self.JOINT_COUNT:
            return

        global_angles = [self.global_inputs[i]() for i in range(self.JOINT_COUNT)]
        local_angles = [self.local_inputs[i]() for i in range(self.JOINT_COUNT)]
        any_correction = (any(abs(a) > 0.001 for a in global_angles) or
                          any(abs(a) > 0.001 for a in local_angles))

        result = pose.astype(np.float64).copy()
        if not any_correction:
            self.pose_output.send(result.astype(np.float32))
            return

        in_rvecs = result[:self.JOINT_COUNT]
        local = Rotation.from_rotvec(in_rvecs).as_quat(scalar_first=True)
        world = self._world_quats

        # FK: local -> world
        for i in self.TOPO_ORDER:
            p = self.PARENT_INDEX[i]
            if p == -1:
                world[i] = local[i]
            else:
                world[i] = quaternion_multiply_scalar_first(world[p], local[i])

        # Apply per-joint corrections in world frame
        # Q_corrected = Q_global(-alpha) * Q_world * Q_local(beta)
        for i in range(self.JOINT_COUNT):
            g = global_angles[i]
            l = local_angles[i]
            q = world[i]
            if abs(g) > 0.001:
                q = quaternion_multiply_scalar_first(self._yaw_quat(-g), q)
            if abs(l) > 0.001:
                q = quaternion_multiply_scalar_first(q, self._yaw_quat(l))
            world[i] = q

        # IK: world -> corrected local (uses corrected parent worlds)
        corrected = np.zeros((self.JOINT_COUNT, 4), dtype=np.float64)
        for i in self.TOPO_ORDER:
            p = self.PARENT_INDEX[i]
            if p == -1:
                corrected[i] = world[i]
            else:
                corrected[i] = quaternion_multiply_scalar_first(self._qinv(world[p]), world[i])

        out_rvecs = Rotation.from_quat(corrected, scalar_first=True).as_rotvec()

        # Unwrap each output rotvec to the branch closest to its input rotvec,
        # so full-rotation joints (notably pelvis) stay continuous.
        two_pi = 2.0 * np.pi
        for i in range(self.JOINT_COUNT):
            out = out_rvecs[i]
            norm = float(np.linalg.norm(out))
            if norm > 1e-9:
                unit = out / norm
                offset = round(float((in_rvecs[i] - out).dot(unit) / two_pi))
                if offset != 0:
                    out = out + offset * two_pi * unit
            result[i] = out

        self.pose_output.send(result.astype(np.float32))


class SMPLBodyNode(SMPLNode):
    limb_dict = {
        'pelvis_left_hip': 'left_hip',
        'pelvis_right_hip': 'right_hip',
        'pelvis_spine1': 'lower_back',
        'left_hip_left_knee': 'left_thigh',
        'right_hip_right_knee': 'right_thigh',
        'spine1_spine2': 'mid_back',
        'left_knee_left_ankle': 'left_lower_leg',
        'right_knee_right_ankle': 'right_lower_leg',
        'spine2_spine3': 'upper_back',
        'left_ankle_left_foot': 'left_foot',
        'right_ankle_right_foot': 'right_foot',
        'spine3_neck': 'lower_neck',
        'spine3_left_collar': 'left_shoulder_blade',
        'spine3_right_collar': 'right_shoulder_blade',
        'neck_head': 'upper_neck',
        'left_collar_left_shoulder': 'left_shoulder',
        'right_collar_right_shoulder': 'right_shoulder',
        'left_shoulder_left_elbow': 'left_upper_arm',
        'right_shoulder_right_elbow': 'right_upper_arm',
        'left_elbow_left_wrist': 'left_forearm',
        'right_elbow_right_wrist': 'right_forearm',
        'left_wrist_left_index1': 'left_hand',
        'right_wrist_left_index2': 'right_hand',   # SMPL: joint 23 is the right hand
        'right_wrist_right_index1': 'right_hand'   # SMPL-H: wrist to first knuckle
    }
    @staticmethod
    def factory(name, data, args=None):
        node = SMPLBodyNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)
        self.smpl_model = None
        self.file_name = ''
        self.model_type = 'pkl'
        self.limbs = {}
        self.joint_positions = None
        self.betas = self.add_input('betas', callback=self.receive_betas)
        self.betas.set([0.0] * 16)
        self.kinematic_tree = None
        self.load_button = self.add_property('load', widget_type='button', callback=self.load_body)
        self.file_name = self.add_label('')
        self.skeleton_data_out = self.add_output('skeleton_data')
        load_path = ''
        self.load_path = self.add_option('path', widget_type='text_input', default_value=load_path, callback=self.smpl_path_changed)

    def load_smpl_model(self, in_path):
        if os.path.isfile(in_path):
            self.smpl_model, self.model_type = self.load_SMPL_R_model_file(in_path)
            if self.smpl_model is not None:
                self.file_name.set(in_path.split('/')[-1])
                self.load_path.set(in_path)
                self.process_smpl_model()
                # on patch load the cords are not connected yet:
                # post_load_callback sends instead
                if not self.in_loading_process:
                    self.execute()
        elif in_path != '':
            print('smpl_body: no such file', in_path)

    def post_load_callback(self):
        if self.smpl_model is not None:
            self.execute()

    def process_smpl_model(self):
        self.betas.set(self.chumpy_to_numpy(self.smpl_model.betas))
        self.kinematic_tree = self.smpl_model.kintree_table
        self.joint_positions = self.chumpy_to_numpy(self.smpl_model.J)
        self.limbs = {}
        self.update_betas()

    def shaped_joints(self, betas):
        # Rest joint positions for these betas: J = J_regressor (v_template +
        # shapedirs . betas). Assigning smpl_model.betas only rebinds an
        # attribute -- the model's own J does not follow it -- so recompute.
        model = self.smpl_model
        shapedirs = getattr(model, 'shapedirs', None)
        if shapedirs is None:
            return self.joint_positions
        shapedirs = self.chumpy_to_numpy(shapedirs)
        b = np.zeros(shapedirs.shape[-1])
        betas = np.asarray(any_to_array(betas), dtype=float).ravel()
        n = min(len(b), len(betas))
        b[:n] = betas[:n]
        v_shaped = self.chumpy_to_numpy(model.v_template) + shapedirs.dot(b)
        return np.asarray(model.J_regressor.dot(v_shaped))

    def update_betas(self):
        # SMPL-H adds finger joints; bones with no entry in limb_dict (the
        # finger segments) are skipped -- gl_body has no bones for them.
        for index, start in enumerate(self.kinematic_tree[0]):
            end = self.kinematic_tree[1, index]
            if not (0 <= start < len(self.joint_names) and 0 <= end < len(self.joint_names)):
                continue
            limb_name = self.limb_dict.get(self.joint_names[start] + '_' + self.joint_names[end])
            if limb_name is None:
                continue
            limb_diff = self.joint_positions[end] - self.joint_positions[start]
            self.limbs[limb_name] = limb_diff

    def chumpy_to_numpy(self, chumpy_array):
        numpy_array = np.array(chumpy_array.ravel()).reshape(chumpy_array.shape)
        return numpy_array

    def receive_betas(self):
        # No model loaded yet. Betas can arrive from a beta editor before a
        # model file has been chosen -- and do, on patch load, via
        # post_load_callback -- so dereferencing None here failed the entire
        # patch load with an AttributeError. load_smpl_model() already guards
        # the same way.
        if self.smpl_model is None:
            return
        betas = self.betas()
        if betas is None:
            return
        self.joint_positions = self.shaped_joints(betas)
        self.update_betas()
        if not self.in_loading_process:
            self.execute()

    def smpl_path_changed(self):
        in_path = self.load_path()
        self.load_smpl_model(in_path)

    def execute(self):
        limb_keys = list(self.limbs.keys())
        for limb in limb_keys:
            limb_data = list(self.limbs[limb])
            limb_data = [limb] + limb_data
            self.skeleton_data_out.send(limb_data)

    def load_body(self, args=None):
        LoadDialog(self, callback=self.load_smpl_callback, extensions=['.pkl'])
        # with dpg.file_dialog(modal=True, directory_selector=False, show=True, height=400, width=800,
        #                      user_data=self, callback=self.load_smpl_callback, tag="file_dialog_id"):
        #     # dpg.add_file_extension(".npz")
        #     dpg.add_file_extension(".pkl")

    def load_smpl_callback(self, load_path):
        if load_path != '':
            self.load_smpl_model(load_path)
        else:
            print('no file chosen')


class SMPLTakeNode(SMPLNode):
    @staticmethod
    def factory(name, data, args=None):
        node = SMPLTakeNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)
        speed = 1
        self.smpl_data = None
        self.joint_data = None
        self.frames = 0
        self.streaming = False
        self.current_frame = 0
        self.root_positions = None
        self.take_config = None       # gender / betas / framerate from the take file
        self.config_pending = False   # sent ahead of the first frame after a load
        self.on_off = self.add_input('on/off', widget_type='checkbox', callback=self.start_stop_streaming)
        self.speed = self.add_input('speed', widget_type='drag_float', default_value=speed)
        self.input = self.add_input('frame', widget_type='drag_int', triggers_execution=True, callback=self.frame_widget_changed)
        self.load_button = self.add_property('load', widget_type='button', callback=self.load_take)
        self.file_name = self.add_label('')
        self.joint_data_out = self.add_output('joint_data')
        self.root_position_out = self.add_output('root_position')
        # the performer's body (gender, betas) for a mesh or torque node, so
        # it draws this dancer and not the average SMPL body
        self.config_out = self.add_output('config')
        load_path = ''
        self.load_path = self.add_option('path', widget_type='text_input', default_value=load_path, callback=self.load_smpl_callback)
        # self.message_handlers['load'] = self.load_take_message

    def start_stop_streaming(self):
        if self.on_off():
            if not self.streaming and self.load_path() != '':
                self.add_frame_task()
                self.streaming = True
        else:
            if self.streaming:
                self.remove_frame_tasks()
                self.streaming = False

    def frame_task(self):
        self.current_frame += self.speed()
        if self.current_frame >= self.frames:
            self.current_frame = 0
        elif self.current_frame < 0:
            # playing backwards: wrap from the first frame to the last
            self.current_frame = max(self.frames - 1, 0)
        self.input.set(self.current_frame)
        frame = int(self.current_frame)
        if self.joint_data is not None and frame < self.frames:
            self.send_frame(frame)

    def send_frame(self, frame):
        # Sent with the first frame, not at load time: a patch loads the take
        # before its links exist, so a send then would reach nobody.
        if self.config_pending and self.take_config is not None:
            self.config_pending = False
            self.config_out.send(self.take_config)
        self.joint_data_out.send(self.joint_data[frame])
        # a poses-only take has no root positions and sends none
        if self.root_positions is not None and frame < len(self.root_positions):
            self.root_position_out.send(self.root_positions[frame])

    def load_smpl_callback(self):
        in_path = self.load_path()
        self.load_smpl(in_path)

    def load_smpl(self, in_path):
        if os.path.isfile(in_path):
            self.smpl_data, self.root_positions = self.load_smpl_take_file(in_path)
            self.take_config = self.load_take_config(in_path)
            self.config_pending = True
            if self.smpl_data is not None:
                self.file_name.set(in_path.split('/')[-1])
                self.load_path.set(in_path)
                self.joint_data = self.extract_joint_data(self.smpl_data)
                self.joint_data = self.joint_data.reshape((self.joint_data.shape[0], self.joint_data.shape[1] // 3, 3))
                self.frames = self.joint_data.shape[0]
                self.current_frame = 0
                self.start_stop_streaming()

    @staticmethod
    def load_take_config(in_path):
        # None when the take carries neither gender nor betas
        try:
            data = np.load(in_path, allow_pickle=True)
            config = {}
            if 'gender' in data:
                gender = data['gender']
                if isinstance(gender, np.ndarray):
                    gender = gender.item() if gender.shape == () else gender[0]
                if isinstance(gender, bytes):
                    gender = gender.decode()
                config['gender'] = str(gender)
            if 'betas' in data:
                config['betas'] = np.array(data['betas'], dtype=np.float32).flatten()
            if 'mocap_framerate' in data:
                config['mocap_framerate'] = float(data['mocap_framerate'])
            return config if ('gender' in config or 'betas' in config) else None
        except Exception as e:
            print('smpl_take: could not read the body from', in_path, '-', repr(e))
            return None

    def frame_widget_changed(self):
        data = self.input()
        if self.joint_data is not None and 0 <= int(data) < self.frames:
            self.current_frame = int(data)
            frame = int(self.current_frame)
            self.send_frame(frame)

    def execute(self):
        if self.input.fresh_input:
            data = self.input()
            # handled, do_output = self.check_for_messages(data)
            # if not handled:
            t = type(data)
            if t == int:
                if self.joint_data is not None and 0 <= int(data) < self.frames:
                    self.current_frame = int(data)
                    frame = int(self.current_frame)
                    self.send_frame(frame)

    def load_take(self, args=None):
        LoadDialog(self, callback=self.load_npz_callback, extensions=['.npz'])
        # with dpg.file_dialog(modal=True, directory_selector=False, show=True, height=400, width=800,
        #                      user_data=self, callback=self.load_npz_callback, tag="file_dialog_id"):
        #     dpg.add_file_extension(".npz")

    def load_npz_callback(self, load_path):
        if load_path != '':
            self.load_smpl(load_path)
        else:
            print('no file chosen')


class SMPLPoseToJointsNode(SMPLNode):
    @staticmethod
    def factory(name, data, args=None):
        node = SMPLPoseToJointsNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)

        self.joint_offsets = []
        for index, key in enumerate(self.joint_names):
            if index < 22:
                self.joint_offsets.append(index)

        self.input = self.add_input('pose in', triggers_execution=True)
        self.output_as = self.add_property('output_as', widget_type='combo', default_value='quaternions')
        self.output_as.widget.combo_items = ['quaternions', 'euler angles', 'roll_pitch_yaw']
        self.use_degrees = self.add_property('degrees', widget_type='checkbox', default_value=False)
        # self.gl_chain_input = self.add_input('gl chain', triggers_execution=True)
        self.joint_outputs = []

        for index, key in enumerate(self.joint_names):
            if index < 22:
                stripped_key = key.replace('_', ' ')
                output = self.add_output(stripped_key)
                self.joint_outputs.append(output)

    def execute(self):
        if self.input.fresh_input:
            incoming = self.input()
            output_quaternions = (self.output_as() == 'quaternions')
            output_rpy = (self.output_as() == 'roll_pitch_yaw')

            t = type(incoming)
            if t == np.ndarray:
                for i, index in enumerate(self.joint_offsets):
                    if index < incoming.shape[0]:
                        joint_value = incoming[index]
                        if output_quaternions:
                            rot = scipy.spatial.transform.Rotation.from_rotvec(any_to_list(joint_value), degrees=self.use_degrees())
                            q = rot.as_quat()
                            joint_value = np.array([q[3], q[0], q[1], q[2]])
                        elif output_rpy:
                            rot = scipy.spatial.transform.Rotation.from_rotvec(any_to_list(joint_value), degrees=self.use_degrees())
                            q = rot.as_euler('XYZ', degrees=self.use_degrees())
                            joint_value = np.array([q[3], q[0], q[1], q[2]])
                        self.joint_outputs[i].set_value(joint_value)
                self.send_all()

class SMPLPoseQuatsToJointsNode(SMPLNode):
    @staticmethod
    def factory(name, data, args=None):
        node = SMPLPoseQuatsToJointsNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)

        self.joint_offsets = []
        for index, key in enumerate(self.joint_names):
            if index < 22:
                self.joint_offsets.append(index)

        self.input = self.add_input('pose in', triggers_execution=True)
        # self.output_as = self.add_property('output_as', widget_type='combo', default_value='quaternions')
         # self.gl_chain_input = self.add_input('gl chain', triggers_execution=True)
        self.joint_outputs = []

        for index, key in enumerate(self.joint_names):
            if index < 22:
                stripped_key = key.replace('_', ' ')
                output = self.add_output(stripped_key)
                self.joint_outputs.append(output)

    def execute(self):
        if self.input.fresh_input:
            incoming = self.input()

            t = type(incoming)
            if t == torch.Tensor:
                incoming = any_to_array(incoming)
                t = type(incoming)
            if t == np.ndarray:
                for i, index in enumerate(self.joint_offsets):
                    if index < incoming.shape[0]:
                        joint_value = incoming[index]
                        self.joint_outputs[i].set_value(joint_value)
                self.send_all()


class FloorZeroNode(SMPLNode):
    """
    One-time floor calibration for the root translation.

    On 'calibrate', runs a single SMPL forward-kinematics pass on the current
    pose (using betas/gender from the config dict, or a neutral skeleton if no
    config is supplied) to find the lowest foot height relative to the root,
    then stores a *constant* vertical offset that puts that foot on the floor.
    The offset is applied to every subsequent 'trans', so real vertical motion
    (jumps, crouches) is preserved.

    Conventional wiring feeds everything Z-up: the (tracker-corrected) trans is
    routed through shadow_to_smpl's 'positions' input, so this node's 'trans'
    and 'pose' both come out Z-up, and 'pose' is axis-angle.  The node also
    emits the offset as a plain float ('offset'), so the same vertical shift can
    be added to a Y-up trans elsewhere (e.g. for Shadow-file saving).

    Inputs (default Z-up; set up_axis to Y for a Y-up chain):
        trans  : [x, y, z] root world position
        pose   : 22x3 axis-angle OR 22x4 quaternions (wxyz), SMPL joint order
        config : dict with 'betas'/'gender'/'framerate' (optional)
    """

    # SMPL kinematic tree (parent index) for the 22 body joints. parent < child
    # throughout, so a single forward sweep resolves all world transforms.
    SMPL_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
    FOOT_JOINTS = (10, 11)   # left_foot, right_foot

    @staticmethod
    def factory(name, data, args=None):
        return FloorZeroNode(name, data, args)

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)

        self.trans_input = self.add_input('trans', triggers_execution=True)  # [x, y, z]
        self.pose_input = self.add_input('pose')      # 22x3 axis-angle or 22x4 quats (wxyz)
        self.config_input = self.add_input('config')  # gender / betas / framerate
        self.calibrate_prop = self.add_property('calibrate', widget_type='button', callback=self.do_calibrate)

        self.up_axis_prop = self.add_property('up_axis', widget_type='combo', default_value='Z')
        self.up_axis_prop.widget.combo_items = ['Y', 'Z']
        self.floor_height_prop = self.add_option('floor_height', widget_type='drag_float', default_value=0.0)
        # Distance from the foot joint down to the sole; subtracted so the sole
        # (not the joint) lands on floor_height. Dial in for your body/model.
        self.sole_offset_prop = self.add_option('sole_offset', widget_type='drag_float', default_value=0.0)

        self.trans_output = self.add_output('trans')
        self.offset_output = self.add_output('offset')               # plain float; reuse on a Y-up trans
        self.foot_height_output = self.add_output('measured sole height')

        self.processor = None
        self.gender = 'neutral'
        self.betas = None
        self.framerate = 60.0
        self._config_dirty = True

        self.offset = 0.0
        self.calibrated = False
        self._calibrate_pending = False

    def do_calibrate(self):
        # Defer the FK to execute(), so it runs with the freshest trans + pose.
        self._calibrate_pending = True
        if getattr(self, 'in_loading_process', False):
            return
        if self.pose_input() is None:
            print('floor_zero: no pose yet - will calibrate once a pose and trans arrive')

    def _up_index(self):
        return 1 if self.up_axis_prop() == 'Y' else 2

    def _update_config(self):
        if not self.config_input.fresh_input:
            return
        cfg = self.config_input()
        if not isinstance(cfg, dict):
            return
        for k in ('motioncapture_framerate', 'mocap_framerate', 'framerate'):
            if k in cfg:
                fr = float(cfg[k])
                if fr != self.framerate:
                    self.framerate = fr
                    self._config_dirty = True
                break
        if 'gender' in cfg:
            g = str(cfg['gender'])
            if g != self.gender:
                self.gender = g
                self._config_dirty = True
        if 'betas' in cfg:
            b = any_to_array(cfg['betas'])
            if self.betas is None or not np.array_equal(self.betas, b):
                self.betas = b
                self._config_dirty = True

    def _ensure_processor(self):
        # Neutral skeleton when no betas/config were supplied.
        if self.processor is None or self._config_dirty:
            self.processor = SMPLProcessor(
                framerate=self.framerate,
                betas=self.betas,
                gender=self.gender,
                model_path=os.path.dirname(os.path.abspath(__file__)))
            self._config_dirty = False

    @staticmethod
    def _pose_to_rotations(pose):
        """Accept 22x3 axis-angle or 22x4 quats (wxyz), flat or 2D -> Rotation."""
        arr = any_to_array(pose).astype(np.float64)
        if arr.ndim == 1:
            # 22 joints: axis-angle -> 66 (div by 3, not 4); quats -> 88 (div by 4).
            if arr.size % 4 == 0 and arr.size % 3 != 0:
                arr = arr.reshape(-1, 4)
            elif arr.size % 3 == 0:
                arr = arr.reshape(-1, 3)
            else:
                return None
        if arr.ndim != 2:
            return None
        if arr.shape[-1] == 4:
            return Rotation.from_quat(arr, scalar_first=True)
        if arr.shape[-1] == 3:
            return Rotation.from_rotvec(arr)
        return None

    def _lowest_foot_rel_root(self, pose_rots, up_index):
        """Single FK pass -> lowest foot-joint up-coord relative to the root."""
        self._ensure_processor()
        offsets = self.processor.skeleton_offsets  # (>=22, 3) parent-frame
        parents = self.SMPL_PARENTS
        n = min(len(parents), len(pose_rots), offsets.shape[0])

        rots = [None] * n
        positions = np.zeros((n, 3))
        for i in range(n):
            p = parents[i]
            if p < 0:
                rots[i] = pose_rots[i]   # root: local == global orientation
            else:
                positions[i] = positions[p] + rots[p].apply(offsets[i])
                rots[i] = rots[p] * pose_rots[i]
        foot_vs = [positions[j][up_index] for j in self.FOOT_JOINTS if j < n]
        return min(foot_vs) if foot_vs else 0.0

    def execute(self):
        self._update_config()

        trans = self.trans_input()
        if trans is None:
            return
        trans = any_to_array(trans).astype(np.float64).flatten()[:3]
        up = self._up_index()

        if self._calibrate_pending and self.pose_input() is not None:
            # stays pending until a pose has arrived
            self._calibrate_pending = False
            pose_rots = self._pose_to_rotations(self.pose_input())
            if pose_rots is None:
                print('floor_zero: calibration failed: pose is not 22x3 or 22x4')
            else:
                try:
                    foot_rel = self._lowest_foot_rel_root(pose_rots, up)
                    # World up-coord of the sole at calibration.
                    sole = trans[up] + foot_rel - self.sole_offset_prop()
                    self.offset = self.floor_height_prop() - sole
                    self.calibrated = True
                    self.foot_height_output.send(float(sole))
                except Exception as e:
                    print('floor_zero: calibration failed:', e)

        out = trans.copy()
        if self.calibrated:
            out[up] += self.offset
        self.offset_output.send(float(self.offset))
        self.trans_output.send(out.astype(np.float32))


# from smpl

def backwards_compatibility_replacements(dd):

    # replacements
    if 'default_v' in dd:
        dd['v_template'] = dd['default_v']
        del dd['default_v']
    if 'template_v' in dd:
        dd['v_template'] = dd['template_v']
        del dd['template_v']
    if 'joint_regressor' in dd:
        dd['J_regressor'] = dd['joint_regressor']
        del dd['joint_regressor']
    if 'blendshapes' in dd:
        dd['posedirs'] = dd['blendshapes']
        del dd['blendshapes']
    if 'J' not in dd:
        dd['J'] = dd['joints']
        del dd['joints']

    # defaults
    if 'bs_style' not in dd:
        dd['bs_style'] = 'lbs'


def ready_arguments(fname_or_dict):
    if not isinstance(fname_or_dict, dict):
        dd = pickle.load(open(fname_or_dict, 'rb'), encoding='latin1')
    else:
        dd = fname_or_dict

    backwards_compatibility_replacements(dd)

    # SMPL-H files (and .npz models) store these strings as bytes in 0-d arrays
    for s in ['bs_type', 'bs_style']:
        if s in dd:
            v = dd[s]
            if isinstance(v, np.ndarray) and v.ndim == 0:
                v = v.item()
            if isinstance(v, bytes):
                v = v.decode('latin1')
            dd[s] = v

    want_shapemodel = 'shapedirs' in dd
    nposeparms = dd['kintree_table'].shape[1] * 3

    if 'trans' not in dd:
        dd['trans'] = np.zeros(3)
    if 'pose' not in dd:
        dd['pose'] = np.zeros(nposeparms)
    if 'shapedirs' in dd and 'betas' not in dd:
        dd['betas'] = np.zeros(dd['shapedirs'].shape[-1])

    for s in ['v_template', 'weights', 'posedirs', 'pose', 'trans', 'shapedirs', 'betas', 'J']:
        if (s in dd) and not hasattr(dd[s], 'dterms'):
            dd[s] = ch.array(dd[s])

    if want_shapemodel:
        dd['v_shaped'] = dd['shapedirs'].dot(dd['betas']) + dd['v_template']
        v_shaped = dd['v_shaped']
        J_tmpx = MatVecMult(dd['J_regressor'], v_shaped[:, 0])
        J_tmpy = MatVecMult(dd['J_regressor'], v_shaped[:, 1])
        J_tmpz = MatVecMult(dd['J_regressor'], v_shaped[:, 2])
        dd['J'] = ch.vstack((J_tmpx, J_tmpy, J_tmpz)).T
        dd['v_posed'] = v_shaped + dd['posedirs'].dot(posemap(dd['bs_type'])(dd['pose']))
    else:
        dd['v_posed'] = dd['v_template'] + dd['posedirs'].dot(posemap(dd['bs_type'])(dd['pose']))

    return dd


def load_model(fname_or_dict):
    dd = ready_arguments(fname_or_dict)

    args = {
        'pose': dd['pose'],
        'v': dd['v_posed'],
        'J': dd['J'],
        'weights': dd['weights'],
        'kintree_table': dd['kintree_table'],
        'xp': ch,
        'want_Jtr': True
    }

    result, Jtr = verts_core(**args)
    result = result + dd['trans'].reshape((1, 3))
    result.J_transformed = Jtr + dd['trans'].reshape((1, 3))

    for k, v in dd.items():
        setattr(result, k, v)

    return result

def ischumpy(x): return hasattr(x, 'dterms')

def verts_decorated(trans, pose,
                    v_template, J, weights, kintree_table, bs_style, f,
                    bs_type=None, posedirs=None, betas=None, shapedirs=None, want_Jtr=False):
    for which in [trans, pose, v_template, weights, posedirs, betas, shapedirs]:
        if which is not None:
            assert ischumpy(which)

    v = v_template

    if shapedirs is not None:
        if betas is None:
            betas = ch.zeros(shapedirs.shape[-1])
        v_shaped = v + shapedirs.dot(betas)
    else:
        v_shaped = v

    if posedirs is not None:
        v_posed = v_shaped + posedirs.dot(posemap(bs_type)(pose))
    else:
        v_posed = v_shaped

    v = v_posed

    if sp.issparse(J):
        regressor = J
        J_tmpx = MatVecMult(regressor, v_shaped[:, 0])
        J_tmpy = MatVecMult(regressor, v_shaped[:, 1])
        J_tmpz = MatVecMult(regressor, v_shaped[:, 2])
        J = ch.vstack((J_tmpx, J_tmpy, J_tmpz)).T
    else:
        assert (ischumpy(J))

    assert (bs_style == 'lbs')
    result, Jtr = verts_core(pose, v, J, weights, kintree_table, want_Jtr=True, xp=ch)

    tr = trans.reshape((1, 3))
    result = result + tr
    Jtr = Jtr + tr

    result.trans = trans
    result.f = f
    result.pose = pose
    result.v_template = v_template
    result.J = J
    result.weights = weights
    result.kintree_table = kintree_table
    result.bs_style = bs_style
    result.bs_type = bs_type
    if posedirs is not None:
        result.posedirs = posedirs
        result.v_posed = v_posed
    if shapedirs is not None:
        result.shapedirs = shapedirs
        result.betas = betas
        result.v_shaped = v_shaped
    if want_Jtr:
        result.J_transformed = Jtr
    return result


# def verts_core(pose, v, J, weights, kintree_table, bs_style, want_Jtr=False, xp=ch):
#     if xp == ch:
#         assert (hasattr(pose, 'dterms'))
#         assert (hasattr(v, 'dterms'))
#         assert (hasattr(J, 'dterms'))
#         assert (hasattr(weights, 'dterms'))
#
#     assert (bs_style == 'lbs')
#     result = verts_core(pose, v, J, weights, kintree_table, want_Jtr, xp)
#
#     return result
#

class Rodrigues(ch.Ch):
    dterms = 'rt'

    def compute_r(self):
        return cv2.Rodrigues(self.rt.r)[0]

    def compute_dr_wrt(self, wrt):
        if wrt is self.rt:
            return cv2.Rodrigues(self.rt.r)[1].T


def lrotmin(p):
    if isinstance(p, np.ndarray):
        p = p.ravel()[3:]
        return np.concatenate([(cv2.Rodrigues(np.array(pp))[0]-np.eye(3)).ravel() for pp in p.reshape((-1, 3))]).ravel()
    if p.ndim != 2 or p.shape[1] != 3:
        p = p.reshape((-1,3))
    p = p[1:]
    return ch.concatenate([(Rodrigues(pp)-ch.eye(3)).ravel() for pp in p]).ravel()


def posemap(s):
    if s == 'lrotmin':
        return lrotmin
    else:
        raise Exception('Unknown posemapping: %s' % (str(s),))


def global_rigid_transformation(pose, J, kintree_table, xp):
    results = {}
    pose = pose.reshape((-1, 3))
    id_to_col = {kintree_table[1, i]: i for i in range(kintree_table.shape[1])}
    parent = {i: id_to_col[kintree_table[0, i]] for i in range(1, kintree_table.shape[1])}

    if xp == ch:
        rodrigues = lambda x: Rodrigues(x)
    else:
        import cv2
        rodrigues = lambda x: cv2.Rodrigues(x)[0]

    with_zeros = lambda x: xp.vstack((x, xp.array([[0.0, 0.0, 0.0, 1.0]])))
    results[0] = with_zeros(xp.hstack((rodrigues(pose[0, :]), J[0, :].reshape((3, 1)))))

    for i in range(1, kintree_table.shape[1]):
        results[i] = results[parent[i]].dot(with_zeros(xp.hstack((
            rodrigues(pose[i, :]),
            ((J[i, :] - J[parent[i], :]).reshape((3, 1)))
        ))))

    pack = lambda x: xp.hstack([np.zeros((4, 3)), x.reshape((4, 1))])

    results = [results[i] for i in sorted(results.keys())]
    results_global = results

    if True:
        results2 = [results[i] - (pack(
            results[i].dot(xp.concatenate(((J[i, :]), 0))))
        ) for i in range(len(results))]
        results = results2
    result = xp.dstack(results)
    return result, results_global


def verts_core(pose, v, J, weights, kintree_table, want_Jtr=False, xp=ch):
    A, A_global = global_rigid_transformation(pose, J, kintree_table, xp)
    T = A.dot(weights.T)

    rest_shape_h = xp.vstack((v.T, np.ones((1, v.shape[0]))))

    v = (T[:, 0, :] * rest_shape_h[0, :].reshape((1, -1)) +
         T[:, 1, :] * rest_shape_h[1, :].reshape((1, -1)) +
         T[:, 2, :] * rest_shape_h[2, :].reshape((1, -1)) +
         T[:, 3, :] * rest_shape_h[3, :].reshape((1, -1))).T

    v = v[:, :3]

    if not want_Jtr:
        return v
    Jtr = xp.vstack([g[:3, 3] for g in A_global])
    return (v, Jtr)


#######

hashes = {
    "ACCAD.tar.bz2": {
        "unpacks_to": "ACCAD",
        "hash": "193442a2ab66cb116932b8bce08ecb89",
    },
    "BMLhandball.tar.bz2": {
        "unpacks_to": "BMLhandball",
        "hash": "8947df17dd59d052ae618daf24ccace3",
    },
    "BMLmovi.tar.bz2": {
        "unpacks_to": "BMLmovi",
        "hash": "6dfb134273f284152aa2d0838d7529d5",
    },
    "CMU.tar.bz2": {"unpacks_to": "CMU", "hash": "f04bc3f37f3eafebfb12ba0cf706ca72"},
    "DFaust67.tar.bz2": {
        "unpacks_to": "DFaust_67",
        "hash": "7e5f11ed897da72c5159ef3c747383b8",
    },
    "EKUT.tar.bz2": {"unpacks_to": "EKUT", "hash": "221ee4a27a03afd1808cbb11af067879"},
    "HumanEva.tar.bz2": {
        "unpacks_to": "HumanEva",
        "hash": "ca781438b08caafd8a42b91cce905a03",
    },
    "KIT.tar.bz2": {"unpacks_to": "KIT", "hash": "3813500a3909f6ded1a1fffbd27ff35a"},
    "MPIHDM05.tar.bz2": {
        "unpacks_to": "MPI_HDM05",
        "hash": "f76da8deb9e583c65c618d57fbad1be4",
    },
    "MPILimits.tar.bz2": {
        "unpacks_to": "MPI_Limits",
        "hash": "72398ec89ff8ac8550813686cdb07b00",
    },
    "MPImosh.tar.bz2": {
        "unpacks_to": "MPI_mosh",
        "hash": "a00019cac611816b7ac5b7e2035f3a8a",
    },
    "SFU.tar.bz2": {"unpacks_to": "SFU", "hash": "cb10b931509566c0a49d72456e0909e2"},
    "SSMsynced.tar.bz2": {
        "unpacks_to": "SSM_synced",
        "hash": "7cc15af6bf95c34e481d58ed04587b58",
    },
    "TCDhandMocap.tar.bz2": {
        "unpacks_to": "TCD_handMocap",
        "hash": "c500aa07973bf33ac1587a521b7d66d3",
    },
    "TotalCapture.tar.bz2": {
        "unpacks_to": "TotalCapture",
        "hash": "b2c6833d3341816f4550799b460a1b27",
    },
    "Transitionsmocap.tar.bz2": {
        "unpacks_to": "Transitions_mocap",
        "hash": "705e8020405357d9d65d17580a6e9b39",
    },
    "EyesJapanDataset.tar.bz2": {
        "unpacks_to": "Eyes_Japan_Dataset",
        "hash": "d19fc19771cfdbe8efe2422719e5f3f1",
    },
    "BMLrub.tar.bz2": {
        "unpacks_to": "BioMotionLab_NTroje",
        "hash": "8b82ffa6c79d42a920f5dde1dcd087c3",
    },
    "DanceDB.tar.bz2": {
        "unpacks_to": "DanceDB",
        "hash": "9ce35953c4234489036ecb1c26ae38bc",
    },
}

class ProgressParallel(joblib.Parallel):
    def __call__(self, *args, **kwargs):
        with tqdm(total=kwargs["total"]) as self._pbar:
            del kwargs["total"]
            return joblib.Parallel.__call__(self, *args, **kwargs)

    def print_progress(self):
        self._pbar.n = self.n_completed_tasks
        self._pbar.refresh()


def md5_update_from_file(filename: Union[str, Path], hash: Hash) -> Hash:
    assert Path(filename).is_file()
    with open(str(filename), "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash.update(chunk)
    return hash


def md5_file(filename: Union[str, Path]) -> str:
    return str(md5_update_from_file(filename, hashlib.md5()).hexdigest())


def md5_update_from_dir(directory: Union[str, Path], hash: Hash) -> Hash:
    assert Path(directory).is_dir()
    for path in sorted(Path(directory).iterdir(), key=lambda p: str(p).lower()):
        hash.update(path.name.encode())
        if path.is_file():
            hash = md5_update_from_file(path, hash)
        elif path.is_dir():
            hash = md5_update_from_dir(path, hash)
    return hash


def md5_dir(directory: Union[str, Path]) -> str:
    return str(md5_update_from_dir(directory, hashlib.md5()).hexdigest())


def npz_paths(npz_directory):
    npz_directory = Path(npz_directory).resolve()
    npz_paths = []
    for r, d, f in os.walk(npz_directory, followlinks=True):
        for fname in f:
            if "npz" == fname.split(".")[-1] and fname != "shape.npz":
                yield os.path.join(npz_directory, r, fname)


def npz_len(npz_path, strict=True):
    cdata = np.load(npz_path)
    h = md5_file(npz_path)
    dirs = [hashes[h]['unpacks_to'] for h in hashes]
    if strict:
        m = []
        for p in Path(npz_path).parents:
            m += [d for d in dirs if p.name == d]
        assert len(m) == 1, f"Subdir of {npz_path} contains {len(m)} of {dirs}"
        subdir = m[0]
    else:
        subdir = Path(npz_path).parts[-2]
    return subdir, h, cdata["poses"].shape[0]


def npz_lens(unpacked_directory, n_jobs, strict=True):
    paths = [p for p in npz_paths(unpacked_directory)]
    return ProgressParallel(n_jobs=n_jobs)(
        [joblib.delayed(npz_len)(npz_path, strict=strict) for npz_path in paths], total=len(paths)
    )


def save_lens(save_path, npz_file_lens):
    with gzip.open(save_path, "wt") as f:
        f.write(json.dumps(npz_file_lens))

def keep_slice(n, keep):
    drop = (1.0 - keep) / 2.0
    return slice(int(n * drop), int(n * keep + n * drop))


def viable_slice(cdata, keep):
    """
    Inspects a dictionary loaded from `.npz` numpy dumps
    and creates a slice of the viable indexes.
    args:

        - `cdata`: dictionary containing keys:
            ['poses', 'gender', 'mocap_framerate', 'betas',
             'marker_data', 'dmpls', 'marker_labels', 'trans']
        - `keep`: ratio of the file to keep, between zero and 1.,
            drops leading and trailing ends of the arrays

    returns:

        - viable: slice that can access frames in the arrays:
            cdata['poses'], cdata['marker_data'], cdata['dmpls'], cdata['trans']
    """
    assert (
        keep > 0.0 and keep <= 1.0
    ), "Proportion of array to keep must be between zero and one"
    n = cdata["poses"].shape[0]
    return keep_slice(n, keep)

# Cell
def npz_contents(
    npz_path,
    clip_length,
    overlapping,
    keep=0.8,
    keys=("poses", "dmpls", "trans", "betas", "gender"),
    shuffle=False,
    seed=None,
):
    # cache this because we will often be accessing the same file multiple times
    cdata = np.load(npz_path)

    # slice of viable indices
    viable = viable_slice(cdata, keep)

    # slice iterator
    # every time the file is opened the non-overlapping slices will be the same
    # this may not be preferred, but loading overlapping means a lot of repetitive data
    def clip_slices(viable, clip_length, overlapping):
        i = 0
        step = 1 if overlapping else clip_length
        for i in range(viable.start, viable.stop, step):
            if i + clip_length < viable.stop:
                yield slice(i, i + clip_length)

    # buffer the iterator and shuffle here, when implementing that
    buf_clip_slices = [s for s in clip_slices(viable, clip_length, overlapping)]
    if shuffle:
        # this will be correlated over workers
        # seed should be passed drawn from torch Generator
        seed = seed if seed else random.randint(1e6)
        random.Random(seed).shuffle(buf_clip_slices)

    # iterate over slices
    for s in buf_clip_slices:
        data = {}
        # unpack and enforce data type
        to_load = [k for k in ("poses", "dmpls", "trans") if k in keys]
        for k in to_load:
            data[k] = cdata[k][s].astype(np.float32)
        if "betas" in keys:
            r = s.stop - s.start
            data["betas"] = np.repeat(
                cdata["betas"][np.newaxis].astype(np.float32), repeats=r, axis=0
            )
        if "gender" in keys:

            def gender_to_int(g):
                # casting gender to integer will raise a warning in future
                g = str(g.astype(str))
                return {"male": -1, "neutral": 0, "female": 1}[g]

            data["gender"] = np.array(
                [gender_to_int(cdata["gender"]) for _ in range(s.start, s.stop)]
            )
        yield data


class AMASS(tudata.IterableDataset):
    def __init__(
        self,
        amass_location,
        clip_length,
        overlapping,
        keep=0.8,
        transform=None,
        data_keys=("poses", "trans"),
        file_list_seed=0,
        shuffle=False,
        seed=None,
        strict=True
    ):
        assert clip_length > 0 and type(clip_length) is int
        self.transform = transform
        self.data_keys = data_keys
        self.amass_location = amass_location
        # these should be shuffled but pull shuffle argument out of dataloader worker arguments
        self._npz_paths = [npz_path for npz_path in npz_paths(amass_location)]
        random.Random(file_list_seed).shuffle(self._npz_paths)
        self._npz_paths = tuple(self._npz_paths)
        self.npz_paths = self._npz_paths
        self.clip_length = clip_length
        self.overlapping = overlapping
        self.keep = keep
        self.shuffle = shuffle
        self.seed = seed if seed else random.randint(0, 1e6)
        self.strict = strict

    def infer_len(self, n_jobs=4):
        # uses known dimensions of the npz files in the AMASS dataset to infer the length
        # with clip_length and overlapping settings stored
        lenfile = Path(self.amass_location) / Path("npz_file_lens.json.gz")
        # try to load file
        if lenfile.exists():
            with gzip.open(lenfile, "rt") as f:
                self.npz_lens = json.load(f)
                def filter_lens(npz_lens):
                    # filter out file length information to only existing dirs
                    datasets = [p.name for p in Path(self.amass_location).glob('*') if p.is_dir()]
                    return [(p, h, l) for p, h, l in npz_lens
                            if p in datasets]
                self.npz_lens = filter_lens(self.npz_lens)
        else:  # if it's not there, recompute it and create the file
            print(f'Inspecting {len(self.npz_paths)} files to determine dataset length'
                  f', saving the result to {lenfile}')
            self.npz_lens = npz_lens(self.amass_location, n_jobs, strict=self.strict)
            save_lens(lenfile, self.npz_lens)

        # using stored lengths to infer the total dataset length
        def lenslice(s):
            if self.overlapping:
                return (s.stop - s.start) - (self.clip_length - 1)
            else:
                return math.floor((s.stop - s.start) / self.clip_length)

        N = 0
        for p, h, l in self.npz_lens:
            s = keep_slice(l, keep=self.keep)
            N += lenslice(s)

        return N

    def __len__(self):
        if hasattr(self, "N"):
            return self.N
        else:
            self.N = self.infer_len()
            return self.N

    def __iter__(self):
        if self.shuffle:
            self.npz_paths = list(self.npz_paths)
            random.Random(self.seed).shuffle(self.npz_paths)
        for npz_path in self.npz_paths:
            for data in npz_contents(
                npz_path,
                self.clip_length,
                self.overlapping,
                keys=self.data_keys,
                keep=self.keep,
                shuffle=self.shuffle,
                seed=self.seed,
            ):
                self.seed += 1  # increment to vary shuffle over files
                yield {k: self.transform(data[k]) for k in data}


class QuatFlipYZAxesNode(Node):
    @staticmethod
    def factory(name, data, args=None):
        node = QuatFlipYZAxesNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)
        self.ROT_X_NEG_90 = Rotation.from_euler('x', -90, degrees=True)
        self.quats_input = self.add_input('pose in', triggers_execution=True)
        self.quats_output = self.add_output('flipped pose out')
        self.rotate_joint = JointTranslator.bmolab_active_joints['pelvis_anchor']

    def execute(self):
        original_quats = self.quats_input().copy()
        original_quat = original_quats[self.rotate_joint]
        original_rot = Rotation.from_quat(original_quat, scalar_first=True)

        # Compose the rotations: New Rotation = (-90 deg X-Rot) * (Original Rot)
        new_rot = self.ROT_X_NEG_90 * original_rot

        # Convert the resulting Rotation object back to a quaternion numpy array
        original_quats[self.rotate_joint] = new_rot.as_quat(scalar_first=True)
        self.quats_output.send(original_quats)

class SMPLTransToYUpNode(Node):
    """
    Convert an SMPL root translation from SMPL's Z-up frame to a normal Y-up
    frame: [x, y, z] -> [x, z, -y].  This is the same conversion smpl_torque
    applies by default (axis_permutation 'x, z, -y').  Accepts a single
    [x, y, z] vector or an (F, 3) array of frames; extra trailing components
    beyond the first 3 are passed through unchanged.
    """
    @staticmethod
    def factory(name, data, args=None):
        return SMPLTransToYUpNode(name, data, args)

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)
        self.trans_input = self.add_input('z-up trans', triggers_execution=True)
        self.trans_output = self.add_output('y-up trans')

    def execute(self):
        trans = any_to_array(self.trans_input()).astype(np.float64)
        if trans.shape[-1] < 3:
            return
        out = trans.copy()
        out[..., 1] = trans[..., 2]
        out[..., 2] = -trans[..., 1]
        self.trans_output.send(out)


class SMPLTorqueNode(SMPLNode):
    @staticmethod
    def factory(name, data, args=None):
        node = SMPLTorqueNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)
        self.pose_input = self.add_input('pose', triggers_execution=True)
        self.trans_input = self.add_input('trans')
        self.config_input = self.add_input('config') # gender, betas, framerate
        
        # self.torques_output removed

        self.combined_effort_output = self.add_output('combined_effort')

        self.output_positions = self.add_output('joint_positions')
        self.output_root = self.add_output('root_torque')
        
        self.message_handlers['set_max_torque'] = self.set_max_torque_handler
        self.message_handlers['print_max_torque'] = self.print_max_torque
        
        self.torque_ratios = {} # Format: {generic_joint_key: ratio_vector}
        
        self.output_torque_vectors = self.add_output("torque_vectors")
        self.inertia_output = self.add_output("inertias")
        self.gravity_torque_vec_output = self.add_output('gravity_torque_vectors')
        self.dynamic_torque_vec_output = self.add_output('dynamic_torque_vectors')
        self.passive_torque_vec_output = self.add_output('passive_torque_vectors')

        # kilograms, not newtons -- the body's mass distributed over contact
        # points. x 9.81 for weight-equivalent force. Renamed from
        # 'contact_pressure'; the archive keeps old links working.
        self.contact_mass_output = self.add_output('contact_mass')
        self.contact_mass_output.name_archive.append('contact_pressure')
        self.output_com = self.add_output('com_pos')
        self.output_zmp = self.add_output('zmp_pos')
        self.output_limb_lengths = self.add_output('limb_lengths')
        self.noise_score_output = self.add_output('noise_score')
        self.noise_report_output = self.add_output('noise_report')
        # Diagnostic: per-joint coherence gate [0,1] (only sent while the gate
        # or adaptive front-end is enabled) — wire to a heatmap to see where
        # the pipeline is opening up for ballistic motion.
        self.coherence_gate_output = self.add_output('coherence_gate')
        self.floor_level_output = self.add_output('floor_level')

        
        # Frame Evaluator outputs
        self.frame_eval_forces_output = self.add_output('frame_eval_forces')
        self.frame_eval_necessity_output = self.add_output('frame_eval_necessity')
        self.frame_eval_zmp_output = self.add_output('frame_eval_zmp')

        self.contact_points_output = self.add_output('contact_points')
        
        # Noise stats controls
        self.reset_noise_stats_input = self.add_input('reset_noise_stats', widget_type='button', callback=self._reset_noise_stats)
        # Trigger on a new take/file: clears all per-frame streaming state so a
        # new sequence does not difference against the previous one's last frame
        # (frame-0 spike) or, with the adaptive front-end, get normalised against
        # the previous file's speed statistics.
        self.reset_state_input = self.add_input('reset_state', widget_type='button', callback=self._reset_state)


        # kilograms; a total_mass arriving in config replaces it
        self.total_mass_prop = self.add_option('total_mass', widget_type='drag_float', default_value=75.0,
                                               min=1.0, callback=self._on_total_mass_changed)
        self.zero_root_torque = self.add_option('zero_root_torque', widget_type='checkbox', default_value=True)
        self.add_gravity_prop = self.add_option('add_gravity', widget_type='checkbox', default_value=True)
        self.enable_app_gravity_prop = self.add_option('enable_apparent_gravity', widget_type='checkbox', default_value=True)
        self.up_axis_prop = self.add_property('up_axis', widget_type='combo', default_value='Y')
        self.up_axis_prop.widget.combo_items = ['Y', 'Z']
        self.axis_perm_prop = self.add_property('axis_permutation', widget_type='text_input', default_value='x, z, -y', callback=self._on_axis_perm_changed)
        self.quat_format_prop = self.add_property('quat_format', widget_type='combo', default_value='wxyz')
        self.quat_format_prop.widget.combo_items = ['xyzw', 'wxyz']
        
        self.enable_passive_limits = self.add_option('enable_passive_limits', widget_type='checkbox', default_value=True)
        
        

        self.floor_enable_prop = self.add_option('floor_contact_enable', widget_type='checkbox', default_value=True)
        self.floor_height_prop = self.add_option('floor_height', widget_type='drag_float', default_value=0.0)
        self.floor_tol_prop = self.add_option('floor_tolerance', widget_type='drag_float', default_value=0.15)
        self.reset_floor_input = self.add_input('reset_floor', widget_type='button', callback=self._reset_floor)
        
        # Bias: Negative = Toe Preference, Positive = Heel Preference

        
        # Contact Method Selection
        self.contact_method_prop = self.add_option('contact_method', widget_type='combo', default_value='logodds_valved')
        self.contact_method_prop.widget.combo_items = ['logodds', 'logodds_valved', 'support_balance', 'shared_body', 'stability_v2']
        self.impact_caution_prop = self.add_option(
            'impact_caution', widget_type='drag_float', default_value=0.5, min=0.0, max=1.0,
            tooltip='support_balance and shared_body: how far to distrust tracker jiggle just after a hard contact (0 = off)')
        self.carry_speed_prop = self.add_option(
            'carry_speed', widget_type='drag_float', default_value=1.0, min=0.0, max=5.0,
            tooltip='support_balance: a part moving this fast (m/s) carries only half its share and the rest is left unassigned (0 = always assign all the weight). shared_body: the same, except for the feet')
        self.tracker_place_prop = self.add_option(
            'tracker_place', widget_type='combo', default_value='right_thigh',
            tooltip='shared_body only: where the root tracker is worn. right_thigh (the archive takes) also corrects the body rising when that leg lifts; use belt for a tracker on a belt')
        self.tracker_place_prop.widget.combo_items = ['right_thigh', 'belt']
        self.torque_method_prop = self.add_option(
            'torque_method', widget_type='combo', default_value='standard',
            tooltip='steady: calmer torques with less lag, from what body, muscles and floor could really have done. Use it with contact_method shared_body and the right tracker_place. The com_ filters and the coherence gate do not act on it')
        self.torque_method_prop.widget.combo_items = ['standard', 'steady']

        self.enable_body_contacts_prop = self.add_option('enable_body_contacts', widget_type='checkbox', default_value=False)

        self.contact_force_threshold_prop = self.add_option('contact_force_threshold', widget_type='drag_float', default_value=0.1)
        
        # --- Log-Odds Evidence Streams ---
        self.lo_height_prop = self.add_option('lo_height', widget_type='checkbox', default_value=True)
        self.lo_kinematic_prop = self.add_option('lo_kinematic', widget_type='checkbox', default_value=True)
        self.lo_structural_prop = self.add_option('lo_structural', widget_type='checkbox', default_value=True)
        self.lo_divergence_prop = self.add_option('lo_divergence', widget_type='checkbox', default_value=True)
        # Standalone touchdown stream — separate from the kinematic stream's
        # internal td_impulse sub-signal.  Off by default (legacy stream).
        self.lo_touchdown_prop = self.add_option('lo_touchdown', widget_type='checkbox', default_value=False)
        # Stream weights
        self.lo_w_height_prop = self.add_option('lo_w_height', widget_type='drag_float', default_value=1.0)
        self.lo_w_kinematic_prop = self.add_option('lo_w_kinematic', widget_type='drag_float', default_value=0.5)
        self.lo_w_structural_prop = self.add_option('lo_w_structural', widget_type='drag_float', default_value=1.0)
        self.lo_w_divergence_prop = self.add_option('lo_w_divergence', widget_type='drag_float', default_value=1.0)
        self.lo_w_touchdown_prop = self.add_option('lo_w_touchdown', widget_type='drag_float', default_value=1.0)
        # Accumulator
        self.lo_decay_rate_prop = self.add_option('lo_decay_rate', widget_type='drag_float', default_value=0.90)
        # Structural-stream per-foot force EMA (1.0 = off; lower = heavier smoothing)
        self.lo_struct_force_ema_alpha_prop = self.add_option(
            'lo_struct_force_ema_alpha', widget_type='drag_float', default_value=1.0)
        # Effort-relief biomechanical prior (default OFF; soft positive on
        # hand candidates near a high-strain spine joint with positive lever
        # arm to the lean side)
        self.fe_relief_enable_prop = self.add_option(
            'fe_relief_enable', widget_type='checkbox', default_value=False)
        self.fe_relief_strain_threshold_prop = self.add_option(
            'fe_relief_strain_threshold', widget_type='drag_float', default_value=25.0)
        self.struct_relief_logodds_prop = self.add_option(
            'struct_relief_logodds', widget_type='drag_float', default_value=0.3)

        
        # --- World-Frame Dynamics ---
        self.world_frame_dynamics_prop = self.add_option('world_frame_dynamics', widget_type='checkbox', default_value=True)
        self.com_pos_mc_prop = self.add_option('com_pos_min_cutoff', widget_type='drag_float', default_value=999.0)
        self.com_pos_beta_prop = self.add_option('com_pos_beta', widget_type='drag_float', default_value=1.0)
        self.com_vel_mc_prop = self.add_option('com_vel_min_cutoff', widget_type='drag_float', default_value=20.0)
        self.com_vel_beta_prop = self.add_option('com_vel_beta', widget_type='drag_float', default_value=0.1)
        self.com_acc_mc_prop = self.add_option('com_acc_min_cutoff', widget_type='drag_float', default_value=5.0)
        self.com_acc_beta_prop = self.add_option('com_acc_beta', widget_type='drag_float', default_value=0.8)
        self.smooth_input_window_prop = self.add_property('smooth_input_window', widget_type='drag_int', default_value=0)
        # Trans-only MA window in ms (fps-scaled), decoupled from pose
        # smoothing — the trans sensor is a projecting mass that flops during
        # extreme movement, and trans tolerates filtering far better than
        # pose. 0 = trans follows smooth_input_window (legacy).
        self.smooth_trans_window_ms_prop = self.add_property('smooth_trans_window_ms', widget_type='drag_float', default_value=50.0)
        self.smooth_trans_mode_prop = self.add_option(
            'smooth_trans_mode', widget_type='combo', default_value='average',
            tooltip='average: plain mean of the window, runs half a window late. line_fit: no lag at steady speed; use a window of about 120 ms')
        self.smooth_trans_mode_prop.widget.combo_items = ['average', 'line_fit']
        self.zmp_sg_window_prop = self.add_property('zmp_sg_window', widget_type='drag_int', default_value=0)
        # Savitzky-Golay acceleration window in ms (fps-scaled), replacing the
        # old acc_smooth_window frame count. A frame count changes duration
        # with the capture rate — 7 frames is 70 ms on Shadow at 100 Hz but
        # 58 ms at 120 and 117 at 60 — and dynamic torque sits directly
        # downstream, so the same movement produced different transients at
        # different rates (measured on CMU 120 vs 60 Hz: p99 differed 9%,
        # high-frequency content 39%). 0 = off. 70 reproduces the tuned
        # 7-frame window at Shadow's 100 Hz.
        self.acc_smooth_ms_prop = self.add_property('acc_smooth_ms', widget_type='drag_float', default_value=0.0)
        self.torque_smooth_window_prop = self.add_property('torque_smooth_window', widget_type='drag_int', default_value=0)

        # --- Coherence gate / adaptive front-end (popping response) ---
        # Masters + headline knobs only; the calibrated valve thresholds
        # (coh/env/abs lo-hi, smooth_ms) stay at SMPLProcessingOptions defaults.
        self.coherence_gate_enable_prop = self.add_option('coherence_gate_enable', widget_type='checkbox', default_value=False)
        self.coherence_gate_strength_prop = self.add_option('coherence_gate_strength', widget_type='drag_float', default_value=1.0)
        self.adaptive_frontend_prop = self.add_option('adaptive_frontend', widget_type='checkbox', default_value=False)
        self.adaptive_frontend_cutoff_lo_prop = self.add_option('adaptive_frontend_cutoff_lo', widget_type='drag_float', default_value=4.0)
        # Node defaults = validated live config (2026-07-11, popping_1 +
        # Eyes_Japan nail): Hill n=3/p50=0.15 @ strength 1, attack/release
        # 5/50 ms, cutoff_hi 30. Processor dataclass defaults stay
        # conservative (hill off, symmetric EMA) for the detector pipeline.
        self.adaptive_frontend_cutoff_hi_prop = self.add_option('adaptive_frontend_cutoff_hi', widget_type='drag_float', default_value=30.0)
        # Asymmetric gate EMA: fast attack opens the cutoff during a 1-2 frame
        # accent; slow release ramps down smoothly. -1 = symmetric (25 ms).
        self.coherence_gate_attack_prop = self.add_option('coherence_gate_attack_ms', widget_type='drag_float', default_value=5.0)
        self.coherence_gate_release_prop = self.add_option('coherence_gate_release_ms', widget_type='drag_float', default_value=50.0)
        # Hill sharpening of the 3-valve product: gate = p^n/(p^n+p50^n).
        # Decisive on real accents without strength-saturation's flicker
        # pass-through; use with strength=1. n=0 disables (legacy path).
        self.coherence_gate_hill_n_prop = self.add_option('coherence_gate_hill_n', widget_type='drag_float', default_value=3.0)
        self.coherence_gate_hill_p50_prop = self.add_option('coherence_gate_hill_p50', widget_type='drag_float', default_value=0.15)
        # Valve thresholds (soft-ramp lo→hi per valve; calibrated defaults).
        self.coherence_gate_coh_lo_prop = self.add_option('coherence_gate_coh_lo', widget_type='drag_float', default_value=0.7)
        self.coherence_gate_coh_hi_prop = self.add_option('coherence_gate_coh_hi', widget_type='drag_float', default_value=1.8)
        self.coherence_gate_env_lo_prop = self.add_option('coherence_gate_env_lo', widget_type='drag_float', default_value=0.30)
        self.coherence_gate_env_hi_prop = self.add_option('coherence_gate_env_hi', widget_type='drag_float', default_value=0.65)
        self.coherence_gate_abs_lo_prop = self.add_option('coherence_gate_abs_lo', widget_type='drag_float', default_value=400.0)
        self.coherence_gate_abs_hi_prop = self.add_option('coherence_gate_abs_hi', widget_type='drag_float', default_value=1000.0)

        
        # --- Spine Geometry ---
        self.use_s_curve_spine_prop = self.add_option('use_s_curve_spine', widget_type='checkbox', default_value=True)

        # The processor in a process of its own (remote_worker), so it neither
        # waits for nor delays the render loop.  Toggling rebuilds it.
        self.worker_prop = self.add_option('worker_process', widget_type='checkbox', default_value=True,
                                           callback=self._on_worker_changed)
        
        # Calibrated default for Subject_81: [0.0, -0.14, 0.05]


        self.processor = None
        self._rebuild_processor = False
        # Default config
        self.framerate = 60.0
        self.gender = 'neutral'
        self.betas = None
        
    def _to_array(self, d):
        d = any_to_array(d)
        return d

    def _on_total_mass_changed(self):
        self._rebuild_processor = True

    def _make_processor(self):
        """A new SMPLProcessor -- in a worker process if worker_process is on
        and one can be started -- replacing (and closing) any current one."""
        old, self.processor = self.processor, None
        kwargs = dict(framerate=self.framerate, betas=self.betas, gender=self.gender,
                      total_mass_kg=self.total_mass_prop() or 75.0, exact_mass=True,
                      model_path=os.path.dirname(os.path.abspath(__file__)))  # Use absolute path to dpg_system
        if isinstance(old, RemoteSMPLProcessor):
            if self.worker_prop() and old.alive:
                try:
                    old.recreate(**kwargs)
                    return old
                except Exception as e:
                    print(f'SMPLTorqueNode: worker rebuild failed ({e}); starting a new one')
            old.close()
        if self.worker_prop():
            remote = None
            try:
                remote = RemoteSMPLProcessor(**kwargs)
                remote.wait_ready()
                return remote
            except Exception as e:
                print(f'SMPLTorqueNode: worker process failed ({e}); running in-process')
                if remote is not None:
                    remote.close()
        return SMPLProcessor(**kwargs)

    def _on_worker_changed(self):
        # Rebuilt on the next frame, on the thread that runs the node.
        if self.processor is not None:
            self._rebuild_processor = True

    def custom_cleanup(self):
        if isinstance(self.processor, RemoteSMPLProcessor):
            self.processor.close()

    def _on_axis_perm_changed(self):
        if self.processor:
            self.processor.set_axis_permutation(self.axis_perm_prop())

    def _contact_places(self, up):
        """Where to draw each contact point, (30, 3), or None for: below the joint, on the floor."""
        return None

    def _reset_noise_stats(self):
        """Reset noise statistics for a new file evaluation."""
        if self.processor:
            self.processor.reset_noise_stats()

    def _reset_state(self):
        """Clear all per-frame streaming state — call when a new take/file
        begins so its first frame starts from a fresh processor (no cross-take
        seam, no adaptive-front-end normalisation carryover)."""
        if self.processor:
            self.processor.reset_physics_state()

    def _reset_floor(self):
        """Reset the adaptive floor height estimate back to the configured floor_height."""
        if self.processor:
            base_height = self.floor_height_prop() if hasattr(self, 'floor_height_prop') else 0.0
            self.processor._inferred_floor_height = base_height
            print(f"SMPLTorqueNode: Adaptive floor reset to {base_height:.3f}")

    def _get_structural_stream(self):
        est = getattr(self.processor, '_logodds_estimator', None) if self.processor else None
        return getattr(est, 'structural_stream', None) if est is not None else None


    def execute(self):
        # 1. Handle Config

        if self.config_input.fresh_input:
            cfg = self.config_input()
            if isinstance(cfg, dict):
                changed = False
                
                fr_key = None
                for k in ('motioncapture_framerate', 'mocap_framerate', 'framerate'):
                    if k in cfg:
                        fr_key = k
                        break
                if fr_key is not None:
                    fr = float(cfg[fr_key])
                    if fr != self.framerate:
                        self.framerate = fr
                        changed = True
                        
                if 'gender' in cfg:
                    g = str(cfg['gender'])
                    if g != self.gender:
                        self.gender = g
                        changed = True
                        
                if 'betas' in cfg:
                    b = self._to_array(cfg['betas'])
                    # Simple check
                    if self.betas is None or not np.array_equal(self.betas, b):
                        self.betas = b
                        changed = True

                if 'total_mass' in cfg:
                    mass = any_to_float(cfg['total_mass'])
                    if mass > 0 and abs(mass - (self.total_mass_prop() or 0.0)) > 1e-3:
                        self.total_mass_prop.set(mass)
                        changed = True
                
                # Re-init processor if needed
                if changed or self.processor is None:
                    self.processor = self._make_processor()
                    self._on_axis_perm_changed()
                    self._restore_max_torque_overrides()
                    
                    # Send updated limb lengths immediately upon config change
                    if hasattr(self.processor, 'skeleton_offsets'):
                         offsets = self.processor.skeleton_offsets # (24, 3)
                         lengths = np.linalg.norm(offsets, axis=-1) # (24,)
                         self.output_limb_lengths.send(lengths)
        
        # Ensure processor exists
        if self.processor is None or self._rebuild_processor:
             self._rebuild_processor = False
             self.processor = self._make_processor()
             self._on_axis_perm_changed()
             self._restore_max_torque_overrides()
             
             # Send initial limb lengths
             if hasattr(self.processor, 'skeleton_offsets'):
                 offsets = self.processor.skeleton_offsets
                 lengths = np.linalg.norm(offsets, axis=-1)
                 self.output_limb_lengths.send(lengths)

        # 2. Process Data
        if self.pose_input.fresh_input:
            pose = self._to_array(self.pose_input())
            trans = self.trans_input()
            if trans is None:
                trans = np.zeros(3)
            else:
                trans = self._to_array(trans)
                
            # Input format handling
            # SMPLProcessor expects (F, 24, 3) or (F, 24, 4) or flattened
            # DPG pose might be (22, 3) or (24, 3) or flattened
            
            # Helper to reshape if flattened [22*3] or [24*3]
            def reshape_pose_input(p_in):
                if p_in.ndim == 1:
                    if p_in.size == 72: # 24*3
                        return p_in.reshape(1, 24, 3)
                    elif p_in.size == 66: # 22*3 (missing hands?)
                        # Pad with identity/zeros.
                        p24 = np.zeros((1, 24, 3))
                        p24[0, :22, :] = p_in.reshape(22, 3)
                        return p24
                    elif p_in.size == 88: # 22*4 quats
                        # Pad to 24*4
                        p24 = np.zeros((1, 24, 4))
                        p24[:, :, 0] = 1.0 # Identity w=1
                        p24[0, :22, :] = p_in.reshape(22, 4)
                        return p24
                    elif p_in.size == 96: # 24*4
                        return p_in.reshape(1, 24, 4)
                    elif p_in.size == 156: # 52*3 SMPL-H / AMASS axis-angle
                        # Take SMPL body (first 24 joints); drop hand joints 24-51.
                        return p_in[:72].reshape(1, 24, 3)
                elif p_in.ndim == 2:
                    # (22, 3), (24, 3), (22, 4), (24, 4)
                    if p_in.shape[0] == 22:
                        # Pad to 24
                        if p_in.shape[1] == 3:
                            p24 = np.zeros((1, 24, 3))
                            p24[0, :22, :] = p_in
                            return p24
                        elif p_in.shape[1] == 4:
                            p24 = np.zeros((1, 24, 4))
                            p24[:, :, 0] = 1.0
                            p24[0, :22, :] = p_in
                            return p24
                    elif p_in.shape[0] == 24:
                        return p_in[np.newaxis, ...] # Add F dim
                return p_in

            pose = reshape_pose_input(pose)

            # Determine input type
            # Shape is now (F, 24, C)
            input_type = 'axis_angle'
            if pose.shape[-1] == 4:
                input_type = 'quat'
            
            # Process
            # Prepare Config
            options = SMPLProcessingOptions(
                input_type=input_type,
                return_quats=True,
                
                # Coordinates
                input_up_axis=self.up_axis_prop(),
                axis_permutation=self.processor.axis_permutation if hasattr(self.processor, 'axis_permutation') else None,
                quat_format=self.quat_format_prop(),
                
                # Physics
                dt=1.0/max(self.framerate, 1.0),
                add_gravity=self.add_gravity_prop(),
                enable_passive_limits=self.enable_passive_limits(),
                enable_apparent_gravity=self.enable_app_gravity_prop(),
                
                
                
                # Floor
                floor_enable=self.floor_enable_prop(),
                floor_height=self.floor_height_prop() if hasattr(self, 'floor_height_prop') else 0.0,
                floor_tolerance=self.floor_tol_prop() if hasattr(self, 'floor_tol_prop') else 0.15,

                contact_method=self.contact_method_prop() if hasattr(self, 'contact_method_prop') else 'logodds_valved',
                support_impact_caution=self.impact_caution_prop(),
                support_carry_speed=self.carry_speed_prop(),
                tracker_place=self.tracker_place_prop(),
                torque_method=self.torque_method_prop(),
                

                world_frame_dynamics=self.world_frame_dynamics_prop() if hasattr(self, 'world_frame_dynamics_prop') else False,
                com_pos_min_cutoff=self.com_pos_mc_prop() if hasattr(self, 'com_pos_mc_prop') else 8.0,
                com_pos_beta=self.com_pos_beta_prop() if hasattr(self, 'com_pos_beta_prop') else 0.05,
                com_vel_min_cutoff=self.com_vel_mc_prop() if hasattr(self, 'com_vel_mc_prop') else 3.0,
                com_vel_beta=self.com_vel_beta_prop() if hasattr(self, 'com_vel_beta_prop') else 0.05,
                com_acc_min_cutoff=self.com_acc_mc_prop() if hasattr(self, 'com_acc_mc_prop') else 2.0,
                com_acc_beta=self.com_acc_beta_prop() if hasattr(self, 'com_acc_beta_prop') else 0.8,
                smooth_input_window=self.smooth_input_window_prop() if hasattr(self, 'smooth_input_window_prop') else 0,
                smooth_trans_window_ms=self.smooth_trans_window_ms_prop() if hasattr(self, 'smooth_trans_window_ms_prop') else 0.0,
                smooth_trans_mode=self.smooth_trans_mode_prop(),
                zmp_sg_window=self.zmp_sg_window_prop() if hasattr(self, 'zmp_sg_window_prop') else 0,

                # Coherence gate / adaptive front-end (popping response)
                coherence_gate_enable=self.coherence_gate_enable_prop() if hasattr(self, 'coherence_gate_enable_prop') else False,
                coherence_gate_strength=self.coherence_gate_strength_prop() if hasattr(self, 'coherence_gate_strength_prop') else 1.0,
                adaptive_frontend=self.adaptive_frontend_prop() if hasattr(self, 'adaptive_frontend_prop') else False,
                adaptive_frontend_cutoff_lo=self.adaptive_frontend_cutoff_lo_prop() if hasattr(self, 'adaptive_frontend_cutoff_lo_prop') else 4.0,
                adaptive_frontend_cutoff_hi=self.adaptive_frontend_cutoff_hi_prop() if hasattr(self, 'adaptive_frontend_cutoff_hi_prop') else 18.0,
                coherence_gate_attack_ms=self.coherence_gate_attack_prop() if hasattr(self, 'coherence_gate_attack_prop') else -1.0,
                coherence_gate_release_ms=self.coherence_gate_release_prop() if hasattr(self, 'coherence_gate_release_prop') else -1.0,
                coherence_gate_hill_n=self.coherence_gate_hill_n_prop() if hasattr(self, 'coherence_gate_hill_n_prop') else 0.0,
                coherence_gate_hill_p50=self.coherence_gate_hill_p50_prop() if hasattr(self, 'coherence_gate_hill_p50_prop') else 0.15,
                coherence_gate_coh_lo=self.coherence_gate_coh_lo_prop() if hasattr(self, 'coherence_gate_coh_lo_prop') else 0.7,
                coherence_gate_coh_hi=self.coherence_gate_coh_hi_prop() if hasattr(self, 'coherence_gate_coh_hi_prop') else 1.8,
                coherence_gate_env_lo=self.coherence_gate_env_lo_prop() if hasattr(self, 'coherence_gate_env_lo_prop') else 0.30,
                coherence_gate_env_hi=self.coherence_gate_env_hi_prop() if hasattr(self, 'coherence_gate_env_hi_prop') else 0.65,
                coherence_gate_abs_lo=self.coherence_gate_abs_lo_prop() if hasattr(self, 'coherence_gate_abs_lo_prop') else 400.0,
                coherence_gate_abs_hi=self.coherence_gate_abs_hi_prop() if hasattr(self, 'coherence_gate_abs_hi_prop') else 1000.0,

                use_s_curve_spine=self.use_s_curve_spine_prop() if hasattr(self, 'use_s_curve_spine_prop') else True,

                enable_body_contacts=self.enable_body_contacts_prop() if hasattr(self, 'enable_body_contacts_prop') else False,

                enable_one_euro_filter=False,
                acc_smooth_window=0,
                acc_smooth_ms=self.acc_smooth_ms_prop() if hasattr(self, 'acc_smooth_ms_prop') else 0.0,
                torque_smooth_window=self.torque_smooth_window_prop() if hasattr(self, 'torque_smooth_window_prop') else 0,
                smooth_contact_forces=False,
                enable_velocity_gate=False,
                
                # Log-odds evidence streams
                logodds_enable_height=self.lo_height_prop() if hasattr(self, 'lo_height_prop') else True,
                logodds_enable_kinematic=self.lo_kinematic_prop() if hasattr(self, 'lo_kinematic_prop') else True,
                logodds_enable_structural=self.lo_structural_prop() if hasattr(self, 'lo_structural_prop') else True,
                logodds_enable_divergence=self.lo_divergence_prop() if hasattr(self, 'lo_divergence_prop') else True,
                logodds_enable_touchdown=self.lo_touchdown_prop() if hasattr(self, 'lo_touchdown_prop') else False,
                # Stream weights
                logodds_weight_height=self.lo_w_height_prop() if hasattr(self, 'lo_w_height_prop') else 1.0,
                logodds_weight_kinematic=self.lo_w_kinematic_prop() if hasattr(self, 'lo_w_kinematic_prop') else 0.5,
                logodds_weight_structural=self.lo_w_structural_prop() if hasattr(self, 'lo_w_structural_prop') else 1.0,
                logodds_weight_divergence=self.lo_w_divergence_prop() if hasattr(self, 'lo_w_divergence_prop') else 1.0,
                logodds_weight_touchdown=self.lo_w_touchdown_prop() if hasattr(self, 'lo_w_touchdown_prop') else 1.0,
                # Accumulator
                logodds_decay_rate=self.lo_decay_rate_prop() if hasattr(self, 'lo_decay_rate_prop') else 0.90,
                logodds_struct_force_ema_alpha=self.lo_struct_force_ema_alpha_prop() if hasattr(self, 'lo_struct_force_ema_alpha_prop') else 1.0,
                # Effort-relief prior (default off)
                logodds_fe_relief_enable=self.fe_relief_enable_prop() if hasattr(self, 'fe_relief_enable_prop') else False,
                logodds_fe_relief_strain_threshold=self.fe_relief_strain_threshold_prop() if hasattr(self, 'fe_relief_strain_threshold_prop') else 25.0,
                logodds_struct_relief_logodds=self.struct_relief_logodds_prop() if hasattr(self, 'struct_relief_logodds_prop') else 0.3,
            )
            
            # Process
            try:
                res = self.processor.process_frame(pose, trans, options)
                
                # Output Torques: (F, 22) -> (22) if F=1
                # Output Inertias: (22,)
                
                # torques = res['torques'] # REMOVED
                inertias = res['inertias']
                efforts_dyn = res.get('efforts_dyn', np.zeros_like(inertias)) 
                efforts_grav = res.get('efforts_grav', np.zeros_like(inertias))
                efforts_net = res.get('efforts_net', np.zeros_like(inertias))
                
                # Vectors
                # If key missing in older processor versions (shouldn't happen), fallback to zeros
                torques_vec = res.get('torques_vec', np.zeros((inertias.shape[0], 24, 3)))
                torques_grav_vec = res.get('torques_grav_vec', np.zeros((inertias.shape[0], 24, 3)))
                torques_passive_vec = res.get('torques_passive_vec', np.zeros((inertias.shape[0], 24, 3)))
                
                # CoM / ZMP
                com_out = getattr(self.processor, 'current_com', np.zeros((inertias.shape[0], 3)))
                zmp_out = getattr(self.processor, 'current_zmp', np.zeros((inertias.shape[0], 3)))
                
                if inertias.shape[0] == 1:
                    # torques = torques[0] # REMOVED
                    efforts_dyn = efforts_dyn[0]
                    efforts_grav = efforts_grav[0]
                    efforts_net = efforts_net[0]
                    com_out = com_out[0] if com_out.ndim > 1 else com_out
                    zmp_out = zmp_out[0] if zmp_out.ndim > 1 else zmp_out
                    inertias = inertias[0]
                    torques_vec = torques_vec[0] # (24, 3)
                    torques_grav_vec = torques_grav_vec[0]
                    torques_passive_vec = torques_passive_vec[0]
                    
                # Zero Root Torque if requested
                if self.zero_root_torque():
                     # Send original root torque (scalar) before zeroing vectors
                     root_val = np.linalg.norm(torques_vec[0])
                     self.output_root.send(root_val)
                    
                     # Zero out index 0
                     inertias = inertias.copy()
                     inertias[0] = 0.0
                     
                     efforts_dyn = efforts_dyn.copy()
                     efforts_dyn[0] = 0.0
                     
                     efforts_grav = efforts_grav.copy()
                     efforts_grav[0] = 0.0
                     
                     efforts_net = efforts_net.copy()
                     efforts_net[0] = 0.0
                     
                     torques_vec = torques_vec.copy()
                     torques_vec[0] = np.zeros(3)
                     
                     torques_grav_vec = torques_grav_vec.copy()
                     torques_grav_vec[0] = np.zeros(3)

                # self.torques_output.send(torques) - Removed

                self.combined_effort_output.send(efforts_net)

                gate = getattr(self.processor, '_cg_gate', None)
                if gate is not None:
                    self.coherence_gate_output.send(gate)

                if 'torques_dyn_vec' in res:
                    self.output_torque_vectors.send(torques_vec)

                if 'inertias' in res:
                    self.inertia_output.send(inertias)

                if 'torques_dyn_vec' in res:
                    t_dyn = res['torques_dyn_vec']
                    if t_dyn.shape[0] == 1:
                        # Unpack if batch=1 (J,3)
                        self.dynamic_torque_vec_output.send(t_dyn[0])
                    else:
                        self.dynamic_torque_vec_output.send(t_dyn)

                self.gravity_torque_vec_output.send(torques_grav_vec)
                self.passive_torque_vec_output.send(torques_passive_vec)


                if 'positions' in res:
                     pos = res['positions']
                     if pos.shape[0] == 1:
                         pos = pos[0] # (24, 3)
                     self.output_positions.send(pos)
                

                     
                press_out = getattr(self.processor, 'contact_mass', None)
                if press_out is not None:
                     if press_out.ndim > 1:
                         press_out = press_out.flatten()
                     self.contact_mass_output.send(press_out)
                     
                self.output_com.send(com_out)
                self.output_zmp.send(zmp_out)
                
                # Send inferred floor level
                floor_level = getattr(self.processor, '_inferred_floor_height', None)
                if floor_level is not None:
                    self.floor_level_output.send(float(floor_level))
                
                # Send noise statistics
                noise_score = self.processor.get_noise_score()
                noise_report = self.processor.get_noise_report()
                self.noise_score_output.send(noise_score)
                self.noise_report_output.send(noise_report)
                

                
                # Frame evaluator outputs
                if 'frame_eval' in res:
                    fe = res['frame_eval']
                    self.frame_eval_forces_output.send(fe.force_array)
                    self.frame_eval_necessity_output.send(fe.necessity_array)
                    # ZMP as 3D point on the floor
                    zmp_3d = np.zeros(3)
                    up = 1 if self.up_axis_prop() == 'Y' else 2
                    plane = [0, 2] if up == 1 else [0, 1]
                    zmp_2d = fe.zmp_approx
                    if zmp_2d is not None and not np.any(np.isnan(zmp_2d)):
                        zmp_3d[plane[0]] = zmp_2d[0]
                        zmp_3d[plane[1]] = zmp_2d[1]
                    floor_h = getattr(self.processor, '_inferred_floor_height', 0.0)
                    zmp_3d[up] = floor_h if floor_h is not None else 0.0
                    self.frame_eval_zmp_output.send(zmp_3d)


                # Active contact points: [[x, y, z, force], ...]
                up = 1 if self.up_axis_prop() == 'Y' else 2
                floor_h = getattr(self.processor, '_inferred_floor_height', 0.0)
                cp = getattr(self.processor, 'contact_mass', None)
                if cp is not None and cp.size > 0:
                    forces = cp[-1] if cp.ndim == 2 else cp
                elif 'frame_eval' in res:
                    forces = res['frame_eval'].force_array
                else:
                    forces = None
                
                world_pos_30 = getattr(self.processor, 'last_world_pos', None)
                if forces is not None and world_pos_30 is not None and world_pos_30.size > 0:
                    last_frame_pos = world_pos_30[-1] if world_pos_30.ndim == 3 else world_pos_30
                    thresh = float(self.contact_force_threshold_prop())
                    floor_h_val = float(floor_h) if floor_h is not None else 0.0
                    n = min(len(forces), last_frame_pos.shape[0])
                    places = self._contact_places(up)
                    active = []
                    for j in range(n):
                        f_j = float(forces[j])
                        if f_j > thresh:
                            p = last_frame_pos[j]
                            xyz = [float(p[0]), float(p[1]), float(p[2])]
                            xyz[up] = floor_h_val
                            if places is not None:
                                xyz = [float(v) for v in places[j]]
                            active.append([xyz[0], xyz[1], xyz[2], f_j])
                    self.contact_points_output.send(np.array(active) if active else np.zeros((0, 4)))
            
            except WorkerDied as e:
                # A new processor on the next frame (its filters start afresh).
                print(f"SMPLTorqueNode: {e}; restarting it")
                self._rebuild_processor = True
            except Exception as e:
                # Catch processing errors (e.g. shape mismatch on first frame)
                print(f"SMPLTorqueNode Error: {e}")
                import traceback
                traceback.print_exc()
                pass



    def print_max_torque(self, message='', args=[]):
        max = self.processor.max_torque_array
        print(max)

    def set_max_torque_handler(self, message='', args=[]):
        """
        Handler for 'set_max_torque' message.
        Expected args: 
        1. [joint_name_filter, value] where value is float or list of 3 floats.
        2. [(24,3) numpy array] -> Sets full profile.
        3. [(24,) numpy array] -> Sets full profile (isotropic).
        """
        if self.processor is None:
            return
            
        # Case 1: Direct Array Payload (Single Argument)
        if len(args) == 1 and isinstance(args[0], np.ndarray):
            arr = args[0]
            if arr.shape == (24, 3) or arr.shape == (24, 1) or arr.shape == (24,):
                # --- Persistence Logic for Arrays (Biometric Back-Projection + Heuristic) ---
                # Strategy: 
                # 1. Analyze Input attributes against Defaults.
                # 2. If Input matches Default BUT we have a saved override, prefer the Override (Heuristic).
                # 3. Construct "Effective Array" that merges Input and Overrides.
                # 4. Apply Effective Array to Processor.
                
                defaults = self.processor._compute_max_torque_profile()
                effective_arr = arr.copy() # Start with input
                
                # Function to ensure we have a vector for math
                def to_vec(v):
                    v = np.array(v, dtype=float)
                    if v.ndim == 0: return np.full(3, v)
                    if v.shape == (1,): return np.full(3, v[0])
                    return v

                # Capture valid joint indices for mapping
                # We need to apply logic per Biometric Group
                
                # Copy old ratios to reference during decision making
                old_ratios = getattr(self, 'torque_ratios', {}).copy()
                new_ratios = {}
                
                overrides_applied = 0
                
                for k in defaults:
                    default_vec = to_vec(defaults[k])
                    
                    # Find ALL joint indices belonging to this group
                    # e.g., 'knee' -> left_knee_idx, right_knee_idx
                    indices = []
                    for i, name in enumerate(self.processor.joint_names):
                        if k in name:
                            indices.append(i)
                            
                    if not indices: continue
                    
                    # Check the First representative for logic (assuming isotropic input for the group if from biometric source)
                    # If input array varies with group (e.g. left knee != right knee), this logic is imperfect but sufficient for biometric groups.
                    rep_idx = indices[0]
                    val_vec = arr[rep_idx]
                    
                    # --- Heuristic Check ---
                    is_default = np.allclose(val_vec, default_vec, rtol=1e-3, atol=1e-3)
                    
                    has_override = False
                    start_ratio = 1.0
                    if k in old_ratios:
                        start_ratio = old_ratios[k]
                        if not np.allclose(start_ratio, 1.0, rtol=1e-3, atol=1e-3):
                            has_override = True
                            
                    final_ratio = 1.0
                    
                    if is_default and has_override:
                        # IGNORE Reset. Restore Override.
                        # Calculate restored value based on CURRENT default (which is what we are comparing against)
                        restored_val = default_vec * start_ratio
                        
                        # Apply to Effective Array (All indices in group)
                        for idx in indices:
                            effective_arr[idx] = restored_val
                            
                        # Keep Old Ratio
                        final_ratio = start_ratio
                        overrides_applied += 1
                        
                    else:
                        # Accept Input (New Custom or Confirmed Default)
                        final_ratio = val_vec / (default_vec + 1e-6)
                        # No change to effective_arr needed (it has input value)
                        
                    # Store
                    new_ratios[k] = final_ratio
                    
                # 1. Apply Effective Array
                self.processor.set_full_max_torque_profile(effective_arr)
                
                # 2. Persist Ratios
                self.torque_ratios = new_ratios
                
                if overrides_applied > 0:
                    print(f"SMPLTorqueNode: Array Input processed. Preserved {overrides_applied} custom overrides against default reset.")
                # else:
                #     print(f"SMPLTorqueNode: Array Input processed. No overrides active or Input was non-default.")
                
                return
                        
                print(f"SMPLTorqueNode: Persisted array settings via {len(self.torque_ratios)} biometric groups.")
                return
            else:
                 print(f"SMPLTorqueNode: Invalid max torque array shape {arr.shape}. Expected (24, 3) or (24,).")
                 return

        # Case 2: Standard [Filter, Value]
        if len(args) >= 2:
            joint_filter = str(args[0])
            try:
                # Value might be float, list, or numpy array
                val = args[1]
                # count = self.processor.set_max_torque(joint_filter, val) # MOVED BELOW CHECK
                
                # --- Persistence Logic (Scaling) ---
                # Calculate ratio relative to current biometric default
                defaults = self.processor._compute_max_torque_profile()
                
                # Function to ensure we have a vector for math
                def to_vec(v):
                    v = np.array(v, dtype=float)
                    if v.ndim == 0: return np.full(3, v)
                    if v.shape == (1,): return np.full(3, v[0])
                    return v

                val_vec = to_vec(val)
                
                # Check which keys were updated
                # Logic mirrors SMPLProcessor.set_max_torque: `if joint_filter in k:`
                for k in defaults:
                    if joint_filter in k:
                        # Calculate Ratio
                        default_vec = to_vec(defaults[k])
                        
                        # --- Heuristic: Default Rejection ---
                        # If the incoming value 'val_vec' matches 'default_vec', AND we already have a custom override,
                        # we assume this is a 'System Reset' (e.g. from file loader) and ignore it to preserve user intent.
                        
                        is_default = np.allclose(val_vec, default_vec, rtol=1e-3, atol=1e-3)
                        
                        existing_ratio = 1.0
                        if hasattr(self, 'torque_ratios') and k in self.torque_ratios:
                             # Check if existing ratio is non-trivial from 1.0 vector
                             r = self.torque_ratios[k] # vector
                             if not np.allclose(r, 1.0, rtol=1e-3, atol=1e-3):
                                 existing_ratio = 2.0 # Just a flag that it's "Custom"
                        
                        if is_default and existing_ratio != 1.0:
                             print(f"SMPLTorqueNode: Ignoring reset to default for '{k}' because custom override is active.")
                             # Skip update!
                             # But wait, set_max_torque was ALREADY called above!
                             # We need to perform this check BEFORE calling set_max_torque.
                             continue
                        
                        # Calculate Ratio
                        ratio = val_vec / (default_vec + 1e-6)
                        
                        # Store intent
                        if not hasattr(self, 'torque_ratios'): self.torque_ratios = {}
                        self.torque_ratios[k] = ratio
                        # print(f"Stored Max Torque Ratio for '{k}': {ratio}")
                
                # --- APPLY Update (Moved below check) ---
                # We can't use the simple 'count = processor.set_max_torque' because we might skip some keys.
                # However, set_max_torque applies to ALL matching keys.
                # If we want to selectively skip, we might differ from processor logic.
                # But typically 'joint_filter' maps to specific joints.
                # If the heuristic triggers, it usually triggers for ALL joints in the filter (if filter is broad and defaults match).
                
                # Let's Refactor: Call set_max_torque ONLY if we didn't skip everything?
                # Or better: Iterate keys and call set_max_torque per key if valid.
                
                count = 0
                for k in defaults:
                    if joint_filter in k:
                         default_vec = to_vec(defaults[k])
                         is_default = np.allclose(val_vec, default_vec, rtol=1e-3, atol=1e-3)
                         
                         has_override = False
                         if hasattr(self, 'torque_ratios') and k in self.torque_ratios:
                             r = self.torque_ratios[k]
                             if not np.allclose(r, 1.0, rtol=1e-3, atol=1e-3):
                                 has_override = True
                                 
                         if is_default and has_override:
                             print(f"SMPLTorqueNode: Ignoring reset to default for '{k}' (Override Active).")
                             continue
                         
                         # Apply Update
                         self.processor.set_max_torque(k, val)
                         count += 1
                         
                         # Update Storage
                         ratio = val_vec / (default_vec + 1e-6)
                         if not hasattr(self, 'torque_ratios'): self.torque_ratios = {}
                         self.torque_ratios[k] = ratio

                if count > 0:
                    print(f"SMPLTorqueNode: Updated max torque for {count} joints matching '{joint_filter}' to {val}")
                else:
                    if count == 0:
                         print(f"SMPLTorqueNode: No update performed (filtered or rejected).")
            except ValueError:
                print(f"SMPLTorqueNode: Invalid torque value '{args[1]}'")
                
            except Exception as e:
                print(f"SMPLTorqueNode: Error updating torque: {e}")
                import traceback
                traceback.print_exc()
                pass

    def _restore_max_torque_overrides(self):
        """
        Re-applies user Max Torque settings by scaling current defaults by stored Ratios.
        """
        if hasattr(self, 'torque_ratios') and self.torque_ratios and self.processor:
            defaults = self.processor._compute_max_torque_profile()
            count = 0
            for k, ratio in self.torque_ratios.items():
                if k in defaults:
                    default_val = defaults[k]
                    # Ensure Vector for safe math
                    v_def = np.array(default_val, dtype=float)
                    if v_def.ndim == 0: v_def = np.full(3, v_def)
                    elif v_def.size == 1: v_def = np.full(3, v_def.item())
                    
                    new_val = v_def * ratio
                    self.processor.set_max_torque(k, new_val)
                    count += 1
            if count > 0:
                 print(f"SMPLTorqueNode: Restored max torque for {count} joint groups based on biometric scaling.")


class SMPLBetaEditorNode(Node):
    """Node for manually tuning SMPL betas and outputting a config dict for smpl_torque."""

    # Semantic labels for beta components (from SMPL-H PCA analysis)
    BETA_LABELS = [
        'beta_0 size',       # Overall body scale (dominant)
        'beta_1 weight',     # Girth; NEGATIVE is heavier. Do not rename: patches find it by name
        'beta_2 arm_ratio',  # Arm length relative to body
        'beta_3 leg_ratio',  # Leg length relative to body
        'beta_4',
        'beta_5 upper lower',
        'beta_6',
        'beta_7 torso length',
        'beta_8 shoulders',
        'beta_9 breadth',
    ]

    @staticmethod
    def factory(name, data, args=None):
        node = SMPLBetaEditorNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)

        # Beta properties (all 10)
        self.beta_props = []
        for i in range(10):
            prop = self.add_property(self.BETA_LABELS[i], widget_type='slider_float', width=100, default_value=0.0, min=-5,  max=5, callback=self._on_param_changed,
                                     tooltip='Negative is heavier, positive is lighter.' if i == 1 else None)
            self.beta_props.append(prop)

        # Body parameters
        self.gender_prop = self.add_property('gender', widget_type='combo', default_value='neutral', callback=self._on_gender_changed)
        self.gender_prop.widget.combo_items = ['male', 'female', 'neutral']
        self.total_mass_prop = self.add_property('total_mass', widget_type='drag_float', default_value=75.0, callback=self._on_param_changed)

        # Weight and height of the shape itself; total_mass is what it should weigh
        self.shape_status = self.add_status('')
        self.solve_weight_button = self.add_input('solve weight', widget_type='button', callback=self._solve_weight)

        # Optional input: full 10-element beta array overrides properties
        self.betas_input = self.add_input('betas_in', callback=self._on_betas_received)

        # Reset / Save / Load buttons
        self.reset_input = self.add_input('reset', widget_type='button', callback=self._reset_betas)
        self.save_input = self.add_input('save', widget_type='button', callback=self._save_betas)
        self.load_input = self.add_input('load', widget_type='button', callback=self._load_betas)

        # File path option (used by save/load if set, otherwise opens file dialog)
        self.file_path_option = self.add_option('file_path', widget_type='text_input', width=200, default_value='')

        # Solve-for-β1 controls: hold limb lengths fixed while changing weight.
        # The first solve snapshots current betas as the limb-length reference;
        # later solves reuse it so repeated runs don't drift.
        self.solve_target_b1 = self.add_property('solve_target β1', widget_type='drag_float',
                                                 default_value=0.0)
        self.solve_reg = self.add_option('solve_reg', widget_type='drag_float', default_value=1e-4)
        self.solve_button = self.add_input('solve β1', widget_type='button', callback=self._solve_beta1)
        self.clear_ref_button = self.add_input('clear solve ref', widget_type='button',
                                               callback=self._clear_solve_reference)
        self._solve_reference_betas = None
        self._smpl_model_cache = None
        self._smpl_model_cache_gender = None

        # Outputs
        self.config_output = self.add_output('config')
        self.betas_output = self.add_output('betas')
        self.limb_lengths_output = self.add_output('limb_lengths')

    # --- Preset Support ---
    def get_preset_state(self):
        """Return current state for the presets node."""
        preset = {}
        preset['betas'] = self._get_betas_array().tolist()
        preset['gender'] = self.gender_prop()
        preset['total_mass'] = self.total_mass_prop()
        return preset

    def set_preset_state(self, preset):
        """Restore state from a preset dict."""
        if 'betas' in preset:
            b = preset['betas']
            if isinstance(b, (list, np.ndarray)):
                b = np.array(b).flatten()
                for i in range(min(len(b), 10)):
                    self.beta_props[i].widget.set(float(b[i]))
        if 'gender' in preset:
            self.gender_prop.widget.set(preset['gender'])
        if 'total_mass' in preset:
            self.total_mass_prop.widget.set(float(preset['total_mass']))
        self._recompute_and_send()

    # --- Save / Load ---
    def _get_save_path(self):
        """Return file path from option, or None to trigger file dialog."""
        path = self.file_path_option()
        if path and str(path).strip():
            p = str(path).strip()
            if not p.endswith('.npy'):
                p += '.npy'
            return p
        return None

    def _save_betas(self):
        """Save betas + gender + mass to a numpy file."""
        path = self._get_save_path()
        if path:
            self._do_save(path)
        else:
            SaveDialog(self, callback=self._save_file_callback, extensions=['.npy'],
                       default_filename='betas.npy')

    def _save_file_callback(self, save_path):
        """Native save dialog callback."""
        if save_path:
            if not save_path.endswith('.npy'):
                save_path += '.npy'
            self._do_save(save_path)

    def _do_save(self, path):
        """Write betas, gender, and mass to a .npy file."""
        try:
            betas = self._get_betas_array()
            data = {
                'betas': betas,
                'gender': self.gender_prop(),
                'total_mass': float(self.total_mass_prop()),
            }
            np.save(path, data)
            print(f"SMPLBetaEditorNode: Saved betas to {path}")
        except Exception as e:
            print(f"SMPLBetaEditorNode: Error saving betas: {e}")

    def _load_betas(self):
        """Load betas + gender + mass from a numpy file."""
        path = self._get_save_path()
        if path and os.path.exists(path):
            self._do_load(path)
        else:
            LoadDialog(self, callback=self._load_file_callback, extensions=['.npy'])

    def _load_file_callback(self, load_path):
        """Native load dialog callback."""
        if load_path:
            self._do_load(load_path)

    def _do_load(self, path):
        """Read betas, gender, and mass from a .npy file."""
        try:
            data = np.load(path, allow_pickle=True).item()
            if 'betas' in data:
                b = np.array(data['betas']).flatten()
                for i in range(min(len(b), 10)):
                    self.beta_props[i].widget.set(float(b[i]))
            if 'gender' in data:
                self.gender_prop.widget.set(data['gender'])
            if 'total_mass' in data:
                self.total_mass_prop.widget.set(float(data['total_mass']))
            self._solve_reference_betas = None
            self._recompute_and_send()
            print(f"SMPLBetaEditorNode: Loaded betas from {path}")
        except Exception as e:
            print(f"SMPLBetaEditorNode: Error loading betas: {e}")

    def _reset_betas(self):
        for prop in self.beta_props:
            prop.widget.set(0.0)
        self._solve_reference_betas = None
        self._recompute_and_send()

    def custom_create(self, from_file):
        if not from_file:
            self._recompute_and_send()

    def load_custom(self, container):
        """Properties are now restored; defer output until links are connected."""
        pass

    def post_load_callback(self):
        """Called after all links are wired — send restored state to connected nodes."""
        self._recompute_and_send()

    def _get_betas_array(self):
        """Assemble a 10-element betas array from the property widgets."""
        betas = np.zeros(10)
        for i, prop in enumerate(self.beta_props):
            betas[i] = prop()
        return betas

    def _on_betas_received(self):
        """When a full betas array or config dict arrives via input, update the property widgets."""
        raw = self.betas_input()
        if raw is None:
            return
        if isinstance(raw, dict):
            if 'betas' in raw:
                b = any_to_array(raw['betas']).flatten()
                for i in range(min(len(b), 10)):
                    self.beta_props[i].widget.set(float(b[i]))
            if 'gender' in raw:
                self.gender_prop.widget.set(str(raw['gender']).strip().strip("'\""))
            if 'total_mass' in raw:
                self.total_mass_prop.widget.set(float(raw['total_mass']))
        else:
            b = any_to_array(raw).flatten()
            for i in range(min(len(b), 10)):
                self.beta_props[i].widget.set(float(b[i]))
        self._solve_reference_betas = None
        self._recompute_and_send()

    def _on_param_changed(self):
        """Any property changed — recompute and send."""
        self._recompute_and_send()

    def _recompute_and_send(self):
        """Recompute limb properties and send config + limb lengths."""
        betas = self._get_betas_array()
        gender = self.gender_prop()
        total_mass = self.total_mass_prop()

        # Build config dict (matches smpl_torque config input format)
        config = {
            'betas': betas,
            'gender': gender,
            'total_mass': float(total_mass),
        }
        self.config_output.send(config)

        # Send raw betas array
        self.betas_output.send(betas.copy())
        self._show_shape(betas, gender)

        # Compute limb lengths using SMPLProcessor
        try:
            processor = SMPLProcessor(
                framerate=60.0,
                betas=betas,
                gender=gender,
                total_mass_kg=total_mass,
                model_path=os.path.dirname(os.path.abspath(__file__))
            )
            lengths = processor.limb_data.get('lengths', {})
            masses = processor.limb_data.get('masses', {})

            result = {
                'lengths': lengths,
                'masses': masses,
                'total_mass_scaled': float(total_mass),    # no longer scaled; kept for patches that read it
            }
            offsets = processor.limb_data.get('offsets')
            if offsets is not None:
                result['offsets'] = offsets
            self.limb_lengths_output.send(result)
        except Exception as e:
            print(f"SMPLBetaEditorNode: Error computing limb properties: {e}")

    def _shape_space(self, gender):
        from dpg_system.betas_from_video import smplh_space
        from dpg_system.smplh_models import smplh_gender_tag
        return smplh_space(smplh_gender_tag(gender, os.path.dirname(os.path.abspath(__file__))).lower())

    def _show_shape(self, betas, gender):
        """Show what a body of this shape would weigh, from its volume."""
        try:
            from dpg_system.betas_from_video import body_height, body_weight
            space = self._shape_space(gender)
            surface = space.surface(betas)
            self.shape_status.set('shape: %.1f kg, %.1f cm' % (body_weight(surface, space.faces),
                                                               body_height(surface) * 100))
        except Exception as e:
            self.shape_status.set('no weight estimate: ' + str(e))

    def _on_gender_changed(self):
        # The same betas are another body now, so its bones are not a reference
        self._solve_reference_betas = None
        self._recompute_and_send()

    def _solve_weight(self):
        """Change the girth until the shape weighs total_mass, holding the
        reference's bone lengths and height."""
        try:
            from dpg_system.betas_from_video import solve_for_weight
            reference = self._solve_reference_betas
            if reference is None:
                reference = self._get_betas_array().copy()
            betas = solve_for_weight(self._shape_space(self.gender_prop()), reference,
                                     float(self.total_mass_prop()), reg=float(self.solve_reg()))
            if np.abs(betas).max() > 5.0:
                raise ValueError('%g kg is out of range for these bones' % self.total_mass_prop())
        except Exception as e:
            self.shape_status.set(str(e))
            return
        self._solve_reference_betas = reference
        for i in range(10):
            self.beta_props[i].widget.set(float(betas[i]))
        self.solve_target_b1.widget.set(float(betas[1]))
        self._recompute_and_send()

    def _clear_solve_reference(self):
        """Forget the captured limb-length reference; next solve will recapture."""
        self._solve_reference_betas = None
        print("SMPLBetaEditorNode: cleared solve reference")

    def _get_smpl_model(self, gender):
        """Cache one smplx model per gender so repeated solves don't reload."""
        if self._smpl_model_cache is not None and self._smpl_model_cache_gender == gender:
            return self._smpl_model_cache
        from dpg_system.smpl_utilities.solve_betas_for_weight import load_smpl_model
        model_path = os.path.dirname(os.path.abspath(__file__))
        self._smpl_model_cache = load_smpl_model(gender, model_path)
        self._smpl_model_cache_gender = gender
        return self._smpl_model_cache

    def _solve_beta1(self):
        """Hold limb lengths fixed (from the reference) and fit the other 9 betas
        so β1 lands at solve_target β1. First call snapshots current betas as
        the reference; subsequent calls reuse it to avoid drift."""
        try:
            from dpg_system.smpl_utilities.solve_betas_for_weight import solve
        except Exception as e:
            print(f"SMPLBetaEditorNode: solver import failed: {e}")
            return

        if self._solve_reference_betas is None:
            self._solve_reference_betas = self._get_betas_array().copy()
            print(f"SMPLBetaEditorNode: captured solve reference "
                  f"(β = {np.round(self._solve_reference_betas, 3).tolist()})")

        gender = self.gender_prop()
        target_b1 = float(self.solve_target_b1())
        reg = float(self.solve_reg())

        try:
            model = self._get_smpl_model(gender)
        except Exception as e:
            print(f"SMPLBetaEditorNode: failed to load SMPL model: {e}")
            return

        try:
            new_betas, target_lengths, final_lengths = solve(
                self._solve_reference_betas, target_b1, model, reg=reg, verbose=False)
        except Exception as e:
            print(f"SMPLBetaEditorNode: solve failed: {e}")
            return

        max_err = float(np.max(np.abs(final_lengths - target_lengths)))
        rms_err = float(np.sqrt(np.mean((final_lengths - target_lengths) ** 2)))
        print(f"SMPLBetaEditorNode: solved β1={target_b1:+.3f}  "
              f"max bone Δ={max_err*1000:.1f}mm  rms={rms_err*1000:.1f}mm")

        for i in range(10):
            self.beta_props[i].widget.set(float(new_betas[i]))
        self._recompute_and_send()

    def execute(self):
        """Triggered by betas_in input if it has triggers_execution."""
        if self.betas_input.fresh_input:
            self._on_betas_received()


class ShadowToSMPLNode(Node):
    """
    Converts raw Shadow mocap data (37 joints) to SMPL format (22 joints).

    Input:  37 local quaternions (wxyz) from Shadow suit.
            37 positions (Y-up) — positions[4] is extracted as root translation.
    Output: 22x4 quaternions (wxyz) or 22x3 axis-angle in SMPL joint order.

    Uses the same translation process as
    smpl_utilities/shadow_to_smpl_aligned.py: local quaternions are copied
    directly per joint, fixed parent-frame bind-pose offsets correct Shadow's
    slightly bent-elbow / shoulder-roll T-pose against SMPL's flat T-pose, and
    a Y-up → Z-up rotation is applied to the root orientation and translation
    only.  (The earlier change-of-basis conjugation q_smpl = C·q·C⁻¹ rotated
    collars/shoulders off-axis and has been removed.)
    """

    # Bind-pose offsets between Shadow's rest pose and SMPL's rest pose,
    # keyed by SMPL joint index (wxyz).  Shadow's T-pose has slightly bent
    # elbows and a hair of shoulder roll, so a direct copy of the local quat
    # at rest over-extends the SMPL elbows; these are pre-multiplied in the
    # parent's local frame.  Measured by matching T-pose renderings via the
    # pose_adjust node.  Mirrors _BIND_OFFSETS_WXYZ in shadow_to_smpl_aligned.py.
    _BIND_OFFSETS_WXYZ = {
        13: [1.0, 0.0,  0.025, 0.0],  # left_collar
        14: [1.0, 0.0, -0.025, 0.0],  # right_collar
        16: [1.0, 0.0, -0.050, 0.0],  # left_shoulder
        17: [1.0, 0.0,  0.050, 0.0],  # right_shoulder
        18: [1.0, 0.0, -0.100, 0.0],  # left_elbow
        19: [1.0, 0.0,  0.100, 0.0],  # right_elbow
        20: [1.0, 0.0,  0.050, 0.0],  # left_wrist
        21: [1.0, 0.0, -0.050, 0.0],  # right_wrist
    }

    @staticmethod
    def factory(name, data, args=None):
        return ShadowToSMPLNode(name, data, args)

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)

        self.pose_input = self.add_input('pose', triggers_execution=True)
        self.positions_input = self.add_input('positions')
        self.config_input = self.add_input('config')

        self.output_format_prop = self.add_property('output_format', widget_type='combo', default_value='quaternions')
        self.output_format_prop.widget.combo_items = ['quaternions', 'axis_angle']
        self.output_up_axis_prop = self.add_property('output_up_axis', widget_type='combo', default_value='Z-up')
        self.output_up_axis_prop.widget.combo_items = ['Y-up', 'Z-up']
        self.floor_height_prop = self.add_property('floor_height', widget_type='drag_float', default_value=0.0)

        self.pose_output = self.add_output('pose')
        self.trans_output = self.add_output('trans')

        self._warned_no_positions = False

        # Fixed parent-frame bind-pose offsets (SMPL index → Rotation), built
        # once from _BIND_OFFSETS_WXYZ.  These do not depend on betas/gender.
        self._bind_offsets = {
            j: Rotation.from_quat(q, scalar_first=True)
            for j, q in self._BIND_OFFSETS_WXYZ.items()
        }

    def execute(self):
        # The 'config' input (betas/gender) no longer affects the translation:
        # the bind-pose offsets are fixed constants.  Drain it so it doesn't
        # accumulate, but it has no effect on the output.
        if self.config_input.fresh_input:
            _ = self.config_input()

        if not self.pose_input.fresh_input:
            return

        raw_pose = self.pose_input()
        if raw_pose is None:
            return

        shadow_data = any_to_array(raw_pose)

        # Reshape flattened input
        if shadow_data.ndim == 1:
            if shadow_data.size == 37 * 4:
                shadow_data = shadow_data.reshape(37, 4)
            elif shadow_data.size == 20 * 4:
                shadow_data = shadow_data.reshape(20, 4)
            else:
                return

        if shadow_data.shape[-1] != 4:
            return

        # Re-order to SMPL (22) joint order via a direct per-joint copy, the
        # same mapping shadow_to_smpl_aligned.py uses.
        n_quats = shadow_data.shape[0]
        if n_quats == 37:
            smpl_quats = JointTranslator.translate_from_shadow_to_smpl(shadow_data)
            pelvis_idx = 4   # shadow index for PelvisAnchor
            # The aligned script maps only the 20 active joints, leaving SMPL
            # left_foot (10) / right_foot (11) at identity.  translate_from_
            # shadow_to_smpl would copy Shadow's BallOfFoot rotations into them,
            # so reset them to identity to match the script's output.
            smpl_quats[10] = [1.0, 0.0, 0.0, 0.0]
            smpl_quats[11] = [1.0, 0.0, 0.0, 0.0]
        elif n_quats == 20:
            smpl_quats = JointTranslator.translate_from_bmolab_active_to_smpl(shadow_data)
            pelvis_idx = 5   # bmolab active index for pelvis_anchor
        else:
            return

        # Fixed parent-frame bind-pose offsets (collar/shoulder/elbow/wrist),
        # pre-multiplied in the parent's local frame.  Corrects Shadow's
        # slightly bent-elbow / shoulder-roll T-pose against SMPL's flat T-pose.
        # Always applied, matching shadow_to_smpl_aligned.py.
        for smpl_i, offset in self._bind_offsets.items():
            if smpl_i >= smpl_quats.shape[0]:
                continue
            q_local = Rotation.from_quat(smpl_quats[smpl_i], scalar_first=True)
            smpl_quats[smpl_i] = (offset * q_local).as_quat(scalar_first=True)

        # Coordinate conversion (root orientation + translation)
        z_up = self.output_up_axis_prop() == 'Z-up'
        if z_up:
            R_yup_to_zup = Rotation.from_euler('X', 90, degrees=True)
            root_rot = Rotation.from_quat(smpl_quats[0], scalar_first=True)
            smpl_quats[0] = (R_yup_to_zup * root_rot).as_quat(scalar_first=True)

        # Extract root position.
        # Format-aware pelvis row: 37-joint shadow uses index 4 (PelvisAnchor),
        # 20-joint active uses index 5 (pelvis_anchor).
        raw_positions = self.positions_input()
        p = None
        if raw_positions is not None:
            positions = any_to_array(raw_positions)
            if positions.ndim == 1 and positions.size == 3:
                # Pre-extracted trans vector
                p = positions
            elif positions.ndim == 1 and positions.size >= (pelvis_idx + 1) * 3:
                positions = positions.reshape(-1, 3)
                if positions.shape[0] > pelvis_idx:
                    p = positions[pelvis_idx]
            elif positions.ndim == 2 and positions.shape[0] > pelvis_idx:
                p = positions[pelvis_idx]

        if p is not None:
            if z_up:
                # Y-up → Z-up: [x, y, z] → [x, -z, y]
                trans = np.array([p[0], -p[2], p[1]], dtype=np.float32)
            else:
                trans = p.astype(np.float32)
            # Floor offset subtracted from the output's up-axis component
            floor = float(self.floor_height_prop())
            if floor != 0.0:
                up_idx = 2 if z_up else 1
                trans[up_idx] -= floor
        else:
            if not self._warned_no_positions:
                print("ShadowToSMPLNode: 'positions' input not connected (or malformed) — emitting zero trans. Wire shadow body_pos_N to enable root translation.")
                self._warned_no_positions = True
            trans = np.zeros(3, dtype=np.float32)
        self.trans_output.send(trans)

        # Output format
        if self.output_format_prop() == 'axis_angle':
            rots = Rotation.from_quat(smpl_quats, scalar_first=True)
            self.pose_output.send(rots.as_rotvec().astype(np.float32))
        else:
            self.pose_output.send(smpl_quats.astype(np.float32))


