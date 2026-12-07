"""Exact fixed-beta MANO joints without deforming the unused mesh vertices.

The16native MANO joints depend on the shaped rest skeleton and rigid chain;
only the five mesh fingertip vertices require pose blend shapes and skinning.
This computes those same quantities with SMPL-X's rotation/rigid routines.
It changes neither pose conventions nor priors, scale, topology or assets.
"""
from __future__ import annotations

from types import MethodType

import torch
from torch import nn


class FixedShapeJointLayer(nn.Module):
    """Frozen shape cache; the owner is passed explicitly to avoid module cycles."""
    def __init__(self, model):
        super().__init__()
        self.register_buffer('rest_joints', torch.empty(0))
        self.register_buffer('tip_rest_vertices', torch.empty(0))
        self.register_buffer('tip_pose_basis', torch.empty(0))
        self.register_buffer('tip_weights', torch.empty(0))
        self._levels = ()
        self._parent_ids = ()
        self._source_identity = None
        self.refresh(model)

    @staticmethod
    def source_identity(model):
        mano = model.mano
        sources = (model.betas, mano.v_template, mano.shapedirs,
            mano.J_regressor, mano.posedirs, mano.lbs_weights,
            mano.parents, model.tip_vertex_indices)
        return tuple((value.data_ptr(), value._version, value.dtype, value.device) for value in sources)

    def refresh(self, model):
        from smplx.lbs import blend_shapes, vertices2joints
        mano = model.mano
        if (model.betas.requires_grad or mano.shapedirs.requires_grad
                or mano.v_template.requires_grad or mano.posedirs.requires_grad
                or mano.lbs_weights.requires_grad or mano.J_regressor.requires_grad):
            raise ValueError('Fast MANO joints require fixed beta, template and blend/skin weights')
        if (model.betas.shape != (1, 10) or mano.J_regressor.shape != (16, 778)
                or mano.posedirs.shape != (135, 778*3) or mano.lbs_weights.shape != (778, 16)
                or tuple(model.tip_vertex_indices.shape) != (5,)
                or mano.use_pca or mano.joint_mapper is not None
                or hasattr(mano, 'transl')):
            raise ValueError('Fast MANO joints require the fixed-shape16joint/778vertex absolute-pose layer')
        with torch.no_grad():
            shaped = mano.v_template + blend_shapes(model.betas, mano.shapedirs)
            tips = model.tip_vertex_indices
            self.rest_joints = vertices2joints(mano.J_regressor, shaped).detach()
            self.tip_rest_vertices = shaped[:, tips].detach().clone()
            self.tip_pose_basis = mano.posedirs.reshape(135, 778, 3)[:, tips].reshape(135, 15).detach().contiguous()
            self.tip_weights = mano.lbs_weights[tips].detach().contiguous()
        # Every finger is an independent three-joint chain. Batch siblings
        # at equal depth while retaining each original parent@local product.
        parents = mano.parents.detach().cpu().tolist()
        self._parent_ids = tuple(parents)
        depths = [0]*len(parents)
        for i in range(1, len(parents)):
            if not 0 <= parents[i] < i:
                raise ValueError('Expected a parent-first MANO kinematic tree')
            depths[i] = depths[parents[i]]+1
        self._levels = tuple(tuple(i for i, value in enumerate(depths) if value == depth)
            for depth in range(1, max(depths)+1))
        self._source_identity = self.source_identity(model)

    def rigid_transform(self, rotations, joints, parents):
        """SMPL-X rigid-chain formula, with the five siblings in one matmul."""
        from smplx.lbs import transform_mat
        from torch.nn import functional as F
        n = len(rotations)
        columns = joints[..., None]
        relative = columns.clone()
        relative[:, 1:] -= columns[:, parents[1:]]
        local = transform_mat(rotations.reshape(-1, 3, 3), relative.reshape(-1, 3, 1)).reshape(n, 16, 4, 4)
        chain = [None]*16
        chain[0] = local[:, 0]
        # Lists are small immutable native topology; tensor index selection
        # and parent multiplications remain differentiable in every pose.
        for level in self._levels:
            parent_transforms = torch.stack([chain[self._parent_ids[i]] for i in level], dim=1)
            products = parent_transforms @ local[:, level]
            for slot, i in enumerate(level):
                chain[i] = products[:, slot]
        transforms = torch.stack(chain, dim=1)
        posed = transforms[:, :, :3, 3]
        homogeneous = F.pad(columns, [0, 0, 0, 1])
        corrected = transforms - F.pad(transforms @ homogeneous, [3, 0, 0, 0, 0, 0, 0, 0])
        return posed, corrected

    def forward(self, model, global_orient, hand_pose):
        from smplx.lbs import batch_rodrigues
        if (global_orient.ndim != 2 or global_orient.shape[1] != 3
                or hand_pose.ndim != 2 or hand_pose.shape[1] != 45
                or len(global_orient) != len(hand_pose)):
            raise ValueError('Expected global_orient[T,3] and hand_pose[T,45]')
        if (global_orient.dtype != model.betas.dtype or hand_pose.dtype != model.betas.dtype
                or global_orient.device != model.betas.device or hand_pose.device != model.betas.device):
            raise ValueError('Move/cast the MANO module and pose tensors to the same device and dtype')
        # A .to()/double() or explicit fixed-shape edit invalidates precomputed
        # constants. Recompute in the new dtype rather than cast rounded joints.
        if self.source_identity(model) != self._source_identity:
            self.refresh(model)
        n = len(hand_pose)
        mano = model.mano
        full_pose = torch.cat([global_orient, hand_pose], dim=1) + mano.pose_mean
        rotations = batch_rodrigues(full_pose.reshape(-1, 3)).reshape(n, 16, 3, 3)
        identity = torch.eye(3, dtype=full_pose.dtype, device=full_pose.device)
        features = (rotations[:, 1:] - identity).reshape(n, 135)
        tips_posed = (features @ self.tip_pose_basis).reshape(n, 5, 3) + self.tip_rest_vertices
        native_joints, relative_transforms = self.rigid_transform(rotations,
            self.rest_joints.expand(n, -1, -1), mano.parents)
        transforms = torch.matmul(self.tip_weights[None], relative_transforms.reshape(n, 16, 16)).reshape(n, 5, 4, 4)
        homogeneous = torch.cat([tips_posed, torch.ones((n, 5, 1),
            dtype=full_pose.dtype, device=full_pose.device)], dim=-1)
        tips = (transforms @ homogeneous[..., None])[..., :3, 0]
        joints = torch.cat([native_joints, tips], dim=1)[:, model.joint_map]
        return {'joints': model.scale * (joints - joints[:, :1])}


def _joint_forward(self, global_orient, hand_pose, *, return_vertices=False):
    if return_vertices:
        return self._full_mesh_forward(global_orient, hand_pose, return_vertices=True)
    return self._fixed_joint_layer(self, global_orient, hand_pose)


def enable_fast_joint_forward(model):
    """Install a drop-in joint path; full vertex requests keep the original path.

    No trainable parameter is added. All existing prior/calibration attributes
    and methods belong to the same original model. Calling twice is harmless.
    """
    if hasattr(model, '_full_mesh_forward'):
        return model
    layer = FixedShapeJointLayer(model)
    object.__setattr__(model, '_full_mesh_forward', model.forward)
    model.add_module('_fixed_joint_layer', layer)
    model.forward = MethodType(_joint_forward, model)
    metadata = dict(getattr(model, 'model_metadata', {}))
    metadata['joint_forward'] = {'implementation': 'fixed_beta16rigid_joints_plus5skinned_tips',
        'full_mesh_vertices_computed_for_joint_loss': 5, 'full_mesh_vertex_count': 778,
        'shape_cached': True, 'pose_prior_unchanged': True, 'absolute_pose_convention_unchanged': True,
        'full_vertex_request': 'original SMPL-X forward', 'asset_files_modified': False}
    model.model_metadata = metadata
    return model


def disable_fast_joint_forward(model):
    """Restore the full-mesh joint path, useful for numerical/benchmark checks."""
    original = getattr(model, '_full_mesh_forward', None)
    if original is not None:
        model.forward = original
        delattr(model, '_full_mesh_forward')
        delattr(model, '_fixed_joint_layer')
        metadata = dict(getattr(model, 'model_metadata', {}))
        metadata.pop('joint_forward', None)
        model.model_metadata = metadata
    return model
