"""Differentiable camera geometry and the fixed-shape MANO hand layer.

All geometry is in meters. Hand poses are absolute MANO local axis-angle
rotations in radians, not offsets from the learned hand mean. The learned
mean and PCA statistics are exposed separately as a statistical pose prior.
"""
from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import torch
from torch import Tensor, nn



MANO_TO_21 = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18,
              10, 11, 12, 19, 7, 8, 9, 20]
JOINT_NAMES = [
    'wrist', 'thumb_cmc', 'thumb_mcp', 'thumb_ip', 'thumb_tip',
    'index_mcp', 'index_pip', 'index_dip', 'index_tip',
    'middle_mcp', 'middle_pip', 'middle_dip', 'middle_tip',
    'ring_mcp', 'ring_pip', 'ring_dip', 'ring_tip',
    'little_mcp', 'little_pip', 'little_dip', 'little_tip',
]


def _as_tensor(value: Any, like: Tensor) -> Tensor:
    return torch.as_tensor(value, dtype=like.dtype, device=like.device)


def project_equidistant(
    points: Tensor,
    K: Tensor,
    D: Tensor,
    R: Tensor | None = None,
    t: Tensor | None = None,
    *,
    eps: float = 1e-8,
    return_depth: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Project ``(..., N, 3)`` points with the OpenCV fisheye model.

    ``K`` is ``(..., 3, 3)`` and ``D`` is ``(..., 4)``. Leading camera
    dimensions broadcast with points, e.g. points ``(T,J,3)`` and one ``K``.
    Optional extrinsics apply ``X_camera = R @ X + t``; ``R`` must be a
    rotation matrix, and ``t`` is ``(...,3)``. Intrinsic skew is supported as
    K[0,1], equivalent to OpenCV's alpha=K[0,1]/K[0,0].

    Returns UV pixels, optionally with the *unclamped* camera Z. Values with
    Z <= eps are only finite numerical placeholders: callers must mask/penalize
    those depths and image bounds. Negative-Z points are not valid observations.
    Clamping the radius before sqrt keeps optical-axis gradients finite.
    """
    if points.shape[-1] != 3 or not points.is_floating_point():
        raise ValueError('points must be a floating tensor with last dimension 3')
    if eps <= 0:
        raise ValueError('eps must be positive')
    K, D = _as_tensor(K, points), _as_tensor(D, points)
    if K.shape[-2:] != (3, 3) or D.shape[-1] != 4:
        raise ValueError('Expected K[...,3,3] and equidistant D[...,4]')
    camera = points
    if R is not None:
        R = _as_tensor(R, points)
        if R.shape[-2:] != (3, 3):
            raise ValueError('R must end in 3x3')
        camera = torch.matmul(camera, R.transpose(-1, -2))
    if t is not None:
        t = _as_tensor(t, points)
        if t.shape[-1] != 3:
            raise ValueError('t must end in 3')
        camera = camera + t.unsqueeze(-2)
    depth = camera[..., 2]
    xy = camera[..., :2] / depth.clamp_min(eps).unsqueeze(-1)
    radius2 = xy.square().sum(dim=-1)
    radius = radius2.clamp_min(eps * eps).sqrt()
    theta = torch.atan(radius)
    theta2 = theta.square()
    k1, k2, k3, k4 = [D[..., i].unsqueeze(-1) for i in range(4)]
    polynomial = 1 + theta2 * (k1 + theta2 * (k2 + theta2 * (k3 + theta2 * k4)))
    radial = theta / radius * polynomial
    distorted = xy * radial.unsqueeze(-1)
    u = (K[..., 0, 0].unsqueeze(-1) * distorted[..., 0]
         + K[..., 0, 1].unsqueeze(-1) * distorted[..., 1]
         + K[..., 0, 2].unsqueeze(-1))
    v = (K[..., 1, 1].unsqueeze(-1) * distorted[..., 1]
         + K[..., 1, 2].unsqueeze(-1))
    uv = torch.stack([u, v], dim=-1)
    return (uv, depth) if return_depth else uv


def project_pinhole(points: Tensor, K: Tensor, *, eps: float = 1e-8,
                    return_depth: bool = False) -> Tensor | tuple[Tensor, Tensor]:
    """Project already-camera-space points through an undistorted pinhole.

    This differs from equidistant4 even when its distortion coefficients are
    zero. K may contain a crop-adjusted principal point and intrinsic skew.
    Nonpositive Z remains an invalid depth; only division has a finite clamp.
    """
    if points.shape[-1] != 3 or not points.is_floating_point() or eps <= 0:
        raise ValueError('Expected floating camera points[...,N,3] and positive eps')
    K = _as_tensor(K, points)
    if K.shape[-2:] != (3, 3):
        raise ValueError('Expected pinhole K[...,3,3]')
    depth = points[..., 2]
    xy = points[..., :2] / depth.clamp_min(eps).unsqueeze(-1)
    u = (K[..., 0, 0].unsqueeze(-1)*xy[..., 0]
         + K[..., 0, 1].unsqueeze(-1)*xy[..., 1]
         + K[..., 0, 2].unsqueeze(-1))
    v = K[..., 1, 1].unsqueeze(-1)*xy[..., 1]+K[..., 1, 2].unsqueeze(-1)
    uv = torch.stack([u, v], dim=-1)
    return (uv, depth) if return_depth else uv


def axis_angle_to_matrix(axis_angle: Tensor) -> Tensor:
    """Stable Rodrigues rotation for ``(...,3)`` radians, including exact zero."""
    if axis_angle.shape[-1] != 3:
        raise ValueError('axis_angle must end in 3')
    x, y, z = axis_angle.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1)
    skew = skew.reshape(axis_angle.shape[:-1] + (3, 3))
    theta = torch.linalg.vector_norm(axis_angle, dim=-1)
    # sin(theta)/theta and (1-cos(theta))/theta^2 without 0/0 branches.
    a = torch.sinc(theta / math.pi)[..., None, None]
    b = (0.5 * torch.sinc(theta / (2 * math.pi)).square())[..., None, None]
    eye = torch.eye(3, dtype=axis_angle.dtype, device=axis_angle.device)
    return eye + a * skew + b * (skew @ skew)


def rotation_chordal_temporal_loss(axis_angles: Tensor) -> Tensor:
    """Mean squared rotation-matrix change across time ``(T,...,3)``.

    This smoothness regularizer avoids axis-angle branch jumps. It is a chordal
    penalty, not a physical dynamics model or an angular-speed measurement.
    """
    if axis_angles.shape[-1] != 3:
        raise ValueError('Expected (T,...,3) axis-angle rotations')
    if len(axis_angles) < 2:
        return axis_angles.sum() * 0
    rotations = axis_angle_to_matrix(axis_angles)
    return (rotations[1:] - rotations[:-1]).square().sum(dim=(-1, -2)).mean()


class FixedShapeMANO(nn.Module):
    """Right MANO with frozen beta and external scale from calibration.json.

    Forward arguments are ``global_orient(T,3)`` and ``hand_pose(T,45)``
    absolute axis-angle radians in native MANO finger order. Zero means
    identity rotations: ``flat_hand_mean=True`` prevents adding the learned
    mean. Geometry is scaled once *after* MANO and rooted at wrist joint 0:
    ``J=s*(J_MANO-J_MANO[0])``. Wrist placement in camera coordinates belongs
    to the caller and must be added after this forward pass.

    Returned joint order is wrist, then thumb/index/middle/ring/little chains
    with four landmarks each, identical to the existing WiLoR wrapper. Tips
    are mesh vertices (skin surface), not independently measured bone centers.
    """

    def __init__(
        self,
        calibration_path: str | Path,
        mano_model_path: str | Path,
        *,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        from .runtime_compat import apply
        apply()
        import smplx
        from smplx.vertex_ids import vertex_ids

        calibration_path, mano_model_path = Path(calibration_path), Path(mano_model_path)
        calibration = json.loads(calibration_path.read_text(encoding='utf-8'))
        beta = np.asarray(calibration['betas'], dtype=float)
        scale = float(calibration['scale'])
        if calibration.get('side') != 'right' or calibration.get('mirror'):
            raise ValueError('FixedShapeMANO expects an unmirrored right-hand calibration')
        if beta.shape != (10,) or not np.isfinite(beta).all():
            raise ValueError('Expected 10 finite fixed betas')
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError('External scale must be finite and positive')
        if not mano_model_path.is_file():
            raise FileNotFoundError(mano_model_path)
        if 'RIGHT' not in mano_model_path.name.upper():
            raise ValueError('Expected the MANO_RIGHT model file')
        self.calibration_path = str(calibration_path.resolve())
        self.mano_model_path = str(mano_model_path.resolve())
        self.pose_convention = 'absolute_native_MANO_axis_angle_radians; zero_is_identity'
        self.joint_names = tuple(JOINT_NAMES)
        self.register_buffer('betas', torch.tensor(beta, dtype=dtype).reshape(1, 10))
        self.register_buffer('scale', torch.tensor(scale, dtype=dtype))
        self.register_buffer('joint_map', torch.tensor(MANO_TO_21, dtype=torch.long))
        self.register_buffer('tip_vertex_indices', torch.tensor(
            list(vertex_ids['mano'].values()), dtype=torch.long))

        # Inspect and preserve the asset's own statistical prior. Components
        # are NOT unit eigenvectors: row norms encode learned pose amplitudes.
        # The corresponding supplied training coefficients have unit variance.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            with mano_model_path.open('rb') as handle:
                data = pickle.load(handle, encoding='latin1')
        mean = np.asarray(data['hands_mean'], dtype=float)
        components = np.asarray(data['hands_components'], dtype=float)
        coefficients = np.asarray(data['hands_coeffs'], dtype=float)
        if (mean.shape != (45,) or components.shape != (45, 45)
                or coefficients.ndim != 2 or coefficients.shape[1] != 45
                or not all(np.isfinite(x).all() for x in [mean, components, coefficients])):
            raise ValueError('Unexpected or nonfinite MANO pose prior arrays')
        inverse = np.linalg.inv(components)
        variance = coefficients.var(axis=0)
        if np.min(variance) <= 0:
            raise ValueError('Degenerate MANO coefficient variance')
        self.register_buffer('prior_pose_mean', torch.tensor(mean, dtype=dtype))
        self.register_buffer('prior_components', torch.tensor(components, dtype=dtype))
        self.register_buffer('prior_components_inverse', torch.tensor(inverse, dtype=dtype))
        self.register_buffer('prior_coefficient_mean', torch.tensor(coefficients.mean(0), dtype=dtype))
        self.register_buffer('prior_coefficient_std', torch.tensor(variance**0.5, dtype=dtype))
        self.prior_metadata = {
            'kind': 'single_Gaussian_approximation_to_asset_MANO_PCA_coefficients',
            'training_pose_count_in_asset': int(len(coefficients)),
            'components_row_norm_range': [float(np.linalg.norm(components, axis=1).min()),
                                         float(np.linalg.norm(components, axis=1).max())],
            'coefficient_variance_range': [float(variance.min()), float(variance.max())],
            'physical_joint_limits_enforced': False,
            'coordinate_caveat': 'Euclidean prior on native axis-angle coordinates; not rotation-branch invariant.',
        }
        self.mano = smplx.MANO(
            model_path=str(mano_model_path), is_rhand=True, use_pca=False,
            num_pca_comps=45, flat_hand_mean=True, dtype=dtype,
            create_global_orient=False, create_hand_pose=False,
            create_betas=False, create_transl=False, create_body_pose=False,
        ).eval().requires_grad_(False)
        self.register_buffer('faces', torch.as_tensor(np.asarray(self.mano.faces), dtype=torch.long))

    def forward(
        self, global_orient: Tensor, hand_pose: Tensor, *, return_vertices: bool = False,
    ) -> dict[str, Tensor]:
        if (global_orient.ndim != 2 or global_orient.shape[1] != 3
                or hand_pose.ndim != 2 or hand_pose.shape[1] != 45
                or len(global_orient) != len(hand_pose)):
            raise ValueError('Expected global_orient[T,3] and hand_pose[T,45]')
        if (global_orient.dtype != self.betas.dtype or hand_pose.dtype != self.betas.dtype
                or global_orient.device != self.betas.device or hand_pose.device != self.betas.device):
            raise ValueError('Move/cast the MANO module and pose tensors to the same device and dtype')
        out = self.mano(
            betas=self.betas.expand(len(hand_pose), -1), global_orient=global_orient,
            hand_pose=hand_pose, return_verts=True,
        )
        joints = torch.cat([out.joints, out.vertices[:, self.tip_vertex_indices]], dim=1)
        joints = joints[:, self.joint_map]
        wrist = joints[:, :1]
        result = {'joints': self.scale * (joints - wrist)}
        if return_vertices:
            result['vertices'] = self.scale * (out.vertices - wrist)
        return result

    def pca_pose_coefficients(self, hand_pose: Tensor) -> Tensor:
        """Native asset coefficients for absolute hand axis-angle ``(...,45)``."""
        if hand_pose.shape[-1] != 45:
            raise ValueError('Expected absolute native MANO hand axis-angle (...,45)')
        return (hand_pose - self.prior_pose_mean) @ self.prior_components_inverse

    def standardized_pose_coefficients(self, hand_pose: Tensor) -> Tensor:
        coefficients = self.pca_pose_coefficients(hand_pose)
        return (coefficients - self.prior_coefficient_mean) / self.prior_coefficient_std

    def mano_pose_prior(self, hand_pose: Tensor) -> Tensor:
        """Mean squared standardized coefficients; a statistical regularizer."""
        return self.standardized_pose_coefficients(hand_pose).square().mean()
