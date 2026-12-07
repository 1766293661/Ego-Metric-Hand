"""Compare fitted pose candidates without treating smaller motion as truth.

Geometric safety and paired temporal non-regression precede the caller's
unchanged loss comparison. Triggers only control whether to try another seed;
SDK handedness scores never become point localization confidences.
"""
from __future__ import annotations

import hashlib
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .legacy.optimizer_observations import observation_inputs


TEMPORAL_METRICS = (
    'root_angular_velocity_rad_s', 'local_angular_velocity_rad_s',
    'root_angular_acceleration_rad_s2', 'local_angular_acceleration_rad_s2',
    'wrist_acceleration_m_s2', 'mesh_acceleration_m_s2',
)


def _distribution(values):
    values = np.asarray(values, np.float64).ravel()
    values = values[np.isfinite(values)]
    return {'count': int(len(values)),
        'mean': float(values.mean()) if len(values) else None,
        **{f'p{p}': float(np.percentile(values, p)) if len(values) else None for p in (50, 90, 95)},
        'max': float(values.max()) if len(values) else None}


def _signature(*arrays):
    digest = hashlib.sha256()
    for value in arrays:
        array = np.ascontiguousarray(value)
        digest.update(str((array.shape, array.dtype.str)).encode('ascii'))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _triangulation_evidence(data, inputs, joints, model):
    """A measured-ray reference is partial evidence, never geometry ground truth."""
    from .pose_initialization import PALM, triangulate_palm
    geometry = {**data, 'point_valid_mask': inputs.input_mask}
    maximum_reprojection_px, minimum_parallax_deg = 4., 2.
    points, residuals, parallax = triangulate_palm(geometry,
        max_reprojection_px=maximum_reprojection_px)
    with torch.inference_mode():
        neutral = model(torch.zeros((1, 3), dtype=model.betas.dtype, device=model.betas.device),
            model.prior_pose_mean[None])['joints'][0].detach().cpu().numpy()
    width = float(np.linalg.norm(neutral[5]-neutral[17]))
    support = np.zeros(points.shape[:-1], bool)
    for frame in range(len(points)):
        good = (np.isfinite(points[frame, PALM]).all(-1)
            & (parallax[frame, PALM] >= minimum_parallax_deg)
            & (residuals[frame, PALM] <= maximum_reprojection_px))
        ids = PALM[good]
        if len(ids) < 3 or 5 not in ids or 17 not in ids:
            continue
        span = np.linalg.norm(points[frame, 5]-points[frame, 17])
        extent = np.max(np.linalg.norm(points[frame, ids, None]-points[frame, None, ids], axis=-1))
        # Match the existing independent observation gate's broad metric check.
        if .55*width <= span <= 1.8*width and extent <= 3*width:
            support[frame, ids] = True
    finite = support & np.isfinite(joints).all(-1)
    return {'status': 'supported' if support.any() else 'unknown',
        'supported_frames': int(support.any(-1).sum()), 'supported_points': int(support.sum()),
        'support_signature_sha256': _signature(support),
        'minimum_parallax_deg': minimum_parallax_deg,
        'maximum_inlier_reprojection_px': maximum_reprojection_px,
        'minimum_palm_joints': 3, 'required_palm_joint_indices': [5, 17],
        'fixed_palm_width_ratio_range': [.55, 1.8], 'maximum_extent_to_fixed_width_ratio': 3.,
        'parallax_deg': _distribution(parallax[support]),
        'measurement_reprojection_px': _distribution(residuals[support]),
        'candidate_distance_m': _distribution(np.linalg.norm(joints-points, axis=-1)[finite]),
        'meaning': 'Independent current-image ray/palm plausibility evidence; unknown is not a geometry pass or ground truth. No unseen-view refit was performed.'}


def evaluate_candidate(data, result, model, config):
    """Return JSON-safe geometric gates and timestamp-aware paired metrics.

    All 778 surface vertices are evaluated in one bounded window forward pass.
    Invalid frames break temporal edges; missing camera frames never gain an
    observation. No axis-angle component differences or time resampling occur.
    """
    inputs = observation_inputs(data, config)
    theta = np.asarray(result['theta'], np.float64)
    wrist = np.asarray(result['translation_m'], np.float64)
    timestamps = np.asarray(data['timestamps_ns'], np.int64)
    n = len(timestamps)
    if n < 1:
        raise ValueError('Candidate quality requires at least one timestamp')
    if theta.shape != (n, 48) or wrist.shape != (n, 3):
        raise ValueError('Candidate requires theta[T,48] and translation_m[T,3]')
    finite = np.isfinite(theta).all(-1) & np.isfinite(wrist).all(-1)
    clean_theta = np.where(finite[:, None], theta, 0.)
    clean_wrist = np.where(finite[:, None], wrist, 0.)
    tensor = lambda value: torch.as_tensor(value, dtype=model.betas.dtype, device=model.betas.device)
    with torch.inference_mode():
        output = model(tensor(clean_theta[:, :3]), tensor(clean_theta[:, 3:]), return_vertices=True)
        local_joints = output['joints'].detach().cpu().numpy().astype(np.float64)
        local_mesh = output['vertices'].detach().cpu().numpy().astype(np.float64)
    if local_joints.shape != (n, 21, 3) or local_mesh.ndim != 3 or local_mesh.shape[0] != n or local_mesh.shape[-1] != 3:
        raise ValueError('Candidate quality requires current fixed-shape joints and complete mesh vertices')
    xyz = local_joints+clean_wrist[:, None]
    mesh = local_mesh+clean_wrist[:, None]
    geometry_finite = np.isfinite(xyz).all((1, 2)) & np.isfinite(mesh).all((1, 2))
    valid = inputs.usable & finite & geometry_finite
    camera_points = np.einsum('vij,tkj->tvki', np.asarray(data['R']), xyz)+np.asarray(data['t'])[None, :, None]
    depth = camera_points[..., 2][inputs.input_mask & finite[:, None, None]]
    nonpositive = int(np.count_nonzero(~np.isfinite(depth) | (depth <= 0)))
    missing_supported = int(np.count_nonzero(inputs.usable & ~(finite & geometry_finite)))
    root_below_floor = int(np.count_nonzero(inputs.usable & finite & (wrist[:, 2] <= config.min_wrist_depth_m)))
    geometric_safe = missing_supported == 0 and nonpositive == 0 and root_below_floor == 0
    dt = np.diff(timestamps).astype(np.float64)*1e-9
    safe_dt = np.where(np.isfinite(dt) & (dt > 0), dt, 1.)
    edges = valid[1:] & valid[:-1] & np.isfinite(dt) & (dt > 0) & (dt <= config.maximum_adjacent_dt_s)
    triples = edges[1:] & edges[:-1]
    midpoint_dt = (safe_dt[1:]+safe_dt[:-1])*.5
    rotations = Rotation.from_rotvec(clean_theta.reshape(-1, 3)).as_matrix().reshape(n, 16, 3, 3)
    increments = rotations[1:] @ np.swapaxes(rotations[:-1], -1, -2)
    omega = (Rotation.from_matrix(increments.reshape(-1, 3, 3)).as_rotvec().reshape(n-1, 16, 3)/safe_dt[:, None, None]
             if n >= 2 else np.empty((0, 16, 3)))
    speed = np.linalg.norm(omega, axis=-1)
    angular_acceleration = np.linalg.norm(np.diff(omega, axis=0), axis=-1)/midpoint_dt[:, None]
    wrist_velocity = np.diff(clean_wrist, axis=0)/safe_dt[:, None]
    wrist_acceleration = np.linalg.norm(np.diff(wrist_velocity, axis=0), axis=-1)/midpoint_dt
    mesh_velocity = np.diff(mesh, axis=0)/safe_dt[:, None, None]
    mesh_acceleration = np.linalg.norm(np.diff(mesh_velocity, axis=0), axis=-1)/midpoint_dt[:, None]
    temporal = {'support_signature_sha256': _signature(timestamps, valid, edges, triples,
            inputs.measurement_mask, inputs.input_mask, inputs.weights),
        'edge_count': int(edges.sum()), 'triple_count': int(triples.sum()),
        'root_angular_velocity_rad_s': _distribution(speed[edges, 0]),
        'local_angular_velocity_rad_s': _distribution(speed[edges, 1:]),
        'root_angular_acceleration_rad_s2': _distribution(angular_acceleration[triples, 0]),
        'local_angular_acceleration_rad_s2': _distribution(angular_acceleration[triples, 1:]),
        'wrist_acceleration_m_s2': _distribution(wrist_acceleration[triples]),
        'mesh_acceleration_m_s2': _distribution(mesh_acceleration[triples]),
        'root_speed_above_sigma_count': int(np.count_nonzero(speed[edges, 0] > config.angular_velocity_sigma_rad_s)),
        'local_speed_above_sigma_count': int(np.count_nonzero(speed[edges, 1:] > config.angular_velocity_sigma_rad_s)),
        'diagnostic_speed_sigma_rad_s': float(config.angular_velocity_sigma_rad_s)}
    tri = _triangulation_evidence(data, inputs, xyz, model)
    return {'geometry': {'safe': bool(geometric_safe), 'accepted_depth_min_m': float(depth.min()) if len(depth) else None,
        'nonpositive_depth_points': nonpositive, 'missing_supported_pose_frames': missing_supported,
        'root_below_configured_depth_floor_frames': root_below_floor,
        'triangulated_palm': tri, 'fixed_beta_bone_length_is_shared_weak_check': True},
        'temporal': temporal, 'limitations': [
            'Smaller motion is only paired non-regression evidence; it does not establish true motion or anatomical side.',
            'Fixed beta/scale do not resolve bone-axis twist, palm orientation or chirality.',
            'Existing speed sigma is a reporting threshold, not a hard physiological speed limit.',
            'Triangulation is partial diagnostic evidence; unknown cannot certify geometry.']}


def should_try_context_seed(data, model, config, trigger_rotation_deg=60., min_views=2, identity_threshold=.8):
    """Gate computational cost, never declare which pose/hand is correct."""
    if not np.isfinite(trigger_rotation_deg) or not 0 <= trigger_rotation_deg <= 180:
        raise ValueError('Trigger rotation must lie in [0,180] degrees')
    if isinstance(min_views, bool) or not isinstance(min_views, (int, np.integer)) or min_views < 1:
        raise ValueError('Minimum trigger view count must be a positive integer')
    if not np.isfinite(identity_threshold) or not 0 <= identity_threshold <= 1:
        raise ValueError('Identity threshold must lie in [0,1]')
    inputs = observation_inputs(data, config)
    initial = np.asarray(data['initial_theta'], float)
    wrist = np.asarray(data['initial_translation_m'], float)
    fixed = np.asarray(data.get('fixed_seed_context_mask', np.zeros(len(initial), bool)), bool)
    finite_fixed = fixed & np.isfinite(initial).all(-1) & np.isfinite(wrist).all(-1)
    new = ~fixed
    report = {'triggered': False, 'reasons': [], 'maximum_root_seed_gap_deg': None,
        'low_view_observed_new_frames': 0, 'identity_uncertain_new_frames': 0,
        'meaning': 'Trigger controls trying a numerical seed only; handedness scores are not point confidence or correctness.'}
    if not finite_fixed.any() or np.any(fixed & ~finite_fixed) or not new.any():
        report['reasons'] = ['No finite committed context and new frames']
        return False, report
    last = int(np.flatnonzero(finite_fixed)[-1])
    root_good = new & np.isfinite(initial[:, :3]).all(-1)
    if root_good.any():
        gap = (Rotation.from_rotvec(initial[last, :3]).inv()*Rotation.from_rotvec(initial[root_good, :3])).magnitude()*180/np.pi
        report['maximum_root_seed_gap_deg'] = float(gap.max())
        if np.any(gap > trigger_rotation_deg): report['reasons'].append('root_seed_rotation_gap')
    # Entirely missing/interpolated reference frames are not observed frames.
    observed_new = new & inputs.measurement_frames
    view_count = inputs.measurement_mask.sum(-1) >= config.minimum_unique_joints
    low = observed_new & (view_count.sum(-1) < min_views)
    report['low_view_observed_new_frames'] = int(low.sum())
    if low.any(): report['reasons'].append('few_measured_views')
    uncertain = np.asarray(data.get('hand_identity_uncertain', np.zeros(len(initial), bool)), bool)
    if uncertain.ndim == 0: uncertain = np.full(len(initial), bool(uncertain))
    if uncertain.shape != (len(initial),): raise ValueError('hand_identity_uncertain must be scalar or [T]')
    identity_bad = uncertain & new
    score_key = next((key for key in ('sdk_handedness_scores', 'handedness_scores') if key in data), None)
    if score_key is not None:
        scores = np.asarray(data[score_key], float)
        if scores.shape == (len(initial),): scores = scores[:, None]
        if scores.shape != inputs.measurement_mask.shape[:2]:
            raise ValueError('SDK handedness scores must be [T,V], or [T] for one camera')
        observed_view = inputs.measurement_mask.any(-1)
        identity_bad |= new & (observed_view & np.isfinite(scores) & (scores < identity_threshold)).any(-1)
    report['identity_uncertain_new_frames'] = int(identity_bad.sum())
    if identity_bad.any(): report['reasons'].append('identity_uncertain_or_low_handedness_score')
    report['triggered'] = bool(report['reasons'])
    return report['triggered'], report


def compare_candidate_quality(baseline_metrics, candidate_metrics):
    """Require geometric safety and paired Pareto non-regression before loss."""
    base, candidate = baseline_metrics, candidate_metrics
    report = {'accepted_by_quality': False, 'regressions': [], 'floating_tolerance': {'absolute': 1e-7, 'relative': 1e-6},
        'original_loss_checked': False, 'triangulation_is_diagnostic_not_ground_truth': True}
    if not candidate['geometry']['safe']:
        return False, 'Candidate failed geometric safety checks.', report
    a, b = base['temporal'], candidate['temporal']
    if a['support_signature_sha256'] != b['support_signature_sha256']:
        return False, 'Candidate has different timestamp/finite/observation support.', report
    if min(a['triple_count'], b['triple_count']) < 1:
        return False, 'Insufficient consecutive supported triples to assess temporal quality.', report
    for name in TEMPORAL_METRICS:
        if a[name]['count'] != b[name]['count'] or a[name]['count'] == 0:
            return False, f'Incomparable or absent temporal samples: {name}.', report
        for metric in ('mean', 'p95'):
            previous, current = a[name][metric], b[name][metric]
            if previous is None or current is None or not np.isfinite(previous) or not np.isfinite(current):
                return False, f'Nonfinite temporal metric: {name}.{metric}.', report
            tolerance = max(1e-7, abs(previous)*1e-6)
            if current > previous+tolerance:
                report['regressions'].append({'metric': f'{name}.{metric}', 'baseline': previous,
                    'candidate': current, 'tolerance': tolerance})
    for name in ('root_speed_above_sigma_count', 'local_speed_above_sigma_count'):
        if b[name] > a[name]:
            report['regressions'].append({'metric': name, 'baseline': a[name], 'candidate': b[name]})
    if report['regressions']:
        return False, 'Candidate trades away at least one paired temporal metric.', report
    report['accepted_by_quality'] = True
    return True, 'Geometry safety and all paired temporal non-regression checks passed; caller must still require lower original loss.', report
