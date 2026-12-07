"""Metric palm initialization from one camera's rays, not triangulation.

The fixed-shape MANO palm supplies metric pair distances. PnP provides an
orientation hypothesis, then a robust ray-pair fit estimates wrist depth.
This numerical seed creates no observations and cannot certify an otherwise
ambiguous monocular pose. Finger pose, beta, scale and fixed context are kept.
"""
from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import torch


PALM = np.asarray([0, 5, 9, 13, 17])


def _pixels(points, K, D, kind):
    if np.any(points[:, 2] <= .01) or not np.isfinite(points).all():
        return None
    if kind == 0:
        return cv2.fisheye.projectPoints(points.reshape(1, -1, 3), np.zeros(3),
            np.zeros(3), K, D)[0].reshape(-1, 2)
    homogeneous = points @ K.T
    return homogeneous[:, :2] / homogeneous[:, 2:]


def _conditioned(points, minimum_span):
    singular = np.linalg.svd(points-points.mean(0), compute_uv=False)
    return bool(singular[0] >= minimum_span and singular[1] >= .04*singular[0])


def _palm_candidates(source, target, rays, K, D, kind, limit):
    """Leave-one-out hypotheses reject a bad anchor without inventing a point."""
    subsets = [np.arange(len(source))]
    if len(source) == 5:
        subsets += [np.delete(np.arange(5), i) for i in range(5)]
    candidates = []
    for selected in subsets:
        if not _conditioned(source[selected], .005):
            continue
        try:
            result = cv2.solvePnPGeneric(np.ascontiguousarray(source[selected]),
                np.ascontiguousarray(rays[selected, :2]), np.eye(3), None,
                flags=cv2.SOLVEPNP_SQPNP)
        except cv2.error:
            continue
        if not result[0]:
            continue
        for vector, shift in zip(result[1], result[2]):
            try:
                vector, shift = cv2.solvePnPRefineLM(np.ascontiguousarray(source[selected]),
                    np.ascontiguousarray(rays[selected, :2]), np.eye(3), None,
                    vector.copy(), shift.copy(),
                    criteria=(cv2.TERM_CRITERIA_COUNT+cv2.TERM_CRITERIA_EPS, 100, 1e-12))
            except cv2.error:
                continue
            rotation = cv2.Rodrigues(vector)[0]
            wrist = shift.reshape(3)
            predicted = _pixels(source@rotation.T+wrist, K, D, kind)
            if predicted is None:
                continue
            errors = np.linalg.norm(predicted-target, axis=-1)
            inliers = errors <= limit
            if inliers.sum() < 4 or not inliers[0]:
                continue
            candidates.append({'rotation': rotation, 'wrist': wrist, 'inliers': inliers,
                'count': int(inliers.sum()), 'error': float(np.median(errors[inliers]))})
    return candidates


def initialize_from_monocular_rays(data, model, theta, translation, *,
                                    min_depth_m=.08, max_depth_m=3.,
                                    max_reprojection_px=12.):
    """Return ``theta, translation, report`` with supported mono palm seeds.

    Inputs use the optimizer's ``[T, V, 21, ...]`` observation convention.
    Exactly one calibrated view is required. Relative palm geometry is rigid;
    a robust window orientation reduces framewise planar-PnP branch switches.
    Fixed context and frames without a usable PnP hypothesis remain unchanged.
    A rejected metric depth retains its fallback translation, but keeps the
    coherent palm orientation rather than alternating with a neutral root.
    """
    poses = np.asarray(theta, np.float32).copy()
    wrists = np.asarray(translation, np.float32).copy()
    points = np.asarray(data['keypoints'], float)
    n = len(poses)
    if poses.shape != (n, 48) or wrists.shape != (n, 3) or points.shape != (n, 1, 21, 2):
        raise ValueError('Monocular ray initialization requires theta[T,48], t[T,3] and one view[T,1,21,2]')
    if not (0 < min_depth_m < max_depth_m and max_reprojection_px > 0):
        raise ValueError('Ray depth bounds and reprojection limit must be positive and ordered')
    K, D, R, camera_t = (np.asarray(data[key], float)[0] for key in ('K', 'D', 'R', 't'))
    kind = int(np.asarray(data['projection_kind'])[0])
    if (K.shape != (3, 3) or R.shape != (3, 3) or camera_t.shape != (3,)
            or not all(np.isfinite(x).all() for x in (K, D, R, camera_t))
            or kind not in (0, 1) or not np.allclose(R.T@R, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(R), 1., atol=1e-6)):
        raise ValueError('Ray initialization needs finite calibrated intrinsics and rigid extrinsics')
    fixed = np.asarray(data.get('fixed_seed_context_mask', np.zeros(n, bool)))
    if fixed.shape != (n,) or fixed.dtype != np.bool_:
        raise ValueError('fixed_seed_context_mask must contain boolean flags[T]')
    valid = np.asarray(data.get('point_valid_mask', np.isfinite(points).all(-1)), bool).copy()
    if valid.shape != (n, 1, 21):
        raise ValueError('Expected point_valid_mask[T,1,21]')
    valid &= np.isfinite(points).all(-1)
    for key in ('measurement_mask', 'optimizer_inlier_mask'):
        if key in data:
            extra = np.asarray(data[key], bool)
            if extra.shape != valid.shape:
                raise ValueError(f'{key} must match point_valid_mask')
            valid &= extra
    if 'observation_weight' in data:
        weights = np.asarray(data['observation_weight'], float)
        if weights.shape != valid.shape:
            raise ValueError('observation_weight must match point_valid_mask')
        valid &= np.isfinite(weights) & (weights > 0)
    if 'detection_valid' in data:
        valid &= np.asarray(data['detection_valid'], bool)[:, :, None]
    if 'frame_indices' in data:
        valid &= (np.asarray(data['frame_indices']) >= 0)[:, :, None]
    report = {'method': 'Single-view metric MANO palm PnP and robust joint-ray pair-distance depth initialization.',
        'input_mode': 'mono', 'new_2d_observations_created': False,
        'fixed_beta_scale_unchanged': True, 'finger_pose_prior_changed': False,
        'translation_frames': 0, 'rotation_frames': 0, 'accepted_frames': 0,
        'translation_frame_indices': [], 'rotation_frame_indices': [],
        'triangulated_palm_points': 0, 'ray_pair_count': 0, 'candidate_frames': 0,
        'fixed_context_frames': int(fixed.sum()), 'rejected_frames': 0,
        'monocular_ambiguity_resolved': False, 'metric_ground_truth_verified': False,
        'context_policy': 'Fixed context is preserved exactly; its orientation guides ambiguous branches.'}
    with torch.inference_mode():
        neutral = model(torch.zeros((1, 3), dtype=model.betas.dtype, device=model.betas.device),
            model.prior_pose_mean[None])['joints'][0].detach().cpu().numpy().astype(float)
    source_palm = neutral[PALM]-neutral[0]
    from .legacy.optimize_multiview import pixel_to_normalized_ray
    records = []
    context_ids = np.flatnonzero(fixed & np.isfinite(poses[:, :3]).all(-1))
    context_rotation = (R@Rotation.from_rotvec(poses[context_ids[-1], :3]).as_matrix()
                        if len(context_ids) else None)
    for frame in np.flatnonzero(~fixed):
        good = valid[frame, 0, PALM]
        if good.sum() < 4 or not good[0]:
            continue
        target = points[frame, 0, PALM[good]]
        source = source_palm[good]
        if not _conditioned(target, 8.) or not _conditioned(source, .005):
            continue
        rays = np.asarray([np.r_[pixel_to_normalized_ray(p, K, D, kind), 1.] for p in target])
        candidates = _palm_candidates(source, target, rays, K, D, kind, max_reprojection_px)
        candidates = [c for c in candidates if min_depth_m < c['wrist'][2] < max_depth_m]
        if not candidates:
            continue
        best_count = max(c['count'] for c in candidates)
        candidates = [c for c in candidates if c['count'] == best_count]
        best_error = min(c['error'] for c in candidates)
        if context_rotation is not None:
            close = [c for c in candidates if c['error'] <= best_error+1.]
            winner = min(close, key=lambda c: Rotation.from_matrix(context_rotation.T@c['rotation']).magnitude())
        else:
            winner = min(candidates, key=lambda c: c['error'])
        records.append({'frame': frame, 'source': source, 'target': target, 'rays': rays, **winner})
    report['candidate_frames'] = len(records)
    if not records:
        report['fallback'] = 'No current-image, noncollapsed metric palm supports a positive-depth seed.'
        return poses, wrists, report
    rotations = Rotation.from_matrix(np.asarray([row['rotation'] for row in records]))
    if context_rotation is not None:
        context = Rotation.from_matrix(context_rotation)
        compatible = (context.inv()*rotations).magnitude() <= np.deg2rad(60.)
        # Previous committed context participates in the numerical seed. A
        # contradictory planar-PnP branch must not silently replace it merely
        # because that branch occupies most of the current window.
        if compatible.any():
            considered = rotations[compatible]
            distances = np.asarray([(item.inv()*considered).magnitude() for item in considered])
            medoid = int(np.argmin(np.median(distances, axis=1)))
            selected = (considered[medoid].inv()*rotations).magnitude() <= np.deg2rad(45.)
            consensus_mask = compatible & selected
            anchored = np.concatenate([rotations[consensus_mask].as_quat(), context.as_quat()[None]])
            consensus = Rotation.from_quat(anchored).mean().as_matrix()
        else:
            consensus_mask = np.zeros(len(records), bool)
            consensus = context_rotation.copy()
        report['context_orientation_anchor_used'] = True
        report['context_compatible_candidate_frames'] = int(compatible.sum())
    else:
        distances = np.asarray([(item.inv()*rotations).magnitude() for item in rotations])
        medoid = int(np.argmin(np.median(distances, axis=1)))
        consensus_mask = distances[medoid] <= np.deg2rad(45.)
        consensus = rotations[consensus_mask].mean().as_matrix()
        report['context_orientation_anchor_used'] = False
    reference_rotation = Rotation.from_matrix(R.T@consensus).as_rotvec()
    reprojection, metric_errors, depths = [], [], []
    for row in records:
        frame = row['frame']
        # A valid current-image palm supplies an orientation seed even when
        # its scalar depth fit is rejected. Resetting only rejected frames to
        # root=0 creates alternating rotation basins within one fit window.
        poses[frame, :3] = reference_rotation
        report['rotation_frames'] += 1
        report['rotation_frame_indices'].append(int(frame))
        keep = row['inliers']
        source, target, rays = (row[key][keep] for key in ('source', 'target', 'rays'))
        posed = source@consensus.T
        pairs = np.asarray(list(combinations(range(len(source)), 2)), int)
        a, b = pairs.T
        lengths = np.linalg.norm(source[a]-source[b], axis=-1)
        lower = max(min_depth_m, .011-float(posed[:, 2].min()))
        if lower >= max_depth_m:
            continue
        def ray_errors(z):
            lifted = (z[0]+posed[:, 2, None])*rays
            return np.linalg.norm(lifted[a]-lifted[b], axis=-1)-lengths
        try:
            fit = least_squares(lambda z: ray_errors(z)/.005,
                [np.clip(row['wrist'][2], lower+1e-5, max_depth_m-1e-5)],
                bounds=(lower, max_depth_m), loss='soft_l1', f_scale=1., max_nfev=40)
        except (ValueError, np.linalg.LinAlgError):
            continue
        depth = float(fit.x[0])
        lateral = (depth+posed[:, 2, None])*rays[:, :2]-posed[:, :2]
        shift = np.r_[np.median(lateral, axis=0), depth]
        predicted = _pixels(posed+shift, K, D, kind)
        pair_error = np.abs(ray_errors([depth]))
        if (not fit.success or not np.isfinite(shift).all() or predicted is None
                or not lower+1e-5 < depth < max_depth_m-1e-5
                or np.max(np.linalg.norm(predicted-target, axis=-1)) > max_reprojection_px
                or np.median(pair_error/np.maximum(lengths, .005)) > .2):
            report['rejected_frames'] += 1
            continue
        wrists[frame] = R.T@(shift-camera_t)
        reprojection.extend(np.linalg.norm(predicted-target, axis=-1).tolist())
        metric_errors.extend(pair_error.tolist()); depths.append(depth)
        report['accepted_frames'] += 1
        report['translation_frame_indices'].append(int(frame))
        report['ray_pair_count'] += len(pairs)
    report.update(translation_frames=report['accepted_frames'],
        palm_reprojection_median_px=float(np.median(reprojection)) if reprojection else None,
        ray_pair_residual_median_mm=float(np.median(metric_errors)*1000) if metric_errors else None,
        wrist_depth_median_m=float(np.median(depths)) if depths else None,
        consensus_source_frames=[int(row['frame']) for row, keep in zip(records, consensus_mask) if keep])
    if not report['accepted_frames']:
        report['fallback'] = 'Ray-pair refinement failed positive-depth or geometric consistency checks.'
    return poses, wrists, report
