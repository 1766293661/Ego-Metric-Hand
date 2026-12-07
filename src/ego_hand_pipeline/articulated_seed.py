"""Image-supported articulated MANO seeds; no observations are replaced.

This optional initializer keeps calibrated beta/scale and optimizes absolute
native MANO rotations. It has no temporal term, allowing extended fingers to
escape the neutral/prior finger configuration before the normal window fit.
"""
from __future__ import annotations

from dataclasses import replace
from itertools import combinations
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .pose_initialization import _intersect, _project


PARENTS = np.asarray([-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19])


def triangulate_articulated(data, model, *, max_reprojection_px=8.):
    """Independent pair consensus with conservative fixed-bone plausibility.

    A rejected joint is absent from the seed objective. Two-view agreement is
    not ground truth: weak depth/bone geometry is also rejected, never filled.
    """
    n, views = np.asarray(data['keypoints']).shape[:2]
    points = np.full((n, 21, 3), np.nan, np.float32)
    valid = np.asarray(data.get('point_valid_mask', np.isfinite(data['keypoints']).all(-1)), bool).copy()
    valid &= np.isfinite(data['keypoints']).all(-1)
    if 'detection_valid' in data:
        valid &= np.asarray(data['detection_valid'], bool)[:, :, None]
    if 'frame_indices' in data:
        valid &= (np.asarray(data['frame_indices']) >= 0)[:, :, None]
    if 'observation_weight' in data:
        reliability = np.asarray(data['observation_weight'])
        if reliability.shape != valid.shape:
            raise ValueError('observation_weight must match keypoints[T,V,21]')
        valid &= np.isfinite(reliability) & (reliability > 0)
    for frame in range(n):
        for joint in range(21):
            seen = np.flatnonzero(valid[frame, :, joint]).tolist()
            hypotheses = []
            for pair in combinations(seen, 2):
                estimate = _intersect(data, frame, joint, pair)
                if estimate is None:
                    continue
                point, _ = estimate
                errors = {view: np.linalg.norm(predicted-data['keypoints'][frame, view, joint])
                    for view in seen if (predicted := _project(point, data, view)) is not None}
                inliers = [view for view, error in errors.items() if error <= max_reprojection_px]
                if len(inliers) >= 2:
                    hypotheses.append((len(inliers), -np.mean([errors[v] for v in inliers]), point, inliers))
            if not hypotheses:
                continue
            _, _, point, inliers = max(hypotheses, key=lambda row: row[:2])
            refined = _intersect(data, frame, joint, inliers)
            if refined is not None:
                point = refined[0]
            if all((pixel := _project(point, data, view)) is not None
                   and np.linalg.norm(pixel-data['keypoints'][frame, view, joint]) <= max_reprojection_px
                   for view in inliers):
                points[frame, joint] = point
    with torch.inference_mode():
        neutral = model(torch.zeros((1, 3), dtype=model.betas.dtype, device=model.betas.device),
            torch.zeros((1, 45), dtype=model.betas.dtype, device=model.betas.device))['joints'][0].cpu().numpy()
    rejected = 0
    for frame in range(n):
        for joint in range(1, 21):
            parent = PARENTS[joint]
            if not np.isfinite(points[frame, [parent, joint]]).all():
                continue
            length = np.linalg.norm(points[frame, joint]-points[frame, parent])
            expected = np.linalg.norm(neutral[joint]-neutral[parent])
            if not .45*expected <= length <= 1.8*expected:
                points[frame, joint] = np.nan
                rejected += 1
        if np.isfinite(points[frame, 0]).all():
            far = np.linalg.norm(points[frame]-points[frame, :1], axis=-1) > .27
            rejected += int(far.sum())
            points[frame, far] = np.nan
    return points, {'triangulated_joint_count': int(np.isfinite(points).all(-1).sum()),
        'bone_or_extent_rejected': rejected, 'maximum_seed_reprojection_px': max_reprojection_px}


def initialize_articulated(data, model, theta, translation, *, iterations=100,
                           mode='pixel', triangulation_iterations=100, config=None,
                           pixel_loss='pseudo_huber'):
    """Return a guarded seed for the caller's unchanged temporal pixel fit.

    ``pixel`` directly fits pose/t to accepted current-image points without
    temporal regularization. ``triangulated`` first performs fixed-shape3D IK,
    then the same image refinement. Input arrays and model assets stay fixed.
    The candidate is accepted only if the original pixel objective improves.
    """
    from .legacy.optimize_multiview import MultiviewConfig, multiview_loss
    from .legacy.optimizer_observations import observation_inputs
    if mode not in ('pixel', 'triangulated', 'world'):
        raise ValueError('mode must be pixel, triangulated or world')
    if pixel_loss not in ('pseudo_huber', 'l2'):
        raise ValueError('pixel_loss must be pseudo_huber or l2')
    if iterations < 1 or triangulation_iterations < 1:
        raise ValueError('Seed iteration budgets must be positive')
    settings = replace(config or MultiviewConfig(), temporal_weight=0., temporal_velocity_weight=0.)
    inputs = observation_inputs(data, settings)
    before_theta = np.asarray(theta, np.float32).copy()
    before_t = np.asarray(translation, np.float32).copy()
    n = len(before_theta)
    if before_theta.shape != (n, 48) or before_t.shape != (n, 3):
        raise ValueError('Expected theta[T,48] and translation[T,3]')
    observed = inputs.measurement_frames & np.isfinite(before_theta).all(-1) & np.isfinite(before_t).all(-1)
    report = {'method': mode, 'new_2d_observations_created': False, 'fixed_beta_scale': True,
        'pixel_seed_loss': pixel_loss,
        'temporal_weight_during_seed': 0., 'image_supported_frames': int(observed.sum()),
        'iterations': iterations, 'accepted_frames': 0, 'triangulation': None}
    if not observed.any():
        report['fallback'] = 'No finite image-supported pose seed'
        return before_theta, before_t, report
    ids = np.flatnonzero(observed)
    device, dtype = model.betas.device, model.betas.dtype
    tensor = lambda value: torch.as_tensor(value, dtype=dtype, device=device)
    pose = torch.nn.Parameter(tensor(before_theta[ids]).clone())
    wrist = torch.nn.Parameter(tensor(before_t[ids]).clone())
    target = tensor(data['keypoints'][ids])
    weights = tensor(inputs.weights[ids])
    stamps = np.asarray(data['timestamps_ns'], np.int64)[ids]
    times = tensor((stamps-int(stamps[0]))*1e-9)
    eligible = torch.ones(len(ids), dtype=torch.bool, device=device)
    camera = [tensor(data[key]) for key in ('K', 'D', 'R', 't')]
    def image_objective():
        if pixel_loss == 'l2':
            from .legacy.optimize_multiview import project_views
            xyz = model(pose[:, :3], pose[:, 3:])['joints']+wrist[:, None]
            uv, depth = project_views(xyz, *camera, projection_kind=data['projection_kind'], return_depth=True)
            mask = (weights > 0) & torch.isfinite(target).all(-1)
            clean = torch.where(mask[..., None], target, uv.detach())
            priority = torch.ones_like(weights); priority[:, :, 0] = settings.wrist_weight
            value = ((uv-clean).square().sum(-1)*weights*priority).sum()/weights.sum().clamp_min(1)/settings.reprojection_sigma_px**2
            value += 100*((torch.relu(.01-depth)/.01).square()*weights).sum()/weights.sum().clamp_min(1)
            value += settings.prior_weight*model.standardized_pose_coefficients(pose[:, 3:]).square().mean()
            return value
        return multiview_loss(pose, wrist, target, weights, times, eligible, model,
            *camera, settings, projection_kind=data['projection_kind'])[0]
    def frame_cost(theta_value, t_value):
        from .legacy.optimize_multiview import project_views
        with torch.inference_mode():
            xyz = model(theta_value[:, :3], theta_value[:, 3:])['joints']+t_value[:, None]
            uv, depth = project_views(xyz, *camera, projection_kind=data['projection_kind'], return_depth=True)
            mask = (weights > 0) & torch.isfinite(target).all(-1)
            clean = torch.where(mask[..., None], target, uv)
            square = (uv-clean).square().sum(-1)
            robust = 2*settings.robust_delta_px**2*(torch.sqrt(1+square/settings.robust_delta_px**2)-1)
            priority = torch.ones_like(weights); priority[:, :, 0] = settings.wrist_weight
            denominator = weights.sum((1, 2)).clamp_min(1)
            value = (robust*weights*priority).sum((1, 2))/denominator/settings.reprojection_sigma_px**2
            value += 100*((torch.relu(.01-depth)/.01).square()*weights).sum((1, 2))/denominator
            value += settings.prior_weight*model.standardized_pose_coefficients(theta_value[:, 3:]).square().mean(-1)
            return value
    initial_cost = frame_cost(pose, wrist).cpu().numpy()
    started = time.perf_counter()
    if mode == 'world':
        world = np.asarray(data.get('world_landmarks_m_diagnostic', []), np.float32)
        if world.shape != (*np.asarray(data['keypoints']).shape[:2], 21, 3):
            report['world_fallback'] = 'No synchronized SDK world diagnostics; use original pixel seed'
        else:
            with torch.inference_mode():
                neutral = model(torch.zeros((1, 3), dtype=dtype, device=device),
                    model.prior_pose_mean[None])['joints'][0].cpu().numpy()
            width = float(np.linalg.norm(neutral[5]-neutral[17]))
            palm = np.asarray([0, 5, 9, 13, 17])
            source_frames, source_views, desired = [], [], []
            for i, frame in enumerate(ids):
                rotation = Rotation.from_rotvec(before_theta[frame, :3]).as_matrix()
                reference_palm = neutral[palm]@rotation.T
                for view in range(world.shape[1]):
                    estimate = world[frame, view].astype(float)
                    if (not np.isfinite(estimate).all() or inputs.weights[frame, view].sum() < 6
                            or (inputs.weights[frame, view, palm] > 0).sum() < 3):
                        continue
                    estimate -= estimate[:1]
                    detected_width = np.linalg.norm(estimate[5]-estimate[17])
                    if not .02 < detected_width < .15:
                        continue
                    estimate *= width/detected_width
                    u, _, vt = np.linalg.svd(estimate[palm].T@reference_palm)
                    correction = vt.T@u.T
                    if np.linalg.det(correction) < 0:
                        vt[-1] *= -1; correction = vt.T@u.T
                    desired.append(estimate@correction.T)
                    source_frames.append(i); source_views.append(view)
            if desired:
                source_frames = np.asarray(source_frames)
                variable = torch.nn.Parameter(tensor(before_theta[ids[source_frames]]).clone())
                target_world = tensor(np.asarray(desired))
                ik = torch.optim.LBFGS([variable], max_iter=triangulation_iterations, lr=.5,
                    line_search_fn='strong_wolfe')
                def world_closure():
                    ik.zero_grad()
                    predicted = model(variable[:, :3], variable[:, 3:])['joints']
                    loss = ((predicted-target_world)/.01).square().mean()
                    loss += .005*model.standardized_pose_coefficients(variable[:, 3:]).square().mean()
                    loss.backward()
                    return loss
                ik.step(world_closure)
                estimates = variable.detach().cpu().numpy()
                winner_cost, winner_pose = initial_cost.copy(), before_theta[ids].copy()
                selected_views = np.full(len(ids), -1, int)
                for view in range(world.shape[1]):
                    trial = before_theta[ids].copy()
                    matching = np.flatnonzero(np.asarray(source_views) == view)
                    matching_frames = source_frames[matching]
                    trial[matching_frames] = estimates[matching]
                    costs = frame_cost(tensor(trial), wrist).cpu().numpy()
                    accepted = np.isfinite(costs) & (costs < winner_cost)
                    winner_pose[accepted], winner_cost[accepted] = trial[accepted], costs[accepted]
                    selected_views[accepted] = view
                with torch.no_grad():
                    pose.copy_(tensor(winner_pose))
                report['world_seed'] = {'candidate_count': len(desired),
                    'selected_candidate_frames': int((selected_views >= 0).sum()),
                    'selected_view_indices': selected_views.tolist(),
                    'use': 'Numerical IK seed only; never added as an observation or final3D loss',
                    'orientation': 'Wrist-relative diagnostic palm Kabsch aligned to existing calibrated palm seed',
                    'scale': 'Fixed MANO MCP width; model beta/scale unchanged'}
            else:
                report['world_fallback'] = 'No finite image-supported world diagnostics'
    if mode == 'triangulated':
        xyz, information = triangulate_articulated(data, model)
        report['triangulation'] = information
        selected = tensor(xyz[ids])
        valid3d = torch.isfinite(selected).all(-1)
        clean3d = torch.nan_to_num(selected)
        ik = torch.optim.LBFGS([pose, wrist], max_iter=triangulation_iterations, lr=.5,
            line_search_fn='strong_wolfe')
        def ik_closure():
            ik.zero_grad()
            predicted = model(pose[:, :3], pose[:, 3:])['joints']+wrist[:, None]
            residual = ((predicted-clean3d)/.01).square().sum(-1)
            loss = (residual*valid3d).sum()/valid3d.sum().clamp_min(1)
            loss += .01*model.standardized_pose_coefficients(pose[:, 3:]).square().mean()
            loss.backward()
            return loss
        if valid3d.any():
            ik.step(ik_closure)
    optimizer = torch.optim.LBFGS([pose, wrist], max_iter=iterations, lr=.5, line_search_fn='strong_wolfe')
    def closure():
        optimizer.zero_grad()
        loss = image_objective()
        loss.backward()
        return loss
    optimizer.step(closure)
    final_cost = frame_cost(pose, wrist).cpu().numpy()
    accepted = np.isfinite(final_cost) & (final_cost < initial_cost)
    candidate_theta, candidate_t = pose.detach().cpu().numpy(), wrist.detach().cpu().numpy()
    accepted &= np.isfinite(candidate_theta).all(-1) & np.isfinite(candidate_t).all(-1) & (candidate_t[:, 2] > settings.min_wrist_depth_m)
    before_theta[ids[accepted]], before_t[ids[accepted]] = candidate_theta[accepted], candidate_t[accepted]
    report.update(accepted_frames=int(accepted.sum()), elapsed_s=time.perf_counter()-started,
        mean_original_pixel_objective_before=float(np.mean(initial_cost)),
        mean_original_pixel_objective_candidate=float(np.mean(final_cost)),
        mean_original_pixel_objective_selected=float(np.mean(np.where(accepted, final_cost, initial_cost))))
    return before_theta, before_t, report
