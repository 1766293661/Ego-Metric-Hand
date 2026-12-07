"""Robust calibrated multi-view wrist/palm seeds, never new2D observations.

The returned theta/t are numerical initial values in the existing physical
reference. Unsupported geometry leaves the caller's fallback untouched.
"""
from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

PALM = np.asarray([0, 5, 9, 13, 17])


def _project(point, data, view):
    xyz = data['R'][view] @ point + data['t'][view]
    if not np.isfinite(xyz).all() or xyz[2] <= .01:
        return None
    k = data['K'][view]
    if int(data['projection_kind'][view]) == 1:
        p = k @ xyz
        return p[:2]/p[2]
    return cv2.fisheye.projectPoints(xyz.reshape(1,1,3), np.zeros(3), np.zeros(3),
        k, data['D'][view])[0].reshape(2)


def _intersect(data, frame, joint, views):
    from .legacy.optimize_multiview import pixel_to_normalized_ray
    equations = []
    rays = []
    for v in views:
        ray = pixel_to_normalized_ray(data['keypoints'][frame,v,joint],
            data['K'][v], data['D'][v], data['projection_kind'][v])
        p = np.c_[data['R'][v], data['t'][v]]
        equations.extend([ray[0]*p[2]-p[0], ray[1]*p[2]-p[1]])
        direction = data['R'][v].T @ np.r_[ray,1.]
        rays.append(direction/np.linalg.norm(direction))
    parallax = max(np.rad2deg(np.arccos(np.clip(a@b,-1,1))) for a,b in combinations(rays,2))
    if parallax < .5:
        return None
    _,_,vt = np.linalg.svd(np.asarray(equations))
    if abs(vt[-1,3]) < 1e-10:
        return None
    point = vt[-1,:3]/vt[-1,3]
    if not np.isfinite(point).all() or not .081 < point[2] < 3.:
        return None
    if any(_project(point,data,v) is None for v in views):
        return None
    return point,parallax


def triangulate_palm(data, *, max_reprojection_px=12.):
    """Pair consensus then inlier refit; cheirality and ray-parallax checked."""
    n,views,joints = np.asarray(data['keypoints']).shape[:3]
    xyz = np.full((n,joints,3), np.nan)
    residual = np.full((n,joints), np.nan)
    parallax = np.full((n,joints), np.nan)
    valid = np.asarray(data.get('point_valid_mask', np.isfinite(data['keypoints']).all(-1)),bool).copy()
    valid &= np.isfinite(data['keypoints']).all(-1)
    if 'detection_valid' in data:
        valid &= np.asarray(data['detection_valid'])[:,:,None]
    if 'frame_indices' in data:
        valid &= (np.asarray(data['frame_indices'])>=0)[:,:,None]
    for frame in range(n):
        for joint in PALM:
            seen = np.flatnonzero(valid[frame,:,joint]).tolist()
            if len(seen)<2:
                continue
            hypotheses = []
            for pair in combinations(seen,2):
                result = _intersect(data,frame,joint,pair)
                if result is None:
                    continue
                point,angle = result
                errors = {v:float(np.linalg.norm(_project(point,data,v)-data['keypoints'][frame,v,joint]))
                    for v in seen if _project(point,data,v) is not None}
                inliers = [v for v,e in errors.items() if e<=max_reprojection_px]
                if len(inliers)>=2:
                    hypotheses.append((len(inliers),-float(np.mean([errors[v] for v in inliers])),point,inliers,angle))
            if not hypotheses:
                continue
            _,_,point,inliers,angle = max(hypotheses,key=lambda item:item[:2])
            refined = _intersect(data,frame,joint,inliers)
            if refined is not None:
                point,angle = refined
            errors = [np.linalg.norm(_project(point,data,v)-data['keypoints'][frame,v,joint]) for v in inliers]
            if max(errors)>max_reprojection_px:
                continue
            xyz[frame,joint],residual[frame,joint],parallax[frame,joint] = point,np.mean(errors),angle
    return xyz,residual,parallax


def initialize_from_multiview(data, model, theta, translation):
    """Seed metric wrists using conditional depth uncertainty and a palm prior.

    Well-conditioned triangulation is retained exactly. Weak depth is blended
    with a same-image fixed-shape palm estimate along the reference wrist ray;
    unavailable palm estimates retain the caller's fallback. These are numeric
    seeds, never new observations or a claim of measured 3D ground truth.
    """
    poses = np.asarray(theta,np.float32).copy()
    wrist = np.asarray(translation,np.float32).copy()
    if poses.shape!=(len(wrist),48) or wrist.shape!=(len(poses),3):
        raise ValueError('Expected numerical theta[T,48] and translation[T,3] seeds')
    original_theta, original_wrist = poses.copy(), wrist.copy()
    fixed = np.asarray(data.get('fixed_seed_context_mask', np.zeros(len(wrist), bool)))
    if fixed.shape != (len(wrist),) or fixed.dtype != np.bool_:
        raise ValueError('fixed_seed_context_mask must contain boolean flags[T]')
    geometry = {key:np.asarray(data[key]) for key in ('keypoints','K','D','R','t','projection_kind')}
    for key in ('point_valid_mask','detection_valid','frame_indices'):
        if key in data:geometry[key]=np.asarray(data[key])
    points,residual,parallax = triangulate_palm(geometry)
    valid = np.asarray(geometry.get('point_valid_mask', np.isfinite(geometry['keypoints']).all(-1)), bool).copy()
    valid &= np.isfinite(geometry['keypoints']).all(-1)
    if 'detection_valid' in geometry:
        valid &= geometry['detection_valid'][:, :, None]
    if 'frame_indices' in geometry:
        valid &= geometry['frame_indices'][:, :, None] >= 0
    # Prefer an explicitly named camera; otherwise the physical reference has
    # identity extrinsics. No inference from camera names or baseline length.
    camera_ids = list(data.get('camera_ids', []))
    named_reference = data.get('reference_camera_id', data.get('reference_camera'))
    if named_reference in camera_ids:
        reference = camera_ids.index(named_reference)
    else:
        reference = int(np.argmin(np.linalg.norm(geometry['R']-np.eye(3), axis=(1, 2))
                                  + np.linalg.norm(geometry['t'], axis=1)))
    metadata = {'method':'Calibrated triangulation with conditional depth uncertainty and fixed-shape palm-ray fallback.',
        'new_2d_observations_created':False,'finger_pose_prior_changed':False,
        'fixed_beta_scale_unchanged':True,
        'translation_frames':0,'rotation_frames':0,'palm_consensus_frames':0,
        'minimum_parallax_deg':.5,'maximum_inlier_reprojection_px':12.,
        'context_policy':'Accepted fixed context is retained exactly; caller may also restore its context afterward.',
        'triangulated_palm_points':int(np.isfinite(points).all(-1).sum()),
        'attempted_palm_points':int((np.asarray(geometry.get('point_valid_mask',
            np.isfinite(geometry['keypoints']).all(-1)))[:,:,PALM].sum(axis=1)>=2).sum()),
        'rejected_palm_frames':0, 'depth_reference_view':reference,
        'depth_uncertainty':[], 'fully_triangulated_depth_frames':0,
        'blended_depth_frames':0, 'monocular_depth_frames':0,
        'caller_fallback_depth_frames':0,
        'uncertainty_assumptions':[
            'First-order independent pixel noise with a 1px floor; calibrated cameras are treated as exact.',
            'Relative depth sigma <=5% retains triangulation; >=25% uses the available palm prior.',
            'Reliability is a heuristic blending strength, not measured accuracy or detector confidence.',
            'Wrong correlated correspondences and calibration bias may evade this conditional estimate.']}
    metadata['rejected_or_unsupported_palm_points'] = metadata['attempted_palm_points']-metadata['triangulated_palm_points']
    good_wrist = np.isfinite(points[:,0]).all(-1)
    reliability = np.zeros(len(wrist), float)
    from .triangulation_uncertainty import estimate_triangulation_uncertainty
    for frame in range(len(wrist)):
        if not good_wrist[frame]:
            metadata['depth_uncertainty'].append(None)
            continue
        inliers = []
        for view in np.flatnonzero(valid[frame,:,0]):
            pixel = _project(points[frame,0], geometry, view)
            if pixel is not None and np.linalg.norm(pixel-geometry['keypoints'][frame,view,0]) <= 12.:
                inliers.append(int(view))
        estimate = estimate_triangulation_uncertainty(points[frame,0],
            {**geometry, 'observed_pixels':geometry['keypoints'][frame,:,0]},
            inliers, reference_view=reference)
        metadata['depth_uncertainty'].append(estimate)
        reliability[frame] = estimate['depth_reliability'] if estimate['supported'] else 0.
    metadata['depth_reliability'] = reliability.tolist()
    strong = good_wrist & (reliability >= 1.) & ~fixed
    weak = good_wrist & (reliability < 1.) & ~fixed
    wrist[strong] = points[strong,0]
    metadata['fully_triangulated_depth_frames'] = int(strong.sum())
    # Only weak, genuinely triangulated frames request a monocular alternative.
    # A single-view or zero-parallax input keeps the established honest fallback.
    if weak.any():
        from .monocular_ray_initialization import initialize_from_monocular_rays
        mono = {key:geometry[key][reference:reference+1]
                for key in ('K','D','R','t','projection_kind')}
        mono['keypoints'] = geometry['keypoints'][:,reference:reference+1]
        mono['point_valid_mask'] = valid[:,reference:reference+1].copy()
        mono['point_valid_mask'][~weak] = False
        mono['fixed_seed_context_mask'] = fixed
        mono_pose, mono_wrist, mono_report = initialize_from_monocular_rays(
            mono, model, poses, wrist)
        metadata['monocular_depth_fallback'] = mono_report
        accepted_depth = set(mono_report['translation_frame_indices'])
        from .legacy.optimize_multiview import pixel_to_normalized_ray
        for frame in np.flatnonzero(weak):
            if frame not in accepted_depth or not valid[frame,reference,0]:
                metadata['caller_fallback_depth_frames'] += 1
                continue
            camera_r = geometry['R'][reference]
            camera_t = geometry['t'][reference]
            measured_depth = (camera_r@points[frame,0]+camera_t)[2]
            prior_depth = (camera_r@mono_wrist[frame]+camera_t)[2]
            alpha = reliability[frame]
            depth = alpha*measured_depth+(1-alpha)*prior_depth
            ray = pixel_to_normalized_ray(geometry['keypoints'][frame,reference,0],
                geometry['K'][reference],geometry['D'][reference],geometry['projection_kind'][reference])
            if not np.isfinite(depth) or not .08 < depth < 3.:
                metadata['caller_fallback_depth_frames'] += 1
                continue
            # A changed Z changes X and Y as well. Keep the complete wrist on
            # the current reference-image ray instead of retaining noisy XY.
            wrist[frame] = camera_r.T@(np.r_[ray*depth,depth]-camera_t)
            poses[frame,:3] = mono_pose[frame,:3]
            metadata['blended_depth_frames' if alpha > 0 else 'monocular_depth_frames'] += 1
    metadata['translation_frames'] = (metadata['fully_triangulated_depth_frames']
        +metadata['blended_depth_frames']+metadata['monocular_depth_frames'])
    with torch.inference_mode():
        neutral = model(torch.zeros((1,3),dtype=model.betas.dtype,device=model.betas.device),
            model.prior_pose_mean[None])['joints'][0].cpu().numpy()
    rotations,frame_ids,rotation_weights = [],[],[]
    for frame in np.flatnonzero(good_wrist & (reliability > 0)):
        good = np.isfinite(points[frame,PALM]).all(-1)
        if good.sum()<3:
            continue
        source = neutral[PALM[good]]-neutral[0]
        target = points[frame,PALM[good]]-points[frame,0]
        # A collinear or nearly collapsed palm cannot determine an orientation.
        if np.linalg.svd(source,compute_uv=False)[1]<.005 or np.linalg.svd(target,compute_uv=False)[1]<.005:
            metadata['rejected_palm_frames']+=1
            continue
        u,_,vt = np.linalg.svd(source.T@target)
        rotation = vt.T@u.T
        if np.linalg.det(rotation)<0:
            vt[-1]*=-1;rotation=vt.T@u.T
        if np.max(np.linalg.norm(source@rotation.T-target,axis=-1))>.06:
            metadata['rejected_palm_frames']+=1
            continue
        rotations.append(rotation);frame_ids.append(frame);rotation_weights.append(reliability[frame])
    if not rotations:
        metadata['rotation_frames'] = int(np.any(poses[:,:3] != original_theta[:,:3],axis=1).sum())
        metadata['fallback']='No reliable triangulated palm rotation; retain monocular palm or caller orientation seeds.'
        return poses,wrist,metadata
    rotations = Rotation.from_matrix(np.asarray(rotations))
    rotation_weights = np.asarray(rotation_weights)
    distances = np.asarray([(rotation.inv()*rotations).magnitude() for rotation in rotations])
    medoid = int(np.argmin(np.average(distances,axis=1,weights=rotation_weights)))
    accepted = distances[medoid]<=np.deg2rad(45.)
    consensus = rotations[accepted].mean(weights=rotation_weights[accepted])
    # Opposite palm normal is a possible poorly conditioned solution. Compare
    # complete current-image palm projections using the SAME measured targets.
    # This chooses a seed only; it never modifies observations or the loss.
    axes = np.eye(3)
    candidates = [consensus.as_matrix()]
    candidates.extend(consensus.as_matrix()@Rotation.from_rotvec(axis*np.pi).as_matrix() for axis in axes)
    def score(rotation):
        errors=[]
        weights=[]
        for frame in range(len(poses)):
            if reliability[frame] <= 0 or not np.isfinite(wrist[frame]).all():continue
            for view in range(geometry['keypoints'].shape[1]):
                for joint in PALM:
                    target=geometry['keypoints'][frame,view,joint]
                    if not np.isfinite(target).all():continue
                    if not valid[frame,view,joint]:continue
                    predicted=_project(rotation@neutral[joint]+wrist[frame],geometry,view)
                    if predicted is not None:
                        errors.append(np.linalg.norm(predicted-target))
                        weights.append(reliability[frame])
        return float(np.average(np.minimum(errors,100.),weights=weights)) if errors else float('inf')
    scores=[score(rotation) for rotation in candidates]
    winner=int(np.argmin(scores))
    if not np.isfinite(scores[winner]):
        metadata['fallback']='No finite palm projection score; preserve original rotation seed.'
        return poses,wrist,metadata
    rotate = good_wrist & (reliability > 0) & ~fixed
    poses[rotate,:3]=Rotation.from_matrix(candidates[winner]).as_rotvec()
    poses[fixed],wrist[fixed] = original_theta[fixed],original_wrist[fixed]
    metadata.update(rotation_frames=int((rotate | np.any(poses[:,:3] != original_theta[:,:3],axis=1)).sum()),palm_consensus_frames=int(accepted.sum()),
        consensus_source_frames=[int(frame) for frame,keep in zip(frame_ids,accepted) if keep],
        candidate_palm_mean_clipped_error_px=scores,selected_rotation_candidate=winner,
        triangulated_wrist_reprojection_mean_px=float(np.nanmean(residual[:,0])) if good_wrist.any() else None,
        median_wrist_parallax_deg=float(np.nanmedian(parallax[:,0])) if good_wrist.any() else None)
    return poses,wrist,metadata
