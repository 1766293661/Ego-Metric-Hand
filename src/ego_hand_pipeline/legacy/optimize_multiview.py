"""Selected-camera MANO fitting in a declared physical reference system.

One theta and wrist translation per capture instant are shared by all views.
Missing camera frames contribute zero reprojection loss. Current measurements
and optional tracker estimates retain separate confidence and provenance.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time

from .runtime_compat import apply
apply()
import numpy as np
import cv2
import torch
from torch import nn
from torch.nn import functional as F

from .pose_model import FixedShapeMANO, axis_angle_to_matrix, project_equidistant, project_pinhole
from .temporal_regularization import acceleration_regularization
from .optimizer_observations import observation_inputs, TRACKER_ARRAY_KEYS

OPTIMIZER_ALGORITHM_VERSION='v5'
PROJECTION_NAMES=('equidistant4','pinhole')


@dataclass
class MultiviewConfig:
    score_threshold: float = .3
    minimum_unique_joints: int = 6
    max_inferred_gap_s: float = .25
    maximum_adjacent_dt_s: float = .2
    robust_delta_px: float = 5.
    reprojection_sigma_px: float = 5.
    wrist_weight: float = 50.
    temporal_weight: float = .2
    prior_weight: float = .01
    angular_velocity_sigma_rad_s: float = 4.
    translation_velocity_sigma_m_s: float = .5
    temporal_velocity_weight: float = 0.
    root_angular_speed_limit_rad_s: float = 0.
    translation_acceleration_sigma_m_s2: float = 5.
    angular_acceleration_sigma_rad_s2: float = 100.
    local_rotation_acceleration_weight: float = 0.
    joint_acceleration_sigma_m_s2: float = 10.
    min_wrist_depth_m: float = .08
    translation_parameter_scale_m: float = 1.
    window_frames: int = 48
    context_frames: int = 8
    outer_steps: int = 5
    lbfgs_iterations: int = 200
    threads: int = 2


def projection_kind_array(value,views):
    """Validate declared camera models; legacy inputs retain all equidistant4."""
    kind=np.zeros(views,dtype=np.int8) if value is None else np.asarray(value)
    if kind.shape!=(views,) or not np.isin(kind,[0,1]).all():
        raise ValueError('projection_kind must be [V] containing only 0=equidistant4 or 1=pinhole')
    return kind.astype(np.int8,copy=True)


def pixel_to_normalized_ray(pixel,K,D,projection_kind=0):
    """Undo the selected camera model for independent translation seeding."""
    if projection_kind==0:
        return cv2.fisheye.undistortPoints(np.asarray(pixel,dtype=np.float64).reshape(1,1,2),
            np.asarray(K,dtype=np.float64),np.asarray(D,dtype=np.float64)).reshape(2)
    if projection_kind==1:
        ray=np.linalg.solve(np.asarray(K,dtype=np.float64),np.r_[np.asarray(pixel,dtype=float),1.])
        return ray[:2]/ray[2]
    raise ValueError('Unknown projection_kind')


def project_views(joints_reference_m,K,D,R,camera_t,return_depth=False,*,projection_kind=None):
    """X_v=R_v X_reference+t_v; all camera parameters stay in physical units."""
    camera_points=torch.matmul(joints_reference_m[:,None],R[None].transpose(-1,-2))
    camera_points=camera_points+camera_t[None,:,None,:]
    if projection_kind is None:
        return project_equidistant(camera_points,K,D,return_depth=return_depth)
    kind=torch.as_tensor(projection_kind,device=camera_points.device)
    if kind.shape!=(len(K),) or not bool(((kind==0)|(kind==1)).all()):
        raise ValueError('projection_kind must contain one supported model per camera')
    # Rectified recordings use only pinhole cameras. Avoid evaluating the
    # unused fisheye polynomial/atan graph on every optimizer closure.
    if bool((kind==1).all()):
        projected=project_pinhole(camera_points,K)
        return (projected,camera_points[...,2]) if return_depth else projected
    if bool((kind==0).all()):
        projected=project_equidistant(camera_points,K,D)
        return (projected,camera_points[...,2]) if return_depth else projected
    equidistant=project_equidistant(camera_points,K,D)
    pinhole=project_pinhole(camera_points,K)
    projected=torch.where((kind==1)[None,:,None,None],pinhole,equidistant)
    return (projected,camera_points[...,2]) if return_depth else projected


def multiview_masks(data,config):
    times=np.asarray(data['timestamps_ns'],dtype=np.int64)
    n,v=np.asarray(data['keypoints']).shape[:2]
    if len(times)!=n or n<2 or np.any(np.diff(times)<=0):
        raise ValueError('Reference timestamps must be strictly increasing with at least two frames')
    frame_indices=np.asarray(data['frame_indices'])
    if frame_indices.shape!=(n,v):
        raise ValueError('Expected native camera frame_indices[T,V] with -1 for absent views')
    resolution=np.asarray(data['resolution'])
    if resolution.shape!=(v,2):
        raise ValueError('Expected camera resolutions[V,2]')
    # This public mask query must remain independent of filtered-target
    # validation. The fitting entry point validates its targets separately.
    mask_data={key:value for key,value in data.items() if key!='optimizer_keypoints'}
    inputs=observation_inputs(mask_data,config)
    return inputs.measurement_mask,inputs.measurement_frames,inputs.usable


def multiview_loss(theta,wrist_t,target,weights,timestamps,eligible,model,K,D,R,camera_t,config,*,projection_kind=None,
                   depth_reliability=None,depth_axis=None):
    finite_pose=torch.isfinite(theta).all(-1)&torch.isfinite(wrist_t).all(-1)
    clean_theta=torch.where(finite_pose[:,None],theta,torch.zeros_like(theta))
    clean_wrist=torch.where(finite_pose[:,None],wrist_t,torch.zeros_like(wrist_t))
    local=model(clean_theta[:,:3],clean_theta[:,3:])['joints']
    reference=local+clean_wrist[:,None,:]
    uv,depth=project_views(reference,K,D,R,camera_t,return_depth=True,projection_kind=projection_kind)
    # Mask BEFORE arithmetic: NaNs in missing views cannot leak into 0*NaN.
    valid=(weights>0)&torch.isfinite(weights)&torch.isfinite(target).all(-1)&finite_pose[:,None,None]
    clean_target=torch.where(valid[...,None],target,uv.detach())
    clean_weights=torch.where(valid,weights,torch.zeros_like(weights))
    error2=(uv-clean_target).square().sum(-1)
    robust=2*config.robust_delta_px**2*(torch.sqrt(1+error2/config.robust_delta_px**2)-1)
    denominator=clean_weights.sum().clamp_min(1)
    # Joint0 is the MANO wrist. Keep the same confidence/visibility gate, but
    # give its accepted residual the user-requested priority over finger joints.
    joint_priority=torch.ones_like(clean_weights)
    joint_priority[...,0]=config.wrist_weight
    reprojection=(robust*clean_weights*joint_priority).sum()/denominator/config.reprojection_sigma_px**2
    # Absent/invalid views contribute no depth or reprojection penalties.
    barrier=(F.relu(.01-depth)/.01).square()
    reprojection=reprojection+100*(barrier*clean_weights).sum()/denominator

    temporal,temporal_terms=acceleration_regularization(theta,wrist_t,local,timestamps,eligible,config,
        depth_reliability=depth_reliability,depth_axis=depth_axis)
    prior_per_frame=model.standardized_pose_coefficients(clean_theta[:,3:]).square().mean(-1)
    prior_mask=eligible&finite_pose
    prior=torch.where(prior_mask,prior_per_frame,torch.zeros_like(prior_per_frame)).sum()/prior_mask.sum().clamp_min(1)
    total=reprojection+config.temporal_weight*temporal+config.prior_weight*prior
    return total,{'reprojection':reprojection,'temporal':temporal,'prior':prior,**temporal_terms}


def optimizer_targets(data,mask):
    """Filtered wrist targets cannot expand the original observation mask."""
    raw=np.asarray(data['keypoints'])
    selected=np.asarray(data.get('optimizer_keypoints',raw))
    if selected.shape!=raw.shape:
        raise ValueError('optimizer_keypoints must match raw keypoints[T,V,21,2]')
    raw_finite=np.isfinite(raw).all(-1)
    target_finite=np.isfinite(selected).all(-1)
    if np.any(target_finite&~raw_finite):
        raise ValueError('Filtered targets may not manufacture missing 2D observations')
    if np.any(mask&~target_finite):
        raise ValueError('Every accepted raw observation needs a finite optimizer target')
    return selected


def fit_multiview_sequence(data,model,theta0=None,translation0=None,config=None,progress=None):
    config=config or MultiviewConfig()
    if (isinstance(config.translation_parameter_scale_m,bool)
            or not np.isfinite(config.translation_parameter_scale_m)
            or config.translation_parameter_scale_m<=0):
        raise ValueError('translation_parameter_scale_m must be finite and positive')
    translation_unit=float(config.translation_parameter_scale_m)
    if (isinstance(config.local_rotation_acceleration_weight,bool)
            or not np.isfinite(config.local_rotation_acceleration_weight)
            or config.local_rotation_acceleration_weight<0):
        raise ValueError('local_rotation_acceleration_weight must be finite and nonnegative')
    if not 0<=config.score_threshold<=1 or not 1<=config.minimum_unique_joints<=21:
        raise ValueError('Invalid confidence or joint-count threshold')
    if min(config.window_frames,config.outer_steps,config.lbfgs_iterations)<1 or config.context_frames<0:
        raise ValueError('Invalid optimization budget or context')
    if min(config.robust_delta_px,config.reprojection_sigma_px,config.maximum_adjacent_dt_s,
           config.angular_velocity_sigma_rad_s,config.translation_velocity_sigma_m_s,config.min_wrist_depth_m,
           config.translation_acceleration_sigma_m_s2,config.angular_acceleration_sigma_rad_s2,
           config.joint_acceleration_sigma_m_s2)<=0:
        raise ValueError('Loss scales, dt bound and depth must be positive')
    if min(config.temporal_weight,config.prior_weight,config.max_inferred_gap_s,config.temporal_velocity_weight)<0:
        raise ValueError('Loss weights and gap limit must be nonnegative')
    if (not np.isfinite(config.root_angular_speed_limit_rad_s)
            or config.root_angular_speed_limit_rad_s < 0):
        raise ValueError('Root angular speed limit must be finite and nonnegative')
    if not np.isfinite(config.wrist_weight) or config.wrist_weight<=0:
        raise ValueError('Wrist reprojection weight must be positive and finite')
    if any(p.requires_grad for p in model.parameters()) or model.betas.requires_grad or model.scale.requires_grad:
        raise ValueError('Shape model, beta and scale must stay fixed')
    mask,observed,usable=multiview_masks(data,config)
    inputs=observation_inputs(data,config)
    target_points=inputs.targets
    if observed.sum()<2:
        raise ValueError('Too few supported capture instants across the available views')
    n,v=np.asarray(data['keypoints']).shape[:2]
    projection_kind=projection_kind_array(data.get('projection_kind'),v)
    theta0=data.get('initial_theta') if theta0 is None else theta0
    translation0=data.get('initial_translation_m') if translation0 is None else translation0
    if theta0 is None or translation0 is None:
        raise ValueError('Provide finite initial_theta[T,48] and initial_translation_m[T,3] in the reference camera')
    theta=np.asarray(theta0,dtype=np.float32).copy()
    translation=np.asarray(translation0,dtype=np.float32).copy()
    if theta.shape!=(n,48) or translation.shape!=(n,3):
        raise ValueError('Invalid reference-coordinate initialization shape')
    fixed_context=np.asarray(data.get('fixed_seed_context_mask',np.zeros(n,bool)))
    if fixed_context.shape!=(n,) or fixed_context.dtype!=np.bool_:
        raise ValueError('fixed_seed_context_mask must contain boolean flags[T]')
    if (np.any(fixed_context & (~np.isfinite(theta).all(-1) | ~np.isfinite(translation).all(-1)))
            or np.any(translation[fixed_context,2]<=config.min_wrist_depth_m)):
        raise ValueError('Fixed committed context must be finite and above the physical depth floor')
    # Initializer endpoints intentionally stay NaN. Unknown parameters get an
    # independent neutral numerical seed, never a neighboring frame's pose.
    # These seeds are NOT observations and unsupported output remains NaN.
    seed_missing=~np.isfinite(theta).all(-1)|~np.isfinite(translation).all(-1)
    if seed_missing.any():
        theta[seed_missing]=0
        theta[seed_missing,3:]=model.prior_pose_mean.detach().cpu().numpy()
        translation[seed_missing]=[0,0,.6]
        for frame in np.flatnonzero(seed_missing&inputs.input_mask.any(axis=(1,2))):
            counts=inputs.input_mask[frame].sum(-1)
            view=int(np.argmax(counts))
            good=inputs.input_mask[frame,view]
            pixel=(target_points[frame,view,0] if good[0]
                   else np.median(target_points[frame,view,good],axis=0))
            ray=pixel_to_normalized_ray(pixel,data['K'][view],data['D'][view],projection_kind[view])
            point_in_view=np.r_[ray*.6,.6]
            translation[frame]=np.asarray(data['R'][view]).T@(point_in_view-np.asarray(data['t'][view]))
    initial_theta_used=theta.copy()
    initial_translation_used=translation.copy()
    translation[~fixed_context,2]=np.maximum(translation[~fixed_context,2],config.min_wrist_depth_m+1e-4)
    for name,shape in [('K',(v,3,3)),('D',(v,4)),('R',(v,3,3)),('t',(v,3))]:
        value=np.asarray(data[name])
        if value.shape!=shape or not np.isfinite(value).all():
            raise ValueError(f'Expected finite {name}{shape}')
    device,dtype=model.betas.device,model.betas.dtype
    def tensor(value):return torch.as_tensor(value,device=device,dtype=dtype)
    K,D,R,camera_t=(tensor(data[name]) for name in ['K','D','R','t'])
    target=tensor(target_points)
    weights=tensor(inputs.weights)
    timestamps=tensor((np.asarray(data['timestamps_ns'],dtype=np.int64)-int(data['timestamps_ns'][0]))/1e9)
    active=torch.as_tensor(usable,device=device,dtype=torch.bool)
    depth_reliability = tensor(data['depth_reliability']) if 'depth_reliability' in data else None
    depth_axis = tensor(data['depth_axis']) if 'depth_axis' in data else None
    fixed_beta=model.betas.clone()
    fixed_scale=model.scale.clone()
    torch.set_num_threads(config.threads)
    history=[]
    # One joint pose/translation, projected to EVERY calibrated camera per closure.
    for start in range(0,n,config.window_frames):
        end=min(n,start+config.window_frames)
        if not usable[start:end].any():continue
        context_start=max(0,start-config.context_frames)
        offset=start-context_start
        history_theta=tensor(theta[context_start:start])
        history_t=tensor(translation[context_start:start])
        pose_variable=nn.Parameter(tensor(theta[start:end]).clone())
        raw=tensor(translation[start:end]).clone()
        z=raw[:,2]-config.min_wrist_depth_m
        raw[:,2]=z+torch.log(-torch.expm1(-z))
        # Reparameterize only the optimizer coordinates. Physical translation,
        # inverse-softplus seed, depth floor and loss retain their metre units.
        translation_variable=nn.Parameter(raw/translation_unit)
        frozen_mask=torch.as_tensor(fixed_context[context_start:end],device=device,dtype=torch.bool)
        frozen_theta=tensor(initial_theta_used[context_start:end])
        frozen_wrist=tensor(initial_translation_used[context_start:end])
        optimizer=torch.optim.LBFGS([pose_variable,translation_variable],lr=.5,
                                    max_iter=config.lbfgs_iterations,max_eval=config.lbfgs_iterations*2,
                                    history_size=12,line_search_fn='strong_wolfe',
                                    tolerance_grad=1e-6,tolerance_change=1e-8)
        def current():
            physical_raw=translation_variable*translation_unit
            wrist=torch.cat([physical_raw[:,:2],config.min_wrist_depth_m+F.softplus(physical_raw[:,2:])],-1)
            pose=torch.cat([history_theta,pose_variable])
            wrist=torch.cat([history_t,wrist])
            # Apply fixed physical context before BOTH loss evaluation and
            # final theta/t materialization; no optimizer-coordinate leakage.
            pose=torch.where(frozen_mask[:,None],frozen_theta,pose)
            wrist=torch.where(frozen_mask[:,None],frozen_wrist,wrist)
            return pose,wrist
        def evaluate():
            pose,wrist=current()
            return multiview_loss(pose,wrist,target[context_start:end],weights[context_start:end],
                                  timestamps[context_start:end],active[context_start:end],model,K,D,R,camera_t,config,
                                  projection_kind=projection_kind,
                                  depth_reliability=(depth_reliability[context_start:end] if depth_reliability is not None else None),
                                  depth_axis=depth_axis)
        def closure():
            optimizer.zero_grad(set_to_none=True)
            loss,_=evaluate()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite multiview loss')
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in [pose_variable,translation_variable]):
                raise FloatingPointError('Nonfinite multiview gradient')
            return loss
        with torch.no_grad():initial,initial_terms=evaluate()
        best=float(initial)
        best_pose=pose_variable.detach().clone();best_t=translation_variable.detach().clone()
        for step in range(config.outer_steps):
            previous_iterations=optimizer.state[pose_variable].get('n_iter',0)
            optimizer.step(closure)
            with torch.no_grad():loss,terms=evaluate()
            value=float(loss)
            if np.isfinite(value) and value<best:
                best=value;best_pose=pose_variable.detach().clone();best_t=translation_variable.detach().clone()
            row={'start':start,'end':end,'step':step,'total':value,**{k:float(x) for k,x in terms.items()}}
            history.append(row)
            if progress:progress(json.dumps(row))
            # LBFGS returns before entering its iteration loop when its own
            # gradient convergence criterion is already met. Repeating the
            # identical call cannot improve this fixed objective.
            if optimizer.state[pose_variable].get('n_iter',0)==previous_iterations:
                history.append({'window_start':start,'window_end':end,
                    'converged':True,'reason':'LBFGS gradient tolerance met'})
                break
        with torch.no_grad():
            pose_variable.copy_(best_pose);translation_variable.copy_(best_t)
            pose,wrist=current()
            theta[start:end]=pose[offset:].cpu().numpy();translation[start:end]=wrist[offset:].cpu().numpy()
        history.append({'window_start':start,'window_end':end,'initial_total':float(initial),'best_total':best})
    if not torch.equal(model.betas,fixed_beta) or not torch.equal(model.scale,fixed_scale):
        raise RuntimeError('Fixed shape changed')
    joints=np.empty((n,21,3),dtype=np.float32)
    projected=np.empty((n,v,21,2),dtype=np.float32)
    with torch.inference_mode():
        for start in range(0,n,config.window_frames):
            end=min(n,start+config.window_frames)
            xyz=model(tensor(theta[start:end,:3]),tensor(theta[start:end,3:]))['joints']+tensor(translation[start:end])[:,None,:]
            joints[start:end]=xyz.cpu().numpy()
            projected[start:end]=project_views(xyz,K,D,R,camera_t,projection_kind=projection_kind).cpu().numpy()
    for value in [theta,translation,joints,projected]:value[~usable]=np.nan
    contributing_views=mask.any(-1).sum(-1).astype(np.uint8)
    frame_status=np.where(observed,1,np.where(usable,2,0)).astype(np.uint8)
    result={'theta':theta,'translation_m':translation,'joints_reference_m':joints,
            'projected_keypoints':projected,'projection_kind':projection_kind,
            'observed_joint_mask':mask,'frame_status':frame_status,
            'observed_frame_mask':observed,'usable_frame_mask':usable,
            'tracked_frame_mask':inputs.tracked_frames,
            'tracked_joint_mask':inputs.tracked_joint_mask,
            'input_joint_mask':inputs.input_mask,
            'input_contributing_views':inputs.input_mask.any(-1).sum(-1).astype(np.uint8),
            'optimizer_target_weights':inputs.weights,
            'contributing_views':contributing_views,'history':history,
            'independent_initialization_seed_mask':seed_missing,
            'initial_theta_used':initial_theta_used,'initial_translation_used_m':initial_translation_used,
            'raw_keypoints_2d':np.asarray(data['keypoints']).copy(),
            'optimizer_keypoints':np.asarray(target_points).copy(),
            'keypoint_scores':np.asarray(data['scores']).copy(),
            'wrist_2d_prefiltered_mask':np.asarray(data.get('wrist_filter_applied_mask',np.zeros((n,v),dtype=bool)),dtype=bool)}
    for key in TRACKER_ARRAY_KEYS:
        if key in data:result[key]=np.asarray(data[key]).copy()
    return result


def reprojection_report(projected,keypoints,mask,camera_ids):
    result={}
    for index,name in enumerate(camera_ids):
        error=np.linalg.norm(projected[:,index]-keypoints[:,index],axis=-1)[mask[:,index]]
        error=error[np.isfinite(error)]
        result[name]={'points':len(error),'mean_px':float(error.mean()) if len(error) else None,
                      'median_px':float(np.median(error)) if len(error) else None,
                      'p90_px':float(np.percentile(error,90)) if len(error) else None}
    return result
