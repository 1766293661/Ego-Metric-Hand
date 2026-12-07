"""Timestamp-aware acceleration terms shared by MANO sequence optimizers.

Rotations are compared on SO(3), never by subtracting axis-angle components.
Only finite eligible consecutive triples with valid capture intervals count.
"""
from __future__ import annotations

import math

import torch

from .pose_model import axis_angle_to_matrix


def acceleration_regularization(theta,wrist_t,local_joints,timestamps,eligible,config,*,
                                depth_reliability=None,depth_axis=None):
    """Penalize wrist XYZ, global/local angular and joint acceleration.

    The angular velocity is the differentiable relative rotation increment
    ``(R_next @ R_previous.T - I) / dt``. Its consecutive change approximates
    angular acceleration without axis-angle branch discontinuities. Unlike a
    pure skew approximation this still penalizes abrupt near-pi increments.
    An optional legacy speed term is off by default: constant translation speed
    should not itself be discouraged.

    Optional depth reliability describes geometric support, not landmark
    confidence. Weak support adds at most three times the existing acceleration
    penalty along one reference-frame depth axis. It does not constrain absolute
    depth, speed, lateral motion or rotation. The default preserves the original
    objective, while reliability one contributes exactly zero extra cost.

    A positive ``root_angular_speed_limit_rad_s`` additionally penalizes only
    root rotation increments exceeding that speed. The SO(3) chord avoids
    axis-angle branch artifacts and catches alternating near-pi rotations,
    whose consecutive rotation increments can have little acceleration.
    """
    supplied_speed_limit=getattr(config,'root_angular_speed_limit_rad_s',0.)
    try:
        root_speed_limit=float(supplied_speed_limit)
    except (TypeError,ValueError) as error:
        raise ValueError('root_angular_speed_limit_rad_s must be finite and nonnegative') from error
    if isinstance(supplied_speed_limit,bool) or not math.isfinite(root_speed_limit) or root_speed_limit<0:
        raise ValueError('root_angular_speed_limit_rad_s must be finite and nonnegative')
    reliability=None
    if depth_reliability is not None:
        supplied=torch.as_tensor(depth_reliability,device=theta.device)
        if (supplied.shape!=(len(theta),) or not torch.is_floating_point(supplied)
                or not bool(torch.isfinite(supplied).all())
                or not bool(((supplied>=0)&(supplied<=1)).all())):
            raise ValueError('depth_reliability must contain finite floating-point values[T] in [0,1]')
        reliability=torch.as_tensor(depth_reliability,device=theta.device,
                                    dtype=theta.dtype).detach()
    axis=None
    if depth_axis is not None or reliability is not None:
        supplied_axis=torch.as_tensor([0.,0.,1.] if depth_axis is None else depth_axis,
                                      device=theta.device)
        if supplied_axis.shape!=(3,) or torch.is_complex(supplied_axis):
            raise ValueError('depth_axis must be a finite unit vector[3] in the reference frame')
        axis=supplied_axis.detach().to(dtype=theta.dtype)
        if (not bool(torch.isfinite(axis).all())
                or not bool(torch.isclose(torch.linalg.vector_norm(axis),axis.new_tensor(1.),
                                          atol=1e-6,rtol=1e-6))):
            raise ValueError('depth_axis must be a finite unit vector[3] in the reference frame')
    finite=(torch.isfinite(theta).all(-1)&torch.isfinite(wrist_t).all(-1)
            &torch.isfinite(local_joints).all((-1,-2))&torch.isfinite(timestamps))
    valid=eligible&finite
    pose=torch.where(finite[:,None],theta,torch.zeros_like(theta))
    wrist=torch.where(finite[:,None],wrist_t,torch.zeros_like(wrist_t))
    local=torch.where(finite[:,None,None],local_joints,torch.zeros_like(local_joints))
    zero=(pose.sum()+wrist.sum()+local.sum())*0
    terms={name:zero for name in ['translation_acceleration','rotation_acceleration',
                                  'local_rotation_acceleration','joint_acceleration','velocity',
                                  'translation_depth_acceleration','root_angular_speed_excess']}
    local_rotation_weight=float(getattr(config,'local_rotation_acceleration_weight',0.))
    terms['temporal_valid_triples']=zero.detach()
    if len(theta)<2:return zero,terms
    dt=timestamps[1:]-timestamps[:-1]
    valid_dt=torch.isfinite(dt)&(dt>0)&(dt<=config.maximum_adjacent_dt_s)
    safe_dt=torch.where(valid_dt,dt,torch.ones_like(dt))
    edges=valid[1:]&valid[:-1]&valid_dt
    rotations=axis_angle_to_matrix(pose.reshape(-1,16,3))
    root_rotation=rotations[:,0]
    increments=root_rotation[1:]@root_rotation[:-1].transpose(-1,-2)
    identity=torch.eye(3,dtype=theta.dtype,device=theta.device)
    angular_velocity=(increments-identity)/safe_dt[:,None,None]
    translation_velocity=(wrist[1:]-wrist[:-1])/safe_dt[:,None]
    local_velocity=(local[1:]-local[:-1])/safe_dt[:,None,None]

    def masked_mean(values,mask):
        return torch.where(mask,values,torch.zeros_like(values)).sum()/mask.sum().clamp_min(1)

    if root_speed_limit:
        # ||R_next - R_previous||_F / sqrt(2) = 2 sin(angle / 2).
        # The allowed chord follows each actual capture interval. Clamping
        # at pi makes all possible increments admissible over a long interval.
        chord=torch.linalg.vector_norm(root_rotation[1:]-root_rotation[:-1],dim=(-1,-2))/math.sqrt(2.)
        allowed_chord=2*torch.sin((root_speed_limit*safe_dt*.5).clamp_max(math.pi*.5))
        excess_speed=torch.relu(chord-allowed_chord)/safe_dt
        terms['root_angular_speed_excess']=masked_mean(excess_speed.square(),edges)/config.angular_velocity_sigma_rad_s**2
    if config.temporal_velocity_weight:
        angular_speed=.5*(rotations[1:]-rotations[:-1]).square().sum((-1,-2)).mean(-1)/safe_dt.square()
        speed=angular_speed/config.angular_velocity_sigma_rad_s**2
        speed=speed+translation_velocity.square().sum(-1)/config.translation_velocity_sigma_m_s**2
        terms['velocity']=masked_mean(speed,edges)
    if len(theta)>=3:
        triples=edges[1:]&edges[:-1]
        midpoint_dt=(safe_dt[1:]+safe_dt[:-1])*.5
        translation_acceleration=(translation_velocity[1:]-translation_velocity[:-1])/midpoint_dt[:,None]
        angular_acceleration=(angular_velocity[1:]-angular_velocity[:-1])/midpoint_dt[:,None,None]
        joint_acceleration=(local_velocity[1:]-local_velocity[:-1])/midpoint_dt[:,None,None]
        terms['translation_acceleration']=masked_mean(translation_acceleration.square().sum(-1),triples)/config.translation_acceleration_sigma_m_s2**2
        if reliability is not None:
            # A triple is only as reliable as its least-supported instant. The
            # fixed bound makes depth acceleration at most four times the base
            # translation penalty; no additional information is manufactured.
            triple_reliability=torch.minimum(torch.minimum(reliability[:-2],reliability[1:-1]),
                                             reliability[2:])
            depth_acceleration=(translation_acceleration*axis).sum(-1)
            extra=3*(1-triple_reliability)*depth_acceleration.square()
            terms['translation_depth_acceleration']=masked_mean(extra,triples)/config.translation_acceleration_sigma_m_s2**2
        terms['rotation_acceleration']=masked_mean(.5*angular_acceleration.square().sum((-1,-2)),triples)/config.angular_acceleration_sigma_rad_s2**2
        if local_rotation_weight:
            # Joint positions cannot observe rotation around a bone's own
            # axis. Penalize native local SO(3) acceleration separately, using
            # the same capture triples, without diluting the global-root term.
            local_increments=rotations[1:,1:]@rotations[:-1,1:].transpose(-1,-2)
            local_angular_velocity=(local_increments-identity)/safe_dt[:,None,None,None]
            local_angular_acceleration=(local_angular_velocity[1:]-local_angular_velocity[:-1])/midpoint_dt[:,None,None,None]
            terms['local_rotation_acceleration']=masked_mean(
                .5*local_angular_acceleration.square().sum((-1,-2)).mean(-1),triples)/config.angular_acceleration_sigma_rad_s2**2
        terms['joint_acceleration']=masked_mean(joint_acceleration[:,1:].square().sum(-1).mean(-1),triples)/config.joint_acceleration_sigma_m_s2**2
        terms['temporal_valid_triples']=triples.sum()
    total=terms['translation_acceleration']+terms['rotation_acceleration']+terms['joint_acceleration']
    total=total+local_rotation_weight*terms['local_rotation_acceleration']
    total=total+config.temporal_velocity_weight*terms['velocity']
    if reliability is not None:
        total=total+terms['translation_depth_acceleration']
    if root_speed_limit:
        total=total+terms['root_angular_speed_excess']
    return total,terms
