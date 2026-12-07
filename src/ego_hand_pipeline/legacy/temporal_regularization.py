"""Timestamp-aware acceleration terms shared by MANO sequence optimizers.

Rotations are compared on SO(3), never by subtracting axis-angle components.
Only finite eligible consecutive triples with valid capture intervals count.
"""
from __future__ import annotations

import torch

from .pose_model import axis_angle_to_matrix


def acceleration_regularization(theta,wrist_t,local_joints,timestamps,eligible,config):
    """Penalize wrist XYZ, global/local angular and joint acceleration.

    The angular velocity is the differentiable relative rotation increment
    ``(R_next @ R_previous.T - I) / dt``. Its consecutive change approximates
    angular acceleration without axis-angle branch discontinuities. Unlike a
    pure skew approximation this still penalizes abrupt near-pi increments.
    An optional legacy speed term is off by default: constant translation speed
    should not itself be discouraged.
    """
    finite=(torch.isfinite(theta).all(-1)&torch.isfinite(wrist_t).all(-1)
            &torch.isfinite(local_joints).all((-1,-2))&torch.isfinite(timestamps))
    valid=eligible&finite
    pose=torch.where(finite[:,None],theta,torch.zeros_like(theta))
    wrist=torch.where(finite[:,None],wrist_t,torch.zeros_like(wrist_t))
    local=torch.where(finite[:,None,None],local_joints,torch.zeros_like(local_joints))
    zero=(pose.sum()+wrist.sum()+local.sum())*0
    terms={name:zero for name in ['translation_acceleration','rotation_acceleration',
                                  'local_rotation_acceleration','joint_acceleration','velocity']}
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
    return total,terms
