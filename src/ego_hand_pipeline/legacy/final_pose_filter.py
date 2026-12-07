"""SG on the FINAL dense 3D output, followed only by fixed-MANO geometry recovery.

No framewise pixel fit runs after this stage. In particular, wrist translation
is exactly the filtered final wrist, so later IK cannot undo trajectory smoothing.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .pose_model import axis_angle_to_matrix
from .savgol_filter import smooth_positions


def filter_final_pose(model,theta,wrist,joints,valid,timestamps,*,window_length=11,iterations=60):
    filtered=smooth_positions(joints,valid,timestamps,window_length=window_length,polyorder=2)
    target=np.asarray(filtered.joints_m,dtype=np.float32)
    final_wrist=target[:,0].copy()
    local_target=target-final_wrist[:,None]
    pose=np.asarray(theta,dtype=np.float32).copy()
    local=np.full_like(joints,np.nan,dtype=np.float32)
    ids=np.flatnonzero(valid)
    dtype,device=model.betas.dtype,model.betas.device
    def tensor(x):return torch.as_tensor(x,dtype=dtype,device=device)
    first,last=int(ids[0]),int(ids[-1])+1
    projection_errors=[]
    for start in range(first,last,96):
        stop=min(last,start+96)
        begin=max(first,start-4)
        fixed=tensor(pose[begin:start])
        initial=tensor(pose[start:stop])
        parameter=nn.Parameter(initial.clone())
        reference=axis_angle_to_matrix(torch.cat([fixed,initial]).reshape(-1,16,3)).detach()
        desired=tensor(local_target[begin:stop])
        optimizer=torch.optim.LBFGS([parameter],lr=.5,max_iter=iterations,
            history_size=10,line_search_fn='strong_wolfe',tolerance_grad=1e-6,tolerance_change=1e-9)
        def objective():
            rotations=torch.cat([fixed,parameter])
            positions=model(rotations[:,:3],rotations[:,3:])['joints']
            residual=positions-desired
            target_loss=(residual/.01).square().mean()
            anchor=(axis_angle_to_matrix(rotations.reshape(-1,16,3))-reference).square().mean()
            second=residual[2:]-2*residual[1:-1]+residual[:-2]
            temporal=(second/.003).square().mean() if len(second) else residual.sum()*0
            return target_loss+.001*anchor+.1*temporal
        best=float(objective().detach());best_pose=parameter.detach().clone()
        def closure():
            optimizer.zero_grad(set_to_none=True)
            loss=objective()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite final SG geometry recovery')
            loss.backward()
            if not torch.isfinite(parameter.grad).all():raise FloatingPointError('Nonfinite final SG geometry gradient')
            return loss
        optimizer.step(closure)
        with torch.no_grad():
            if float(objective())<best:best_pose=parameter.detach().clone()
            pose[start:stop]=best_pose.cpu().numpy()
            local[start:stop]=model(best_pose[:,:3],best_pose[:,3:])['joints'].cpu().numpy()
            projection_errors.extend(np.linalg.norm(local[start:stop]-local_target[start:stop],axis=-1).ravel().tolist())
    final_joints=local+final_wrist[:,None]
    if not np.array_equal(final_joints[valid,0],target[valid,0]):
        raise RuntimeError('Geometry recovery changed the final filtered wrist')
    for value in [pose,final_wrist,final_joints]:value[~valid]=np.nan
    return pose,final_wrist,final_joints,target,filtered.covered,{
        'method':'Savitzky-Golay','window_length':window_length,'polyorder':2,
        'stage':'final 3D camera-space coordinates after pixel-constrained refitting',
        'filter':filtered.metadata,'bone_geometry_recovery':'pose-only fixed beta/scale MANO fit to filtered 3D targets',
        'geometry_recovery_iterations':iterations,
        'mean_geometry_projection_error_mm':float(np.mean(projection_errors)*1000),
        'wrist_exactly_final_sg_target':True,'pixel_refitting_after_final_filter':False,
        'no_temporal_padding':True,'missing_endpoint_fill':False}
