"""Independent same-capture geometry gates; never relabel or rewrite pixels.

All existing data arrays remain untouched. New masks/weights are proposals for
the measurement loss, not claims that accepted points are ground truth.
"""
from __future__ import annotations

from itertools import combinations
import numpy as np

PALM=np.asarray([0,5,9,13,17])
QUALITY_FLAGS={'trusted_pair_member':1,'rejected_view_consensus_outlier':2,
    'ambiguous_pair':4,'single_view_unverified':8,'metric_pair_unsupported':16,
    'partial_joint_outlier':32}


def _neutral_width(model):
    """Use only fixed shape/scale, with no current fitted pose or translation."""
    if isinstance(model,dict):
        width=float(model['palm_width_m'])
    else:
        import torch
        with torch.inference_mode():
            neutral=model(torch.zeros((1,3),dtype=model.betas.dtype,device=model.betas.device),
                model.prior_pose_mean[None])['joints'][0].detach().cpu().numpy()
        width=float(np.linalg.norm(neutral[5]-neutral[17]))
    if not np.isfinite(width)or not .015<width<.2:
        raise ValueError('Fixed model palm width must be finite and expressed in metres')
    return width


def _rays(points,K,D,kind):
    import cv2
    result=np.full(points.shape[:-1]+(3,),np.nan,float)
    good=np.isfinite(points).all(-1)
    if not good.any():return result
    q=points[good].reshape(-1,1,2).astype(np.float64)
    if int(kind)==1:
        p=np.c_[q[:,0],np.ones(len(q))]@np.linalg.inv(K).T
        xy=p[:,:2]/p[:,2:]
    elif int(kind)==0:
        xy=cv2.fisheye.undistortPoints(q,K,np.asarray(D).reshape(4,1))[:,0]
        # OpenCV's normalized fisheye inverse is limited to a forward
        # pinhole hemisphere. Reject its numerical sentinel/unstable inverse
        # rather than using an arbitrary >90degree bearing as consensus.
        estimate=np.c_[xy,np.ones(len(xy))]
        rebuilt=cv2.fisheye.projectPoints(estimate.reshape(-1,1,3),np.zeros(3),np.zeros(3),K,np.asarray(D).reshape(4,1))[0][:,0]
        stable=np.isfinite(xy).all(-1)&(np.linalg.norm(xy,axis=-1)<np.tan(np.deg2rad(80)))
        stable &= np.linalg.norm(rebuilt-q[:,0],axis=-1)<.05
        xy[~stable]=np.nan
    elif int(kind)==2:
        xy=cv2.undistortPoints(q,K,np.asarray(D))[:,0]
    else:raise ValueError('Unknown projection_kind')
    ray=np.c_[xy,np.ones(len(xy))]
    ray/=np.linalg.norm(ray,axis=-1,keepdims=True)
    result[good]=ray
    return result


def _project(point,data,view):
    import cv2
    xyz=data['R'][view]@point+data['t'][view]
    if not np.isfinite(xyz).all()or xyz[2]<=.01:return None
    kind=int(data['projection_kind'][view]);K=data['K'][view]
    if kind==1:
        uv=K@xyz
        return uv[:2]/uv[2]
    function=cv2.fisheye.projectPoints if kind==0 else cv2.projectPoints
    return function(xyz.reshape(1,1,3),np.zeros(3),np.zeros(3),K,data['D'][view])[0].reshape(2)


def _pair_errors(rays_a,rays_b,R_a,t_a,R_b,t_b,focal_a,focal_b):
    """Angular point-to-epipolar-plane distance in equivalent focal pixels."""
    R=R_b@R_a.T;t=t_b-R@t_a
    x,y,z=t
    E=np.asarray([[0.,-z,y],[z,0.,-x],[-y,x,0.]])@R
    normal_b=rays_a@E.T;normal_a=rays_b@E
    numerator=np.abs(np.sum(rays_b*normal_b,axis=-1))
    with np.errstate(invalid='ignore',divide='ignore'):
        a=np.arcsin(np.clip(numerator/np.linalg.norm(normal_a,axis=-1),0,1))*focal_a
        b=np.arcsin(np.clip(numerator/np.linalg.norm(normal_b,axis=-1),0,1))*focal_b
    return .5*(a+b)


def _triangulate(rays,data,frame,joint,pair):
    equations=[];directions=[]
    for view in pair:
        ray=rays[frame,view,joint]
        if not np.isfinite(ray).all()or ray[2]<=1e-6:return None
        xy=ray[:2]/ray[2];P=np.c_[data['R'][view],data['t'][view]]
        equations.extend([xy[0]*P[2]-P[0],xy[1]*P[2]-P[1]])
        directions.append(data['R'][view].T@ray)
    angle=float(np.rad2deg(np.arccos(np.clip(directions[0]@directions[1],-1,1))))
    if not .5<=angle<=80:return None
    _,_,vt=np.linalg.svd(equations)
    if abs(vt[-1,3])<1e-10:return None
    point=vt[-1,:3]/vt[-1,3]
    if not np.isfinite(point).all():return None
    if any(not .04<(data['R'][v]@point+data['t'][v])[2]<5. for v in pair):return None
    return point,angle


def gate_multiview_observations(data,model):
    """Return shallow data copy with independent measurement mask/weights.

    Input is one hand, keypoints[T,V,21,2], calibrated world-to-camera R/t in
    metres. Existing pixels/scores/masks are immutable. Three-view rejection
    requires a metrically plausible independent pair plus strong third-view
    disagreement. Two conflicting views are both downweighted, never ranked.
    """
    raw=np.asarray(data['keypoints'])
    if raw.ndim!=4 or raw.shape[2:]!=(21,2):raise ValueError('Expected keypoints[T,V,21,2]')
    n,views=raw.shape[:2]
    camera={k:np.asarray(data[k],float)for k in ('K','R','t')}
    camera['D']=np.asarray(data['D'],float)
    camera['projection_kind']=np.asarray(data['projection_kind'])
    if camera['K'].shape!=(views,3,3)or camera['R'].shape!=(views,3,3)or camera['t'].shape!=(views,3):
        raise ValueError('Calibrated K/R/t dimensions disagree with observations')
    if not all(np.isfinite(v).all()for v in camera.values()):raise ValueError('Nonfinite camera geometry')
    if not np.allclose(np.swapaxes(camera['R'],-1,-2)@camera['R'],np.eye(3),atol=1e-6)or not np.allclose(np.linalg.det(camera['R']),1.,atol=1e-6):
        raise ValueError('Camera R must contain proper rotations')
    valid=np.asarray(data.get('point_valid_mask',np.isfinite(raw).all(-1)),bool).copy()
    if valid.shape!=raw.shape[:-1]:raise ValueError('Invalid point_valid_mask shape')
    valid &= np.isfinite(raw).all(-1)
    if 'detection_valid'in data:valid &= np.asarray(data['detection_valid'],bool)[...,None]
    if 'frame_indices'in data:valid &= (np.asarray(data['frame_indices'])>=0)[...,None]
    weight=valid.astype(np.float32)
    quality=np.zeros((n,views),np.uint8)
    rays=np.full((n,views,21,3),np.nan)
    focal=np.sqrt(camera['K'][:,0,0]*camera['K'][:,1,1])
    if np.any(focal<=0):raise ValueError('Positive calibrated focal lengths required')
    threshold=np.empty((n,views))
    for view in range(views):
        rays[:,view]=_rays(raw[:,view],camera['K'][view],camera['D'][view],camera['projection_kind'][view])
        for frame in range(n):
            p=raw[frame,view,valid[frame,view]]
            extent=float(np.linalg.norm(np.ptp(p,axis=0)))if len(p)>1 else 0.
            threshold[frame,view]=max(4.,.015*extent,.004*focal[view])
    pairs=list(combinations(range(views),2));pair_error={}
    for a,b in pairs:
        pair_error[a,b]=_pair_errors(rays[:,a],rays[:,b],camera['R'][a],camera['t'][a],
            camera['R'][b],camera['t'][b],focal[a],focal[b])
    width=_neutral_width(model)
    report={'method':'Independent calibrated ray/epipolar pair consensus with fixed-shape palm-width plausibility; no fitted-MANO residual.',
        'original_observations_modified':False,'automatic_hand_side_swaps':False,
        'model_palm_width_m':width,'threshold_policy':'max(4px,0.015handbboxdiagonal,0.004focal) in equivalent focal pixels; third outlier at least3times threshold',
        'quality_flags':QUALITY_FLAGS,'frames':n,'original_valid_points':int(valid.sum()),
        'rejected_view_events':[],'partial_joint_rejections':[],'ambiguous_pair_frames':0,
        'metric_pair_unsupported_frames':0,'trusted_pair_frames':0,
        'limitations':['Accepted observations are not ground truth. Same-row wrong-hand correspondences can satisfy epipolar geometry.',
            'Fixed width is a broad plausibility test, not a measured depth or current pose constraint.',
            'No simultaneous opposite-label candidate association is performed by this single-hand gate.',
            'Raw fisheye bearings beyond80degrees or failing inverse/forward roundtrip are unsupported for geometric decisions; their original pixels remain unmodified.']}
    for frame in range(n):
        present=np.flatnonzero(valid[frame].sum(-1)>=6)
        if len(present)==1:
            quality[frame,present]|=QUALITY_FLAGS['single_view_unverified'];continue
        if len(present)<2:continue
        summaries={};trusted=[]
        for a,b in combinations(present,2):
            key=(int(min(a,b)),int(max(a,b)))
            joint_good=valid[frame,a]&valid[frame,b]&np.isfinite(pair_error[key][frame])
            palm=PALM[joint_good[PALM]]
            if len(palm)<3 or joint_good.sum()<8:continue
            median=float(np.median(pair_error[key][frame,palm]))
            limit=float(.5*(threshold[frame,a]+threshold[frame,b]))
            summaries[key]={'median':median,'threshold':limit,'palm_joints':len(palm)}
            if median>limit:continue
            points={}
            for joint in PALM[joint_good[PALM]]:
                tri=_triangulate(rays,camera,frame,int(joint),key)
                if tri is not None:points[int(joint)]=tri[0]
            if len(points)<3 or 5 not in points or 17 not in points:continue
            metric_width=float(np.linalg.norm(points[5]-points[17]))
            ratio=metric_width/width
            if not .55<=ratio<=1.8:continue
            # Check multiple palm distances: same-row mismatched hands can
            # have tiny epipolar residual but imply an enormous/collapsed palm.
            if max(np.linalg.norm(x-y)for x in points.values()for y in points.values())>3*width:continue
            trusted.append((median/limit,key,points,ratio))
        if not trusted:
            if len(present)==2:
                key=tuple(map(int,present))
                pair=summaries.get(key)
                if pair and pair['median']>pair['threshold']:
                    weight[frame,present]*=.5
                    quality[frame,present]|=QUALITY_FLAGS['ambiguous_pair']
                    report['ambiguous_pair_frames']+=1
                else:
                    quality[frame,present]|=QUALITY_FLAGS['metric_pair_unsupported']
                    report['metric_pair_unsupported_frames']+=1
            else:
                quality[frame,present]|=QUALITY_FLAGS['metric_pair_unsupported']
                report['metric_pair_unsupported_frames']+=1
            continue
        report['trusted_pair_frames']+=1
        # A trustworthy pair is chosen from same-capture multi-joint geometry;
        # no preferred camera or fitted 3D skeleton enters this decision.
        _,pair,points,width_ratio=min(trusted,key=lambda x:x[0])
        quality[frame,list(pair)]|=QUALITY_FLAGS['trusted_pair_member']
        for third in present:
            third=int(third)
            if third in pair:continue
            disagreements=[]
            for view in pair:
                key=tuple(sorted((view,third)))
                summary=summaries.get(key)
                disagreements.append(summary is not None and summary['median']>3*summary['threshold'])
            projected=[]
            for joint,point in points.items():
                if not valid[frame,third,joint]:continue
                predicted=_project(point,camera,third)
                if predicted is not None:projected.append((joint,float(np.linalg.norm(predicted-raw[frame,third,joint]))))
            strong_limit=3*threshold[frame,third]
            if len(projected)>=3 and all(disagreements) and np.median([e for _,e in projected])>strong_limit:
                weight[frame,third]=0.
                quality[frame,third]|=QUALITY_FLAGS['rejected_view_consensus_outlier']
                report['rejected_view_events'].append({'frame':frame,'rejected_view':third,'supporting_pair':list(pair),
                    'pair_width_ratio':width_ratio,'palm_projection_median_px':float(np.median([e for _,e in projected])),
                    'strong_threshold_px':float(strong_limit),'evidence_joint_count':len(projected)})
                continue
            # Individual finger points need the same independent pair support.
            rejected=[]
            for joint in np.flatnonzero(valid[frame,pair[0]]&valid[frame,pair[1]]&valid[frame,third]):
                if pair_error[pair][frame,joint]>max(threshold[frame,list(pair)]):continue
                e0=pair_error[tuple(sorted((pair[0],third)))][frame,joint]
                e1=pair_error[tuple(sorted((pair[1],third)))][frame,joint]
                if not min(e0,e1)>strong_limit:continue
                tri=_triangulate(rays,camera,frame,int(joint),pair)
                if tri is None:continue
                point=tri[0]
                # A finger point must stay in the fixed-shape hand-sized region.
                center=np.median(list(points.values()),axis=0)
                if np.linalg.norm(point-center)>4*width:continue
                predicted=_project(point,camera,third)
                if predicted is not None and np.linalg.norm(predicted-raw[frame,third,joint])>strong_limit:
                    weight[frame,third,joint]=0.;rejected.append(int(joint))
            if rejected:
                quality[frame,third]|=QUALITY_FLAGS['partial_joint_outlier']
                report['partial_joint_rejections'].append({'frame':frame,'view':third,'joint_indices':rejected,'supporting_pair':list(pair)})
    result=dict(data)
    result.update(measurement_mask=valid&(weight>0),observation_weight=weight,camera_quality=quality)
    report.update(retained_measurements=int(result['measurement_mask'].sum()),
        rejected_measurements=int((valid&~result['measurement_mask']).sum()),
        downweighted_measurements=int(((weight>0)&(weight<1)).sum()),
        rejected_views=len(report['rejected_view_events']),
        original_raw_fields_retained=True)
    return result,report
