"""Physical acceleration, missing-triple and filtered-observation regressions."""

import unittest

import numpy as np
import torch

from ego_hand_pipeline.legacy.optimize_multiview import (OPTIMIZER_ALGORITHM_VERSION,MultiviewConfig,
                                multiview_masks,optimizer_targets)
from ego_hand_pipeline.legacy.temporal_regularization import acceleration_regularization


class AccelerationTests(unittest.TestCase):
    def inputs(self,times):
        times=torch.tensor(times,dtype=torch.float64)
        theta=torch.zeros((len(times),48),dtype=torch.float64,requires_grad=True)
        local=torch.zeros((len(times),21,3),dtype=torch.float64,requires_grad=True)
        wrist=torch.stack([times*.2+.01,times*.3-.02,times*.1+.6],-1).requires_grad_()
        return theta,wrist,local,times,torch.ones(len(times),dtype=torch.bool)

    def test_defaults_restore_point_three_confidence_and_keep_acceleration_settings(self):
        self.assertEqual(OPTIMIZER_ALGORITHM_VERSION,'v5')
        cfg = MultiviewConfig()
        self.assertEqual(cfg.score_threshold,.3)
        self.assertEqual(cfg.temporal_weight,.2)
        self.assertEqual(cfg.temporal_velocity_weight,0)

    def test_constant_translation_velocity_on_real_uneven_timestamps_has_zero_cost(self):
        values=self.inputs([0.,.03,.07,.10,.16])
        loss,terms=acceleration_regularization(*values,MultiviewConfig())
        self.assertLess(float(loss),1e-24)
        self.assertEqual(int(terms['temporal_valid_triples']),3)
        loss.backward()
        for x in values[:3]:self.assertTrue(torch.isfinite(x.grad).all())

    def test_known_translation_acceleration_and_time_scaling(self):
        theta,wrist,local,ts,active=self.inputs([0.,.02,.055,.09])
        acceleration=.8
        wrist=torch.stack([ts.square()*acceleration*.5,ts*0,ts*0+.6],-1)
        cfg=MultiviewConfig()
        loss,terms=acceleration_regularization(theta,wrist,local,ts,active,cfg)
        self.assertAlmostEqual(float(terms['translation_acceleration']),(.8/5.)**2,places=12)
        slower,_=acceleration_regularization(theta,wrist,local,ts*2,active,cfg)
        self.assertAlmostEqual(float(slower),float(loss)/16,places=12)

    def test_constant_global_angular_velocity_and_equivalent_rotation_branches(self):
        theta,wrist,local,ts,active=self.inputs([0.,.03,.06,.09])
        for z in [.7*ts,torch.arange(4,dtype=torch.float64)*2*np.pi]:
            pose=theta.detach().clone();pose[:,2]=z;pose.requires_grad_()
            loss,terms=acceleration_regularization(pose,wrist,local,ts,active,MultiviewConfig())
            self.assertLess(float(terms['rotation_acceleration']),1e-22)
            loss.backward()
            self.assertTrue(torch.isfinite(pose.grad).all())

    def test_invalid_middle_and_large_capture_gaps_never_form_triples(self):
        theta,wrist,local,ts,active=self.inputs([0.,.03,.06,.09,.12])
        active[2]=False
        pose=theta.detach().clone();position=wrist.detach().clone();joints=local.detach().clone()
        pose[2]=np.nan;position[2]=np.nan;joints[2]=np.nan
        pose.requires_grad_();position.requires_grad_();joints.requires_grad_()
        loss,terms=acceleration_regularization(pose,position,joints,ts,active,MultiviewConfig())
        self.assertEqual(float(loss),0)
        self.assertEqual(int(terms['temporal_valid_triples']),0)
        loss.backward()
        for x in [pose,position,joints]:self.assertTrue(torch.isfinite(x.grad).all())
        theta,wrist,local,ts,active=self.inputs([0.,.03,.60,.63])
        loss,terms=acceleration_regularization(theta,wrist,local,ts,active,MultiviewConfig())
        self.assertEqual(int(terms['temporal_valid_triples']),0)
        self.assertEqual(float(loss),0)

    def test_joint_jitter_is_penalized_with_finite_nonzero_gradient(self):
        theta,wrist,local,ts,active=self.inputs([0.,.03,.06,.09,.12])
        joints=local.detach().clone();joints[2,8,0]=.01;joints.requires_grad_()
        loss,terms=acceleration_regularization(theta,wrist,joints,ts,active,MultiviewConfig())
        self.assertGreater(float(terms['joint_acceleration']),0)
        loss.backward()
        self.assertTrue(torch.isfinite(joints.grad).all())
        self.assertGreater(float(joints.grad.abs().sum()),0)

    def test_two_frames_have_no_acceleration_penalty(self):
        loss,terms=acceleration_regularization(*self.inputs([0.,.03]),MultiviewConfig())
        self.assertEqual(float(loss),0)
        self.assertEqual(int(terms['temporal_valid_triples']),0)


class FilteredTargetMaskTests(unittest.TestCase):
    def data(self):
        return {'keypoints':np.full((3,2,21,2),100.,dtype=np.float32),
            'scores':np.full((3,2,21),.8,dtype=np.float32),
            'timestamps_ns':np.arange(3)*16_666_667,
            'frame_indices':np.tile(np.arange(3)[:,None],(1,2)),
            'resolution':np.tile([640,480],(2,1))}

    def test_point_three_confidence_inclusive_and_filtered_wrist_does_not_expand_mask(self):
        data=self.data();data['scores'][0]=.299;data['scores'][1]=.3
        data['optimizer_keypoints']=data['keypoints'].copy()
        data['optimizer_keypoints'][:,:,0,0]+=3
        mask,observed,_=multiview_masks(data,MultiviewConfig())
        self.assertFalse(observed[0]);self.assertTrue(observed[1]);self.assertTrue(mask[1].all())
        target=optimizer_targets(data,mask)
        self.assertTrue(np.array_equal(target,data['optimizer_keypoints']))
        self.assertFalse(mask[0].any())

    def test_explicit_half_confidence_override_still_has_strict_inclusive_gate(self):
        data=self.data();data['scores'][0]=.499;data['scores'][1]=.5
        mask,observed,_=multiview_masks(data,MultiviewConfig(score_threshold=.5))
        self.assertFalse(observed[0]);self.assertTrue(observed[1]);self.assertTrue(mask[1].all())

    def test_adding_missing_pixels_or_removing_required_target_is_rejected(self):
        data=self.data();data['keypoints'][1,0,0]=np.nan
        data['optimizer_keypoints']=data['keypoints'].copy();data['optimizer_keypoints'][1,0,0]=[100,100]
        mask,_,_=multiview_masks(data,MultiviewConfig())
        with self.assertRaisesRegex(ValueError,'manufacture'):
            optimizer_targets(data,mask)
        data['optimizer_keypoints']=data['keypoints'].copy();data['optimizer_keypoints'][1,0,1]=np.nan
        with self.assertRaisesRegex(ValueError,'finite optimizer target'):
            optimizer_targets(data,mask)


if __name__=='__main__':unittest.main()
