"""Local MANO rotation acceleration closes the stationary-XYZ twist gap."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from ego_hand_pipeline.legacy.optimize_multiview import MultiviewConfig
from ego_hand_pipeline.legacy.temporal_regularization import acceleration_regularization


def config(weight=1.):
    values=vars(MultiviewConfig()).copy()
    values['local_rotation_acceleration_weight']=weight
    return SimpleNamespace(**values)


def inputs(n=6, dt=.02):
    theta=torch.zeros((n,48),dtype=torch.float64)
    wrist=torch.zeros((n,3),dtype=torch.float64)
    xyz=torch.zeros((n,21,3),dtype=torch.float64)
    times=torch.arange(n,dtype=torch.float64)*dt
    active=torch.ones(n,dtype=torch.bool)
    return theta,wrist,xyz,times,active


class LocalRotationAccelerationTests(unittest.TestCase):
    def test_constant_local_angular_speed_has_zero_acceleration(self):
        theta,wrist,xyz,times,active=inputs()
        theta[:,5]=times*1.7
        _,terms=acceleration_regularization(theta,wrist,xyz,times,active,config())
        self.assertLess(float(terms['local_rotation_acceleration']),1e-22)
        self.assertEqual(float(terms['rotation_acceleration']),0.)

    def test_axis_angle_branch_equivalence_does_not_create_a_jump(self):
        theta,wrist,xyz,times,active=inputs()
        theta[:,5]=.4
        alternate=theta.clone();alternate[1::2,5]+=2*np.pi
        a,_=acceleration_regularization(theta,wrist,xyz,times,active,config())
        b,terms=acceleration_regularization(alternate,wrist,xyz,times,active,config())
        self.assertLess(float(abs(a-b)),1e-22)
        self.assertLess(float(terms['local_rotation_acceleration']),1e-22)

    def test_stationary_joint_xyz_does_not_hide_local_finger_twist(self):
        theta,wrist,xyz,times,active=inputs()
        theta[2,5]=1.2;theta.requires_grad_()
        old,old_terms=acceleration_regularization(theta,wrist,xyz,times,active,config(0.))
        loss,terms=acceleration_regularization(theta,wrist,xyz,times,active,config(1.))
        self.assertEqual(float(old),0.)
        self.assertEqual(float(old_terms['local_rotation_acceleration']),0.)
        self.assertGreater(float(loss),0.)
        self.assertEqual(float(terms['joint_acceleration']),0.)
        self.assertEqual(float(terms['rotation_acceleration']),0.)
        loss.backward()
        self.assertTrue(torch.isfinite(theta.grad).all())
        self.assertGreater(float(theta.grad[:,3:].abs().sum()),0.)

    def test_missing_and_invalid_dt_break_the_same_capture_triples(self):
        theta,wrist,xyz,times,active=inputs(3)
        theta[1,5]=1.
        for variant in ('ineligible','nonfinite','large_dt','repeated_dt'):
            p,t,a=theta.clone(),times.clone(),active.clone()
            if variant=='ineligible':a[1]=False
            elif variant=='nonfinite':p[1,5]=float('nan')
            elif variant=='large_dt':t[2]=1.
            else:t[1]=t[0]
            with self.subTest(variant=variant):
                loss,terms=acceleration_regularization(p,wrist,xyz,t,a,config())
                self.assertTrue(torch.isfinite(loss))
                self.assertEqual(float(terms['local_rotation_acceleration']),0.)
                self.assertEqual(int(terms['temporal_valid_triples']),0)

    def test_time_scaling_and_weighting_leave_original_root_term_unchanged(self):
        theta,wrist,xyz,times,active=inputs()
        theta[2,2]=.4;theta[2,5]=.7
        base,terms0=acceleration_regularization(theta,wrist,xyz,times,active,config(0.))
        weighted,terms=acceleration_regularization(theta,wrist,xyz,times,active,config(.1))
        _,slower=acceleration_regularization(theta,wrist,xyz,times*2,active,config(1.))
        self.assertEqual(float(terms['rotation_acceleration']),float(terms0['rotation_acceleration']))
        torch.testing.assert_close(weighted,base+.1*terms['local_rotation_acceleration'],atol=1e-14,rtol=1e-14)
        torch.testing.assert_close(slower['local_rotation_acceleration'],terms['local_rotation_acceleration']/16,atol=1e-14,rtol=1e-14)

    def test_mean_over_fifteen_fingers_does_not_change_root_weight(self):
        theta,wrist,xyz,times,active=inputs()
        theta[2,5]=.7
        _,one=acceleration_regularization(theta,wrist,xyz,times,active,config())
        for joint in range(1,16):theta[2,joint*3+2]=.7
        _,all_fingers=acceleration_regularization(theta,wrist,xyz,times,active,config())
        torch.testing.assert_close(all_fingers['local_rotation_acceleration'],
            one['local_rotation_acceleration']*15,atol=1e-12,rtol=1e-12)


if __name__=='__main__':unittest.main()
