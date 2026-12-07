"""Geometric depth uncertainty changes acceleration only, with bounded cost."""
import unittest

import numpy as np
import torch

from ego_hand_pipeline.legacy.optimize_multiview import MultiviewConfig
from ego_hand_pipeline.legacy.temporal_regularization import acceleration_regularization


class DepthUncertaintyTemporalTests(unittest.TestCase):
    def inputs(self,times=(0.,.02,.055,.09,.14),acceleration=(0.,0.,.8)):
        times=torch.tensor(times,dtype=torch.float64)
        theta=torch.zeros((len(times),48),dtype=torch.float64,requires_grad=True)
        local=torch.zeros((len(times),21,3),dtype=torch.float64,requires_grad=True)
        a=torch.tensor(acceleration,dtype=torch.float64)
        wrist=(torch.tensor([.01,-.02,.6],dtype=torch.float64)
               +times[:,None]*torch.tensor([.2,-.3,.1],dtype=torch.float64)
               +.5*times[:,None].square()*a).requires_grad_()
        return theta,wrist,local,times,torch.ones(len(times),dtype=torch.bool)

    def test_full_reliability_preserves_original_loss_and_terms_exactly(self):
        values=self.inputs()
        original,old_terms=acceleration_regularization(*values,MultiviewConfig())
        confident,new_terms=acceleration_regularization(*values,MultiviewConfig(),
            depth_reliability=torch.ones(len(values[0]),dtype=torch.float64))
        self.assertTrue(torch.equal(confident,original))
        self.assertEqual(float(new_terms['translation_depth_acceleration']),0.)
        for name,value in old_terms.items():
            self.assertTrue(torch.equal(new_terms[name],value),name)

    def test_weak_depth_support_adds_bounded_penalty_and_finite_gradients(self):
        values=self.inputs()
        original,base=acceleration_regularization(*values,MultiviewConfig())
        loss,terms=acceleration_regularization(*values,MultiviewConfig(),
            depth_reliability=np.zeros(len(values[0]),dtype=np.float64))
        self.assertAlmostEqual(float(terms['translation_depth_acceleration']),3*(.8/5.)**2,places=12)
        self.assertAlmostEqual(float(loss),4*float(original),places=12)
        for name in ('translation_acceleration','rotation_acceleration','local_rotation_acceleration',
                     'joint_acceleration','velocity','temporal_valid_triples'):
            self.assertTrue(torch.equal(base[name],terms[name]),name)
        loss.backward()
        for value in values[:3]:
            self.assertTrue(torch.isfinite(value.grad).all())
        self.assertGreater(float(values[1].grad.abs().sum()),0.)

    def test_lateral_acceleration_is_unchanged_and_axis_is_in_reference_coordinates(self):
        values=self.inputs(acceleration=(.8,0.,0.))
        original,_=acceleration_regularization(*values,MultiviewConfig())
        lateral,terms=acceleration_regularization(*values,MultiviewConfig(),
            depth_reliability=[0.]*len(values[0]))
        self.assertAlmostEqual(float(terms['translation_depth_acceleration']),0.,places=24)
        self.assertTrue(torch.equal(lateral,original))
        aligned,terms=acceleration_regularization(*values,MultiviewConfig(),
            depth_reliability=[0.]*len(values[0]),depth_axis=[1,0,0])
        self.assertAlmostEqual(float(aligned),4*float(original),places=12)
        self.assertAlmostEqual(float(terms['translation_depth_acceleration']),3*(.8/5.)**2,places=12)

    def test_constant_velocity_is_not_penalized_at_any_reliability(self):
        values=self.inputs(acceleration=(0.,0.,0.))
        for reliability in ([0.]*5,[1.]*5,[1.,.2,.7,0.,1.]):
            with self.subTest(reliability=reliability):
                loss,terms=acceleration_regularization(*values,MultiviewConfig(),
                    depth_reliability=reliability)
                self.assertLess(float(loss),1e-23)
                self.assertLess(float(terms['translation_depth_acceleration']),1e-23)

    def test_triple_uses_weakest_reliability_and_uneven_capture_intervals(self):
        values=self.inputs(times=(0.,.02,.07))
        _,terms=acceleration_regularization(*values,MultiviewConfig(),
            depth_reliability=[1.,.2,1.])
        self.assertEqual(int(terms['temporal_valid_triples']),1)
        self.assertAlmostEqual(float(terms['translation_depth_acceleration']),3*.8*(.8/5.)**2,places=12)
        slower=list(values);slower[3]=values[3]*2
        _,slow_terms=acceleration_regularization(*slower,MultiviewConfig(),
            depth_reliability=[1.,.2,1.])
        self.assertAlmostEqual(float(slow_terms['translation_depth_acceleration']),
            float(terms['translation_depth_acceleration'])/16,places=12)

    def test_missing_ineligible_or_large_gap_triples_add_no_cost(self):
        values=list(self.inputs())
        values[4][2]=False
        for index in range(3):
            values[index]=values[index].detach().clone()
            values[index][2]=float('nan')
            values[index].requires_grad_()
        loss,terms=acceleration_regularization(*values,MultiviewConfig(),depth_reliability=[0.]*5)
        self.assertEqual(float(loss),0.)
        self.assertEqual(int(terms['temporal_valid_triples']),0)
        self.assertEqual(float(terms['translation_depth_acceleration']),0.)
        loss.backward()
        for value in values[:3]:self.assertTrue(torch.isfinite(value.grad).all())
        values=self.inputs(times=(0.,.02,.6,.62))
        loss,terms=acceleration_regularization(*values,MultiviewConfig(),depth_reliability=[0.]*4)
        self.assertEqual(float(loss),0.)
        self.assertEqual(int(terms['temporal_valid_triples']),0)

    def test_short_sequences_add_no_acceleration_cost(self):
        for times in ((0.,),(0.,.03)):
            values=self.inputs(times=times)
            loss,terms=acceleration_regularization(*values,MultiviewConfig(),
                depth_reliability=[0.]*len(times))
            self.assertEqual(float(loss),0.)
            self.assertEqual(float(terms['translation_depth_acceleration']),0.)

    def test_invalid_reliability_and_depth_axis_are_rejected(self):
        values=self.inputs()
        bad_reliability=([0.]*4,[0,0,0,0,0],[False]*5,
                         [0.,0.,float('nan'),0.,0.],[0.,0.,float('inf'),0.,0.],
                         [0.,0.,-.1,0.,0.],[0.,0.,1.1,0.,0.],[[0.]]*5)
        for reliability in bad_reliability:
            with self.subTest(reliability=reliability),self.assertRaisesRegex(ValueError,'depth_reliability'):
                acceleration_regularization(*values,MultiviewConfig(),depth_reliability=reliability)
        for axis in ([0,0,0],[0,0,2],[0,1],[0,float('nan'),1],[0,0,float('inf')],[0,0,1j]):
            with self.subTest(axis=axis),self.assertRaisesRegex(ValueError,'depth_axis'):
                acceleration_regularization(*values,MultiviewConfig(),
                    depth_reliability=[.5]*5,depth_axis=axis)


if __name__=='__main__':unittest.main()
