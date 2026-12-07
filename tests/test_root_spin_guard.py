"""SO(3) root-speed guard catches fast flips without penalizing normal motion."""
import math
import unittest

import torch

from ego_hand_pipeline.legacy.optimize_multiview import MultiviewConfig
from ego_hand_pipeline.legacy.temporal_regularization import acceleration_regularization


def config(limit=0.):
    value=MultiviewConfig()
    value.root_angular_speed_limit_rad_s=limit
    return value


class RootSpinGuardTests(unittest.TestCase):
    def inputs(self,angles,times=None):
        n=len(angles)
        times=torch.arange(n,dtype=torch.float64)/60 if times is None else torch.tensor(times,dtype=torch.float64)
        theta=torch.zeros((n,48),dtype=torch.float64)
        theta[:,2]=torch.tensor(angles,dtype=torch.float64)
        theta.requires_grad_()
        wrist=torch.stack([times*.2,times*-.1,times*.3+.6],-1).requires_grad_()
        joints=torch.zeros((n,21,3),dtype=torch.float64,requires_grad=True)
        return theta,wrist,joints,times,torch.ones(n,dtype=torch.bool)

    def test_default_zero_limit_and_below_limit_preserve_loss_and_terms_exactly(self):
        values=self.inputs([0.,.04,.10,.16],times=[0.,.02,.05,.08])
        legacy,legacy_terms=acceleration_regularization(*values,config())
        # Missing configuration fields in older callers also disable the guard.
        missing=config();del missing.root_angular_speed_limit_rad_s
        unchanged,unchanged_terms=acceleration_regularization(*values,missing)
        safe,safe_terms=acceleration_regularization(*values,config(12.))
        self.assertTrue(torch.equal(legacy,unchanged))
        self.assertTrue(torch.equal(legacy,safe))
        for name,value in legacy_terms.items():
            self.assertTrue(torch.equal(value,unchanged_terms[name]),name)
            self.assertTrue(torch.equal(value,safe_terms[name]),name)
        self.assertEqual(float(safe_terms['root_angular_speed_excess']),0.)

    def test_above_limit_has_positive_cost_and_gradient_reduces_rotation_jump(self):
        values=self.inputs([0.,.6],times=[0.,.02])
        baseline,_=acceleration_regularization(*values,config())
        guarded,terms=acceleration_regularization(*values,config(12.))
        self.assertEqual(float(baseline),0.)
        self.assertGreater(float(terms['root_angular_speed_excess']),0.)
        guarded.backward()
        self.assertGreater(float(values[0].grad[1,2]),0.)
        self.assertLess(float(values[0].grad[0,2]),0.)
        for value in values[:3]:self.assertTrue(torch.isfinite(value.grad).all())
        expected=((2*math.sin(.6/2)-2*math.sin(12*.02/2))/.02)**2/4**2
        self.assertAlmostEqual(float(guarded),expected,places=12)

    def test_alternating_pi_rotations_are_not_hidden_by_acceleration_aliasing(self):
        values=self.inputs([0.,math.pi,0.,math.pi,0.])
        baseline,base_terms=acceleration_regularization(*values,config())
        guarded,terms=acceleration_regularization(*values,config(12.))
        self.assertLess(float(base_terms['rotation_acceleration']),1e-20)
        self.assertLess(float(baseline),1e-20)
        self.assertGreater(float(terms['root_angular_speed_excess']),100.)
        guarded.backward()
        for value in values[:3]:self.assertTrue(torch.isfinite(value.grad).all())

    def test_equivalent_two_pi_branches_and_identity_have_finite_zero_guard(self):
        for angles in ([0.]*5,[2*math.pi*i for i in range(5)]):
            with self.subTest(angles=angles):
                values=self.inputs(angles)
                loss,terms=acceleration_regularization(*values,config(12.))
                self.assertEqual(float(terms['root_angular_speed_excess']),0.)
                loss.backward()
                for value in values[:3]:self.assertTrue(torch.isfinite(value.grad).all())

    def test_actual_capture_intervals_preserve_speed_threshold(self):
        costs=[]
        for dt in (.005,.015):
            for speed in (5.,30.):
                values=self.inputs([0.,speed*dt],times=[0.,dt])
                _,terms=acceleration_regularization(*values,config(12.))
                value=float(terms['root_angular_speed_excess'])
                if speed==5.:self.assertEqual(value,0.)
                else:
                    self.assertGreater(value,0.)
                    costs.append(value)
                    expected=((2*math.sin(speed*dt/2)-2*math.sin(12*dt/2))/dt)**2/4**2
                    self.assertAlmostEqual(value,expected,places=12)
        # Chord speed approaches angular speed as the capture interval shrinks.
        self.assertLess(abs(costs[1]/costs[0]-1),.03)

    def test_missing_frames_and_large_capture_gaps_exclude_edges(self):
        values=list(self.inputs([0.,2.,0.],times=[0.,.02,.04]))
        values[4][1]=False
        for index in range(3):
            values[index]=values[index].detach().clone()
            values[index][1]=float('nan');values[index].requires_grad_()
        loss,terms=acceleration_regularization(*values,config(12.))
        self.assertEqual(float(loss),0.)
        self.assertEqual(float(terms['root_angular_speed_excess']),0.)
        loss.backward()
        for value in values[:3]:self.assertTrue(torch.isfinite(value.grad).all())
        values=self.inputs([0.,2.],times=[0.,.5])
        loss,terms=acceleration_regularization(*values,config(12.))
        self.assertEqual(float(loss),0.)
        self.assertEqual(float(terms['root_angular_speed_excess']),0.)

    def test_only_root_rotation_is_guarded(self):
        values=list(self.inputs([0.,0.],times=[0.,.02]))
        theta=values[0].detach().clone();theta[1,5]=2.;theta.requires_grad_();values[0]=theta
        # Changing finger rotation and translating quickly do not activate it.
        values[1]=torch.tensor([[0.,0.,.5],[1.,1.,2.]],dtype=torch.float64,requires_grad=True)
        loss,terms=acceleration_regularization(*values,config(12.))
        self.assertEqual(float(loss),0.)
        self.assertEqual(float(terms['root_angular_speed_excess']),0.)

    def test_invalid_limit_is_rejected(self):
        values=self.inputs([0.,0.])
        for limit in (-1.,float('nan'),float('inf'),True,None):
            with self.subTest(limit=limit),self.assertRaisesRegex(ValueError,'root_angular_speed_limit'):
                acceleration_regularization(*values,config(limit))


if __name__=='__main__':unittest.main()
