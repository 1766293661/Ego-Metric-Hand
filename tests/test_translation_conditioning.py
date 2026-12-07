"""Physical invariance and useful convergence of optimizer unit scaling."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import os
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ego_hand_pipeline.optimization import make_hand_model
import ego_hand_pipeline.legacy.optimize_multiview as api

ROOT=Path(__file__).resolve().parents[1]


class CaptureLBFGS:
    records=[]
    def __init__(self,parameters,**kwargs):
        self.parameters=list(parameters)
        self.state={p:{}for p in self.parameters}
    def zero_grad(self,set_to_none=True):
        for p in self.parameters:p.grad=None
    def step(self,closure):
        loss=closure()
        self.records.append({'loss':float(loss.detach()),
            'values':[p.detach().clone()for p in self.parameters],
            'gradients':[p.grad.detach().clone()for p in self.parameters]})
        return loss


class TranslationConditioningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        assets = os.environ.get('EGO_HAND_TEST_ASSETS')
        if not assets:
            raise unittest.SkipTest('Set EGO_HAND_TEST_ASSETS to optional licensed MANO/profile test assets')
        assets = Path(assets)
        profile, model = assets/'right.json', assets/'MANO_RIGHT.pkl'
        if not profile.is_file() or not model.is_file():
            raise unittest.SkipTest('Optional right.json and MANO_RIGHT.pkl are not installed')
        cls.model=make_hand_model('right', profile, model)

    def scene(self):
        n=4;theta=np.zeros((n,48),np.float32)
        theta[:,:3]=[.55,-.32,1.35]
        theta[:,3:]=self.model.prior_pose_mean.detach().numpy()
        theta[:,[3,12,21,30,39]]+=.35
        translation=np.tile([.015,.02,.55],(n,1)).astype(np.float32)
        translation[:,0]+=np.arange(n)*.001
        k=np.tile([[800.,0.,800.],[0.,800.,600.],[0.,0.,1.]],(3,1,1)).astype(np.float32)
        r=np.tile(np.eye(3),(3,1,1)).astype(np.float32)
        t=np.asarray([[0,0,0],[-.08,0,0],[-.04,.01,0]],np.float32)
        with torch.inference_mode():
            joints=self.model(torch.tensor(theta[:,:3]),torch.tensor(theta[:,3:]))['joints']+torch.tensor(translation)[:,None]
            pixels=api.project_views(joints,*[torch.tensor(x)for x in(k,np.zeros((3,4),np.float32),r,t)],
                projection_kind=np.ones(3,np.int8)).numpy()
        seed=theta.copy();seed[:,:3]+=[.15,-.12,.14];seed[:,3:]+=.12
        wrist=translation+np.asarray([.012,-.014,.03],np.float32)
        data={'keypoints':pixels,'scores':np.ones((n,3,21),np.float32),
            'native_sdk_scores':np.full((n,3,21),np.nan,np.float32),
            'point_valid_mask':np.ones((n,3,21),bool),'K':k,'D':np.zeros((3,4),np.float32),
            'R':r,'t':t,'projection_kind':np.ones(3,np.int8),'resolution':np.tile([1600,1200],(3,1)),
            'frame_indices':np.tile(np.arange(n)[:,None],(1,3)),
            'timestamps_ns':1796027240304169000+np.arange(n,dtype=np.int64)*16667000,
            'initial_theta':seed,'initial_translation_m':wrist}
        return data,theta,translation

    def test_scaled_variables_preserve_physical_projection_loss_and_gradients(self):
        data,_,_=self.scene();before=deepcopy(data)
        config=api.MultiviewConfig(outer_steps=1,lbfgs_iterations=1,window_frames=4,context_frames=0)
        records={};results={}
        for unit in (1.,.1,.01):
            CaptureLBFGS.records=[]
            with patch.object(api.torch.optim,'LBFGS',CaptureLBFGS):
                results[unit]=api.fit_multiview_sequence(data,self.model,config=replace(config,translation_parameter_scale_m=unit),progress=None)
            records[unit]=CaptureLBFGS.records[0]
        for unit in (.1,.01):
            np.testing.assert_allclose(results[unit]['translation_m'],results[1.]['translation_m'],atol=1e-7,rtol=0)
            np.testing.assert_allclose(results[unit]['projected_keypoints'],results[1.]['projected_keypoints'],atol=2e-4,rtol=0)
            self.assertAlmostEqual(records[unit]['loss'],records[1.]['loss'],places=3)
            torch.testing.assert_close(records[unit]['gradients'][0],records[1.]['gradients'][0],atol=3e-4,rtol=2e-5)
            torch.testing.assert_close(records[unit]['gradients'][1]/unit,records[1.]['gradients'][1],atol=.01,rtol=2e-4)
        for key,value in data.items():np.testing.assert_array_equal(value,before[key])

    def test_default_unit_one_matches_explicit_legacy_parameterization(self):
        data,_,_=self.scene()
        config=api.MultiviewConfig(outer_steps=1,lbfgs_iterations=1,window_frames=4,context_frames=0)
        self.assertEqual(config.translation_parameter_scale_m,1.)
        def run(cfg):
            CaptureLBFGS.records=[]
            with patch.object(api.torch.optim,'LBFGS',CaptureLBFGS):
                result=api.fit_multiview_sequence(data,self.model,config=cfg,progress=None)
            return result,CaptureLBFGS.records[0]
        default,record=run(config);explicit,_=run(replace(config,translation_parameter_scale_m=1.))
        np.testing.assert_array_equal(default['projected_keypoints'],explicit['projected_keypoints'])
        raw=torch.tensor(data['initial_translation_m']);z=raw[:,2]-config.min_wrist_depth_m
        raw[:,2]=z+torch.log(-torch.expm1(-z))
        torch.testing.assert_close(record['values'][1],raw,atol=0,rtol=0)

    def test_high_pose_real_mano_short_fit_reduces_mcp_without_scale_regression(self):
        data,_,_=self.scene();config=api.MultiviewConfig(window_frames=4,context_frames=0,
            outer_steps=2,lbfgs_iterations=60,temporal_weight=.01,prior_weight=.0001)
        mask=api.observation_inputs(data,config).measurement_mask
        with torch.inference_mode():
            theta=torch.tensor(data['initial_theta']);wrist=torch.tensor(data['initial_translation_m'])
            joints=self.model(theta[:,:3],theta[:,3:])['joints']+wrist[:,None]
            initial=api.project_views(joints,*[torch.tensor(data[k])for k in('K','D','R','t')],projection_kind=data['projection_kind']).numpy()
        ids=[5,9,13,17]
        before=float(np.linalg.norm(initial-data['keypoints'],axis=-1)[:,:,ids][mask[:,:,ids]].mean())
        results={}
        for unit in (1.,.1):
            fit=api.fit_multiview_sequence(data,self.model,config=replace(config,translation_parameter_scale_m=unit),progress=None)
            error=np.linalg.norm(fit['projected_keypoints']-data['keypoints'],axis=-1)
            results[unit]=float(error[:,:,ids][mask[:,:,ids]].mean())
            self.assertTrue(np.isfinite(fit['theta']).all())
            self.assertTrue((fit['translation_m'][:,2]>config.min_wrist_depth_m).all())
        self.assertLess(results[.1],before*.15)
        self.assertLessEqual(results[.1],results[1.]*1.1+.2)

    def test_invalid_translation_units_fail_before_fit(self):
        data,_,_=self.scene()
        for unit in (0.,-1.,float('nan'),float('inf'),True):
            with self.subTest(unit=unit),self.assertRaisesRegex(ValueError,'translation_parameter_scale_m'):
                api.fit_multiview_sequence(data,self.model,config=api.MultiviewConfig(translation_parameter_scale_m=unit),progress=None)

    def test_optional_local_rotation_weight_has_safe_legacy_default_and_validation(self):
        data,_,_=self.scene()
        self.assertEqual(api.MultiviewConfig().local_rotation_acceleration_weight,0.)
        for value in (-.1,float('nan'),float('inf'),True):
            with self.subTest(value=value),self.assertRaisesRegex(ValueError,'local_rotation_acceleration_weight'):
                api.fit_multiview_sequence(data,self.model,config=api.MultiviewConfig(local_rotation_acceleration_weight=value),progress=None)


if __name__=='__main__':unittest.main()
