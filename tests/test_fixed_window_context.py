"""Committed context must be fixed in the actual loss and physical output."""
from copy import deepcopy
from dataclasses import asdict
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import ego_hand_pipeline.optimization as orchestration
from ego_hand_pipeline.legacy import optimize_multiview as api
from tests.test_new_optimizer import ToyHand,cameras,packets


class DeliberatelyPerturbParameters:
    """Test an optimizer that even attempts to move fixed parameter entries."""
    records=[]
    def __init__(self,params,**kwargs):
        self.params=list(params);self.state={p:{}for p in self.params}
    def zero_grad(self,set_to_none=True):
        for p in self.params:p.grad=None
    def step(self,closure):
        closure()
        with torch.no_grad():
            self.params[0].add_(.03)
            self.params[1].add_(.004)
        loss=closure()
        self.records.append([p.grad.detach().clone()for p in self.params])
        self.state[self.params[0]]['n_iter']=1
        return loss


class FixedContextTests(unittest.TestCase):
    def scene(self):
        torch.set_num_threads(1);model=ToyHand();n=6
        theta=np.zeros((n,48),np.float32);theta[:,:3]=[.4,-.1,1.2];theta[:,3]=.3
        wrist=np.tile([.012,.015,.55],(n,1)).astype(np.float32);wrist[:,0]+=np.arange(n)*.001
        K=np.tile([[800.,0.,800.],[0.,800.,600.],[0.,0.,1.]],(3,1,1)).astype(np.float32)
        R=np.tile(np.eye(3),(3,1,1)).astype(np.float32)
        t=np.array([[0,0,0],[-.08,0,0],[-.04,.01,0]],np.float32);D=np.zeros((3,4),np.float32)
        with torch.inference_mode():
            joints=model(torch.tensor(theta[:,:3]),torch.tensor(theta[:,3:]))['joints']+torch.tensor(wrist)[:,None]
            uv=api.project_views(joints,*[torch.tensor(a)for a in(K,D,R,t)],projection_kind=np.ones(3,np.int8)).numpy()
        seed=theta.copy();seed[:,:3]+=[.06,-.04,.05]
        position=wrist+np.asarray([.006,-.004,.012],np.float32)
        data={'keypoints':uv,'scores':np.ones((n,3,21),np.float32),'native_sdk_scores':np.full((n,3,21),np.nan,np.float32),
            'K':K,'D':D,'R':R,'t':t,'projection_kind':np.ones(3,np.int8),
            'resolution':np.tile([1600,1200],(3,1)), 'frame_indices':np.tile(np.arange(n)[:,None],(1,3)),
            'timestamps_ns':1796027240304169000+np.arange(n,dtype=np.int64)*16667000,
            'initial_theta':seed,'initial_translation_m':position}
        config=api.MultiviewConfig(window_frames=n,context_frames=2,outer_steps=1,lbfgs_iterations=25,
            threads=1,translation_parameter_scale_m=.1,temporal_weight=.01,prior_weight=.0001)
        return model,data,config

    def test_no_mask_and_all_false_have_identical_fresh_behavior(self):
        model,data,config=self.scene()
        baseline=api.fit_multiview_sequence(data,model,config=config,progress=None)
        explicit=api.fit_multiview_sequence({**data,'fixed_seed_context_mask':np.zeros(6,bool)},model,config=config,progress=None)
        for name in ('theta','translation_m','joints_reference_m','projected_keypoints','optimizer_target_weights'):
            np.testing.assert_array_equal(baseline[name],explicit[name])

    def test_prefix_frozen_in_loss_gradients_and_materialized_output(self):
        model,data,config=self.scene();data['fixed_seed_context_mask']=np.arange(6)<2
        before=deepcopy(data);calls=[];real_loss=api.multiview_loss
        def spy(theta,wrist,*args,**kwargs):
            calls.append((theta.detach().numpy().copy(),wrist.detach().numpy().copy()))
            return real_loss(theta,wrist,*args,**kwargs)
        DeliberatelyPerturbParameters.records=[]
        with patch.object(api,'multiview_loss',side_effect=spy),patch.object(api.torch.optim,'LBFGS',DeliberatelyPerturbParameters):
            result=api.fit_multiview_sequence(data,model,config=config,progress=None)
        self.assertGreater(len(calls),2)
        for pose,wrist in calls:
            np.testing.assert_array_equal(pose[:2],data['initial_theta'][:2])
            np.testing.assert_array_equal(wrist[:2],data['initial_translation_m'][:2])
        self.assertTrue(any(not np.array_equal(p[2:],data['initial_theta'][2:])for p,w in calls))
        for gradients in DeliberatelyPerturbParameters.records:
            self.assertEqual(float(gradients[0][:2].abs().sum()),0.)
            self.assertEqual(float(gradients[1][:2].abs().sum()),0.)
            self.assertGreater(float(gradients[0][2:].abs().sum()+gradients[1][2:].abs().sum()),0.)
        np.testing.assert_array_equal(result['theta'][:2],data['initial_theta'][:2])
        np.testing.assert_array_equal(result['translation_m'][:2],data['initial_translation_m'][:2])
        with torch.inference_mode():
            expected=model(torch.tensor(result['theta'][:2,:3]),torch.tensor(result['theta'][:2,3:]))['joints'].numpy()+result['translation_m'][:2,None]
        np.testing.assert_array_equal(result['joints_reference_m'][:2],expected)
        for name,value in data.items():np.testing.assert_array_equal(value,before[name])

    def test_fixed_depth_near_floor_is_not_numerically_clamped(self):
        model,data,config=self.scene();data['fixed_seed_context_mask']=np.arange(6)<1
        data['initial_translation_m'][0,2]=np.float32(config.min_wrist_depth_m+.00002)
        with patch.object(api.torch.optim,'LBFGS',DeliberatelyPerturbParameters):
            result=api.fit_multiview_sequence(data,model,config=config,progress=None)
        np.testing.assert_array_equal(result['translation_m'][0],data['initial_translation_m'][0])

    def test_malformed_or_nonfinite_context_fails_before_fit(self):
        model,data,config=self.scene()
        for mask in (np.zeros(5,bool),np.zeros(6,np.int64),np.zeros((6,1),bool)):
            with self.subTest(shape=mask.shape),self.assertRaisesRegex(ValueError,'boolean flags'):
                api.fit_multiview_sequence({**data,'fixed_seed_context_mask':mask},model,config=config,progress=None)
        for field,column,value in [('initial_theta',0,np.nan),('initial_translation_m',0,np.inf),
                ('initial_translation_m',2,config.min_wrist_depth_m)]:
            altered=deepcopy(data);altered['fixed_seed_context_mask']=np.arange(6)<2
            altered[field][0,column]=value
            with self.subTest(field=field,value=value),self.assertRaisesRegex(ValueError,'Fixed committed context'):
                api.fit_multiview_sequence(altered,model,config=config,progress=None)

    def test_parent_preparation_and_worker_serialization_preserve_context_mask(self):
        with tempfile.TemporaryDirectory()as output:
            engine=orchestration.WindowOptimizer(cameras(),{'right':'toy'},
                {'articulated_initialization':False,'progress':False,'smoothing':False},output,
                model_factory=lambda *args:ToyHand())
            rows=list(packets(8));theta=np.arange(48,dtype=np.float32)*.001;wrist=np.array([.01,-.01,.55],np.float32)
            stamp=rows[2]['timestamp_ns'];engine._context_seeds['right'][stamp]=(theta,wrist)
            data=engine._prepare_window(rows,'right')
            expected=np.zeros(8,bool);expected[2]=True
            np.testing.assert_array_equal(data['fixed_seed_context_mask'],expected)
            np.testing.assert_array_equal(data['initial_theta'][2],theta)
            np.testing.assert_array_equal(data['initial_translation_m'][2],wrist)
            transferred=pickle.loads(pickle.dumps(data))
            key=('right','toy-profile','toy-model')
            seen={}
            def prepared(observations,model,config):
                seen['mask']=observations['fixed_seed_context_mask'];seen['theta']=observations['initial_theta'];seen['wrist']=observations['initial_translation_m']
                return {'worker_received_context':True}
            with patch.dict(orchestration._PROCESS_MODELS,{key:ToyHand()},clear=True),patch.object(orchestration,'_fit_prepared_window',side_effect=prepared):
                result=orchestration._fit_window_process(transferred,'right','toy-profile','toy-model',asdict(engine.config))
            self.assertTrue(result['worker_received_context'])
            np.testing.assert_array_equal(seen['mask'],expected)
            np.testing.assert_array_equal(seen['theta'][2],theta)
            np.testing.assert_array_equal(seen['wrist'][2],wrist)

    def test_unsupported_endpoint_nan_rule_survives_fixed_context(self):
        model,data,config=self.scene()
        data['keypoints'][[0,5]]=np.nan;data['scores'][[0,5]]=np.nan
        data['fixed_seed_context_mask']=np.arange(6)<2
        result=api.fit_multiview_sequence(data,model,config=config,progress=None)
        for key in ('theta','translation_m','joints_reference_m','projected_keypoints'):
            self.assertTrue(np.isnan(result[key][[0,5]]).all())
        np.testing.assert_array_equal(result['theta'][1],data['initial_theta'][1])
        np.testing.assert_array_equal(result['translation_m'][1],data['initial_translation_m'][1])
        self.assertFalse(result['frame_status'][[0,5]].any())
        self.assertTrue(np.isnan(data['keypoints'][[0,5]]).all())


if __name__=='__main__':unittest.main()
