"""Short geometry/gradient regressions for optional articulated pose seeds."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from ego_hand_pipeline.articulated_seed import initialize_articulated, triangulate_articulated
from ego_hand_pipeline.optimization import make_hand_model
from ego_hand_pipeline.legacy.optimize_multiview import MultiviewConfig, project_views


ROOT=Path(__file__).resolve().parents[1]


class ArticulatedSeedTests(unittest.TestCase):
    def model(self, side, directory):
        assets = os.environ.get('EGO_HAND_TEST_ASSETS')
        if not assets:
            self.skipTest('Set EGO_HAND_TEST_ASSETS to optional licensed MANO test assets')
        path=Path(assets)/('MANO_'+side.upper()+'.pkl')
        if not path.is_file():
            self.skipTest('Local real MANO asset unavailable')
        profile=Path(directory)/(side+'.json')
        profile.write_text(json.dumps({'side':side,'mirror':False,'betas':[0.]*10,'scale':1.}))
        return make_hand_model(side,profile,path)

    def data(self, model):
        n=4
        pose=np.tile(model.prior_pose_mean.detach().numpy(),(n,1)).astype(np.float32)
        # A known non-neutral articulated target, with no image/SDK inference.
        pose[:,[1,4,7,10,13,16,19,22,25,28,31,34,37,40,43]]+=.35
        theta=np.c_[np.tile([.3,-.2,.1],(n,1)),pose].astype(np.float32)
        wrist=np.tile([.01,.01,.55],(n,1)).astype(np.float32)
        k=np.tile([[600.,0,320],[0,600.,240],[0,0,1]],(2,1,1)).astype(np.float32)
        d=np.zeros((2,4),np.float32);r=np.tile(np.eye(3),(2,1,1)).astype(np.float32)
        t=np.asarray([[0,0,0],[-.075,0,0]],np.float32)
        with torch.inference_mode():
            xyz=model(torch.tensor(theta[:,:3]),torch.tensor(theta[:,3:]))['joints']+torch.tensor(wrist[:,None])
            pixels=project_views(xyz,*[torch.tensor(a)for a in(k,d,r,t)],projection_kind=[1,1]).numpy()
        data={'K':k,'D':d,'R':r,'t':t,'projection_kind':np.ones(2,np.int8),
            'keypoints':pixels,'scores':np.ones((n,2,21),np.float32),
            'point_valid_mask':np.ones((n,2,21),bool),'detection_valid':np.ones((n,2),bool),
            'frame_indices':np.tile(np.arange(n)[:,None],(1,2)),
            'timestamps_ns':np.arange(n,dtype=np.int64)*16_666_667,
            'resolution':np.tile([640,480],(2,1))}
        initial=theta.copy();initial[:,3:]=model.prior_pose_mean.detach().numpy()
        return data,initial,wrist,xyz.numpy()

    def test_right_and_left_pixel_seed_improve_same_original_observations(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as temporary:
            for side in ('right','left'):
                with self.subTest(side=side):
                    model=self.model(side,temporary);data,pose,wrist,_=self.data(model)
                    target=data['keypoints'].copy();before_pose=pose.copy();before_t=wrist.copy()
                    beta=model.betas.clone();scale=model.scale.clone()
                    result,t,report=initialize_articulated(data,model,pose,wrist,iterations=60)
                    self.assertEqual(report['accepted_frames'],4)
                    self.assertLess(report['mean_original_pixel_objective_selected'],
                        report['mean_original_pixel_objective_before']*.4)
                    np.testing.assert_array_equal(data['keypoints'],target)
                    np.testing.assert_array_equal(pose,before_pose);np.testing.assert_array_equal(wrist,before_t)
                    self.assertTrue(torch.equal(model.betas,beta));self.assertTrue(torch.equal(model.scale,scale))
                    self.assertTrue(np.isfinite(result).all());self.assertTrue(np.isfinite(t).all())

    def test_exact_multiview_triangulation_is_metric_and_weak_baseline_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            model=self.model('right',temporary);data,_,_,truth=self.data(model)
            points,report=triangulate_articulated(data,model)
            self.assertGreater(report['triangulated_joint_count'],70)
            finite=np.isfinite(points).all(-1)
            np.testing.assert_allclose(points[finite],truth[finite],atol=2e-6)
            data['t'][1]=0
            points,_=triangulate_articulated(data,model)
            self.assertFalse(np.isfinite(points).any())

    def test_missing_observations_leave_seed_untouched_and_never_fill_pixels(self):
        with tempfile.TemporaryDirectory() as temporary:
            model=self.model('right',temporary);data,pose,wrist,_=self.data(model)
            data['point_valid_mask'][:]=False;data['keypoints'][:]=np.nan
            result,t,report=initialize_articulated(data,model,pose,wrist,iterations=5)
            np.testing.assert_array_equal(result,pose);np.testing.assert_array_equal(t,wrist)
            self.assertEqual(report['accepted_frames'],0)
            self.assertTrue(np.isnan(data['keypoints']).all())

    def test_triangulated_ik_then_l2_seed_uses_original_pixels_and_quality_mask(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as temporary:
            model=self.model('left',temporary);data,pose,wrist,_=self.data(model)
            original=data['keypoints'].copy()
            data['observation_weight']=np.ones_like(data['scores'])
            data['observation_weight'][:,1,20]=0
            points,_=triangulate_articulated(data,model)
            self.assertTrue(np.isnan(points[:,20]).all())
            result,t,report=initialize_articulated(data,model,pose,wrist,iterations=35,
                mode='triangulated',triangulation_iterations=35,pixel_loss='l2')
            self.assertGreater(report['accepted_frames'],0)
            self.assertLess(report['mean_original_pixel_objective_selected'],
                report['mean_original_pixel_objective_before'])
            np.testing.assert_array_equal(data['keypoints'],original)
            self.assertTrue(np.isfinite(result).all());self.assertTrue(np.isfinite(t).all())

    def test_world_diagnostic_is_only_a_pose_seed_selected_against_unchanged_pixels(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as temporary:
            model=self.model('left',temporary);data,pose,wrist,truth=self.data(model)
            relative=truth-truth[:,:1]
            data['world_landmarks_m_diagnostic']=np.stack([relative,relative],axis=1)
            world=data['world_landmarks_m_diagnostic'].copy();pixels=data['keypoints'].copy()
            result,t,report=initialize_articulated(data,model,pose,wrist,iterations=40,
                mode='world',triangulation_iterations=40,pixel_loss='l2')
            self.assertGreater(report['world_seed']['candidate_count'],0)
            self.assertGreater(report['world_seed']['selected_candidate_frames'],0)
            self.assertLess(report['mean_original_pixel_objective_selected'],
                report['mean_original_pixel_objective_before'])
            np.testing.assert_array_equal(data['keypoints'],pixels)
            np.testing.assert_array_equal(data['world_landmarks_m_diagnostic'],world)
            self.assertFalse(report['new_2d_observations_created'])


if __name__=='__main__':unittest.main()
