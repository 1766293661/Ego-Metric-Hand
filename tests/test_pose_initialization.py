"""Synthetic calibrated palm seed accuracy and honest fallback behavior."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from ego_hand_pipeline.pose_initialization import initialize_from_multiview,triangulate_palm
from tests.test_new_optimizer import ToyHand


class MultiViewPoseInitializationTests(unittest.TestCase):
    def fixture(self):
        model=ToyHand()
        n=6
        rotation=Rotation.from_euler('xyz',[.35,-.3,2.1]).as_matrix()
        with torch.inference_mode():local=model(torch.zeros((1,3)),torch.zeros((1,45)))['joints'][0].numpy()
        wrist=np.tile([.025,.04,.6],(n,1));wrist[:,0]+=np.arange(n)*.002
        joints=local[None]@rotation.T+wrist[:,None]
        q=Rotation.from_euler('x',.25).as_matrix()
        r=np.asarray([np.eye(3),np.eye(3),q])
        t=np.asarray([[-.08,0,0],[0,0,0],q@np.array([-.04,.002,0])])
        k=np.tile([[500.,0.,320.],[0.,500.,240.],[0.,0.,1.]],(3,1,1))
        points=np.empty((n,3,21,2))
        for v in range(3):
            xyz=joints@r[v].T+t[v]
            h=xyz@k[v].T
            points[:,v]=h[...,:2]/h[...,2:]
        data={'keypoints':points,'K':k,'D':np.zeros((3,4)),'R':r,'t':t,
            'projection_kind':np.ones(3,np.int8),'point_valid_mask':np.ones((n,3,21),bool),
            'frame_indices':np.tile(np.arange(n)[:,None],(1,3)), 'detection_valid':np.ones((n,3),bool)}
        return model,data,rotation,wrist

    def test_recovers_same_frame_wrist_and_window_palm_orientation(self):
        model,data,rotation,wrist=self.fixture()
        theta=np.zeros((6,48),np.float32);fallback=np.tile([0,0,.9],(6,1)).astype(np.float32)
        snapshot=data['keypoints'].copy()
        pose,t,meta=initialize_from_multiview(data,model,theta,fallback)
        np.testing.assert_allclose(t,wrist,atol=5e-8)
        np.testing.assert_allclose(Rotation.from_rotvec(pose[:,:3]).as_matrix(),np.tile(rotation,(6,1,1)),atol=2e-7)
        np.testing.assert_array_equal(pose[:,3:],theta[:,3:])
        np.testing.assert_array_equal(data['keypoints'],snapshot)
        self.assertFalse(meta['new_2d_observations_created'])
        self.assertEqual(meta['translation_frames'],6)

    def test_outlying_view_rejected_by_pair_consensus(self):
        model,data,_,wrist=self.fixture()
        data['keypoints'][:,2,:,0]+=150.
        pose,t,meta=initialize_from_multiview(data,model,np.zeros((6,48)),np.tile([0,0,.9],(6,1)))
        np.testing.assert_allclose(t,wrist,atol=5e-8)
        self.assertEqual(meta['translation_frames'],6)

    def test_single_view_or_zero_parallax_preserves_fallback(self):
        for case in ('single','parallel'):
            with self.subTest(case=case):
                model,data,_,_=self.fixture()
                if case=='single':
                    data['point_valid_mask'][:,1:]=False;data['keypoints'][:,1:]=np.nan
                else:
                    data['R'][:]=np.eye(3);data['t'][:]=0
                    data['keypoints'][:]=data['keypoints'][:,1:2]
                theta=np.ones((6,48),np.float32)*.01;t=np.tile([.1,.2,.8],(6,1)).astype(np.float32)
                a,b,meta=initialize_from_multiview(data,model,theta,t)
                np.testing.assert_array_equal(a,theta);np.testing.assert_array_equal(b,t)
                self.assertEqual(meta['translation_frames'],0)

    def narrow_fixture(self, baseline=.005, wrong_view_offset_px=-3.):
        model,data,rotation,_ = self.fixture()
        n = len(data['keypoints'])
        truth = np.tile([.025,.04,1.],(n,1))
        with torch.inference_mode():
            local = model(torch.zeros((1,3)),torch.zeros((1,45)))['joints'][0].numpy()
        xyz = local[None]@rotation.T+truth[:,None]
        data['R'] = np.tile(np.eye(3),(2,1,1))
        data['t'] = np.asarray([[-baseline,0.,0.],[0.,0.,0.]])
        data['K'] = data['K'][:2].copy()
        data['D'] = data['D'][:2].copy()
        data['projection_kind'] = data['projection_kind'][:2].copy()
        data['point_valid_mask'] = data['point_valid_mask'][:,:2].copy()
        data['detection_valid'] = data['detection_valid'][:,:2].copy()
        data['frame_indices'] = data['frame_indices'][:,:2].copy()
        data['keypoints'] = np.empty((n,2,21,2))
        for view in range(2):
            projected = (xyz+data['t'][view])@data['K'][view].T
            data['keypoints'][:,view] = projected[...,:2]/projected[...,2:]
        # A coherent error can satisfy epipolar/reprojection checks while the
        # tiny baseline makes the apparent metric depth substantially wrong.
        data['keypoints'][:,0,:,0] += wrong_view_offset_px
        return model,data,rotation,truth

    def test_weak_short_baseline_uses_metric_palm_depth_without_changing_pixels(self):
        model,data,rotation,truth = self.narrow_fixture()
        snapshot = {key:value.copy() for key,value in data.items()}
        raw,_,_ = triangulate_palm(data)
        self.assertTrue((raw[:,0,2] < .5).all())
        theta = np.zeros((6,48),np.float32)
        fallback = np.tile([0.,0.,.6],(6,1)).astype(np.float32)
        pose,wrist,report = initialize_from_multiview(data,model,theta,fallback)
        np.testing.assert_allclose(wrist,truth,atol=2e-6)
        np.testing.assert_allclose(Rotation.from_rotvec(pose[:,:3]).as_matrix(),
            np.tile(rotation,(6,1,1)),atol=2e-6)
        self.assertEqual(report['depth_reference_view'],1)
        self.assertEqual(report['depth_reliability'],[0.]*6)
        self.assertEqual(report['monocular_depth_frames'],6)
        self.assertEqual(report['palm_consensus_frames'],0)
        for key in snapshot:
            np.testing.assert_array_equal(data[key],snapshot[key])

    def test_partial_uncertainty_blends_depth_and_recomputes_reference_ray_xy(self):
        model,data,_,truth = self.narrow_fixture(baseline=.01,wrong_view_offset_px=-2.)
        raw,_,_ = triangulate_palm(data)
        _,wrist,report = initialize_from_multiview(data,model,np.zeros((6,48)),
            np.tile([0.,0.,.6],(6,1)))
        alpha = np.asarray(report['depth_reliability'])
        self.assertTrue(((alpha > 0)&(alpha < 1)).all())
        expected_z = alpha*raw[:,0,2]+(1-alpha)*truth[:,2]
        expected_xyz = truth/truth[:,2,None]*expected_z[:,None]
        np.testing.assert_allclose(wrist,expected_xyz,atol=2e-6)
        self.assertEqual(report['blended_depth_frames'],6)

    def test_weak_depth_without_a_supported_palm_preserves_caller_fallback(self):
        model,data,_,_ = self.narrow_fixture()
        data['point_valid_mask'][:,:,5:] = False
        theta = np.full((6,48),.01,np.float32)
        fallback = np.tile([.1,.2,.8],(6,1)).astype(np.float32)
        poses,wrist,report = initialize_from_multiview(data,model,theta,fallback)
        np.testing.assert_array_equal(poses,theta)
        np.testing.assert_array_equal(wrist,fallback)
        self.assertEqual(report['translation_frames'],0)
        self.assertEqual(report['caller_fallback_depth_frames'],6)

    def test_strong_geometry_keeps_fixed_context_exactly(self):
        model,data,_,truth = self.fixture()
        theta = np.zeros((6,48),np.float32);theta[:2,:3] = [.1,.2,.3]
        fallback = np.tile([.1,.2,.8],(6,1)).astype(np.float32)
        data['fixed_seed_context_mask'] = np.asarray([True,True,False,False,False,False])
        poses,wrist,report = initialize_from_multiview(data,model,theta,fallback)
        np.testing.assert_array_equal(poses[:2],theta[:2])
        np.testing.assert_array_equal(wrist[:2],fallback[:2])
        np.testing.assert_allclose(wrist[2:],truth[2:],atol=5e-8)
        self.assertEqual(report['depth_reliability'],[1.]*6)


if __name__=='__main__':unittest.main()
