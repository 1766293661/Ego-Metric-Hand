"""Independent synthetic camera geometry, including tempting wrong pairs."""
from copy import deepcopy
import unittest
import numpy as np

from ego_hand_pipeline.observation_quality import gate_multiview_observations,QUALITY_FLAGS


def scene(views=3):
    joints=np.zeros((21,3));joints[:,2]=.5
    for finger,start in enumerate((1,5,9,13,17)):
        for offset in range(4):
            joints[start+offset]=[-.033+finger*.0165,-.025-offset*.022,.5]
    joints[5]=[-.033,-.03,.5];joints[17]=[.033,-.03,.5]
    K=np.tile([[800.,0,800.],[0,800.,600.],[0,0,1.]],(views,1,1))
    R=np.tile(np.eye(3),(views,1,1));t=np.zeros((views,3));t[:,0]=-np.linspace(0,.08,views)
    points=[]
    for v in range(views):
        xyz=joints+t[v];p=xyz@K[v].T;points.append(p[:,:2]/p[:,2:])
    points=np.asarray(points)[None].astype(np.float32)
    return {'keypoints':points,'scores':np.full(points.shape[:-1],np.nan,np.float32),
        'native_sdk_scores':np.full(points.shape[:-1],np.nan,np.float32),
        'point_valid_mask':np.ones(points.shape[:-1],bool),'detection_valid':np.ones((1,views),bool),
        'frame_indices':np.zeros((1,views),np.int64),'K':K,'D':np.zeros((views,4)),
        'R':R,'t':t,'projection_kind':np.ones(views,np.int64),'resolution':np.tile([1600,1200],(views,1))}


class QualityTests(unittest.TestCase):
    def test_agreeing_calibrated_points_keep_all_raw_fields(self):
        data=scene();before=deepcopy(data)
        result,report=gate_multiview_observations(data,{'palm_width_m':.066})
        np.testing.assert_array_equal(result['observation_weight'],1.)
        self.assertEqual(report['rejected_measurements'],0)
        for key,value in before.items():
            np.testing.assert_array_equal(data[key],value)
            self.assertIs(result[key],data[key])
        self.assertTrue(np.isnan(result['scores']).all())

    def test_two_good_views_reject_third_without_preferred_camera(self):
        for outlier in range(3):
            with self.subTest(outlier=outlier):
                data=scene();data['keypoints'][0,outlier,:,1]+=100.
                result,report=gate_multiview_observations(data,{'palm_width_m':.066})
                self.assertFalse(result['measurement_mask'][0,outlier].any())
                self.assertTrue(result['measurement_mask'][0,np.arange(3)!=outlier].all())
                self.assertEqual(report['rejected_views'],1)
                self.assertEqual(report['rejected_view_events'][0]['rejected_view'],outlier)

    def test_two_disagreeing_views_downweight_both_do_not_choose_m02(self):
        data=scene(2);data['keypoints'][0,1,:,1]+=100
        result,report=gate_multiview_observations(data,{'palm_width_m':.066})
        self.assertTrue(result['measurement_mask'].all())
        np.testing.assert_array_equal(result['observation_weight'],.5)
        self.assertEqual(report['rejected_views'],0)
        self.assertTrue((result['camera_quality']&QUALITY_FLAGS['ambiguous_pair']).all())

    def test_one_finger_outlier_rejects_only_supported_point(self):
        data=scene();data['keypoints'][0,2,8,1]+=100
        result,report=gate_multiview_observations(data,{'palm_width_m':.066})
        self.assertFalse(result['measurement_mask'][0,2,8])
        self.assertEqual(int((~result['measurement_mask']).sum()),1)
        self.assertEqual(report['rejected_views'],0)

    def test_epipolar_row_agreement_cannot_override_implausible_metric_width(self):
        data=scene();data['keypoints'][0,1,:,0]=data['keypoints'][0,0,:,0]-2.
        data['keypoints'][0,2,:,1]+=100
        result,report=gate_multiview_observations(data,{'palm_width_m':.066})
        self.assertTrue(result['measurement_mask'].all())
        self.assertEqual(report['rejected_views'],0)
        self.assertEqual(report['metric_pair_unsupported_frames'],1)

    def test_missing_points_are_never_created_and_native_miss_is_ignored(self):
        data=scene();data['frame_indices'][0,2]=-1
        data['keypoints'][0,0,8]=np.nan;data['point_valid_mask'][0,0,8]=False
        result,report=gate_multiview_observations(data,{'palm_width_m':.066})
        self.assertFalse(result['measurement_mask'][0,2].any())
        self.assertFalse(result['measurement_mask'][0,0,8])
        self.assertTrue(np.isnan(result['keypoints'][0,0,8]).all())

    def test_virtual_rotation_does_not_change_consensus(self):
        data=scene();angle=.4
        Q=np.array([[1,0,0],[0,np.cos(angle),-np.sin(angle)],[0,np.sin(angle),np.cos(angle)]])
        ray=np.c_[data['keypoints'][0,2],np.ones(21)]@np.linalg.inv(data['K'][2]).T
        ray=ray@Q.T;p=ray@data['K'][2].T
        data['keypoints'][0,2]=p[:,:2]/p[:,2:]
        data['R'][2]=Q@data['R'][2];data['t'][2]=Q@data['t'][2]
        result,report=gate_multiview_observations(data,{'palm_width_m':.066})
        self.assertTrue(result['measurement_mask'].all())
        self.assertEqual(report['rejected_views'],0)

    def test_bad_camera_rotation_fails_before_quality_decisions(self):
        data=scene();data['R'][1,0,0]=2.
        with self.assertRaisesRegex(ValueError,'proper rotations'):
            gate_multiview_observations(data,{'palm_width_m':.066})

    def test_zero_coefficient_fisheye_is_not_treated_as_pinhole(self):
        import cv2
        data=scene();data['projection_kind'][:]=0
        for v in range(3):
            p=data['keypoints'][0,v]
            ray=np.c_[p,np.ones(21)]@np.linalg.inv(data['K'][v]).T
            data['keypoints'][0,v]=cv2.fisheye.projectPoints(ray.reshape(-1,1,3),np.zeros(3),np.zeros(3),data['K'][v],np.zeros(4))[0][:,0]
        result,report=gate_multiview_observations(data,{'palm_width_m':.066})
        self.assertTrue(result['measurement_mask'].all())
        self.assertGreater(report['trusted_pair_frames'],0)
        self.assertEqual(report['rejected_views'],0)


if __name__=='__main__':unittest.main()
